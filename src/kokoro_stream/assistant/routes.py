from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from flask import Blueprint, Flask, Response, jsonify, request

from kokoro_stream.assistant.briefing import SECTION_KEYS, BriefingWriter
from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.diagram import (
    NO_LLM_MESSAGE,
    DiagramError,
    build_response,
    diagram_budget_chars,
    generate_diagram,
    select_source,
)
from kokoro_stream.assistant.generators import AnswerGenerator, LLMUnavailable, build_generator
from kokoro_stream.assistant.llm import ChatLLM, OllamaChat, chat_llm_for
from kokoro_stream.assistant.metrics import AssistantMetrics
from kokoro_stream.assistant.pipeline import AssistantPipeline
from kokoro_stream.assistant.projects import (
    ProjectError,
    ProjectStore,
    extract_upload,
    supported_upload_suffixes,
    upload_page_count,
)
from kokoro_stream.assistant.retrieval import KnowledgeBase
from kokoro_stream.service.limits import ReleasingIterator, StreamLimiter
from kokoro_stream.service.metrics import Metrics
from kokoro_stream.streaming.pipeline import StreamingSynthesizer

logger = logging.getLogger(__name__)

NDJSON = "application/x-ndjson"
LLM_RECHECK_SECONDS = 15.0  # how often an app in offline mode looks for Ollama again
PUBLIC_ENDPOINTS = frozenset({"assistant.index", "assistant.chat", "assistant.static"})
MAX_HISTORY_CHARS = 4000
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class AssistantRequestError(ValueError):
    pass


def _parse_history(raw: Any, max_turns: int) -> list[dict[str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise AssistantRequestError("history must be a list of {role, content} objects")
    history: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            raise AssistantRequestError("history entries need role 'user' or 'assistant'")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AssistantRequestError("history entries need non-empty string content")
        history.append({"role": item["role"], "content": content[:MAX_HISTORY_CHARS]})
    history = history[-max_turns * 2 :] if max_turns else []
    # The API needs the conversation to start with a user turn and alternate.
    while history and history[0]["role"] != "user":
        history.pop(0)
    cleaned: list[dict[str, str]] = []
    for item in history:
        if cleaned and cleaned[-1]["role"] == item["role"]:
            cleaned[-1] = item
        else:
            cleaned.append(item)
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.pop()
    return cleaned


class ProjectsContext:
    """Project storage plus the chat model that briefings and diagrams use. `llm` may be replaced
    at runtime (tests do); None means no model is available, so briefings are extractive."""

    def __init__(
        self,
        store: ProjectStore,
        llm: ChatLLM | None,
        settings: AssistantSettings,
        diagram_llm: ChatLLM | None = None,
    ) -> None:
        self.store = store
        self.llm = llm
        # Diagrams may use a different, larger local model (see ASSISTANT_DIAGRAM_MODEL); None
        # means the same model as briefings.
        self.diagram_llm = diagram_llm
        self.briefings = BriefingWriter(
            store, lambda: self.llm, settings.map_concurrency, settings.section_concurrency
        )


def diagram_llm_for(generator_name: str, settings: AssistantSettings) -> ChatLLM | None:
    """A separate Ollama client for diagrams when ASSISTANT_DIAGRAM_MODEL names another model.
    qwen2.5:1.5b answers fast but cannot produce the diagram graph: on a 1,571-word document it
    listed section titles as components and found no connections, where llama3.2 drew 15
    components and 14 connections. The diagram model unloads soon after use to free the GPU."""
    if generator_name != "ollama" or not settings.diagram_model or settings.diagram_model == settings.ollama_model:
        return None
    return OllamaChat(
        replace(
            settings,
            ollama_model=settings.diagram_model,
            ollama_keep_alive=settings.diagram_keep_alive,
            ollama_num_ctx=settings.diagram_num_ctx,
        )
    )


def register_assistant(
    app: Flask,
    *,
    settings: AssistantSettings,
    synthesizer: StreamingSynthesizer,
    service_metrics: Metrics,
    limiter: StreamLimiter,
    voices: Sequence[str],
    default_voice: str,
    generator: AnswerGenerator | None = None,
    base_dir: Path | None = None,
    projects_dir: Path | None = None,
    chat_llm: ChatLLM | None = None,
) -> AssistantPipeline:
    knowledge = KnowledgeBase(settings.docs, base_dir or Path.cwd(), settings.passage_chars, settings=settings)
    knowledge.reload()
    metrics = AssistantMetrics(service_metrics.registry)
    pipeline = AssistantPipeline(knowledge, generator or build_generator(settings), synthesizer, settings, metrics)
    warm_up = getattr(pipeline.generator, "warm_up", None)
    if callable(warm_up):
        # Load the local model into GPU memory in the background, so startup isn't blocked and the
        # first question doesn't pay seconds of model loading.
        threading.Thread(target=warm_up, name="assistant-llm-warmup", daemon=True).start()
    projects = ProjectsContext(
        ProjectStore(projects_dir or Path("output") / "projects", settings=settings),
        chat_llm if chat_llm is not None else chat_llm_for(pipeline.generator.name, settings),
        settings,
        diagram_llm=None if chat_llm is not None else diagram_llm_for(pipeline.generator.name, settings),
    )
    blueprint = Blueprint(
        "assistant", __name__, static_folder="static", static_url_path="/assistant/static"
    )

    # Started before Ollama was up (common right after Windows starts)? Keep looking, so the app
    # switches from offline mode to the local model by itself instead of needing a restart.
    can_recover = generator is None and chat_llm is None and settings.llm == "auto"
    recheck_state = {"next": 0.0}
    recheck_lock = threading.Lock()

    @blueprint.before_request
    def recheck_llm() -> None:
        if not can_recover or pipeline.generator.name != "extractive":
            return
        now = time.monotonic()
        with recheck_lock:
            if now < recheck_state["next"]:
                return
            recheck_state["next"] = now + LLM_RECHECK_SECONDS
        found = build_generator(settings)
        if found.name == "extractive":
            return
        logger.info("found %s (%s); leaving offline mode", found.name, found.model)
        pipeline.generator = found
        projects.llm = chat_llm_for(found.name, settings)
        projects.diagram_llm = diagram_llm_for(found.name, settings)
        found_warm_up = getattr(found, "warm_up", None)
        if callable(found_warm_up):
            threading.Thread(target=found_warm_up, name="assistant-llm-warmup", daemon=True).start()

    @blueprint.errorhandler(AssistantRequestError)
    def bad_request(error: AssistantRequestError):
        return jsonify(error=str(error)), 400

    @blueprint.errorhandler(ProjectError)
    def project_error(error: ProjectError):
        return jsonify(error=str(error)), error.status

    @blueprint.get("/")
    def index():
        response = blueprint.send_static_file("index.html")
        response.headers["Cache-Control"] = "no-cache"
        return response

    @blueprint.get("/chat")
    def chat():
        # A 404, not a crash, until the chat page exists.
        response = blueprint.send_static_file("chat.html")
        response.headers["Cache-Control"] = "no-cache"
        return response

    def llm_info() -> dict[str, Any]:
        llm = projects.llm
        if llm is None:
            return {"llm": "extractive", "model": "extractive", "local": True}
        return {"llm": llm.name, "model": llm.model, "local": bool(getattr(llm, "local", False))}

    @blueprint.get("/v1/assistant/config")
    def config():
        return jsonify(
            llm=pipeline.generator.name,
            model=pipeline.generator.model,
            effort=getattr(pipeline.generator, "effort", None),
            voices=list(voices),
            default_voice=default_voice,
            sample_rate=synthesizer.engine.sample_rate,
            engine=type(synthesizer.engine).__name__,
            engine_device=getattr(synthesizer.engine, "device", "cpu"),
            knowledge=knowledge.describe(),
            max_question_chars=settings.max_question_chars,
            company_name=settings.company_name,
            max_doc_chars=settings.max_doc_chars,
            upload_types=supported_upload_suffixes(),
            briefing_sections=list(SECTION_KEYS),
            project_llm=llm_info(),
            offline_reason=getattr(pipeline.generator, "reason", "") if pipeline.generator.name == "extractive" else "",
        )

    def parse_turn() -> tuple[str, str, float, list[dict[str, str]]]:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise AssistantRequestError("expected a JSON object")
        question = body.get("question")
        if not isinstance(question, str) or not question.strip():
            raise AssistantRequestError("question must be a non-empty string")
        question = question.strip()
        if len(question) > settings.max_question_chars:
            raise AssistantRequestError(f"question is longer than {settings.max_question_chars} characters")
        voice = body.get("voice") or default_voice
        if voice not in voices:
            raise AssistantRequestError(f"unknown voice: {voice}")
        try:
            speed = float(body.get("speed", 1.0))
        except (TypeError, ValueError) as error:
            raise AssistantRequestError("speed must be a number") from error
        if not 0.5 <= speed <= 2.0:
            raise AssistantRequestError("speed must be between 0.5 and 2.0")
        return question, voice, speed, _parse_history(body.get("history"), settings.history_turns)

    def too_busy() -> Response:
        service_metrics.rejected_streams.inc()
        response = jsonify(error="too many concurrent streams")
        response.status_code = 429
        response.headers["Retry-After"] = "1"
        return response

    def ndjson_response(events: Iterator[dict[str, Any]], release: Callable[[], None]) -> Response:
        def encode() -> Iterator[bytes]:
            try:
                for event in events:
                    yield (json.dumps(event, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
            finally:
                # On a disconnect, stop the model call now rather than when the generator is collected.
                close = getattr(events, "close", None)
                if close is not None:
                    close()

        response = Response(ReleasingIterator(encode(), release), mimetype=NDJSON)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Accel-Buffering"] = "no"
        return response

    def answer(knowledge_override: Any = None) -> Response:
        question, voice, speed, history = parse_turn()
        if not limiter.try_acquire():
            return too_busy()
        events = pipeline.run(question, voice, speed, history, knowledge=knowledge_override)
        return ndjson_response(events, limiter.release)

    @blueprint.post("/v1/assistant/ask")
    def ask():
        return answer()

    @blueprint.post("/v1/assistant/client-metrics")
    def client_metrics():
        body = request.get_json(silent=True) or {}
        turn_id = body.get("turn_id")
        value = body.get("first_audio_ms")
        if not isinstance(turn_id, str) or not isinstance(value, (int, float)) or not 0 <= value < 600_000:
            raise AssistantRequestError("expected turn_id and first_audio_ms")
        if not metrics.record_client(turn_id, float(value)):
            return jsonify(error="unknown turn"), 404
        return "", 204

    @blueprint.get("/v1/assistant/stats")
    def stats():
        return jsonify(metrics.summary())

    @blueprint.get("/v1/assistant/docs")
    def docs():
        return jsonify(knowledge.describe())

    @blueprint.post("/v1/assistant/reindex")
    def reindex():
        return jsonify(knowledge.reload())

    # ----------------------------------------------------------------------- project briefings

    def summary(meta: dict[str, Any]) -> dict[str, Any]:
        keys = ("project_id", "title", "chars", "words", "passages", "headings", "pages", "reading_minutes", "created_at")
        return {**{key: meta.get(key) for key in keys}, **llm_info()}

    def read_refresh() -> bool:
        body = request.get_json(silent=True)
        if body is None:
            return False
        if not isinstance(body, dict):
            raise AssistantRequestError("expected a JSON object")
        refresh = body.get("refresh", False)
        if not isinstance(refresh, bool):
            raise AssistantRequestError("refresh must be true or false")
        return refresh

    def too_large(what: str) -> ProjectError:
        return ProjectError(f"{what} is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB", 413)

    @blueprint.post("/v1/projects")
    def create_project():
        if request.content_length is not None and request.content_length > MAX_UPLOAD_BYTES:
            raise too_large("the upload")
        upload = request.files.get("file") if request.files else None
        pages = None
        if upload is not None:
            data = upload.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise too_large("the file")
            text = extract_upload(upload.filename or "", data)
            pages = upload_page_count(upload.filename or "", data)
            title = request.form.get("title")
        else:
            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                raise AssistantRequestError("send JSON {title?, text} or a multipart form with a file")
            text, title = body.get("text"), body.get("title")
            if not isinstance(text, str):
                raise AssistantRequestError("text must be a string")
            if title is not None and not isinstance(title, str):
                raise AssistantRequestError("title must be a string")
        if len(text) > settings.max_doc_chars:
            raise ProjectError(
                f"the document has {len(text):,} characters; the limit is {settings.max_doc_chars:,} "
                "(ASSISTANT_MAX_DOC_CHARS)",
                413,
            )
        if not text.strip():
            raise ProjectError("the document is empty", 400)
        meta = projects.store.create(text, title, pages=pages)
        return jsonify(summary(meta)), 201

    @blueprint.get("/v1/projects")
    def list_projects():
        return jsonify(
            projects=[
                {**summary(meta), "has_briefing": meta["has_briefing"], "has_diagram": meta["has_diagram"]}
                for meta in projects.store.list()
            ]
        )

    @blueprint.get("/v1/projects/<project_id>")
    def get_project(project_id: str):
        meta = projects.store.meta(project_id)
        briefing = projects.store.load(project_id, "briefing")
        diagram = projects.store.load(project_id, "diagram")
        return jsonify(
            {
                **summary(meta),
                "briefing": briefing.get("sections") if isinstance(briefing, dict) else None,
                "diagram": diagram if isinstance(diagram, dict) else None,
            }
        )

    @blueprint.delete("/v1/projects/<project_id>")
    def delete_project(project_id: str):
        projects.store.meta(project_id)  # 404 for unknown projects
        projects.store.delete(project_id)
        return "", 204

    @blueprint.post("/v1/projects/<project_id>/briefing")
    def briefing(project_id: str):
        projects.store.meta(project_id)
        refresh = read_refresh()
        if not refresh and isinstance(projects.store.load(project_id, "briefing"), dict):
            # A cached replay costs nothing, so it doesn't take a stream slot.
            return ndjson_response(projects.briefings.run(project_id), lambda: None)
        if not limiter.try_acquire():
            return too_busy()
        return ndjson_response(projects.briefings.run(project_id, refresh=True), limiter.release)

    @blueprint.post("/v1/projects/<project_id>/diagram")
    def diagram(project_id: str):
        started = time.perf_counter()
        meta = projects.store.meta(project_id)
        refresh = read_refresh()
        cached = None if refresh else projects.store.load(project_id, "diagram")
        if isinstance(cached, dict):
            return jsonify({**cached, "source": "cache", "ms": round((time.perf_counter() - started) * 1000, 1)})
        llm = projects.diagram_llm or projects.llm
        if llm is None:
            return jsonify(error=NO_LLM_MESSAGE), 503
        if not limiter.try_acquire():
            return too_busy()
        try:
            text = projects.store.text(project_id)
            budget = diagram_budget_chars(llm)
            notes = projects.store.load(project_id, "notes")
            index = projects.store.index(project_id) if len(text) > budget else None
            source, condensed, warning = select_source(
                text, budget, notes.get("notes") if isinstance(notes, dict) else None, index
            )
            graph, warnings, _ = generate_diagram(llm, meta.get("title", "Project"), source, condensed)
        except LLMUnavailable as error:
            return jsonify(error=f"The language model is unavailable: {error}"), 503
        except DiagramError as error:
            return jsonify(error=f"Could not build a diagram: {error}"), 502
        finally:
            limiter.release()
        if warning:
            warnings.insert(0, warning)
        result = build_response(graph, warnings, llm, started)
        projects.store.save(project_id, "diagram", result)
        return jsonify(result)

    @blueprint.post("/v1/projects/<project_id>/ask")
    def ask_project(project_id: str):
        projects.store.meta(project_id)
        return answer(projects.store.index(project_id))

    app.register_blueprint(blueprint)
    app.extensions["assistant"] = pipeline
    app.extensions["projects"] = projects
    return pipeline
