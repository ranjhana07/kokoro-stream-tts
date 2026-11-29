import json
import threading
import time
from types import SimpleNamespace

import pytest

from kokoro_stream.assistant.bench import TurnSample, read_events, summarize
from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.documents import find_files, load_passages, split_document
from kokoro_stream.assistant.generators import (
    FALLBACK_BETA,
    ClaudeGenerator,
    ExtractiveGenerator,
    LLMUnavailable,
    build_user_message,
)
from kokoro_stream.assistant.metrics import AssistantMetrics, percentile
from kokoro_stream.assistant.pipeline import AssistantPipeline
from kokoro_stream.assistant.retrieval import BM25Index, KnowledgeBase, tokenize
from kokoro_stream.assistant.routes import _parse_history
from kokoro_stream.assistant.sentences import SentenceBuffer, speakable
from kokoro_stream.config import Settings
from kokoro_stream.engine.sine import SineEngine
from kokoro_stream.service.app import create_app

GUIDE = """# Team guide

Welcome to the project. This page explains how to get started.

## Running locally

Run `make run` to start the service with the fake sine engine. It listens on port 8000.

## Deployments

Deployments go out every Tuesday after the release review. The on-call engineer approves them.

```
# not a heading inside a fence
deploy --env prod
```
"""

FAQ = """# FAQ

## Who owns billing?

The payments team owns billing and invoices. Ask in the payments channel.
"""


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    (folder / "nested").mkdir(parents=True)
    (folder / "guide.md").write_text(GUIDE, encoding="utf-8")
    (folder / "nested" / "faq.md").write_text(FAQ, encoding="utf-8")
    (folder / "image.png").write_bytes(b"\x89PNG")
    (folder / ".hidden").mkdir()
    (folder / ".hidden" / "secret.md").write_text("# Secret\n\nnope", encoding="utf-8")
    return folder


@pytest.fixture
def knowledge(docs):
    base = KnowledgeBase([str(docs)], docs.parent, passage_chars=400)
    base.reload()
    return base


def assistant_settings(**overrides):
    values = {"llm": "extractive", "docs": ()}
    values.update(overrides)
    return AssistantSettings(**values).validate()


# --------------------------------------------------------------------------- documents


def test_find_files_skips_unsupported_and_hidden(docs):
    names = sorted(path.name for path in find_files([str(docs), str(docs / "guide.md")], docs.parent))
    assert names == ["faq.md", "guide.md"]


def test_split_document_keeps_headings_and_ignores_headings_in_code():
    passages = split_document(GUIDE, "docs/guide.md", max_chars=400)
    titles = [title for title, _ in passages]
    assert titles == ["guide.md › Team guide", "guide.md › Running locally", "guide.md › Deployments"]
    assert "deploy --env prod" in passages[-1][1]


def test_long_paragraphs_are_split_under_the_limit():
    text = "# Big\n\n" + " ".join(f"Sentence number {i} is here." for i in range(80))
    passages = split_document(text, "big.md", max_chars=300)
    assert len(passages) > 3
    assert all(len(body) <= 300 for _, body in passages)


def test_load_passages_records_relative_sources(docs):
    passages, files = load_passages([str(docs)], docs.parent, 400)
    assert files == ["docs/guide.md", "docs/nested/faq.md"]
    assert [passage.id for passage in passages] == list(range(len(passages)))


def test_missing_paths_are_skipped(tmp_path):
    passages, files = load_passages(["nope", "missing.md"], tmp_path, 400)
    assert passages == [] and files == []


# --------------------------------------------------------------------------- retrieval


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("How do the Deployments work?") == ["deployment", "work"]


def test_search_ranks_the_relevant_section_first(knowledge):
    hits = knowledge.search("when do deployments happen", 3)
    assert hits[0].passage.title.endswith("Deployments")
    assert knowledge.search("who owns billing", 1)[0].passage.source == "docs/nested/faq.md"


def test_search_with_no_matching_terms_returns_nothing(knowledge):
    assert knowledge.search("zebra quantum", 3) == []
    assert BM25Index([]).search("anything", 3) == []


def test_reload_picks_up_new_files(knowledge, docs):
    assert knowledge.search("vacation policy", 1) == []
    (docs / "hr.md").write_text("# Vacation\n\nThe vacation policy allows 25 days.", encoding="utf-8")
    described = knowledge.reload()
    assert "docs/hr.md" in described["files"]
    assert knowledge.search("vacation policy", 1)[0].passage.source == "docs/hr.md"


# --------------------------------------------------------------------------- sentences


def test_first_piece_is_cut_at_the_first_sentence():
    buffer = SentenceBuffer(first_piece_chars=40, piece_chars=200)
    assert buffer.push("Run make run. ") == ["Run make run."]


def test_first_piece_can_end_at_a_clause_once_long_enough():
    buffer = SentenceBuffer(first_piece_chars=30, piece_chars=200)
    pieces = buffer.push("The service streams audio in small frames, so playback ")
    assert pieces == ["The service streams audio in small frames,"]
    # Later pieces wait for a full sentence.
    assert buffer.push("starts early, which matters for ") == []


def test_abbreviations_and_numbers_do_not_end_sentences():
    buffer = SentenceBuffer(first_piece_chars=200, piece_chars=400)
    assert buffer.push("Use a flag, e.g. the cache one. Version 1. is old. Then") == [
        "Use a flag, e.g. the cache one.",
        "Version 1. is old.",
    ]
    assert buffer.flush() == ["Then"]


def test_overlong_text_without_boundaries_is_cut_at_a_space():
    buffer = SentenceBuffer(first_piece_chars=10, piece_chars=50)
    pieces = buffer.push("word " * 30)
    assert pieces and all(len(piece) <= 50 for piece in pieces)


def test_speakable_removes_citations_markdown_and_urls():
    assert speakable("Run **make run** [1] to start [2, 3]. See https://example.com/x") == (
        "Run make run to start. See the linked page"
    )
    assert speakable(" [1] ") == ""


# --------------------------------------------------------------------------- generators


class FakeStream:
    def __init__(self, texts, stop_reason="end_turn", fail_after=None):
        self.texts = texts
        self.stop_reason = stop_reason
        self.fail_after = fail_after

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        for index, text in enumerate(self.texts):
            if self.fail_after is not None and index == self.fail_after:
                raise ConnectionError("stream dropped")
            yield text

    def get_final_message(self):
        return SimpleNamespace(stop_reason=self.stop_reason, model="claude-opus-5-5")


class FakeClient:
    def __init__(self, stream=None, error=None):
        self.calls = []
        self._stream = stream
        self._error = error
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._open))

    def _open(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._stream


class AuthenticationError(Exception):
    pass


def test_claude_generator_sends_docs_history_effort_and_fallbacks(knowledge):
    client = FakeClient(FakeStream(["Deploys go out ", "on Tuesday [1]."]))
    generator = ClaudeGenerator(assistant_settings(effort="low", max_tokens=1024), client=client)
    hits = knowledge.search("deployments", 2)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    text = "".join(generator.stream("When are deployments?", hits, history, threading.Event()))
    assert text == "Deploys go out on Tuesday [1]."
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"] == {"effort": "low"}
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert call["max_tokens"] == 1024
    assert call["messages"][:2] == history
    assert '<document index="1"' in call["messages"][2]["content"]
    assert call["messages"][2]["content"].endswith("Question: When are deployments?")


def test_errors_before_any_text_become_llm_unavailable():
    generator = ClaudeGenerator(assistant_settings(), client=FakeClient(error=AuthenticationError("bad key")))
    with pytest.raises(LLMUnavailable, match="credentials"):
        list(generator.stream("q", [], [], threading.Event()))


def test_errors_after_text_propagate():
    generator = ClaudeGenerator(assistant_settings(), client=FakeClient(FakeStream(["a", "b"], fail_after=1)))
    stream = generator.stream("q", [], [], threading.Event())
    assert next(stream) == "a"
    with pytest.raises(ConnectionError):
        next(stream)


def test_refusal_without_text_is_unavailable():
    generator = ClaudeGenerator(assistant_settings(), client=FakeClient(FakeStream([], stop_reason="refusal")))
    with pytest.raises(LLMUnavailable, match="declined"):
        list(generator.stream("q", [], [], threading.Event()))


def test_user_message_without_hits_says_so():
    assert "no matching excerpts" in build_user_message("q", [])


def test_extractive_answer_quotes_relevant_sentences_with_citations(knowledge):
    hits = knowledge.search("who owns billing", 2)
    text = "".join(ExtractiveGenerator().stream("who owns billing", hits, [], threading.Event()))
    assert "payments team owns billing" in text
    assert "[1]" in text


def test_extractive_answer_without_hits():
    text = "".join(ExtractiveGenerator().stream("anything", [], [], threading.Event()))
    assert "couldn't find" in text


# --------------------------------------------------------------------------- pipeline


class ScriptedGenerator:
    name = "scripted"
    model = "scripted-model"

    def __init__(self, parts, wait_after_first=None):
        self.parts = parts
        self.wait_after_first = wait_after_first
        self.waited_ok = None

    def stream(self, question, hits, history, cancel):
        for index, part in enumerate(self.parts):
            yield part
            if index == 0 and self.wait_after_first is not None:
                self.waited_ok = self.wait_after_first.wait(5)


def make_pipeline(knowledge, synthesizer, generator, **overrides):
    settings = assistant_settings(first_piece_chars=20, piece_chars=120, **overrides)
    return AssistantPipeline(knowledge, generator, synthesizer, settings, AssistantMetrics())


def test_events_arrive_in_order_with_metrics(knowledge, synthesizer):
    pipeline = make_pipeline(knowledge, synthesizer, ScriptedGenerator(["Deploys happen on Tuesday [1]. ", "The on-call engineer approves them."]))
    events = list(pipeline.run("when are deployments", "sine_mid"))
    kinds = [event["type"] for event in events]
    assert kinds[:2] == ["turn", "sources"]
    assert kinds[-2:] == ["metrics", "done"]
    assert "audio" in kinds and "token" in kinds
    metrics = events[-2]
    assert metrics["outcome"] == "ok" and metrics["llm"] == "scripted"
    for stage in ("retrieval_ms", "llm_first_token_ms", "first_piece_ms", "first_audio_ms", "total_ms"):
        assert metrics[stage] is not None
    assert metrics["retrieval_ms"] <= metrics["llm_first_token_ms"] <= metrics["first_audio_ms"] <= metrics["total_ms"]
    assert metrics["audio_seconds"] > 0 and metrics["pieces"] == 2
    assert [event["seq"] for event in events if event["type"] == "audio"] == list(range(kinds.count("audio")))
    assert events[1]["items"][0]["title"].endswith("Deployments")


def test_first_audio_is_sent_before_the_answer_is_finished(knowledge, synthesizer):
    gate = threading.Event()
    generator = ScriptedGenerator(["The first sentence is ready. ", "The second one comes later."], wait_after_first=gate)
    pipeline = make_pipeline(knowledge, synthesizer, generator)
    events = []
    for event in pipeline.run("anything", "sine_mid"):
        events.append(event)
        if event["type"] == "audio":
            gate.set()
    assert generator.waited_ok is True, "audio did not arrive while the LLM was still writing"
    texts = [event.get("text", "") for event in events]
    first_audio = next(index for index, event in enumerate(events) if event["type"] == "audio")
    second_token = next(index for index, text in enumerate(texts) if "second" in text)
    assert first_audio < second_token


def test_unavailable_llm_falls_back_to_the_docs(knowledge, synthesizer):
    class Down:
        name = "claude"
        model = "claude-opus-5-5"

        def stream(self, *args):
            raise LLMUnavailable("the Anthropic API could not be reached")
            yield  # pragma: no cover

    events = list(make_pipeline(knowledge, synthesizer, Down()).run("who owns billing", "sine_mid"))
    notice = next(event for event in events if event["type"] == "notice")
    assert "could not be reached" in notice["message"]
    answer = "".join(event["text"] for event in events if event["type"] == "token")
    assert "payments team" in answer
    assert events[-2]["outcome"] == "llm_fallback" and events[-2]["llm"] == "extractive"


def test_errors_mid_answer_are_reported(knowledge, synthesizer):
    class Breaks:
        name = "scripted"
        model = "m"

        def stream(self, *args):
            yield "Partial answer. "
            raise RuntimeError("boom")

    events = list(make_pipeline(knowledge, synthesizer, Breaks()).run("q", "sine_mid"))
    error = next(event for event in events if event["type"] == "error")
    assert error["stage"] == "llm" and "boom" in error["message"]
    assert events[-2]["outcome"] == "llm_error"


def test_closing_the_stream_cancels_the_turn(knowledge, synthesizer):
    stop_seen = threading.Event()

    class Slow:
        name = "scripted"
        model = "m"

        def stream(self, question, hits, history, cancel):
            for _ in range(200):
                if cancel.is_set():
                    stop_seen.set()
                    return
                yield "More words keep coming. "
                time.sleep(0.01)

    pipeline = make_pipeline(knowledge, synthesizer, Slow())
    events = pipeline.run("q", "sine_mid")
    for event in events:
        if event["type"] == "token":
            break
    events.close()
    assert stop_seen.wait(5)
    assert pipeline.metrics.summary()["turns"] == 0


# --------------------------------------------------------------------------- metrics


def test_percentile_and_summary():
    assert percentile([], 0.5) is None
    assert percentile([5, 1, 3, 2, 4], 0.5) == 3
    assert percentile(list(range(1, 101)), 0.95) == 95
    metrics = AssistantMetrics()
    metrics.record({"turn_id": "a", "llm": "x", "outcome": "ok", "first_audio_ms": 100.0, "total_ms": 900.0})
    metrics.record({"turn_id": "b", "llm": "x", "outcome": "ok", "first_audio_ms": 300.0, "total_ms": 1100.0})
    assert metrics.record_client("b", 340.0)
    assert not metrics.record_client("zzz", 1.0)
    summary = metrics.summary()
    assert summary["turns"] == 2
    assert summary["stages"]["first_audio"]["p50"] == 100.0
    assert summary["stages"]["client_first_audio"]["last"] == 340.0
    assert summary["recent"][0]["turn_id"] == "b"


# --------------------------------------------------------------------------- HTTP


def make_client(tmp_path, docs, generator=None, **service):
    settings = Settings(default_voice="sine_mid", output_dir=str(tmp_path / "out"), warmup=False, **service)
    app = create_app(
        settings,
        SineEngine(sample_rate=settings.sample_rate),
        assistant_settings=assistant_settings(docs=(str(docs),), first_piece_chars=20),
        answer_generator=generator,
    )
    return app.test_client()


def ndjson(response):
    return [json.loads(line) for line in response.data.decode().splitlines() if line]


def test_ui_and_config_are_served(tmp_path, docs):
    client = make_client(tmp_path, docs)
    page = client.get("/")
    assert page.status_code == 200 and b"Onboarding Assistant" in page.data
    assert client.get("/assistant/static/app.js").status_code == 200
    config = client.get("/v1/assistant/config").json
    assert config["llm"] == "extractive"
    assert config["default_voice"] == "sine_mid"
    assert config["knowledge"]["files"] == ["docs/guide.md", "docs/nested/faq.md"] or len(config["knowledge"]["files"]) == 2


def test_ask_streams_ndjson_and_updates_stats(tmp_path, docs):
    client = make_client(tmp_path, docs)
    response = client.post("/v1/assistant/ask", json={"question": "Who owns billing?", "speed": 1.2})
    assert response.status_code == 200
    assert response.mimetype == "application/x-ndjson"
    events = ndjson(response)
    assert events[0]["type"] == "turn" and events[-1]["type"] == "done"
    turn_id = events[0]["turn_id"]
    assert client.post("/v1/assistant/client-metrics", json={"turn_id": turn_id, "first_audio_ms": 412.5}).status_code == 204
    stats = client.get("/v1/assistant/stats").json
    assert stats["turns"] == 1
    assert stats["stages"]["client_first_audio"]["last"] == 412.5
    assert "assistant_stage_seconds_bucket" in client.get("/metrics").data.decode()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "   "},
        {"question": "x" * 3000},
        {"question": "hi", "voice": "nope"},
        {"question": "hi", "speed": 5},
        {"question": "hi", "history": "nope"},
        {"question": "hi", "history": [{"role": "system", "content": "x"}]},
    ],
)
def test_invalid_questions_are_rejected(tmp_path, docs, body):
    assert make_client(tmp_path, docs).post("/v1/assistant/ask", json=body).status_code == 400


def test_history_is_trimmed_and_made_alternating():
    raw = [
        {"role": "assistant", "content": "stray"},
        {"role": "user", "content": "one"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "dangling"},
    ]
    assert _parse_history(raw, max_turns=3) == [
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "answer"},
    ]
    assert _parse_history(raw, max_turns=0) == []


def test_assistant_turns_count_against_max_streams(tmp_path, docs):
    client = make_client(tmp_path, docs, max_streams=1)
    first = client.post("/v1/assistant/ask", json={"question": "Who owns billing?"}, buffered=False)
    assert first.status_code == 200
    second = client.post("/v1/assistant/ask", json={"question": "Who owns billing?"})
    assert second.status_code == 429
    first.close()
    assert client.post("/v1/assistant/ask", json={"question": "Who owns billing?"}).status_code == 200


def test_reindex_and_docs_endpoints(tmp_path, docs):
    client = make_client(tmp_path, docs)
    (docs / "new.md").write_text("# New\n\nFresh content about onboarding buddies.", encoding="utf-8")
    assert len(client.get("/v1/assistant/docs").json["files"]) == 2
    assert len(client.post("/v1/assistant/reindex").json["files"]) == 3


def test_api_keys_protect_the_api_but_not_the_page(tmp_path, docs):
    client = make_client(tmp_path, docs, api_keys=("secret",))
    assert client.get("/").status_code == 200
    assert client.get("/assistant/static/app.css").status_code == 200
    assert client.post("/v1/assistant/ask", json={"question": "hi"}).status_code == 401
    ok = client.post("/v1/assistant/ask", json={"question": "Who owns billing?"}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200


def test_assistant_can_be_disabled(tmp_path):
    settings = Settings(default_voice="sine_mid", output_dir=str(tmp_path), warmup=False)
    app = create_app(settings, SineEngine(sample_rate=24000), assistant_settings=AssistantSettings(enabled=False))
    assert app.test_client().get("/v1/assistant/config").status_code == 404


def test_settings_from_env():
    settings = AssistantSettings.from_env({"ASSISTANT_DOCS": "a, b/,", "ASSISTANT_EFFORT": "MEDIUM", "ASSISTANT_TOP_K": "6"})
    assert settings.docs == ("a", "b/") and settings.effort == "medium" and settings.top_k == 6
    assert AssistantSettings.from_env({}).model == "claude-opus-5-5"
    for bad in ({"ASSISTANT_LLM": "gpt"}, {"ASSISTANT_EFFORT": "huge"}, {"ASSISTANT_TOP_K": "0"}, {"ASSISTANT_TOP_K": "x"}):
        with pytest.raises(ValueError):
            AssistantSettings.from_env(bad)


# --------------------------------------------------------------------------- bench


def test_bench_reads_events_and_summarizes():
    lines = [
        b'{"type":"turn","turn_id":"t"}',
        b"",
        b'{"type":"token","text":"Hi"}',
        b'{"type":"audio","seq":0,"pcm":""}',
        b'{"type":"audio","seq":1,"pcm":""}',
        b'{"type":"metrics","llm":"claude","model":"m","first_audio_ms":120.0,"outcome":"ok","pieces":2}',
        b'{"type":"done"}',
    ]
    sample = TurnSample(1, "q", 200)
    read_events(lines, time.perf_counter(), sample)
    assert sample.audio_events == 2 and sample.first_audio_ms is not None and sample.llm == "claude"
    assert sample.server == {"llm": "claude", "model": "m", "first_audio_ms": 120.0, "outcome": "ok"}
    failed = TurnSample(1, "q", 429, error="busy")
    summary = summarize([sample, failed])
    assert summary["ok"] == 1 and summary["errors"] == 1 and summary["llm"] == ["claude"]


def test_follow_up_questions_search_with_the_previous_turn(knowledge, synthesizer):
    from kokoro_stream.assistant.pipeline import retrieval_query

    history = [
        {"role": "user", "content": "Who owns billing?"},
        {"role": "assistant", "content": "The payments team owns billing and invoices."},
    ]
    query = retrieval_query("What channel do they use?", history)
    assert query.startswith("What channel do they use? What channel do they use?")
    assert "billing" in query and "payments team" in query
    assert retrieval_query("Who owns billing?") == "Who owns billing?"
    # With the previous turn added, the FAQ passage about billing is the top hit.
    assert knowledge.search(query, 1)[0].passage.source.endswith("faq.md")
