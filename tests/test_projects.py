import io
import json
import threading

import pytest

from kokoro_stream.assistant import projects as projects_module
from kokoro_stream.assistant.briefing import (
    MAP_SYSTEM,
    NOT_COVERED,
    SECTION_KEYS,
    LineCleaner,
    doc_budget_chars,
    finalize_section_text,
    section_by_key,
    split_for_map,
)
from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.generators import LLMUnavailable
from kokoro_stream.assistant.projects import (
    ProjectError,
    ProjectStore,
    default_title,
    extract_headings,
    extract_upload,
    is_valid_project_id,
)
from kokoro_stream.config import Settings
from kokoro_stream.engine.sine import SineEngine
from kokoro_stream.service.app import create_app

DOC = """# OrderFlow Overview

OrderFlow takes customer orders from the web shop and reserves stock before charging the customer.

## Architecture

The Order API writes orders to the Orders database and publishes OrderPlaced to Kafka. The Inventory
Service consumes OrderPlaced and reserves stock in Redis and Postgres.

## Getting started

Run `make up` to start the local stack, then `make test`.

## Billing

The Payment Orchestrator charges customers through PayWave and publishes PaymentCaptured.
"""


class FakeLLM:
    """Stands in for OllamaChat/ClaudeChat. Section answers are looked up by section title."""

    name = "ollama"
    model = "fake-model"
    local = True

    def __init__(self, context_tokens=8192, answers=None, json_answers=None, fail=None):
        self.context_tokens = context_tokens
        self.answers = answers or {}
        self.json_answers = list(json_answers or [])
        self.fail = fail
        self.calls = []
        self.json_calls = []
        self.last_usage = {}
        self._lock = threading.Lock()

    def stream(self, system, user, *, max_tokens, temperature=0.2, cancel=None):
        with self._lock:
            self.calls.append((system, user))
        if self.fail is not None:
            raise self.fail
        if system == MAP_SYSTEM:
            text = "- notes: Order API, Kafka, Inventory Service"
        else:
            title = user.split("Briefing section: ", 1)[1].split("\n", 1)[0]
            text = self.answers.get(title, f"- Fact about {title} from the document.")
        for start in range(0, len(text), 5):
            yield text[start : start + 5]
        self.last_usage = {"prompt_tokens": len(user) // 4, "output_tokens": len(text) // 4}

    def complete_json(self, system, user, schema, *, max_tokens, temperature=0.0):
        self.json_calls.append((system, user, schema))
        answer = self.json_answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def make_app(tmp_path, llm=None, service=None, **assistant):
    settings = Settings(default_voice="sine_mid", output_dir=str(tmp_path / "out"), warmup=False, **(service or {}))
    values = {"llm": "extractive", "docs": (), "search": "bm25", "first_piece_chars": 20}
    values.update(assistant)
    app = create_app(
        settings, SineEngine(sample_rate=settings.sample_rate), assistant_settings=AssistantSettings(**values).validate()
    )
    app.extensions["projects"].llm = llm
    return app


def ndjson(response):
    return [json.loads(line) for line in response.data.decode("utf-8").splitlines() if line]


def create(client, text=DOC, **extra):
    response = client.post("/v1/projects", json={"text": text, **extra})
    assert response.status_code == 201, response.json
    return response.json


# --------------------------------------------------------------------------- storage and parsing


def test_headings_and_default_title():
    assert extract_headings(DOC) == ["OrderFlow Overview", "Architecture", "Getting started", "Billing"]
    assert extract_headings("Intro\n=====\n\n```\n# not a heading\n```\n") == ["Intro"]
    assert default_title("\n\n  " + "x" * 120 + "\nmore", []) == "x" * 80
    assert default_title("# **Bold** title", ["**Bold** title"]) == "Bold title"


def test_project_ids_are_validated_strictly(tmp_path):
    store = ProjectStore(tmp_path, settings=AssistantSettings(search="bm25"))
    for bad in ("../../etc", "ABCDEF123456", "abc", "0123456789abc", "..", "0123456789a/"):
        assert not is_valid_project_id(bad)
        with pytest.raises(ProjectError) as error:
            store.meta(bad)
        assert error.value.status == 404
    assert is_valid_project_id("0123456789ab")


def test_store_persists_and_evicts_oldest(tmp_path):
    settings = AssistantSettings(search="bm25", max_projects=2)
    store = ProjectStore(tmp_path, settings=settings)
    first = store.create("# One\n\nalpha text")
    second = store.create("# Two\n\nbeta text")
    third = store.create("# Three\n\ngamma text")
    ids = [meta["project_id"] for meta in store.list()]
    assert ids == [third["project_id"], second["project_id"]]
    assert not store.exists(first["project_id"])
    reopened = ProjectStore(tmp_path, settings=settings)
    assert reopened.meta(third["project_id"])["title"] == "Three"
    assert reopened.index(third["project_id"]).search("gamma", 1)[0].passage.text.startswith("gamma")
    assert (tmp_path / third["project_id"] / "doc.txt").read_text(encoding="utf-8") == "# Three\n\ngamma text"


def test_uploads_by_type(monkeypatch):
    assert extract_upload("notes.MD", "# Ünïcode\n".encode("utf-8-sig")) == "# Ünïcode\n"
    assert extract_upload("a.txt", "caf\xe9".encode("cp1252")) == "café"
    with pytest.raises(ProjectError) as error:
        extract_upload("tool.exe", b"MZ")
    assert error.value.status == 415 and ".md" in str(error.value)
    monkeypatch.setattr(projects_module, "pdf_supported", lambda: False)
    with pytest.raises(ProjectError, match="pypdf") as error:
        extract_upload("spec.pdf", b"%PDF-1.4")
    assert error.value.status == 415
    monkeypatch.setattr(projects_module, "docx_supported", lambda: False)
    with pytest.raises(ProjectError, match="python-docx"):
        extract_upload("spec.docx", b"PK")


@pytest.mark.skipif(not projects_module.docx_supported(), reason="python-docx is not installed")
def test_docx_upload_keeps_headings(tmp_path):
    import docx

    document = docx.Document()
    document.add_heading("Payments Platform", level=0)
    document.add_heading("Architecture", level=1)
    document.add_paragraph("The Ledger service stores payments.")
    buffer = io.BytesIO()
    document.save(buffer)
    client = make_app(tmp_path).test_client()
    response = client.post(
        "/v1/projects", data={"file": (io.BytesIO(buffer.getvalue()), "spec.docx")}, content_type="multipart/form-data"
    )
    assert response.status_code == 201
    assert response.json["title"] == "Payments Platform"
    assert response.json["headings"] == ["Payments Platform", "Architecture"]


# --------------------------------------------------------------------------- HTTP: projects


def test_create_project_contract(tmp_path):
    client = make_app(tmp_path, llm=FakeLLM()).test_client()
    body = create(client)
    assert set(body) >= {
        "project_id", "title", "chars", "words", "passages", "headings", "reading_minutes", "llm", "model", "local"
    }
    assert is_valid_project_id(body["project_id"])
    assert body["title"] == "OrderFlow Overview"
    assert body["chars"] == len(DOC.strip()) and body["words"] == len(DOC.split())
    assert body["passages"] >= 4 and body["reading_minutes"] == 1
    assert (body["llm"], body["model"], body["local"]) == ("ollama", "fake-model", True)
    assert create(client, title="  My title  ")["title"] == "My title"


def test_create_project_from_upload_and_errors(tmp_path):
    client = make_app(tmp_path, max_doc_chars=1000).test_client()
    upload = client.post(
        "/v1/projects",
        data={"file": (io.BytesIO(DOC.encode("utf-8")), "orderflow.md"), "title": "Uploaded"},
        content_type="multipart/form-data",
    )
    assert upload.status_code == 201 and upload.json["title"] == "Uploaded"
    assert upload.json["llm"] == "extractive" and upload.json["local"] is True
    unsupported = client.post(
        "/v1/projects", data={"file": (io.BytesIO(b"x"), "slides.pptx")}, content_type="multipart/form-data"
    )
    assert unsupported.status_code == 415 and "unsupported file type .pptx" in unsupported.json["error"]
    assert client.post("/v1/projects", json={"text": "   \n "}).status_code == 400
    assert client.post("/v1/projects", json={"title": "x"}).status_code == 400
    assert client.post("/v1/projects", data="plain", content_type="text/plain").status_code == 400
    too_big = client.post("/v1/projects", json={"text": "word " * 300})
    assert too_big.status_code == 413 and "1,000" in too_big.json["error"]


def test_list_get_and_delete(tmp_path):
    client = make_app(tmp_path).test_client()
    first = create(client, title="First")
    second = create(client, title="Second")
    listed = client.get("/v1/projects").json["projects"]
    assert [item["project_id"] for item in listed] == [second["project_id"], first["project_id"]]
    assert listed[0]["has_briefing"] is False and listed[0]["has_diagram"] is False
    assert isinstance(listed[0]["created_at"], float)
    detail = client.get(f"/v1/projects/{first['project_id']}").json
    assert detail["title"] == "First" and detail["briefing"] is None and detail["diagram"] is None
    assert client.get("/v1/projects/000000000000").status_code == 404
    assert client.get("/v1/projects/..%2F..%2Fetc").status_code == 404
    assert client.delete(f"/v1/projects/{first['project_id']}").status_code == 204
    assert client.get(f"/v1/projects/{first['project_id']}").status_code == 404
    assert client.delete(f"/v1/projects/{first['project_id']}").status_code == 404


def test_projects_survive_a_restart(tmp_path):
    project = create(make_app(tmp_path).test_client())
    restarted = make_app(tmp_path).test_client()
    assert restarted.get(f"/v1/projects/{project['project_id']}").json["title"] == "OrderFlow Overview"


# --------------------------------------------------------------------------- briefing


def briefing_events(client, project_id, body=None):
    response = client.post(f"/v1/projects/{project_id}/briefing", json=body or {})
    assert response.status_code == 200 and response.mimetype == "application/x-ndjson"
    return ndjson(response)


def collect(events):
    texts = {}
    for event in events:
        if event["type"] == "token":
            texts[event["key"]] = texts.get(event["key"], "") + event["text"]
    return texts


def test_briefing_stream_contract_and_cache(tmp_path):
    llm = FakeLLM(answers={"Glossary": "Not covered in the document.", "In one minute": "OrderFlow takes orders."})
    client = make_app(tmp_path, llm=llm).test_client()
    project = create(client)["project_id"]
    events = briefing_events(client, project)
    start = events[0]
    assert start["type"] == "start" and [s["key"] for s in start["sections"]] == list(SECTION_KEYS)
    assert start["sections"][0] == {"key": "summary", "title": "In one minute"}
    assert (start["llm"], start["model"]) == ("ollama", "fake-model")
    order = [(event["type"], event.get("key")) for event in events if event["type"] in ("section", "section_done")]
    # The summary streams first, alone; the other sections are written several at once, so
    # their events interleave, but each starts before it finishes.
    assert order[:2] == [("section", "summary"), ("section_done", "summary")]
    assert sorted(order[2:]) == sorted((kind, key) for key in SECTION_KEYS[1:] for kind in ("section", "section_done"))
    assert all(order.index(("section", key)) < order.index(("section_done", key)) for key in SECTION_KEYS)
    texts = collect(events)
    done = {event["key"]: event for event in events if event["type"] == "section_done"}
    # Sections merged at the end (one entry per term, topic or name) may differ from the stream;
    # the page shows section_done's text.
    rewritten = {"glossary", "risks", "tech_stack", "data"}
    assert all(texts[key] == done[key]["text"] for key in SECTION_KEYS if key not in rewritten)
    assert done["glossary"]["text"] == NOT_COVERED
    assert done["purpose"]["text"] == "- Fact about Goals and scope from the document."
    metrics, last = events[-2], events[-1]
    assert last == {"type": "done"}
    assert metrics["type"] == "metrics" and metrics["map_reduce"] is False and metrics["cached"] is False
    assert set(metrics["sections"]) == set(SECTION_KEYS) and metrics["first_token_ms"] <= metrics["total_ms"]
    # The same system prompt and document prefix on every call, so Ollama can reuse its prompt cache.
    assert len({system for system, _ in llm.calls}) == 1
    prefixes = {user.split("Briefing section:")[0] for _, user in llm.calls}
    assert len(prefixes) == 1 and "reference material" in llm.calls[0][0]

    calls = len(llm.calls)
    replay = briefing_events(client, project)
    assert len(llm.calls) == calls
    assert replay[-2]["cached"] is True
    assert collect(replay) == {key: done[key]["text"] for key in SECTION_KEYS}
    assert [e["type"] for e in replay if e["type"] in ("start", "metrics", "done")] == ["start", "metrics", "done"]
    detail = client.get(f"/v1/projects/{project}").json
    assert detail["briefing"]["summary"] == "OrderFlow takes orders."
    assert client.get("/v1/projects").json["projects"][0]["has_briefing"] is True

    briefing_events(client, project, {"refresh": True})
    assert len(llm.calls) == calls * 2
    assert client.post(f"/v1/projects/{project}/briefing", json={"refresh": "yes"}).status_code == 400
    assert client.post("/v1/projects/0123456789ab/briefing").status_code == 404


def test_long_documents_use_map_reduce(tmp_path):
    llm = FakeLLM(context_tokens=2048)
    client = make_app(tmp_path, llm=llm).test_client()
    budget = doc_budget_chars(llm)
    long_doc = "# Big\n\n" + "\n\n".join(
        f"## Part {n}\n\n" + "Order API detail sentence. " * 25 + "The service writes to the database; install it with make up."
        for n in range(12)
    )
    assert len(long_doc) > budget
    project = create(client, text=long_doc)["project_id"]
    events = briefing_events(client, project)
    metrics = events[-2]
    assert metrics["map_reduce"] is True and metrics["map_parts"] >= 2
    map_calls = [user for system, user in llm.calls if system == MAP_SYSTEM]
    assert len(map_calls) == metrics["map_parts"]
    # One message only, naming the page count; no per-part progress messages.
    notices = [event["message"] for event in events if event["type"] == "notice"]
    words = len(long_doc.split())
    assert notices == [f"This is a {-(-words // 500)}-page document, so the briefing takes a moment."]
    # The summary streams first, from the document's first part; the map runs after it, and the
    # other sections get the notes plus verbatim excerpts picked for each section.
    systems = [system for system, _ in llm.calls]
    assert systems[0] != MAP_SYSTEM and systems[1] == MAP_SYSTEM
    assert 'kind="the first part of a longer document"' in llm.calls[0][1]
    section_calls = [user for system, user in llm.calls[1:] if system != MAP_SYSTEM]
    assert len(section_calls) == len(SECTION_KEYS) - 1
    assert all("Notes on part 1" in user for user in section_calls)
    with_excerpts = [user for user in section_calls if "Excerpts from the document" in user]
    assert with_excerpts and all("\n[Part " in user for user in with_excerpts)
    assert all(len(user) < budget + 1500 for user in section_calls)
    order = [event["type"] for event in events]
    # The one message comes first, before any section, so the wait is explained up front.
    assert order.index("notice") < order.index("section") and metrics["notes_chars"] > 0
    assert all(len(chunk) <= budget for chunk in split_for_map(long_doc, budget))

    short = create(client)["project_id"]
    assert briefing_events(client, short)[-2]["map_reduce"] is False


def test_briefing_without_a_model_quotes_the_document(tmp_path):
    client = make_app(tmp_path, llm=None).test_client()
    project = create(client)["project_id"]
    events = briefing_events(client, project)
    assert events[0]["llm"] == "extractive"
    assert any(event["type"] == "notice" for event in events)
    texts = {event["key"]: event["text"] for event in events if event["type"] == "section_done"}
    assert texts["summary"].startswith("OrderFlow takes customer orders")
    assert texts["architecture"].startswith("- ") and "OrderPlaced" in texts["architecture"]
    assert all(text for text in texts.values())
    assert client.get("/v1/projects").json["projects"][0]["has_briefing"] is True


def test_unavailable_model_falls_back_and_is_not_cached(tmp_path):
    llm = FakeLLM(fail=LLMUnavailable("Ollama is not reachable"))
    client = make_app(tmp_path, llm=llm).test_client()
    project = create(client)["project_id"]
    events = briefing_events(client, project)
    notices = [event for event in events if event["type"] == "notice"]
    assert len(notices) == 1 and "not reachable" in notices[0]["message"]
    assert len([event for event in events if event["type"] == "section_done"]) == len(SECTION_KEYS)
    assert events[-1] == {"type": "done"}
    assert client.get(f"/v1/projects/{project}").json["briefing"] is None


def test_briefing_takes_a_stream_slot_but_a_replay_does_not(tmp_path):
    client = make_app(tmp_path, llm=FakeLLM(), service={"max_streams": 1}).test_client()
    project = create(client)["project_id"]
    held = client.post(f"/v1/projects/{project}/briefing", json={}, buffered=False)
    assert held.status_code == 200
    assert client.post(f"/v1/projects/{project}/briefing", json={}).status_code == 429
    held.close()
    briefing_events(client, project)
    held = client.post("/v1/assistant/ask", json={"question": "billing"}, buffered=False)
    assert briefing_events(client, project)[-2]["cached"] is True
    held.close()


# --------------------------------------------------------------------------- output cleaning


def clean(section_key, chunks):
    cleaner = LineCleaner(section_by_key(section_key))
    out = "".join(cleaner.push(chunk) for chunk in chunks) + cleaner.finish()
    assert out == cleaner.text
    return finalize_section_text(out)


def test_cleaner_strips_markdown_and_preambles():
    raw = "Here is the tech stack:\n\n* **Python 3.12**: workers\n2. `Go`: services\n\n\n+ Redis: cache\n"
    assert clean("tech_stack", [raw[i : i + 3] for i in range(0, len(raw), 3)]) == (
        "- Python 3.12: workers\n- Go: services\n- Redis: cache"
    )
    assert clean("tech_stack", ["Tech Stack\n- Kafka: events"]) == "- Kafka: events"
    assert clean("summary", ["OrderFlow is", " the **order** platform.\n\nIt runs on EKS."]) == (
        "OrderFlow is the order platform.\nIt runs on EKS."
    )
    assert clean("setup", ["## Local\n- make up"]) == "Local:\n- make up"
    assert clean("risks", ["Not covered in the document. The document does not list risks."]) == NOT_COVERED
    assert clean("risks", [""]) == NOT_COVERED
    assert clean("summary", ["Here's a summary: OrderFlow handles orders."]) == "OrderFlow handles orders."
    assert clean("data", ["Orders database: orders"]) == "- Orders database: orders"


def test_cleaner_streams_without_waiting_for_line_ends():
    cleaner = LineCleaner(section_by_key("summary"))
    assert cleaner.push("OrderFlow is the internal order platform") != ""


# --------------------------------------------------------------------------- ask, pages, auth, config


def test_ask_over_a_project_searches_only_that_document(tmp_path):
    client = make_app(tmp_path, service={"max_streams": 1}).test_client()
    project = create(client)["project_id"]
    other = create(client, text="# Other\n\nThe billing team uses Stripe for invoices.")["project_id"]
    events = ndjson(client.post(f"/v1/projects/{project}/ask", json={"question": "Who charges customers for billing?"}))
    assert [event["type"] for event in events][:2] == ["turn", "sources"]
    titles = [item["title"] for item in events[1]["items"]]
    assert titles and all("Stripe" not in item["snippet"] for item in events[1]["items"])
    assert "Billing" in titles  # the heading alone, without the document name in front
    assert {item["source"] for item in events[1]["items"]} == {"OrderFlow Overview"}
    assert events[-1]["type"] == "done"
    other_events = ndjson(client.post(f"/v1/projects/{other}/ask", json={"question": "billing invoices"}))
    assert "Stripe" in other_events[1]["items"][0]["snippet"]
    assert client.post("/v1/projects/0123456789ab/ask", json={"question": "hi"}).status_code == 404
    assert client.post(f"/v1/projects/{project}/ask", json={"question": ""}).status_code == 400
    assert client.post(f"/v1/projects/{project}/ask", json={"question": "hi", "speed": 9}).status_code == 400
    held = client.post(f"/v1/projects/{project}/ask", json={"question": "billing"}, buffered=False)
    assert client.post(f"/v1/projects/{project}/ask", json={"question": "billing"}).status_code == 429
    held.close()


def test_api_keys_protect_projects_but_not_pages(tmp_path):
    client = make_app(tmp_path, service={"api_keys": ("secret",)}).test_client()
    assert client.get("/").status_code == 200
    assert client.get("/chat").status_code in (200, 404)  # 404 until the chat page exists, never 401
    assert client.get("/assistant/static/app.css").status_code == 200
    assert client.post("/v1/projects", json={"text": DOC}).status_code == 401
    assert client.get("/v1/projects").status_code == 401
    assert client.post("/v1/projects/0123456789ab/briefing").status_code == 401
    ok = client.post("/v1/projects", json={"text": DOC}, headers={"Authorization": "Bearer secret"})
    assert ok.status_code == 201


def test_chat_page_is_served_when_present(tmp_path, monkeypatch):
    app = make_app(tmp_path)
    blueprint = app.blueprints["assistant"]
    monkeypatch.setattr(blueprint, "static_folder", str(tmp_path))
    assert app.test_client().get("/chat").status_code == 404
    (tmp_path / "chat.html").write_text("<p>chat</p>", encoding="utf-8")
    assert app.test_client().get("/chat").data == b"<p>chat</p>"


def test_config_reports_company_and_limits(tmp_path):
    config = make_app(tmp_path).test_client().get("/v1/assistant/config").json
    assert config["company_name"] == "Your Company" and config["max_doc_chars"] == 400_000
    assert ".md" in config["upload_types"] and config["briefing_sections"] == list(SECTION_KEYS)
    custom = make_app(tmp_path, company_name="Example Corp", max_doc_chars=5000).test_client()
    assert custom.get("/v1/assistant/config").json["company_name"] == "Example Corp"
    settings = AssistantSettings.from_env({"ASSISTANT_COMPANY_NAME": " Acme ", "ASSISTANT_MAX_DOC_CHARS": "2000"})
    assert settings.company_name == "Acme" and settings.max_doc_chars == 2000
    for bad in ({"ASSISTANT_MAX_DOC_CHARS": "10"}, {"ASSISTANT_MAX_PROJECTS": "0"}, {"ASSISTANT_MAP_CONCURRENCY": "0"}):
        with pytest.raises(ValueError):
            AssistantSettings.from_env(bad)


class BreaksMidway(FakeLLM):
    def stream(self, system, user, *, max_tokens, temperature=0.2, cancel=None):
        if "Briefing section: Tech stack" in user:
            yield "- Kafka"
            raise RuntimeError("connection reset")
        yield from super().stream(system, user, max_tokens=max_tokens, temperature=temperature, cancel=cancel)


def test_a_failing_section_reports_an_error_and_the_rest_continue(tmp_path):
    client = make_app(tmp_path, llm=BreaksMidway()).test_client()
    project = create(client)["project_id"]
    events = briefing_events(client, project)
    errors = [event for event in events if event["type"] == "error"]
    assert errors == [{"type": "error", "key": "tech_stack", "message": "RuntimeError: connection reset"}]
    done = {event["key"]: event["text"] for event in events if event["type"] == "section_done"}
    assert done["tech_stack"] == "- Kafka" and done["first_week"].startswith("- Fact")
    assert events[-1] == {"type": "done"}
    assert client.get(f"/v1/projects/{project}").json["briefing"] is None


def test_closing_the_briefing_stream_stops_generation_and_frees_the_slot(tmp_path):
    llm = FakeLLM()
    client = make_app(tmp_path, llm=llm, service={"max_streams": 1}).test_client()
    project = create(client)["project_id"]
    response = client.post(f"/v1/projects/{project}/briefing", json={}, buffered=False)
    stream = iter(response.response)
    while b'"type":"token"' not in next(stream):
        pass
    response.close()
    assert len(llm.calls) == 1
    assert client.get(f"/v1/projects/{project}").json["briefing"] is None
    assert client.post(f"/v1/projects/{project}/briefing", json={}).status_code == 200
