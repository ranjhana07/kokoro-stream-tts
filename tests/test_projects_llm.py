import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from kokoro_stream.assistant import llm as llm_module
from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.diagram import SCHEMA
from kokoro_stream.assistant.generators import LLMUnavailable
from kokoro_stream.assistant.llm import ClaudeChat, InvalidJSON, OllamaChat, chat_llm_for, parse_json
from test_projects import DOC, create, make_app


class MockOllama(BaseHTTPRequestHandler):
    """Streaming /api/chat: echoes a JSON graph when `format` is set, else section text."""

    requests: list[dict] = []
    json_reply = ""
    status = 200

    def do_GET(self):
        self._send(200, {"models": [{"name": AssistantSettings().ollama_model}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        if self.status != 200:
            self._send(self.status, {"error": f"model '{body['model']}' not found"})
            return
        text = self.json_reply if body.get("format") else "- From the mock model."
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for start in range(0, len(text), 7):
            line = {"message": {"role": "assistant", "content": text[start : start + 7]}, "done": False}
            self.wfile.write((json.dumps(line) + "\n").encode())
        final = {"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 321, "eval_count": 12}
        self.wfile.write((json.dumps(final) + "\n").encode())

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


GRAPH_JSON = json.dumps(
    {
        "nodes": [
            {"id": "api", "label": "Order API", "kind": "service", "description": "Takes orders"},
            {"id": "db", "label": "Orders database", "kind": "database", "description": "Stores orders"},
        ],
        "edges": [{"from": "api", "to": "db", "label": "writes"}],
        "groups": [],
    }
)


@pytest.fixture
def ollama():
    MockOllama.requests = []
    MockOllama.status = 200
    MockOllama.json_reply = GRAPH_JSON
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_ollama_chat_streams_with_matching_context_and_keep_alive(ollama):
    chat = OllamaChat(AssistantSettings(ollama_url=ollama, ollama_num_ctx=4096))
    text = "".join(chat.stream("SYSTEM", "USER", max_tokens=99))
    assert text == "- From the mock model."
    body = MockOllama.requests[-1]
    assert body["messages"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER"}]
    assert body["stream"] is True and body["keep_alive"] == AssistantSettings().ollama_keep_alive and "format" not in body
    assert body["options"]["num_ctx"] == 4096 and body["options"]["num_predict"] == 99
    assert chat.last_usage == {"prompt_tokens": 321, "output_tokens": 12, "done_reason": "stop"}
    assert chat.local is True and chat.context_tokens == 4096


def test_ollama_chat_json_uses_the_schema_as_format(ollama):
    chat = OllamaChat(AssistantSettings(ollama_url=ollama))
    graph = chat.complete_json("S", "U", SCHEMA, max_tokens=500)
    assert graph["nodes"][0]["label"] == "Order API"
    assert MockOllama.requests[-1]["format"] == SCHEMA and MockOllama.requests[-1]["options"]["temperature"] == 0.0
    MockOllama.json_reply = "not json at all"
    with pytest.raises(InvalidJSON):
        chat.complete_json("S", "U", SCHEMA, max_tokens=500)


def test_ollama_chat_errors_are_unavailable(ollama):
    MockOllama.status = 404
    with pytest.raises(LLMUnavailable, match=f"ollama pull {AssistantSettings().ollama_model}"):
        list(OllamaChat(AssistantSettings(ollama_url=ollama)).stream("S", "U", max_tokens=5))
    with pytest.raises(LLMUnavailable, match="not reachable"):
        list(OllamaChat(AssistantSettings(ollama_url="http://127.0.0.1:9", llm_timeout=2)).stream("S", "U", max_tokens=5))
    assert OllamaChat(AssistantSettings(ollama_url="http://localhost:11434")).url == "http://127.0.0.1:11434"


def test_briefing_and_diagram_through_a_mock_ollama(ollama, tmp_path):
    app = make_app(tmp_path, ollama_url=ollama)
    app.extensions["projects"].llm = OllamaChat(AssistantSettings(ollama_url=ollama))
    client = app.test_client()
    project = create(client)["project_id"]
    events = [json.loads(line) for line in client.post(f"/v1/projects/{project}/briefing").data.decode().splitlines()]
    done = [event for event in events if event["type"] == "section_done"]
    assert len(done) == 10 and done[1]["text"] == "- From the mock model."
    assert all(body["options"]["num_ctx"] == AssistantSettings().ollama_num_ctx for body in MockOllama.requests)
    diagram = client.post(f"/v1/projects/{project}/diagram").json
    assert diagram["mermaid"] == 'flowchart LR\n  api["Order API"]\n  db[("Orders database")]\n  api -->|"writes"| db'
    assert DOC.split("\n")[2] in MockOllama.requests[-1]["messages"][1]["content"]


class FakeStream:
    def __init__(self, texts):
        self.text_stream = iter(texts)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_final_message(self):
        return SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=10, output_tokens=3))


class FakeAnthropic:
    def __init__(self):
        self.calls = []
        self.messages = self

    def stream(self, **kwargs):
        self.calls.append(("stream", kwargs))
        return FakeStream(["- One", " line"])

    def create(self, **kwargs):
        self.calls.append(("create", kwargs))
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=GRAPH_JSON)])


def test_claude_chat_streams_and_uses_structured_outputs():
    client = FakeAnthropic()
    chat = ClaudeChat(AssistantSettings(model="claude-opus-5-5", effort="low"), client=client)
    assert "".join(chat.stream("SYS", "USER", max_tokens=300)) == "- One line"
    kind, kwargs = client.calls[0]
    assert kind == "stream" and kwargs["system"] == "SYS" and kwargs["output_config"] == {"effort": "low"}
    assert kwargs["model"] == "claude-opus-5-5" and kwargs["messages"] == [{"role": "user", "content": "USER"}]
    graph = chat.complete_json("SYS", "USER", SCHEMA, max_tokens=900)
    assert graph["edges"][0]["label"] == "writes"
    kind, kwargs = client.calls[1]
    assert kind == "create" and kwargs["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert kwargs["output_config"]["effort"] == "low" and chat.local is False


def test_claude_errors_before_text_are_unavailable():
    class Broken(FakeAnthropic):
        def stream(self, **kwargs):
            raise type("APIConnectionError", (Exception,), {})("down")

    with pytest.raises(LLMUnavailable, match="could not be reached"):
        list(ClaudeChat(AssistantSettings(), client=Broken()).stream("S", "U", max_tokens=5))


def test_chat_llm_follows_the_answer_generator(monkeypatch):
    settings = AssistantSettings()
    assert isinstance(chat_llm_for("ollama", settings), OllamaChat)
    assert chat_llm_for("extractive", settings) is None
    monkeypatch.setattr(llm_module, "anthropic_installed", lambda: False)
    assert chat_llm_for("claude", settings) is None


def test_parse_json_tolerates_fences_and_chatter():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    with pytest.raises(InvalidJSON):
        parse_json("nope")


def test_truncated_json_is_salvaged_up_to_the_last_complete_object():
    # Cut inside the first edge: both nodes survive, the half-written edge is dropped.
    cut = GRAPH_JSON[: GRAPH_JSON.index('"edges"') + 20]
    graph = parse_json(cut)
    assert graph["_truncated"] is True and len(graph["nodes"]) == 2 and "edges" not in graph
    # A brace inside a string doesn't count as structure.
    tricky = '{"nodes": [{"id": "a", "label": "x}"}, {"id": "b", "label": "y'
    assert parse_json(tricky)["nodes"] == [{"id": "a", "label": "x}"}]
    with pytest.raises(InvalidJSON):
        parse_json('{"nodes": [{"id": "a"')
