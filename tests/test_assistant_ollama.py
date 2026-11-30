import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kokoro_stream.assistant import generators
from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.generators import (
    ClaudeGenerator,
    ExtractiveGenerator,
    LLMUnavailable,
    OllamaGenerator,
    build_generator,
)
from kokoro_stream.engine.kokoro import CPU, CUDA, DIRECTML, expand_providers, provider_options, select_providers

DEFAULT_MODEL = AssistantSettings().ollama_model


class FakeOllama(BaseHTTPRequestHandler):
    """Speaks enough of Ollama's HTTP API: /api/tags, /api/generate, streaming /api/chat."""

    models = ["llama3.2:latest"]
    chat_lines: list[dict] = []
    chat_status = 200
    requests: list[tuple[str, dict]] = []

    def do_GET(self):
        if self.path == "/api/tags":
            self._json(200, {"models": [{"name": name} for name in self.models]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        type(self).requests.append((self.path, body))
        if self.path == "/api/generate":
            self._json(200, {"done": True})
        elif self.path == "/api/chat":
            if self.chat_status != 200:
                self._json(self.chat_status, {"error": f"model '{body['model']}' not found"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for line in self.chat_lines:
                self.wfile.write((json.dumps(line) + "\n").encode())
                self.wfile.flush()

    def _json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama():
    FakeOllama.models = ["llama3.2:latest", DEFAULT_MODEL]
    FakeOllama.chat_status = 200
    FakeOllama.requests = []
    FakeOllama.chat_lines = [
        {"message": {"role": "assistant", "content": "Run make run "}, "done": False},
        {"message": {"role": "assistant", "content": "to start it [1]."}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"},
    ]
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def settings_for(url, **overrides):
    return AssistantSettings(ollama_url=url, **overrides).validate()


def test_ollama_streams_the_answer_and_sends_grounded_messages(ollama):
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    generator = OllamaGenerator(settings_for(ollama, max_tokens=512))
    text = "".join(generator.stream("How do I start it?", [], history, threading.Event()))
    assert text == "Run make run to start it [1]."
    path, body = FakeOllama.requests[-1]
    assert path == "/api/chat"
    assert body["model"] == DEFAULT_MODEL and body["stream"] is True and body["keep_alive"] == "24h"
    assert body["options"]["num_ctx"] == 10240 and body["options"]["num_predict"] == 512
    roles = [message["role"] for message in body["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert "onboarding assistant" in body["messages"][0]["content"]
    assert body["messages"][-1]["content"].endswith("Question: How do I start it?")


def test_missing_model_says_how_to_pull_it(ollama):
    FakeOllama.chat_status = 404
    generator = OllamaGenerator(settings_for(ollama, ollama_model="qwen2.5:7b"))
    with pytest.raises(LLMUnavailable, match="ollama pull qwen2.5:7b"):
        list(generator.stream("q", [], [], threading.Event()))


def test_unreachable_ollama_is_unavailable():
    generator = OllamaGenerator(settings_for("http://127.0.0.1:9", llm_timeout=2))
    with pytest.raises(LLMUnavailable, match="not reachable"):
        list(generator.stream("q", [], [], threading.Event()))
    assert generator.available() is False


def test_error_line_before_text_is_unavailable_and_after_text_is_raised(ollama):
    FakeOllama.chat_lines = [{"error": "out of memory"}]
    generator = OllamaGenerator(settings_for(ollama))
    with pytest.raises(LLMUnavailable, match="out of memory"):
        list(generator.stream("q", [], [], threading.Event()))
    FakeOllama.chat_lines = [{"message": {"content": "Partial"}, "done": False}, {"error": "crashed"}]
    stream = generator.stream("q", [], [], threading.Event())
    assert next(stream) == "Partial"
    with pytest.raises(RuntimeError, match="crashed"):
        next(stream)


def test_available_matches_tags_with_and_without_a_tag(ollama):
    assert OllamaGenerator(settings_for(ollama, ollama_model="llama3.2")).available()
    assert OllamaGenerator(settings_for(ollama, ollama_model="llama3.2:latest")).available()
    assert not OllamaGenerator(settings_for(ollama, ollama_model="mistral")).available()


def test_warm_up_preloads_the_model(ollama):
    OllamaGenerator(settings_for(ollama)).warm_up()
    path, body = FakeOllama.requests[-1]
    assert path == "/api/generate" and body["model"] == DEFAULT_MODEL and body["keep_alive"] == "24h"


def test_auto_prefers_free_local_model_then_claude_then_offline(ollama, monkeypatch):
    assert isinstance(build_generator(settings_for(ollama)), OllamaGenerator)
    FakeOllama.models = []
    monkeypatch.setattr(generators, "anthropic_credentials_present", lambda: False)
    assert isinstance(build_generator(settings_for(ollama)), ExtractiveGenerator)
    monkeypatch.setattr(generators, "anthropic_credentials_present", lambda: True)
    monkeypatch.setattr(generators.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(generators, "ClaudeGenerator", lambda settings: "claude")
    assert build_generator(settings_for(ollama)) == "claude"


def test_explicit_choices():
    assert isinstance(build_generator(AssistantSettings(llm="ollama")), OllamaGenerator)
    assert isinstance(build_generator(AssistantSettings(llm="extractive")), ExtractiveGenerator)
    assert ClaudeGenerator is generators.ClaudeGenerator


def test_localhost_is_rewritten_to_ipv4():
    generator = OllamaGenerator(settings_for("http://localhost:11434/"))
    assert generator.url == "http://127.0.0.1:11434"
    assert OllamaGenerator(settings_for("http://gpu-box:11434")).url == "http://gpu-box:11434"


def test_warm_up_uses_the_same_context_as_questions(ollama):
    OllamaGenerator(settings_for(ollama, ollama_num_ctx=4096)).warm_up()
    _, body = FakeOllama.requests[-1]
    assert body["options"]["num_ctx"] == 4096 and body["options"]["num_predict"] == 1


def test_ollama_settings_from_env():
    settings = AssistantSettings.from_env(
        {"ASSISTANT_OLLAMA_URL": "http://gpu-box:11434/", "ASSISTANT_OLLAMA_MODEL": "qwen2.5:1.5b", "ASSISTANT_LLM": "ollama"}
    )
    assert settings.ollama_url == "http://gpu-box:11434" and settings.ollama_model == "qwen2.5:1.5b"
    with pytest.raises(ValueError):
        AssistantSettings.from_env({"ASSISTANT_OLLAMA_URL": "gpu-box:11434"})


# --------------------------------------------------------------------------- GPU provider choice


def test_auto_expands_to_cuda_then_cpu_and_skips_directml():
    assert expand_providers(["auto"]) == [CUDA, CPU]
    assert select_providers(["auto"], [DIRECTML, CPU]) == [CPU]
    assert select_providers(["auto"], [CUDA, CPU]) == [CUDA, CPU]
    assert select_providers([DIRECTML], [DIRECTML, CPU]) == [DIRECTML, CPU]


def test_cuda_uses_heuristic_cudnn_search():
    options = provider_options([CUDA, CPU])
    assert options[0]["cudnn_conv_algo_search"] == "HEURISTIC"
    assert options[1] == {}


def test_cuda_options_cap_gpu_memory():
    options = provider_options([CUDA, CPU], gpu_mem_mb=1024)[0]
    assert options["gpu_mem_limit"] == str(1024 * 1024 * 1024)
    assert options["arena_extend_strategy"] == "kSameAsRequested"
    assert "gpu_mem_limit" not in provider_options([CUDA], gpu_mem_mb=0)[0]


def test_gpu_memory_errors_are_recognized():
    from kokoro_stream.engine.kokoro import is_gpu_memory_error

    assert is_gpu_memory_error(RuntimeError("CUDA error cudaErrorMemoryAllocation:out of memory"))
    assert not is_gpu_memory_error(RuntimeError("invalid input shape"))
    assert is_gpu_memory_error(RuntimeError("CUBLAS failure 3: the resource allocation failed ; GPU=0"))
    assert is_gpu_memory_error(RuntimeError(
        "BFCArena::AllocateRawInternal Available memory of 35164928 is smaller than requested bytes of 313362432"
    ))


def test_diagrams_use_their_own_model_only_when_it_differs():
    from kokoro_stream.assistant.routes import diagram_llm_for

    settings = AssistantSettings(ollama_model="qwen2.5:1.5b", diagram_model="llama3.2")
    chat = diagram_llm_for("ollama", settings)
    assert chat is not None and chat.model == "llama3.2" and chat.keep_alive == settings.diagram_keep_alive
    assert diagram_llm_for("ollama", AssistantSettings(ollama_model="llama3.2", diagram_model="llama3.2")) is None
    assert diagram_llm_for("ollama", AssistantSettings(diagram_model="")) is None
    assert diagram_llm_for("claude", settings) is None
    assert AssistantSettings.from_env({"ASSISTANT_DIAGRAM_MODEL": "mistral"}).diagram_model == "mistral"


def test_app_leaves_offline_mode_when_ollama_appears(tmp_path, monkeypatch):
    from kokoro_stream.assistant import routes
    from kokoro_stream.config import Settings
    from kokoro_stream.engine.sine import SineEngine
    from kokoro_stream.service.app import create_app

    found = {"model": None}

    def fake_build(settings):
        if found["model"] is None:
            return ExtractiveGenerator()
        generator = ExtractiveGenerator()
        generator.name, generator.model = "ollama", found["model"]
        return generator

    monkeypatch.setattr(routes, "build_generator", fake_build)
    monkeypatch.setattr(routes, "LLM_RECHECK_SECONDS", 0.0)
    settings = Settings(default_voice="sine_mid", output_dir=str(tmp_path), warmup=False)
    app = create_app(settings, SineEngine(sample_rate=24000), assistant_settings=AssistantSettings(llm="auto", docs=()))
    client = app.test_client()
    assert client.get("/v1/assistant/config").json["llm"] == "extractive"
    found["model"] = "qwen2.5:1.5b"  # Ollama finished starting
    config = client.get("/v1/assistant/config").json
    assert config["llm"] == "ollama" and config["model"] == "qwen2.5:1.5b"
    assert config["project_llm"]["llm"] == "ollama"
