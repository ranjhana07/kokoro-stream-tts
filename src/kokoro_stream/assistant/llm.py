"""A small chat-completion layer for briefings and diagrams: any system prompt, streamed text, or
JSON constrained by a schema. Ollama (local, free) and Claude (hosted) behind one interface.

The answer generators in generators.py are built around retrieval passages and the spoken-answer
prompt; briefings need custom prompts and structured output, so they get their own client here.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import threading
from typing import Any, Iterator, Protocol

import requests

from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.generators import LLMUnavailable
from kokoro_stream.assistant.net import local_session

logger = logging.getLogger(__name__)

CLAUDE_CONTEXT_TOKENS = 200_000


class ChatLLM(Protocol):
    name: str
    model: str
    local: bool
    context_tokens: int
    last_usage: dict[str, Any]

    def stream(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        temperature: float = 0.2,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]: ...

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], *, max_tokens: int, temperature: float = 0.0
    ) -> Any: ...


class InvalidJSON(ValueError):
    """The model answered, but not with parseable JSON."""


def salvage_json(text: str) -> Any:
    """Parse JSON that was cut off (the model hit its token limit): keep everything up to the last
    complete object inside an array and close the brackets still open. None if nothing is left."""
    stack: list[str] = []
    in_string = escaped = False
    cut: tuple[int, list[str]] | None = None
    for position, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if not stack:
                return None
            stack.pop()
            if char == "}" and stack and stack[-1] == "]":
                cut = (position + 1, list(stack))
    if cut is None:
        return None
    end, still_open = cut
    try:
        return json.loads(text[:end] + "".join(reversed(still_open)))
    except ValueError:
        return None


def parse_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :] if "{" in text else text
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(text[start : end + 1])
            except ValueError:
                pass
        if start >= 0:
            salvaged = salvage_json(text[start:])
            if isinstance(salvaged, dict):
                salvaged["_truncated"] = True
                return salvaged
    raise InvalidJSON(f"the model did not return valid JSON ({len(text)} characters)")


REPETITION_OPTIONS = {"repeat_penalty": 1.15, "repeat_last_n": 256}


class OllamaChat:
    name = "ollama"
    local = True

    def __init__(self, settings: AssistantSettings, session: requests.Session | None = None) -> None:
        # 127.0.0.1, never localhost: on Windows localhost costs ~2 s per new connection.
        self.url = settings.ollama_url.rstrip("/").replace("://localhost", "://127.0.0.1", 1)
        self.model = settings.ollama_model
        self.keep_alive = settings.ollama_keep_alive
        # The same num_ctx as every other request, or Ollama reloads the model.
        self.context_tokens = settings.ollama_num_ctx
        self.timeout = settings.llm_timeout
        self._session = session or local_session(self.url)
        self.last_usage: dict[str, Any] = {}

    def _chat(
        self, system: str, user: str, *, max_tokens: int, temperature: float, schema: dict[str, Any] | None
    ) -> Iterator[str]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.context_tokens, "num_predict": max_tokens, "temperature": temperature},
        }
        if schema is not None:
            payload["format"] = schema
        else:
            # Free text only: discourages the small model's habit of repeating one line. JSON
            # repeats keys like "id" legitimately, so structured output is left alone.
            payload["options"].update(REPETITION_OPTIONS)
        try:
            response = self._session.post(f"{self.url}/api/chat", json=payload, stream=True, timeout=(3, self.timeout))
        except requests.RequestException as error:
            raise LLMUnavailable(f"Ollama is not reachable at {self.url}") from error
        produced = False
        with response:
            if response.status_code != 200:
                raise LLMUnavailable(self._describe_status(response))
            try:
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        if produced:
                            raise RuntimeError(f"Ollama: {data['error']}")
                        raise LLMUnavailable(f"Ollama: {data['error']}")
                    text = (data.get("message") or {}).get("content", "")
                    if text:
                        produced = True
                        yield text
                    if data.get("done"):
                        self.last_usage = {
                            "prompt_tokens": data.get("prompt_eval_count"),
                            "output_tokens": data.get("eval_count"),
                            "done_reason": data.get("done_reason"),
                        }
                        return
            except requests.RequestException as error:
                if produced:
                    raise
                raise LLMUnavailable(f"Ollama stopped responding: {type(error).__name__}") from error

    def stream(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        temperature: float = 0.2,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        for text in self._chat(system, user, max_tokens=max_tokens, temperature=temperature, schema=None):
            if cancel is not None and cancel.is_set():
                return  # leaving the with-block closes the response, which stops Ollama
            yield text

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], *, max_tokens: int, temperature: float = 0.0
    ) -> Any:
        # Streamed and joined, so the read timeout applies between tokens rather than to the
        # whole generation, which can take longer than ASSISTANT_LLM_TIMEOUT.
        text = "".join(self._chat(system, user, max_tokens=max_tokens, temperature=temperature, schema=schema))
        return parse_json(text)

    def _describe_status(self, response: requests.Response) -> str:
        try:
            detail = response.json().get("error", "")
        except ValueError:
            detail = response.text[:200]
        if response.status_code == 404 and "not found" in detail:
            return f"the model {self.model} is not in Ollama (run: ollama pull {self.model})"
        return f"Ollama returned {response.status_code}: {detail}"


def _describe_claude_error(error: Exception) -> str:
    kind = type(error).__name__
    status = getattr(error, "status_code", None)
    if kind == "AuthenticationError":
        return "the Anthropic API rejected the credentials"
    if kind == "RateLimitError":
        return "the Anthropic API is rate limiting requests"
    if kind in ("APIConnectionError", "APITimeoutError"):
        return "the Anthropic API could not be reached"
    if status is not None:
        return f"the Anthropic API returned an error ({status})"
    return f"{kind}: {error}"


class ClaudeChat:
    name = "claude"
    local = False
    context_tokens = CLAUDE_CONTEXT_TOKENS

    def __init__(self, settings: AssistantSettings, client: Any | None = None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=max(settings.llm_timeout, 60.0), max_retries=1)
        self._client = client
        self.model = settings.model
        self.effort = settings.effort
        self.last_usage: dict[str, Any] = {}

    def stream(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        temperature: float = 0.2,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        produced = False
        try:
            with self._client.messages.stream(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort},
            ) as stream:
                for text in stream.text_stream:
                    if cancel is not None and cancel.is_set():
                        return
                    if text:
                        produced = True
                        yield text
                final = stream.get_final_message()
        except Exception as error:
            if produced:
                raise
            raise LLMUnavailable(_describe_claude_error(error)) from error
        usage = getattr(final, "usage", None)
        self.last_usage = {
            "prompt_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "done_reason": getattr(final, "stop_reason", None),
        }
        if final.stop_reason == "refusal" and not produced:
            raise LLMUnavailable("the model declined this request")

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], *, max_tokens: int, temperature: float = 0.0
    ) -> Any:
        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            )
        except Exception as error:
            raise LLMUnavailable(_describe_claude_error(error)) from error
        if message.stop_reason == "refusal":
            raise LLMUnavailable("the model declined this request")
        text = "".join(getattr(block, "text", "") for block in message.content if getattr(block, "type", "") == "text")
        return parse_json(text)


def anthropic_installed() -> bool:
    return importlib.util.find_spec("anthropic") is not None


def chat_llm_for(generator_name: str, settings: AssistantSettings) -> ChatLLM | None:
    """The chat client that matches the answer generator build_generator picked (so `auto` probes
    Ollama only once, at startup). None means no model: the extractive fallback."""
    if generator_name == "ollama":
        return OllamaChat(settings)
    if generator_name == "claude" and anthropic_installed():
        try:
            return ClaudeChat(settings)
        except Exception:
            logger.exception("could not create the Anthropic client for briefings")
            return None
    return None
