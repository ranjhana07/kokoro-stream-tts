"""One assistant turn: retrieve -> stream the answer -> speak each finished piece while the rest is
still being written.

Three things overlap. The LLM thread streams text and cuts it into pieces; the speech thread
synthesizes pieces in order as soon as they exist; the caller's generator merges both into one
event stream. The first audio therefore waits only for retrieval, the first piece of text and the
synthesis of that piece, not for the whole answer.
"""

from __future__ import annotations

import base64
import logging
import queue
import threading
import time
import uuid
from typing import Any, Iterator, Sequence

from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.generators import AnswerGenerator, ExtractiveGenerator, LLMUnavailable
from kokoro_stream.assistant.metrics import AssistantMetrics
from kokoro_stream.assistant.retrieval import KnowledgeBase, SearchHit
from kokoro_stream.assistant.sentences import SentenceBuffer, speakable
from kokoro_stream.streaming.frames import float_to_pcm16
from kokoro_stream.streaming.pipeline import StreamingSynthesizer

logger = logging.getLogger(__name__)

_LLM_DONE = object()
_SPEECH_DONE = object()
SNIPPET_CHARS = 280
FOLLOW_UP_ANSWER_CHARS = 400


def retrieval_query(question: str, history: Sequence[dict[str, str]] = ()) -> str:
    """What to search for. A follow-up such as "how does it retry?" has no useful words of its
    own, so the previous question and the start of the previous answer are added. The new question
    is repeated so its own words still weigh most."""
    if not history:
        return question
    last_user = next((turn["content"] for turn in reversed(history) if turn["role"] == "user"), "")
    last_answer = next((turn["content"] for turn in reversed(history) if turn["role"] == "assistant"), "")
    return " ".join(part for part in (question, question, last_user, last_answer[:FOLLOW_UP_ANSWER_CHARS]) if part)


def _snippet(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= SNIPPET_CHARS else flat[: SNIPPET_CHARS - 1].rstrip() + "…"


class AssistantPipeline:
    def __init__(
        self,
        knowledge: KnowledgeBase,
        generator: AnswerGenerator,
        synthesizer: StreamingSynthesizer,
        settings: AssistantSettings,
        metrics: AssistantMetrics,
    ) -> None:
        self.knowledge = knowledge
        self.generator = generator
        self.fallback = ExtractiveGenerator()
        self.synthesizer = synthesizer
        self.settings = settings
        self.metrics = metrics

    def run(
        self,
        question: str,
        voice: str,
        speed: float = 1.0,
        history: Sequence[dict[str, str]] = (),
        knowledge: Any = None,
    ) -> Iterator[dict[str, Any]]:
        """One turn. `knowledge` is anything with .search(query, k), such as one project's index;
        it defaults to the pipeline's own knowledge base."""
        started = time.perf_counter()

        def elapsed_ms() -> float:
            return round((time.perf_counter() - started) * 1000, 1)

        turn_id = uuid.uuid4().hex[:12]
        sample_rate = self.synthesizer.engine.sample_rate
        hits = (knowledge if knowledge is not None else self.knowledge).search(
            retrieval_query(question, history), self.settings.top_k
        )
        record: dict[str, Any] = {
            "turn_id": turn_id,
            "question": question[:200],
            "llm": self.generator.name,
            "model": self.generator.model,
            "retrieval_ms": elapsed_ms(),
            "llm_first_token_ms": None,
            "first_piece_ms": None,
            "first_audio_ms": None,
            "client_first_audio_ms": None,
            "total_ms": None,
            "audio_seconds": 0.0,
            "pieces": 0,
            "answer_chars": 0,
            "outcome": "ok",
        }
        yield {
            "type": "turn",
            "turn_id": turn_id,
            "llm": self.generator.name,
            "model": self.generator.model,
            "sample_rate": sample_rate,
        }
        yield {
            "type": "sources",
            "retrieval_ms": record["retrieval_ms"],
            "items": [
                {
                    "n": number,
                    "source": hit.passage.source,
                    "title": hit.passage.title,
                    "snippet": _snippet(hit.passage.text),
                    "score": round(hit.score, 3),
                }
                for number, hit in enumerate(hits, start=1)
            ],
        }

        cancel = threading.Event()
        events: queue.Queue[Any] = queue.Queue()
        pieces: queue.Queue[str | None] = queue.Queue()

        def write_answer() -> None:
            buffer = SentenceBuffer(self.settings.first_piece_chars, self.settings.piece_chars)

            def hand_over(piece: str) -> None:
                if record["first_piece_ms"] is None:
                    record["first_piece_ms"] = elapsed_ms()
                record["pieces"] += 1
                pieces.put(piece)

            try:
                for delta in self._generate(question, hits, history, cancel, events, record):
                    if cancel.is_set():
                        return
                    if record["llm_first_token_ms"] is None:
                        record["llm_first_token_ms"] = elapsed_ms()
                    record["answer_chars"] += len(delta)
                    events.put({"type": "token", "text": delta})
                    for piece in buffer.push(delta):
                        hand_over(piece)
                for piece in buffer.flush():
                    hand_over(piece)
            except Exception as error:
                logger.exception("answer generation failed")
                record["outcome"] = "llm_error"
                events.put({"type": "error", "stage": "llm", "message": f"{type(error).__name__}: {error}"})
            finally:
                pieces.put(None)
                events.put(_LLM_DONE)

        def speak() -> None:
            sequence = 0
            samples = 0
            try:
                while True:
                    piece = pieces.get()
                    if piece is None or cancel.is_set():
                        return
                    text = speakable(piece)
                    if not text:
                        continue
                    chunks = self.synthesizer.prepare(text)
                    for audio in self.synthesizer.render(chunks, voice, speed):
                        if cancel.is_set():
                            return
                        if not audio.size:
                            continue
                        if record["first_audio_ms"] is None:
                            record["first_audio_ms"] = elapsed_ms()
                        samples += audio.size
                        events.put(
                            {
                                "type": "audio",
                                "seq": sequence,
                                "sample_rate": sample_rate,
                                "pcm": base64.b64encode(float_to_pcm16(audio).tobytes()).decode("ascii"),
                            }
                        )
                        sequence += 1
            except Exception as error:
                logger.exception("speech synthesis failed")
                record["outcome"] = "tts_error"
                events.put({"type": "error", "stage": "tts", "message": f"{type(error).__name__}: {error}"})
            finally:
                record["audio_seconds"] = round(samples / sample_rate, 2)
                events.put(_SPEECH_DONE)

        writer = threading.Thread(target=write_answer, name=f"assistant-llm-{turn_id}", daemon=True)
        speaker = threading.Thread(target=speak, name=f"assistant-tts-{turn_id}", daemon=True)
        writer.start()
        speaker.start()
        finished = False
        try:
            remaining = 2
            while remaining:
                item = events.get()
                if item is _LLM_DONE or item is _SPEECH_DONE:
                    remaining -= 1
                    continue
                yield item
            record["total_ms"] = elapsed_ms()
            finished = True
            self.metrics.record(record)
            yield {"type": "metrics", **record}
            yield {"type": "done"}
        finally:
            if not finished:
                # The client went away (or the consumer stopped early): stop both threads.
                cancel.set()
                pieces.put(None)
                record["outcome"] = "cancelled"
                self.metrics.record(record)

    def _generate(
        self,
        question: str,
        hits: Sequence[SearchHit],
        history: Sequence[dict[str, str]],
        cancel: threading.Event,
        events: queue.Queue[Any],
        record: dict[str, Any],
    ) -> Iterator[str]:
        try:
            yield from self.generator.stream(question, hits, history, cancel)
            return
        except LLMUnavailable as error:
            if self.generator is self.fallback:
                raise
            logger.warning("LLM unavailable, answering extractively: %s", error)
            record["llm"] = self.fallback.name
            record["model"] = self.fallback.model
            record["outcome"] = "llm_fallback"
            events.put(
                {
                    "type": "notice",
                    "message": f"The language model is unavailable ({error}), so this answer quotes the docs directly.",
                }
            )
        yield from self.fallback.stream(question, hits, history, cancel)
