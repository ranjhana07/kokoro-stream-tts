"""In-memory retrieval: BM25, optionally fused with embedding search (hybrid).

BM25 over a few thousand passages takes well under a millisecond. Hybrid search adds one query
embedding call to a local Ollama model and a matrix-vector product."""

from __future__ import annotations

import heapq
import logging
import math
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from kokoro_stream.assistant.config import AssistantSettings
from kokoro_stream.assistant.documents import Passage, load_passages
from kokoro_stream.assistant.embeddings import (
    Embedder,
    EmbeddingCache,
    EmbeddingUnavailable,
    OllamaEmbedder,
    embed_passages,
)

logger = logging.getLogger(__name__)

# A word, or a code-ish run of words joined by _ . / : - such as PREFETCH_DEPTH, /v1/tts/stream,
# kokoro_stream.wsgi:app or equal-power. Such a run is indexed whole and also as its parts, so
# "prefetch depth" finds PREFETCH_DEPTH and "prefetch_depth" still prefers the exact identifier.
TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?(?:[_./:-][A-Za-z0-9]+)*")
JOINERS = re.compile(r"[_./:-]")
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
POSSESSIVE = re.compile(r"['’]s$")
TITLE_WEIGHT = 2
STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers him his how i if in into is it its itself just me more most my no nor not
    now of off on once only or other our out over own same she should so some such than that the their
    them then there these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your yours""".split()
)


def _word(word: str) -> str | None:
    word = word.lower()
    if word in STOPWORDS:
        return None
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    # A light stemmer, enough for failing/failed/fail, streaming/streamed/stream and
    # cache/cached: -ing and -ed, then a final e.
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 5 and word.endswith("ed"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in TOKEN.findall(text):
        raw = POSSESSIVE.sub("", raw)
        parts = [part for piece in JOINERS.split(raw) for part in CAMEL.split(piece) if part]
        if len(parts) == 1:
            word = _word(parts[0])
            if word:
                tokens.append(word)
            continue
        # The whole identifier, unstemmed, then its parts. Single letters and digits left over from
        # things like X-API-Key or 0.5 carry no meaning on their own.
        tokens.append(raw.lower())
        for part in parts:
            word = _word(part) if len(part) > 1 else None
            if word:
                tokens.append(word)
    return tokens


# People ask about "settings" and "options" while docs list "variables" under "Configuration".
# Query words in a group also look for the rest of the group at half weight. Keep this short:
# every entry is a guess about vocabulary, and a wrong one pulls in unrelated passages.
SYNONYM_GROUPS = (("setting", "option", "config", "configuration", "variable", "env", "environment"),)
SYNONYM_WEIGHT = 0.5


def _build_synonyms() -> dict[str, tuple[str, ...]]:
    table: dict[str, tuple[str, ...]] = {}
    for group in SYNONYM_GROUPS:
        stems = tuple(dict.fromkeys(term for word in group for term in tokenize(word)))
        for stem in stems:
            table[stem] = tuple(other for other in stems if other != stem)
    return table


SYNONYMS = _build_synonyms()


def _expand(terms: Iterable[str]) -> dict[str, float]:
    """Query terms with weight 1, plus their synonyms at SYNONYM_WEIGHT."""
    weights = dict.fromkeys(terms, 1.0)
    for term in list(weights):
        for other in SYNONYMS.get(term, ()):
            weights.setdefault(other, SYNONYM_WEIGHT)
    return weights


@dataclass(frozen=True)
class SearchHit:
    passage: Passage
    score: float


class BM25Index:
    def __init__(
        self, passages: Iterable[Passage], k1: float = 1.4, b: float = 0.75, title_weight: int = TITLE_WEIGHT
    ) -> None:
        self.passages = list(passages)
        self.k1 = k1
        self.b = b
        self._lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, passage in enumerate(self.passages):
            # The title is indexed with the body, counted title_weight times, so a question about
            # a section name finds that section ahead of passages that merely mention the words.
            counts = Counter(tokenize(passage.text))
            for term in tokenize(passage.title):
                counts[term] += title_weight
            self._lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self._postings[term].append((index, frequency))
        count = len(self.passages)
        self._average_length = (sum(self._lengths) / count) if count else 0.0
        self._idf = {
            term: math.log(1.0 + (count - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    def __len__(self) -> int:
        return len(self.passages)

    def search(self, query: str, k: int) -> list[SearchHit]:
        if not self.passages:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term, weight in _expand(tokenize(query)).items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            for index, frequency in self._postings[term]:
                norm = 1 - self.b + self.b * self._lengths[index] / self._average_length
                scores[index] += weight * idf * frequency * (self.k1 + 1) / (frequency + self.k1 * norm)
        best = heapq.nlargest(k, scores.items(), key=lambda item: item[1])
        return [SearchHit(self.passages[index], score) for index, score in best if score > 0]


    mode = "bm25"

    def describe(self) -> dict[str, object]:
        return {"search": self.mode}


def passage_embedding_text(passage: Passage) -> str:
    """What gets embedded for a passage: its title (file and heading) and its text."""
    return f"{passage.title}\n{passage.text}"


_warned: set[str] = set()
_warned_lock = threading.Lock()


def _warn_once(message: str, *args: object) -> None:
    key = message % args
    with _warned_lock:
        if key in _warned:
            return
        _warned.add(key)
    logger.warning(message, *args)


class HybridIndex:
    """BM25 and embedding search over the same passages, fused with reciprocal rank fusion.

    RRF scores a passage by sum(1 / (rrf_k + rank)) over the two rankings, so it needs no score
    calibration between BM25 and cosine similarity. With mode="vector" only the embedding ranking
    is used. Whenever embeddings are unavailable the index answers with BM25 alone: for good if the
    passages could not be embedded, and for a cool-down after a failed query embedding, because on
    Windows each attempt to reach a stopped Ollama costs about 2 s."""

    RETRY_AFTER_S = 60.0

    def __init__(
        self,
        passages: Iterable[Passage],
        embedder: Embedder,
        cache: EmbeddingCache | None = None,
        mode: str = "hybrid",
        rrf_k: int = 60,
        candidates: int = 20,
        fusion: str = "rrf",
        blend_weight: float = 0.5,
    ) -> None:
        self.passages = list(passages)
        self.bm25 = BM25Index(self.passages)
        # Fusion works on positions; BM25 hits carry the same Passage objects, whatever their ids.
        self._positions = {id(passage): position for position, passage in enumerate(self.passages)}
        self.embedder = embedder
        self.requested_mode = mode
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.fusion = fusion
        self.blend_weight = blend_weight
        self.embedded = 0
        self.embed_ms = 0.0
        self.error: str | None = None
        self._vectors: np.ndarray | None = None
        self._paused_until = 0.0
        if not self.passages:
            return
        started = time.perf_counter()
        try:
            texts = [passage_embedding_text(passage) for passage in self.passages]
            self._vectors, self.embedded = embed_passages(texts, embedder, cache)
        except EmbeddingUnavailable as error:
            self.error = str(error)
            _warn_once("embedding search is off, using BM25 only: %s", error)
        self.embed_ms = (time.perf_counter() - started) * 1000

    def __len__(self) -> int:
        return len(self.passages)

    @property
    def mode(self) -> str:
        """The search actually in use: the requested mode, or bm25 when embeddings are unavailable."""
        if self._vectors is None or time.monotonic() < self._paused_until:
            return "bm25"
        return self.requested_mode

    def _query_vector(self, query: str) -> np.ndarray | None:
        if self.mode == "bm25":
            return None
        try:
            return self.embedder.embed_query(query)
        except EmbeddingUnavailable as error:
            self._paused_until = time.monotonic() + self.RETRY_AFTER_S
            _warn_once("query embedding failed, using BM25 for %.0f s: %s", self.RETRY_AFTER_S, error)
            return None

    def vector_ranking(self, query_vector: np.ndarray, n: int) -> list[tuple[int, float]]:
        similarities = self._vectors @ query_vector
        n = min(n, len(similarities))
        top = np.argpartition(-similarities, n - 1)[:n]
        order = top[np.argsort(-similarities[top])]
        return [(int(index), float(similarities[index])) for index in order]

    def search(self, query: str, k: int) -> list[SearchHit]:
        if not self.passages:
            return []
        query_vector = self._query_vector(query)
        if query_vector is None:
            return self.bm25.search(query, k)
        n = max(k, self.candidates)
        vector = self.vector_ranking(query_vector, n)
        if self.requested_mode == "vector":
            return [SearchHit(self.passages[index], score) for index, score in vector[:k]]
        lexical = [(self._positions[id(hit.passage)], hit.score) for hit in self.bm25.search(query, n)]
        fused = _blend(lexical, vector, self.blend_weight) if self.fusion == "blend" else _rrf(
            [lexical, vector], self.rrf_k
        )
        best = heapq.nlargest(k, fused.items(), key=lambda item: item[1])
        return [SearchHit(self.passages[index], score) for index, score in best]

    def describe(self) -> dict[str, object]:
        return {
            "search": self.mode,
            "search_requested": self.requested_mode,
            "embed_model": self.embedder.model,
            "embedded": self.embedded,
            "embed_ms": round(self.embed_ms, 1),
            "embed_error": self.error,
        }


def _rrf(rankings: Sequence[Sequence[tuple[int, float]]], rrf_k: int) -> dict[int, float]:
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (index, _) in enumerate(ranking, start=1):
            fused[index] += 1.0 / (rrf_k + rank)
    return fused


def _blend(
    lexical: Sequence[tuple[int, float]], vector: Sequence[tuple[int, float]], weight: float
) -> dict[int, float]:
    """weight * min-max scaled cosine + (1 - weight) * BM25 scaled by its best score."""
    fused: dict[int, float] = defaultdict(float)
    if lexical:
        top = lexical[0][1] or 1.0
        for index, score in lexical:
            fused[index] += (1 - weight) * score / top
    if vector:
        high, low = vector[0][1], vector[-1][1]
        span = (high - low) or 1.0
        for index, score in vector:
            fused[index] += weight * (score - low) / span
    return fused


def build_index(passages: Iterable[Passage], settings: AssistantSettings, **options: Any) -> BM25Index | HybridIndex:
    """The search index the settings ask for: BM25, or hybrid/vector search through Ollama
    embeddings (falling back to BM25 when they are unavailable). Both have .search(query, k)
    returning SearchHits, and .describe() reporting the active mode."""
    if settings.search == "bm25":
        return BM25Index(passages)
    embedder = options.pop("embedder", None) or OllamaEmbedder(
        settings.ollama_url, settings.embed_model, keep_alive=settings.ollama_keep_alive
    )
    cache = options.pop("cache", None)
    if cache is None and settings.embed_cache:
        cache = EmbeddingCache(settings.embed_cache)
    return HybridIndex(
        passages,
        embedder,
        cache or None,
        mode=settings.search,
        rrf_k=settings.rrf_k,
        candidates=settings.search_candidates,
        **options,
    )


class KnowledgeBase:
    """Holds the current index and swaps in a new one on reload, so searches never block.

    Without settings it builds a BM25 index, as before; with settings it uses build_index, so
    ASSISTANT_SEARCH decides between hybrid, vector and BM25 search."""

    def __init__(
        self,
        entries: Iterable[str],
        base: Path,
        passage_chars: int,
        settings: AssistantSettings | None = None,
        **index_options: Any,
    ) -> None:
        self.entries = tuple(entries)
        self.base = Path(base)
        self.passage_chars = passage_chars
        self.settings = settings
        self._index_options = index_options
        self._index: BM25Index | HybridIndex = BM25Index([])
        self._files: list[str] = []
        self._built_at = 0.0
        self._build_ms = 0.0
        self._lock = threading.Lock()

    def reload(self) -> dict[str, object]:
        with self._lock:
            started = time.perf_counter()
            passages, files = load_passages(self.entries, self.base, self.passage_chars)
            if self.settings is None:
                index: BM25Index | HybridIndex = BM25Index(passages)
            else:
                index = build_index(passages, self.settings, **dict(self._index_options))
            self._index, self._files = index, files
            self._built_at = time.time()
            self._build_ms = (time.perf_counter() - started) * 1000
        return self.describe()

    def search(self, query: str, k: int) -> list[SearchHit]:
        return self._index.search(query, k)

    def describe(self) -> dict[str, object]:
        index = self._index
        return {
            "files": list(self._files),
            "passages": len(index),
            "built_at": self._built_at,
            "build_ms": round(self._build_ms, 1),
            "entries": list(self.entries),
            **index.describe(),
        }
