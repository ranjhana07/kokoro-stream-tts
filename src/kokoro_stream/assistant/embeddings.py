"""Text embeddings from a local Ollama model, with an on-disk cache of passage vectors.

Passages are embedded once when the index is built. Vectors are cached by (model, sha256 of the
exact embedded text), so a reindex or a restart only embeds passages that changed. A query costs
one embedding call, a few milliseconds on a warm GPU model."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import requests
from kokoro_stream.assistant.net import local_session

logger = logging.getLogger(__name__)

# Some embedding models are trained with task prefixes and retrieve noticeably worse without them.
PREFIXES = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
}


class EmbeddingUnavailable(RuntimeError):
    """The embedding model could not be reached or returned something unusable."""


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def _prefixes(model: str) -> tuple[str, str]:
    return PREFIXES.get(model.split(":")[0], ("", ""))


class OllamaEmbedder:
    """POST /api/embed on an Ollama server. Returns L2-normalized float32 vectors."""

    def __init__(
        self,
        url: str,
        model: str,
        keep_alive: str = "30m",
        batch_size: int = 32,
        query_timeout: float = 10.0,
        build_timeout: float = 120.0,
        session: requests.Session | None = None,
        query_cache: int = 256,
    ) -> None:
        # 127.0.0.1, not localhost: see OllamaGenerator for the 2 s IPv6 penalty on Windows.
        self.url = url.rstrip("/").replace("://localhost", "://127.0.0.1", 1)
        self.model = model
        self.keep_alive = keep_alive
        self.batch_size = batch_size
        self.query_timeout = query_timeout
        self.build_timeout = build_timeout
        self.document_prefix, self.query_prefix = _prefixes(model)
        self._session = session or local_session(self.url)
        # Repeated questions (suggested ones, retries, the load test) skip the embedding call.
        self.query_cache = query_cache
        self._queries: OrderedDict[str, np.ndarray] = OrderedDict()
        self._queries_lock = threading.Lock()

    def _embed(self, texts: Sequence[str], timeout: float) -> np.ndarray:
        try:
            response = self._session.post(
                f"{self.url}/api/embed",
                json={"model": self.model, "input": list(texts), "keep_alive": self.keep_alive},
                timeout=(3, timeout),
            )
        except requests.RequestException as error:
            raise EmbeddingUnavailable(f"Ollama is not reachable at {self.url}: {type(error).__name__}") from error
        with response:
            if response.status_code != 200:
                try:
                    detail = response.json().get("error", "")
                except ValueError:
                    detail = response.text[:200]
                raise EmbeddingUnavailable(f"Ollama /api/embed returned {response.status_code}: {detail}")
            try:
                vectors = response.json()["embeddings"]
            except (ValueError, KeyError) as error:
                raise EmbeddingUnavailable("Ollama /api/embed returned no embeddings") from error
        if len(vectors) != len(texts) or not vectors or not vectors[0]:
            raise EmbeddingUnavailable(f"Ollama /api/embed returned {len(vectors)} vectors for {len(texts)} texts")
        return normalize(np.asarray(vectors, dtype=np.float32))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        parts = [
            self._embed([self.document_prefix + text for text in texts[start : start + self.batch_size]], self.build_timeout)
            for start in range(0, len(texts), self.batch_size)
        ]
        return np.vstack(parts)

    def embed_query(self, text: str) -> np.ndarray:
        with self._queries_lock:
            cached = self._queries.get(text)
            if cached is not None:
                self._queries.move_to_end(text)
                return cached
        vector = self._embed([self.query_prefix + text], self.query_timeout)[0]
        with self._queries_lock:
            self._queries[text] = vector
            while len(self._queries) > self.query_cache:
                self._queries.popitem(last=False)
        return vector


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Passage vectors on disk, one .npz file per model holding text hashes and vectors.

    Writes go to a temporary file that replaces the old one, so a crash mid-write never leaves a
    corrupt cache, and a reader always sees either the old or the new file."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()

    def _path(self, model: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
        return self.directory / f"{safe}.npz"

    def load(self, model: str) -> dict[str, np.ndarray]:
        path = self._path(model)
        if not path.is_file():
            return {}
        try:
            with np.load(path, allow_pickle=False) as data:
                keys, vectors = data["keys"], data["vectors"]
                return {str(key): vectors[index] for index, key in enumerate(keys)}
        except Exception as error:  # a damaged cache is rebuilt, never fatal
            logger.warning("ignoring unreadable embedding cache %s: %s", path, error)
            return {}

    def save(self, model: str, vectors: dict[str, np.ndarray]) -> None:
        if not vectors:
            return
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            keys = sorted(vectors)
            matrix = np.vstack([vectors[key] for key in keys]).astype(np.float32)
            path = self._path(model)
            handle, temporary = tempfile.mkstemp(dir=self.directory, prefix=path.stem, suffix=".tmp")
            try:
                with os.fdopen(handle, "wb") as file:
                    np.savez(file, keys=np.asarray(keys), vectors=matrix)
                os.replace(temporary, path)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise


def embed_passages(
    texts: Sequence[str], embedder: Embedder, cache: EmbeddingCache | None
) -> tuple[np.ndarray, int]:
    """Vectors for texts, from the cache where possible. Returns (matrix, number newly embedded)."""
    known = cache.load(embedder.model) if cache else {}
    keys = [text_key(text) for text in texts]
    missing = list(dict.fromkeys(key for key in keys if key not in known))
    if missing:
        by_key = dict(zip(keys, texts))
        fresh = embedder.embed_documents([by_key[key] for key in missing])
        known.update(zip(missing, fresh))
        if cache:
            # Everything known is kept, since several indexes (the docs, each project) share
            # one file per model. Stale vectors are small: 3 KB each for a 768-dim model.
            cache.save(embedder.model, known)
    if not texts:
        return np.zeros((0, 0), dtype=np.float32), 0
    return normalize(np.vstack([known[key] for key in keys])), len(missing)
