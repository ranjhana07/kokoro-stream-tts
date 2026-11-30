from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

LLM_CHOICES = ("auto", "ollama", "claude", "extractive")
EFFORT_CHOICES = ("low", "medium", "high", "xhigh", "max")
SEARCH_CHOICES = ("hybrid", "bm25", "vector")


def _read_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error


def _read_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {raw!r}") from error


@dataclass(frozen=True)
class AssistantSettings:
    enabled: bool = True
    # Files or folders to index. Relative paths resolve against the working directory and
    # missing entries are skipped, so the defaults index this project's own documentation.
    docs: tuple[str, ...] = ("docs", "README.md", "benchmarks/README.md")
    llm: str = "auto"
    # Local, free: any model pulled into Ollama. Runs on the GPU when there is one.
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b"
    # Kept loaded all day: a model reload costs seconds on the first question after a pause.
    ollama_keep_alive: str = "24h"
    # Architecture diagrams need a model that can produce a connected graph; empty = ollama_model.
    diagram_model: str = "llama3.2"
    diagram_keep_alive: str = "1m"
    # 10240 (about 31k characters, 8 pages) sends a 5-6 page document to the model in one piece,
    # skipping the condensing pass that took 15 s on a 5-page document at 4096. qwen2.5:1.5b
    # loads in 1.8 GB of VRAM at 10240. The diagram model keeps diagram_num_ctx.
    ollama_num_ctx: int = 10240
    diagram_num_ctx: int = 4096
    # Hosted, billed per token: used when ASSISTANT_LLM=claude, or by auto when Ollama is absent.
    model: str = "claude-opus-5-5"
    effort: str = "low"
    max_tokens: int = 4096
    llm_timeout: float = 30.0
    top_k: int = 4
    passage_chars: int = 900
    # Retrieval: BM25, embeddings from Ollama, or both fused with reciprocal rank fusion. Hybrid
    # falls back to BM25 when the embedding model can't be reached.
    # bm25 by default: on the 33-question eval hybrid matched or trailed tuned BM25 at recall@4
    # (0.909 vs 1.000), cost ~30 ms per query and 320 MiB of VRAM. Set hybrid to compare.
    search: str = "bm25"
    embed_model: str = "nomic-embed-text"
    rrf_k: int = 60
    search_candidates: int = 20
    # Passage vectors are cached here by model and text hash; empty disables the cache.
    embed_cache: str = "output/embeddings"
    history_turns: int = 3
    max_question_chars: int = 2000
    first_piece_chars: int = 40
    piece_chars: int = 220
    # Project briefings: documents pasted or uploaded by trainees.
    company_name: str = "Your Company"
    max_doc_chars: int = 400_000
    max_projects: int = 200
    map_concurrency: int = 2
    # Briefing sections written at once after the summary; keep at or below OLLAMA_NUM_PARALLEL.
    section_concurrency: int = 3

    def validate(self) -> "AssistantSettings":
        if self.llm not in LLM_CHOICES:
            raise ValueError(f"ASSISTANT_LLM must be one of {', '.join(LLM_CHOICES)}, got {self.llm!r}")
        if self.effort not in EFFORT_CHOICES:
            raise ValueError(f"ASSISTANT_EFFORT must be one of {', '.join(EFFORT_CHOICES)}")
        if self.top_k < 1:
            raise ValueError("ASSISTANT_TOP_K must be at least 1")
        if self.passage_chars < 200:
            raise ValueError("ASSISTANT_PASSAGE_CHARS must be at least 200")
        if self.search not in SEARCH_CHOICES:
            raise ValueError(f"ASSISTANT_SEARCH must be one of {', '.join(SEARCH_CHOICES)}, got {self.search!r}")
        if self.search != "bm25" and not self.embed_model:
            raise ValueError("ASSISTANT_EMBED_MODEL must be set unless ASSISTANT_SEARCH=bm25")
        if self.rrf_k < 1:
            raise ValueError("ASSISTANT_RRF_K must be at least 1")
        if self.search_candidates < self.top_k:
            raise ValueError("ASSISTANT_SEARCH_CANDIDATES must be at least ASSISTANT_TOP_K")
        if self.max_tokens < 256:
            raise ValueError("ASSISTANT_MAX_TOKENS must be at least 256")
        if self.history_turns < 0:
            raise ValueError("ASSISTANT_HISTORY_TURNS cannot be negative")
        if not 10 <= self.first_piece_chars <= self.piece_chars:
            raise ValueError("ASSISTANT_FIRST_PIECE_CHARS must be at least 10 and no larger than ASSISTANT_PIECE_CHARS")
        if self.llm_timeout <= 0:
            raise ValueError("ASSISTANT_LLM_TIMEOUT must be positive")
        if not self.ollama_url.startswith(("http://", "https://")):
            raise ValueError("ASSISTANT_OLLAMA_URL must start with http:// or https://")
        if self.ollama_num_ctx < 2048:
            raise ValueError("ASSISTANT_OLLAMA_NUM_CTX must be at least 2048")
        if self.max_doc_chars < 1000:
            raise ValueError("ASSISTANT_MAX_DOC_CHARS must be at least 1000")
        if self.max_projects < 1:
            raise ValueError("ASSISTANT_MAX_PROJECTS must be at least 1")
        if not 1 <= self.map_concurrency <= 16:
            raise ValueError("ASSISTANT_MAP_CONCURRENCY must be between 1 and 16")
        if not 1 <= self.section_concurrency <= 16:
            raise ValueError("ASSISTANT_SECTION_CONCURRENCY must be between 1 and 16")
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "AssistantSettings":
        env = os.environ if environ is None else environ
        defaults = cls()
        docs_raw = env.get("ASSISTANT_DOCS")
        docs = (
            tuple(part.strip() for part in docs_raw.split(",") if part.strip())
            if docs_raw is not None
            else defaults.docs
        )
        return cls(
            enabled=_read_int(env, "ASSISTANT_ENABLED", int(defaults.enabled)) != 0,
            docs=docs,
            llm=env.get("ASSISTANT_LLM", defaults.llm).strip().lower(),
            ollama_url=env.get("ASSISTANT_OLLAMA_URL", defaults.ollama_url).strip().rstrip("/"),
            ollama_model=env.get("ASSISTANT_OLLAMA_MODEL", defaults.ollama_model).strip(),
            ollama_keep_alive=env.get("ASSISTANT_OLLAMA_KEEP_ALIVE", defaults.ollama_keep_alive).strip(),
            diagram_model=env.get("ASSISTANT_DIAGRAM_MODEL", defaults.diagram_model).strip(),
            diagram_keep_alive=env.get("ASSISTANT_DIAGRAM_KEEP_ALIVE", defaults.diagram_keep_alive).strip(),
            ollama_num_ctx=_read_int(env, "ASSISTANT_OLLAMA_NUM_CTX", defaults.ollama_num_ctx),
            model=env.get("ASSISTANT_MODEL", defaults.model).strip(),
            effort=env.get("ASSISTANT_EFFORT", defaults.effort).strip().lower(),
            max_tokens=_read_int(env, "ASSISTANT_MAX_TOKENS", defaults.max_tokens),
            llm_timeout=_read_float(env, "ASSISTANT_LLM_TIMEOUT", defaults.llm_timeout),
            top_k=_read_int(env, "ASSISTANT_TOP_K", defaults.top_k),
            passage_chars=_read_int(env, "ASSISTANT_PASSAGE_CHARS", defaults.passage_chars),
            search=env.get("ASSISTANT_SEARCH", defaults.search).strip().lower(),
            embed_model=env.get("ASSISTANT_EMBED_MODEL", defaults.embed_model).strip(),
            rrf_k=_read_int(env, "ASSISTANT_RRF_K", defaults.rrf_k),
            search_candidates=_read_int(env, "ASSISTANT_SEARCH_CANDIDATES", defaults.search_candidates),
            # Next to the job output by default, so one OUTPUT_DIR holds everything the service writes.
            embed_cache=env.get(
                "ASSISTANT_EMBED_CACHE", os.path.join(env.get("OUTPUT_DIR", "output"), "embeddings")
            ).strip(),
            history_turns=_read_int(env, "ASSISTANT_HISTORY_TURNS", defaults.history_turns),
            max_question_chars=_read_int(env, "ASSISTANT_MAX_QUESTION_CHARS", defaults.max_question_chars),
            first_piece_chars=_read_int(env, "ASSISTANT_FIRST_PIECE_CHARS", defaults.first_piece_chars),
            piece_chars=_read_int(env, "ASSISTANT_PIECE_CHARS", defaults.piece_chars),
            company_name=env.get("ASSISTANT_COMPANY_NAME", defaults.company_name).strip() or defaults.company_name,
            max_doc_chars=_read_int(env, "ASSISTANT_MAX_DOC_CHARS", defaults.max_doc_chars),
            max_projects=_read_int(env, "ASSISTANT_MAX_PROJECTS", defaults.max_projects),
            map_concurrency=_read_int(env, "ASSISTANT_MAP_CONCURRENCY", defaults.map_concurrency),
            section_concurrency=_read_int(env, "ASSISTANT_SECTION_CONCURRENCY", defaults.section_concurrency),
        ).validate()
