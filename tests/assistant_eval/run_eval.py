"""Retrieval eval for the onboarding assistant.

Run from the repository root:

    python tests/assistant_eval/run_eval.py            # summary
    python tests/assistant_eval/run_eval.py -v         # plus the rank of every question

It indexes the assistant's default documents (README.md, benchmarks/README.md) exactly as the
service does, asks every question in questions.json and prints recall@1, recall@k, MRR, fact
coverage and the time per search. Relevance is decided by strings and heading titles, never by
passage ids, so the eval stays valid when chunking changes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kokoro_stream.assistant.config import SEARCH_CHOICES, AssistantSettings  # noqa: E402
from kokoro_stream.assistant.embeddings import OllamaEmbedder  # noqa: E402
from kokoro_stream.assistant.retrieval import KnowledgeBase  # noqa: E402

QUESTIONS = Path(__file__).with_name("questions.json")


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def is_relevant(passage, criteria: list[dict]) -> bool:
    for criterion in criteria:
        if "source" in criterion and passage.source != criterion["source"]:
            continue
        if "title" in criterion and criterion["title"] not in passage.title:
            continue
        if all(text in passage.text for text in criterion.get("contains", [])):
            return True
    return False


def evaluate(knowledge: KnowledgeBase, questions: list[dict], k: int = 4, timing_rounds: int = 50) -> dict:
    rows = []
    for item in questions:
        hits = knowledge.search(item["question"], max(k, 10))
        rank = next(
            (position for position, hit in enumerate(hits, start=1) if is_relevant(hit.passage, item["relevant"])),
            None,
        )
        top_text = "\n".join(hit.passage.text for hit in hits[:k])
        facts = item.get("facts", [])
        found = [fact for fact in facts if fact in top_text]
        rows.append(
            {
                "question": item["question"],
                "rank": rank,
                "facts": len(facts),
                "facts_found": len(found),
                "top": [hit.passage.title for hit in hits[:k]],
            }
        )
    count = len(rows)
    timings = []
    for _ in range(timing_rounds):
        for item in questions:
            started = time.perf_counter()
            knowledge.search(item["question"], k)
            timings.append((time.perf_counter() - started) * 1000)
    timings.sort()
    fact_total = sum(row["facts"] for row in rows)
    return {
        "questions": count,
        "k": k,
        "recall@1": sum(1 for row in rows if row["rank"] == 1) / count,
        f"recall@{k}": sum(1 for row in rows if row["rank"] and row["rank"] <= k) / count,
        "mrr@10": sum(1 / row["rank"] for row in rows if row["rank"]) / count,
        "fact_coverage": (sum(row["facts_found"] for row in rows) / fact_total) if fact_total else None,
        "search_ms_median": statistics.median(timings),
        "search_ms_p95": timings[int(len(timings) * 0.95) - 1],
        "search_ms_max": timings[-1],
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-k", type=int, default=AssistantSettings().top_k)
    parser.add_argument("--passage-chars", type=int, default=AssistantSettings().passage_chars)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--rounds", type=int, default=50, help="timing rounds over all questions")
    parser.add_argument("--search", choices=SEARCH_CHOICES, default="bm25", help="needs Ollama unless bm25")
    parser.add_argument("--fusion", choices=("rrf", "blend"), default="rrf")
    parser.add_argument("--blend-weight", type=float, default=0.5, help="weight of the vector score in blend")
    parser.add_argument("--rrf-k", type=int, default=AssistantSettings().rrf_k)
    parser.add_argument("--candidates", type=int, default=AssistantSettings().search_candidates)
    parser.add_argument("--embed-model", default=AssistantSettings().embed_model)
    parser.add_argument("--cache", default=str(ROOT / "output" / "embeddings"), help="'' disables the cache")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    settings = AssistantSettings(
        search=args.search,
        embed_model=args.embed_model,
        rrf_k=args.rrf_k,
        search_candidates=args.candidates,
        embed_cache=args.cache,
    ).validate()
    options = {}
    if args.search != "bm25":
        # No query cache: every timed search pays for its query embedding, as a new question would.
        options = {
            "embedder": OllamaEmbedder(settings.ollama_url, settings.embed_model, query_cache=0),
            "fusion": args.fusion,
            "blend_weight": args.blend_weight,
        }
    knowledge = KnowledgeBase(settings.docs, ROOT, args.passage_chars, settings=settings, **options)
    described = knowledge.reload()
    if described.get("search") != args.search:
        print(f"warning: asked for {args.search} search but the index is using {described.get('search')}")
    result = evaluate(knowledge, load_questions(args.questions), k=args.k, timing_rounds=args.rounds)
    if args.verbose:
        for row in result["rows"]:
            rank = row["rank"] if row["rank"] else "-"
            facts = f"  facts {row['facts_found']}/{row['facts']}" if row["facts"] else ""
            print(f"rank {rank!s:>2}{facts}  {row['question']}")
            if row["rank"] != 1:
                for title in row["top"]:
                    print(f"           {title}")
        print()
    k = result["k"]
    print(f"corpus: {', '.join(described['files'])}, {described['passages']} passages, built in {described['build_ms']} ms")
    if args.search != "bm25":
        print(
            f"search: {described['search']}, {args.fusion if args.search == 'hybrid' else 'vector only'}, "
            f"{described['embed_model']}, {described['embedded']} passages embedded (rest cached)"
        )
    print(f"questions: {result['questions']}")
    print(f"recall@1:  {result['recall@1']:.3f}")
    print(f"recall@{k}:  {result[f'recall@{k}']:.3f}")
    print(f"MRR@10:    {result['mrr@10']:.3f}")
    if result["fact_coverage"] is not None:
        print(f"fact coverage@{k}: {result['fact_coverage']:.3f}")
    print(
        f"search time: median {result['search_ms_median']:.3f} ms, p95 {result['search_ms_p95']:.3f} ms, "
        f"max {result['search_ms_max']:.3f} ms"
    )
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
