"""Measure the assistant end to end from the client side, at one or more concurrency levels.

Every question is a real POST /v1/assistant/ask. Time to first audio is measured when the first
audio event arrives at the client, so it includes retrieval, the LLM, synthesis and the network.
Raw rows are written to JSON so any number you quote can be traced back to a run.

With --doc FILE the document is uploaded as a project first (as the portal does) and every
question is asked about it, at POST /v1/projects/<id>/ask. The table shows the client's view
(what a user hears) next to the server's own stage timings, the same values /metrics records.

    python -m kokoro_stream.assistant.bench --doc sample.md --concurrency 1,5,10,25
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import requests

from kokoro_stream.assistant.metrics import percentile
from kokoro_stream.bench import hostinfo

# Asked about an uploaded document (--doc): general enough for any project document.
PROJECT_QUESTIONS = (
    "What does this project do, in two sentences?",
    "What are the main components?",
    "How do I get it running?",
    "What are the biggest risks?",
    "What should I read first?",
)

DEFAULT_QUESTIONS = (
    "How do I run the service locally?",
    "How does streaming keep the first audio fast?",
    "How do the async jobs work?",
    "What is the frame format?",
    "Which settings control the prefetch window?",
)


@dataclass
class TurnSample:
    concurrency: int
    question: str
    status: int
    first_token_ms: float | None = None
    first_audio_ms: float | None = None
    total_ms: float | None = None
    audio_events: int = 0
    llm: str | None = None
    server: dict[str, Any] | None = None
    error: str | None = None


def read_events(lines: Iterable[bytes], started: float, sample: TurnSample) -> None:
    for raw in lines:
        if not raw:
            continue
        event = json.loads(raw)
        now = (time.perf_counter() - started) * 1000
        kind = event.get("type")
        if kind == "token" and sample.first_token_ms is None:
            sample.first_token_ms = round(now, 1)
        elif kind == "audio":
            sample.audio_events += 1
            if sample.first_audio_ms is None:
                sample.first_audio_ms = round(now, 1)
        elif kind == "error" and sample.error is None:
            sample.error = event.get("message", "error event")
        elif kind == "metrics":
            sample.server = {key: value for key, value in event.items() if key.endswith("_ms") or key in ("llm", "model", "outcome")}
            sample.llm = event.get("llm")
    sample.total_ms = round((time.perf_counter() - started) * 1000, 1)


def ask_once(
    session: requests.Session, url: str, question: str, concurrency: int, headers: dict[str, str], timeout: float,
    path: str = "/v1/assistant/ask",
) -> TurnSample:
    sample = TurnSample(concurrency, question, 0)
    started = time.perf_counter()
    try:
        with session.post(f"{url}{path}", json={"question": question}, headers=headers, stream=True, timeout=timeout) as response:
            sample.status = response.status_code
            if response.status_code != 200:
                sample.error = response.text[:200]
                return sample
            read_events(response.iter_lines(), started, sample)
    except requests.RequestException as error:
        sample.error = f"{type(error).__name__}: {error}"
    return sample


def run_level(
    url: str, concurrency: int, questions: Sequence[str], headers: dict[str, str], timeout: float,
    path: str = "/v1/assistant/ask",
) -> list[TurnSample]:
    barrier = threading.Barrier(concurrency)
    results: list[TurnSample | None] = [None] * concurrency

    def worker(index: int) -> None:
        session = requests.Session()
        barrier.wait()
        results[index] = ask_once(session, url, questions[index % len(questions)], concurrency, headers, timeout, path)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [sample for sample in results if sample is not None]


def summarize(samples: Sequence[TurnSample]) -> dict[str, Any]:
    ok = [sample for sample in samples if sample.status == 200 and sample.first_audio_ms is not None and not sample.error]
    audio = [sample.first_audio_ms for sample in ok]
    tokens = [sample.first_token_ms for sample in ok if sample.first_token_ms is not None]
    totals = [sample.total_ms for sample in ok]

    def server_values(stage: str) -> list[float]:
        return [sample.server[stage] for sample in ok if sample.server and sample.server.get(stage) is not None]

    def server(stage: str) -> float | None:
        return percentile(server_values(stage), 0.5)

    first_audio = server_values("first_audio_ms")
    return {
        "requests": len(samples),
        "ok": len(ok),
        "errors": len(samples) - len(ok),
        "first_audio_p50_ms": percentile(audio, 0.5),
        "first_audio_p95_ms": percentile(audio, 0.95),
        "first_audio_max_ms": max(audio) if audio else None,
        "first_token_p50_ms": percentile(tokens, 0.5),
        "total_p50_ms": percentile(totals, 0.5),
        # The server's own stage timings for the same turns (what /metrics records).
        "server_retrieval_p50_ms": server("retrieval_ms"),
        "server_llm_first_token_p50_ms": server("llm_first_token_ms"),
        "server_first_audio_p50_ms": server("first_audio_ms"),
        "server_first_audio_mean_ms": round(sum(first_audio) / len(first_audio), 1) if first_audio else None,
        "llm": sorted({sample.llm for sample in ok if sample.llm}),
    }


def format_table(summaries: dict[int, dict[str, Any]]) -> str:
    def cell(value: float | None) -> str:
        return "–" if value is None else f"{value:.0f} ms"

    lines = [
        "| concurrent | ok/total | first audio p50 | first audio p95 | first audio max | first token p50 | complete p50 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for concurrency, summary in summaries.items():
        lines.append(
            f"| {concurrency} | {summary['ok']}/{summary['requests']} | {cell(summary['first_audio_p50_ms'])} | "
            f"{cell(summary['first_audio_p95_ms'])} | {cell(summary['first_audio_max_ms'])} | "
            f"{cell(summary['first_token_p50_ms'])} | {cell(summary['total_p50_ms'])} |"
        )
    lines += [
        "",
        "Server side, same turns. The last two columns should agree: one from the turns' own",
        "records, one read from /metrics before and after the level.",
        "| concurrent | retrieval p50 | LLM first token p50 | first audio p50 | first audio mean | /metrics first audio mean |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for concurrency, summary in summaries.items():
        lines.append(
            f"| {concurrency} | {cell(summary.get('server_retrieval_p50_ms'))} | "
            f"{cell(summary.get('server_llm_first_token_p50_ms'))} | {cell(summary.get('server_first_audio_p50_ms'))} | "
            f"{cell(summary.get('server_first_audio_mean_ms'))} | {cell(summary.get('prometheus_first_audio_mean_ms'))} |"
        )
    return "\n".join(lines)


PROMETHEUS_STAGE = re.compile(r'^assistant_stage_seconds_(sum|count)\{stage="([a-z_]+)"\} ([0-9.eE+-]+)$', re.MULTILINE)


def scrape_stages(url: str, headers: dict[str, str]) -> dict[tuple[str, str], float] | None:
    """Sums and counts of the assistant stage histograms from /metrics, or None if unreadable."""
    try:
        text = requests.get(f"{url}/metrics", headers=headers, timeout=10).text
    except requests.RequestException:
        return None
    return {(stage, kind): float(value) for kind, stage, value in PROMETHEUS_STAGE.findall(text)}


def prometheus_mean_ms(before: dict | None, after: dict | None, stage: str) -> float | None:
    """Mean of one stage over the turns between two scrapes, as /metrics reports it."""
    if not before or not after:
        return None
    count = after.get((stage, "count"), 0) - before.get((stage, "count"), 0)
    total = after.get((stage, "sum"), 0) - before.get((stage, "sum"), 0)
    return round(total / count * 1000, 1) if count > 0 else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", default="1,5,10,25", help="comma separated concurrency levels")
    parser.add_argument("--rounds", type=int, default=1, help="repetitions of each level")
    parser.add_argument("--questions", type=Path, help="text file with one question per line")
    parser.add_argument("--doc", type=Path, help="upload this document (.txt, .md, .pdf, .docx) and ask about it")
    parser.add_argument("--project", default="", help="ask about an existing project id instead")
    parser.add_argument("--warmup", type=int, default=2, help="unmeasured questions first, so model loading is not counted")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--json", type=Path, help="write the host description, summaries and raw rows here")
    args = parser.parse_args(argv)

    levels = [int(part) for part in args.concurrency.split(",") if part.strip()]
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    config = requests.get(f"{args.url}/v1/assistant/config", headers=headers, timeout=10).json()
    project = args.project
    if args.doc:
        with args.doc.open("rb") as handle:
            created = requests.post(
                f"{args.url}/v1/projects", files={"file": (args.doc.name, handle)}, headers=headers, timeout=60
            )
        created.raise_for_status()
        project = created.json()["project_id"]
        print(f"uploaded {args.doc.name} as project {project} ({created.json().get('words')} words)", flush=True)
    path = f"/v1/projects/{project}/ask" if project else "/v1/assistant/ask"
    questions = (
        [line.strip() for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.questions
        else list(PROJECT_QUESTIONS if project else DEFAULT_QUESTIONS)
    )
    for index in range(args.warmup):
        ask_once(requests.Session(), args.url, questions[index % len(questions)], 0, headers, args.timeout, path)

    samples: list[TurnSample] = []
    summaries: dict[int, dict[str, Any]] = {}
    for level in levels:
        level_samples: list[TurnSample] = []
        before = scrape_stages(args.url, headers)
        for _ in range(args.rounds):
            level_samples.extend(run_level(args.url, level, questions, headers, args.timeout, path))
        after = scrape_stages(args.url, headers)
        samples.extend(level_samples)
        summaries[level] = summarize(level_samples)
        summaries[level]["prometheus_first_audio_mean_ms"] = prometheus_mean_ms(before, after, "first_audio")
        print(f"concurrency {level}: {summaries[level]['ok']}/{summaries[level]['requests']} ok", flush=True)

    print()
    print(f"Assistant: {config.get('llm')} ({config.get('model')}), engine {config.get('engine')}")
    print(f"Asked about: {args.doc.name if args.doc else project or 'the app docs'}")
    print(format_table(summaries))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "host": hostinfo.collect(),
                    "assistant": config,
                    "arguments": {key: str(value) for key, value in vars(args).items() if key != "api_key"},
                    "project": project or None,
                    "summaries": summaries,
                    "rows": [asdict(sample) for sample in samples],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {args.json}")
    return 0 if all(summary["errors"] == 0 for summary in summaries.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
