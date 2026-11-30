from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path
from typing import Sequence

import requests

from kokoro_stream.bench import hostinfo
from kokoro_stream.bench.results import write_results
from kokoro_stream.bench.scenarios import (
    run_concurrency,
    run_ttfa_comparison,
    running_service,
    summarize_concurrency,
    summarize_ttfa,
)
from kokoro_stream.config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kokoro-bench", description="Measure time to first audio and concurrency")
    parser.add_argument("--scenario", choices=["ttfa", "concurrency"], required=True)
    parser.add_argument("--url", help="measure an already running server (e.g. http://127.0.0.1:8000) instead of starting one")
    parser.add_argument("--name", required=True, help="result file name without extension")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("benchmarks/prompts"))
    parser.add_argument("--prompts", default="short,medium,long", help="comma separated prompt names")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--modes", default="full,stream", help="ttfa scenario only: full, stream or both")
    parser.add_argument("--streams", default="1,5,10,25", help="comma separated stream counts")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--voice")
    parser.add_argument("--engine", choices=["kokoro", "sine"], default="kokoro")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--model-file", default="kokoro-v1.0.onnx")
    parser.add_argument("--providers", help="KOKORO_PROVIDERS for the in-process server, e.g. cpu or cuda")
    parser.add_argument("--gpu-concurrency", type=int, help="Kokoro runs on the GPU at once (KOKORO_GPU_CONCURRENCY)")
    parser.add_argument("--intra-op-threads", type=int)
    parser.add_argument("--workers", type=int, help="prefetch pool threads")
    parser.add_argument("--depth", type=int, help="prefetch depth per stream")
    parser.add_argument("--first-chunk-chars", type=int)
    parser.add_argument("--max-chunk-chars", type=int)
    parser.add_argument("--no-trim", action="store_true")
    parser.add_argument("--no-head-first", action="store_true", help="start lookahead chunks together with the first chunk")
    parser.add_argument("--unique-text", action="store_true", help="concurrency: give every stream different text, so a server-side chunk cache cannot serve it")
    parser.add_argument("--cache", action="store_true", help="keep the chunk cache on, repeated prompts then measure cache hits")
    parser.add_argument("--high-priority", action="store_true", help="raise the process priority on a busy host")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env(
        {
            "KOKORO_ENGINE": args.engine,
            "KOKORO_MODEL_PATH": str(args.model_dir / args.model_file),
            "KOKORO_VOICES_PATH": str(args.model_dir / "voices-v1.0.bin"),
            "KOKORO_VOCAB_PATH": str(args.model_dir / "config.json"),
            **({"KOKORO_PROVIDERS": args.providers} if args.providers else {}),
        }
    )
    overrides: dict[str, object] = {"chunk_cache_mb": settings.chunk_cache_mb if args.cache else 0, "max_streams": 0}
    if args.intra_op_threads:
        overrides["intra_op_threads"] = args.intra_op_threads
    if args.gpu_concurrency:
        overrides["gpu_concurrency"] = args.gpu_concurrency
    if args.workers:
        overrides["prefetch_workers"] = args.workers
    if args.depth:
        overrides["prefetch_depth"] = args.depth
    if args.first_chunk_chars:
        overrides["first_chunk_chars"] = args.first_chunk_chars
    if args.max_chunk_chars:
        overrides["max_chunk_chars"] = args.max_chunk_chars
    if args.no_head_first:
        overrides["prefetch_head_first"] = False
    if args.no_trim:
        overrides["trim_silence"] = False
    return dataclasses.replace(settings, **overrides).validate()


def load_prompts(directory: Path, names: Sequence[str]) -> dict[str, str]:
    prompts: dict[str, str] = {}
    for name in names:
        path = directory / f"{name}.txt"
        prompts[name] = " ".join(path.read_text(encoding="utf-8").split())
    return prompts


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings_from_args(args)
    priority_raised = hostinfo.raise_priority() if args.high_priority else False
    names = [name.strip() for name in args.prompts.split(",") if name.strip()]
    prompts = load_prompts(args.prompts_dir, names)
    def run(url: str) -> tuple[list[dict], dict]:
        if args.scenario == "ttfa":
            modes = tuple(mode.strip() for mode in args.modes.split(",") if mode.strip())
            rows = run_ttfa_comparison(url, prompts, args.repetitions, args.voice, modes)
            return rows, summarize_ttfa(rows)
        counts = [int(value) for value in args.streams.split(",")]
        prompt_name = names[0]
        rows = run_concurrency(url, prompts[prompt_name], prompt_name, counts, args.rounds, args.voice, args.unique_text)
        return rows, summarize_concurrency(rows)

    def measured(url: str) -> tuple[list[dict], dict, dict]:
        """Run against url, with the server's own /metrics read before and after."""
        before = scrape_ttfa(url)
        rows, summary = run(url)
        after = scrape_ttfa(url)
        if before and after and after[1] > before[1]:
            summary["server_metrics"] = {
                "streams": int(after[1] - before[1]),
                "ttfa_mean_ms": round((after[0] - before[0]) / (after[1] - before[1]) * 1000, 1),
            }
        return rows, summary, server_info(url)

    if args.url:
        # Measure the server that is already running (its GPU, its /metrics), instead of
        # loading a second copy of the model in this process.
        url = args.url.rstrip("/")
        rows, summary, server = measured(url)
        recorded_settings = {"external_url": url, "server": server}
        setup = f"running app at {url}"
    else:
        with running_service(settings) as url:
            rows, summary, server = measured(url)
        recorded_settings = {**dataclasses.asdict(settings), "server": server}
        setup = (
            f"standalone server, current code: {settings.prefetch_workers} workers, "
            f"{settings.gpu_concurrency} GPU slots, chunk cache {'on' if settings.chunk_cache_mb else 'off'}"
        )
    arguments = {key: str(value) for key, value in vars(args).items()}
    arguments["priority_raised"] = str(priority_raised)
    json_path, csv_path = write_results(args.out_dir, args.name, rows, summary, recorded_settings, arguments)
    if args.scenario == "concurrency":
        print_concurrency(summary, server, setup, names[0], args.unique_text, args.rounds)
    else:
        print(json.dumps(summary, indent=2))
    print(f"\nResults saved: {json_path} and {csv_path}")
    return 0


TTFA_METRIC = re.compile(r"^tts_time_to_first_audio_seconds_(sum|count) ([0-9.eE+-]+)$", re.MULTILINE)


def scrape_ttfa(url: str) -> tuple[float, float] | None:
    """(sum, count) of the server's time-to-first-audio histogram, or None if unreadable."""
    try:
        found = dict(TTFA_METRIC.findall(requests.get(f"{url}/metrics", timeout=10).text))
        return float(found["sum"]), float(found["count"])
    except (requests.RequestException, KeyError, ValueError):
        return None


def server_info(url: str) -> dict:
    try:
        return requests.get(f"{url}/healthz", timeout=10).json()
    except (requests.RequestException, ValueError):
        return {}


def print_concurrency(
    summary: dict, server: dict, setup: str, prompt: str, unique: bool, rounds: int
) -> None:
    """The concurrency results as a boxed table, with a verdict per level."""

    def seconds(value: float) -> str:
        return f"{value / 1000:.2f} s"

    headers = ["Streams", "OK", "First audio p50", "p95", "Slowest", "Speed (RTF)", "Verdict"]
    rows = []
    for streams, stats in summary.items():
        if not streams.isdigit():
            continue
        ok = stats["streams"] - stats["errors"]
        rtf = stats["rtf_mean"]
        verdict = "keeps up" if rtf < 1 and stats["errors"] == 0 else ("falls behind" if rtf >= 1 else "errors")
        rows.append([
            streams, f"{ok}/{stats['streams']}", seconds(stats["ttfa_p50_ms"]), seconds(stats["ttfa_p95_ms"]),
            seconds(stats["ttfa_max_ms"]), f"{rtf:.2f}", verdict,
        ])
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]

    def line(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * (width + 2) for width in widths) + right

    def cells(values: list[str]) -> str:
        return "│" + "│".join(
            f" {value:<{width}} " if index in (0, 6) else f" {value:>{width}} "
            for index, (value, width) in enumerate(zip(values, widths))
        ) + "│"

    device = server.get("device", "?")
    print()
    print("  STREAMING TEXT-TO-SPEECH, CONCURRENT STREAMS (no LLM)")
    print(f"  Engine: {server.get('engine', '?')} on {device.upper()}  ·  {setup}")
    print(f"  Text: '{prompt}' prompt{', different text per stream (no cache hits)' if unique else ''}  ·  {rounds} round(s) per level")
    print(line("┌", "┬", "┐"))
    print(cells(headers))
    print(line("├", "┼", "┤"))
    for row in rows:
        print(cells(row))
    print(line("└", "┴", "┘"))
    metrics = summary.get("server_metrics")
    if metrics:
        print(
            f"  /metrics check: server recorded {metrics['streams']} streams, mean first audio "
            f"{metrics['ttfa_mean_ms'] / 1000:.2f} s (tts_time_to_first_audio_seconds)"
        )
    overflow = server.get("cpu_overflow_chunks")
    if overflow is not None:
        print(f"  GPU out-of-memory fallbacks since the server started: {overflow} chunks ran on the CPU")
    print("  First audio = time until the first sound arrives at the client.")
    print("  Speed (RTF) = synthesis time / audio length: below 1.00, audio is made faster than it plays.")


if __name__ == "__main__":
    raise SystemExit(main())
