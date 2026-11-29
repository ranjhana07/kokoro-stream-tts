"""Per-turn latency records: Prometheus histograms plus a small in-memory window for the UI."""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram

STAGES = ("retrieval", "llm_first_token", "first_piece", "first_audio", "client_first_audio", "total")
STAGE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[rank]


class AssistantMetrics:
    def __init__(self, registry: CollectorRegistry | None = None, window: int = 200) -> None:
        self.registry = registry or CollectorRegistry()
        self.stage_seconds = Histogram(
            "assistant_stage_seconds",
            "Time from the question arriving to each stage of an assistant turn",
            ["stage"],
            buckets=STAGE_BUCKETS,
            registry=self.registry,
        )
        self.turns = Counter(
            "assistant_turns_total", "Assistant turns by generator and outcome", ["llm", "outcome"], registry=self.registry
        )
        self._recent: deque[dict[str, Any]] = deque(maxlen=window)
        self._lock = threading.Lock()

    def record(self, turn: dict[str, Any]) -> None:
        self.turns.labels(turn.get("llm", "unknown"), turn.get("outcome", "ok")).inc()
        if turn.get("outcome") == "cancelled":
            return
        for stage in STAGES:
            value = turn.get(f"{stage}_ms")
            if value is not None:
                self.stage_seconds.labels(stage).observe(value / 1000)
        with self._lock:
            self._recent.append(dict(turn))

    def record_client(self, turn_id: str, first_audio_ms: float) -> bool:
        with self._lock:
            for turn in reversed(self._recent):
                if turn.get("turn_id") == turn_id:
                    if turn.get("client_first_audio_ms") is not None:
                        return True
                    turn["client_first_audio_ms"] = round(first_audio_ms, 1)
                    break
            else:
                return False
        self.stage_seconds.labels("client_first_audio").observe(first_audio_ms / 1000)
        return True

    def summary(self, recent: int = 20) -> dict[str, Any]:
        with self._lock:
            turns = list(self._recent)
        stages = {}
        for stage in STAGES:
            values = [turn[f"{stage}_ms"] for turn in turns if turn.get(f"{stage}_ms") is not None]
            stages[stage] = {
                "count": len(values),
                "p50": percentile(values, 0.5),
                "p95": percentile(values, 0.95),
                "last": values[-1] if values else None,
            }
        return {"turns": len(turns), "stages": stages, "recent": turns[-recent:][::-1]}
