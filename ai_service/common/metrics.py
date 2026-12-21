"""LLM / retrieval observability: in-process counters and timings, cheap and dependency-free.

    metrics.incr("guardrail.rejected")
    with metrics.timer("retrieval"): ...
    metrics.snapshot()  -> {"counters": {...}, "timings": {name: {count, avg_ms, max_ms}}}

Hosts expose `snapshot()` on a health/metrics route. Per-call details (scores, tokens, fallback reason) are
also written as one JSON log line by `log_event`, so a log shipper can build dashboards without this module."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from contextlib import contextmanager

log = logging.getLogger("app.metrics")
_lock = threading.Lock()
_counters: dict[str, int] = defaultdict(int)
_timings: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])   # count, total_ms, max_ms


def incr(name: str, n: int = 1) -> None:
    with _lock:
        _counters[name] += n


def observe(name: str, ms: float) -> None:
    with _lock:
        t = _timings[name]
        t[0] += 1
        t[1] += ms
        t[2] = max(t[2], ms)


@contextmanager
def timer(name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        observe(name, (time.perf_counter() - start) * 1000)


def approx_tokens(text: str) -> int:
    """~3.5 characters per token: good enough for budgeting and dashboards without a tokenizer dependency."""
    return int(len(text or "") / 3.5) + 1


def log_event(event: str, **fields) -> None:
    log.info(json.dumps({"event": event, **fields}, default=str))


def snapshot() -> dict:
    with _lock:
        return {
            "counters": dict(_counters),
            "timings": {k: {"count": v[0], "avgMs": round(v[1] / v[0], 1) if v[0] else 0, "maxMs": round(v[2], 1)}
                        for k, v in _timings.items()},
        }


def reset() -> None:
    with _lock:
        _counters.clear()
        _timings.clear()
