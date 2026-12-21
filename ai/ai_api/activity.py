"""Idle detection for the on-demand GPU instance.

Only REAL AI work counts as activity (a check, a hint, an SDV job, chat, a document upload/index): probes (`/health`, `/ready`), metrics,
reads of the document list and this endpoint itself never keep the instance awake. The idle watcher on the instance polls
`GET /v1/activity` and powers the instance off after IDLE_LIMIT_SECONDS (default 600 = 10 minutes) without work."""
from __future__ import annotations

import threading
import time

_WORK_PREFIXES = ("/v1/check", "/v1/suggest", "/v1/sdv", "/v1/chat", "/v1/forms/rules", "/v1/convert", "/v1/models/ping")


def is_work(method: str, path: str) -> bool:
    if path.startswith(_WORK_PREFIXES):
        return True
    if path.startswith("/v1/documents"):
        return method != "GET" or path.endswith("/search")       # list / read of document records is not AI work
    return False


class Activity:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self._last = time.monotonic()           # a freshly started instance counts as "just used": it gets the full idle window
        self.inflight = 0

    def begin(self) -> None:
        with self._lock:
            self.inflight += 1
            self._last = time.monotonic()

    def end(self) -> None:
        with self._lock:
            self.inflight = max(0, self.inflight - 1)
            self._last = time.monotonic()

    def snapshot(self, background_tasks: int = 0, queued: int = 0) -> dict:
        with self._lock:
            idle = 0 if self.inflight else int(time.monotonic() - self._last)
            busy = bool(self.inflight or background_tasks or queued)
            return {"idleSeconds": 0 if busy else idle, "busy": busy, "inFlight": self.inflight, "backgroundTasks": background_tasks,
                    "queued": queued, "uptimeSeconds": int(time.time() - self.started_at)}


activity = Activity()
