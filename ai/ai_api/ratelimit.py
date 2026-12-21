"""Small in-process sliding-window rate limiter (per caller). Protects the model from one noisy caller.

It is per process: with several workers the effective limit is multiplied, so also set a limit at the reverse proxy."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from ai_api.errors import ApiError


class RateLimiter:
    def __init__(self):
        self._hits: dict[tuple[str, str], deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, caller: str, bucket: str, limit: int, window: float = 60.0) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        with self._lock:
            q = self._hits[(caller, bucket)]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                retry = max(1, int(window - (now - q[0])) + 1)
                raise ApiError(429, "rate_limited", f"Too many requests (limit {limit} per minute). Try again in {retry}s.",
                               headers={"Retry-After": str(retry)})
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()
