"""Make model calls dependable: limit how many run at once, and retry the failures that are only the server being
busy or a dropped connection ("APIConnectionError: Connection error", resets, 502/503, rate limits).

Why this exists: a local model server (llama.cpp / vLLM / Ollama) serves a few requests at a time. When the UI checks many
fields at once, the extra requests are refused or dropped, and one field gets "could not run" while its neighbour works.
Now at most `llm_max_concurrency` calls are in flight and a transient failure is retried with growing pauses before any
"unable to verify" is reported. Slow answers (read timeouts) are not retried: repeating a 2-minute wait only makes it worse. Real errors (bad request, context overflow, invalid JSON) are NOT retried here."""
from __future__ import annotations

import asyncio
import logging
import random
from typing import Awaitable, Callable, TypeVar

from ai_service.common import metrics
from ai_service.config import settings
from ai_service.llm.meta import take_retry

log = logging.getLogger(__name__)
T = TypeVar("T")

_TRANSIENT_NAMES = {
    "APIConnectionError", "ConnectError", "ConnectTimeout", "ReadError",
    "WriteError", "RemoteProtocolError", "ConnectionError", "ConnectionResetError",
    "ServerDisconnectedError", "RateLimitError", "InternalServerError", "ServiceUnavailableError",
    "TransientLLMError",
}
_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class TransientLLMError(RuntimeError):
    """The model server could not be reached / was busy. Safe to try again."""


class BackpressureError(TransientLLMError):
    """Too many calls are waiting for the model; rejected quickly instead of piling up."""


def is_transient(exc: BaseException) -> bool:
    seen = 0
    while exc is not None and seen < 6:
        if type(exc).__name__ in _TRANSIENT_NAMES:
            return True
        status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        if status in _TRANSIENT_STATUS:
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


_semaphores: dict[int, asyncio.Semaphore] = {}


def _semaphore() -> asyncio.Semaphore:
    loop_id = id(asyncio.get_running_loop())   # one semaphore per event loop (a Semaphore must not cross loops)
    if loop_id not in _semaphores:
        _semaphores.clear()
        _semaphores[loop_id] = asyncio.Semaphore(max(1, settings.llm_max_concurrency))
    return _semaphores[loop_id]


_waiting = 0

# ---- circuit breaker: after N consecutive transient failures stop hammering a down server for a cooldown ----
_breaker = {"fails": 0, "open_until": 0.0}


def _breaker_check() -> None:
    import time as _t
    if _breaker["open_until"] > _t.monotonic():
        metrics.incr("llm.breaker_rejected")
        raise BackpressureError("The AI model server is failing; calls are paused briefly. Try again in a moment.")


def _breaker_record(ok: bool) -> None:
    import time as _t
    if ok:
        _breaker["fails"] = 0
        return
    _breaker["fails"] += 1
    if _breaker["fails"] >= max(1, settings.llm_breaker_threshold):
        _breaker["open_until"] = _t.monotonic() + settings.llm_breaker_cooldown_seconds
        _breaker["fails"] = 0
        metrics.incr("llm.breaker_opened")


async def _acquire_slot() -> asyncio.Semaphore:
    """Wait for a model slot, but refuse when the queue is already long or the wait is too long."""
    global _waiting
    sem = _semaphore()
    if sem.locked():
        if _waiting >= settings.llm_queue_max_waiting:
            metrics.incr("llm.backpressure_rejected")
            raise BackpressureError(f"The AI queue is full ({_waiting} waiting). Try again in a moment.")
        _waiting += 1
        try:
            await asyncio.wait_for(sem.acquire(), timeout=settings.llm_queue_timeout_seconds)
        except asyncio.TimeoutError:
            metrics.incr("llm.queue_timeout")
            raise BackpressureError("Waited too long for a free AI model slot. Try again in a moment.") from None
        finally:
            _waiting -= 1
    else:
        await sem.acquire()
    return sem


async def call_resilient(fn: Callable[[], Awaitable[T]], *, what: str = "model call") -> T:
    """Run `fn()` under the concurrency limit; retry transient failures with exponential backoff + jitter."""
    attempts = max(1, settings.llm_retry_attempts)
    for attempt in range(1, attempts + 1):
        try:
            _breaker_check()
            sem = await _acquire_slot()
            try:
                with metrics.timer("llm.call"):
                    result = await fn()
                    _breaker_record(True)
                    return result
            finally:
                sem.release()
        except Exception as e:  # noqa: BLE001
            if isinstance(e, BackpressureError):
                raise
            if is_transient(e):
                _breaker_record(False)
            metrics.incr("llm.error." + type(e).__name__)
            if is_transient(e) and attempt < attempts and not take_retry():   # the field's retry budget is spent
                raise TransientLLMError(
                    f"The AI model server could not be reached ({type(e).__name__}); retry budget for this check is used up. "
                    "This is a connection problem, not a finding: run the check again once the server is up.") from e
            if isinstance(e, TransientLLMError) and attempt >= attempts:
                raise
            if attempt >= attempts or not is_transient(e):
                if attempt > 1 and is_transient(e):
                    raise TransientLLMError(
                        f"The AI model server could not be reached after {attempt} tries ({type(e).__name__}). "
                        "This is a connection problem, not a finding: run the check again once the server is up."
                    ) from e
                raise
            pause = settings.llm_retry_backoff_seconds * (2 ** (attempt - 1)) * (0.75 + random.random() / 2)
            metrics.incr("llm.retry")
            log.warning("%s failed (%s), retry %d/%d in %.1fs", what, type(e).__name__, attempt, attempts - 1, pause)
            await asyncio.sleep(pause)
    raise AssertionError("unreachable")
