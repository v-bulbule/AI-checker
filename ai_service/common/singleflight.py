"""Single-flight: concurrent identical requests share ONE execution (one expensive LLM call, not N).

    result = await singleflight.run(key, lambda: do_expensive_thing())

While a call for `key` is running, later callers await the same task and get the same result (or exception).
The entry is removed when it finishes, so a later request re-runs (and can hit the normal result cache)."""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, TypeVar

from ai_service.common import metrics

T = TypeVar("T")
_inflight: dict[tuple, asyncio.Task] = {}


async def run(key: str, fn: Callable[[], Awaitable[T]]) -> T:
    loop_key = (id(asyncio.get_running_loop()), key)
    task = _inflight.get(loop_key)
    if task is None:
        task = asyncio.ensure_future(fn())
        _inflight[loop_key] = task
        task.add_done_callback(lambda _t: _inflight.pop(loop_key, None))
    else:
        metrics.incr("singleflight.joined")
    return await asyncio.shield(task)
