"""Per-request side channel for the audit trail and the retry budget.

A caller sets `call_meta` to a dict before calling the model; the provider fills it in place (so it works across the
task copies asyncio makes). `retry_budget` caps ALL retries of one field check, whatever layer performs them."""
from __future__ import annotations

from contextvars import ContextVar
from typing import Optional

call_meta: ContextVar[Optional[dict]] = ContextVar("llm_call_meta", default=None)
retry_budget: ContextVar[Optional[dict]] = ContextVar("llm_retry_budget", default=None)


class LLMOutputTruncated(RuntimeError):
    """The model hit the output-token cap: its answer is cut off and must not be used."""


class LLMContextOverflow(RuntimeError):
    """The prompt filled the model's context window: Ollama would have silently dropped the start (the rules)."""


def take_retry() -> bool:
    """Consume one retry from the current request's budget. False when none is left (no budget set = unlimited)."""
    b = retry_budget.get()
    if b is None:
        return True
    if b["left"] <= 0:
        return False
    b["left"] -= 1
    return True
