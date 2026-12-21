"""
LangSmith tracing: paste LANGSMITH_API_KEY into .env and every LLM call, OCR step,
field extraction, mapping and reconciliation run becomes a viewable trace
(https://smith.langchain.com -> project "ai-checker") with its exact inputs/outputs.

Why this module exists: pydantic-settings reads .env into `settings` but does NOT
export it to os.environ, and the LangChain/LangSmith libraries only look at
os.environ. configure_tracing() copies the values across once at startup.

Everything here degrades to a no-op: no key, tracing switched off, or langsmith not
installed -> the app behaves exactly as before.
"""
import logging
import os
from contextlib import contextmanager
from typing import Any, Callable

from ai_service.config import settings

log = logging.getLogger("app")

_enabled = False


def tracing_enabled() -> bool:
    return _enabled


def configure_tracing() -> bool:
    """Export the LangSmith settings to the environment. Returns True when tracing is on."""
    global _enabled
    key = (settings.langsmith_api_key or os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY") or "").strip()
    if not key or not settings.langsmith_tracing:
        for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
            os.environ[name] = "false"
        _enabled = False
        log.info("LangSmith tracing is OFF (set LANGSMITH_API_KEY in .env to turn it on)")
        return False

    # New names (langsmith >= 0.1.100) and the legacy LANGCHAIN_* names, so either
    # generation of the libraries picks the configuration up.
    env = {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": key,
        "LANGSMITH_PROJECT": settings.langsmith_project,
        "LANGSMITH_ENDPOINT": settings.langsmith_endpoint,
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_API_KEY": key,
        "LANGCHAIN_PROJECT": settings.langsmith_project,
        "LANGCHAIN_ENDPOINT": settings.langsmith_endpoint,
        # Send traces in a background thread so tracing never slows a request down.
        "LANGSMITH_TRACING_BACKGROUND": "true",
    }
    if settings.langsmith_hide_io:
        env["LANGSMITH_HIDE_INPUTS"] = "true"
        env["LANGSMITH_HIDE_OUTPUTS"] = "true"
    os.environ.update(env)
    try:
        import langsmith  # noqa: F401
    except ImportError:
        _enabled = False
        log.warning("LANGSMITH_API_KEY is set but the 'langsmith' package is not installed: pip install langsmith")
        return False
    _enabled = True
    log.info("LangSmith tracing is ON -> project '%s' (%s)", settings.langsmith_project, settings.langsmith_endpoint)
    return True


def traceable(*args: Any, **kwargs: Any) -> Callable:
    """langsmith.traceable when available, else a transparent no-op decorator.
    Usable bare (@traceable) or with arguments (@traceable(name="x", run_type="llm"))."""
    try:
        from langsmith import traceable as _t

        return _t(*args, **kwargs)
    except Exception:  # langsmith missing or incompatible: never break the app over tracing
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn


@contextmanager
def trace_context(**metadata: Any):
    """Attach metadata (submission_id, document_id, ...) to every trace created inside the block."""
    try:
        from langsmith import tracing_context

        ctx = tracing_context(metadata={k: v for k, v in metadata.items() if v is not None})
    except Exception:
        ctx = None
    if ctx is None:
        yield
        return
    with ctx:
        yield
