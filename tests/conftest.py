"""The AI service has no storage, so there is nothing to point at a temp folder. Just make sure a stray `.env`
in the working directory cannot change test behaviour."""
import os

from ai_service.config import settings

settings.llm_retry_backoff_seconds = 0.0   # tests must not wait between retries
settings.llm_retry_attempts = 2

for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "EMBEDDING_PROVIDER", "EMBEDDING_MODEL"):
    os.environ.pop(key, None)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_global_llm_state():
    """The circuit breaker and retry budget are process-wide: a test that fails the model on purpose must not leave them open."""
    from ai_service.llm import resilience
    from ai_service.llm.meta import call_meta, retry_budget
    resilience._breaker.update({"fails": 0, "open_until": 0.0})
    call_meta.set(None)
    retry_budget.set(None)
    yield
