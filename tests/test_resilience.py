import asyncio

import pytest

from ai_service.llm import resilience as rs


class APIConnectionError(Exception):
    pass


def test_transient_failure_is_retried_then_succeeds(monkeypatch):
    monkeypatch.setattr(rs.settings, "llm_retry_backoff_seconds", 0.0)
    monkeypatch.setattr(rs.settings, "llm_retry_attempts", 4)
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise APIConnectionError("Connection error.")
        return "ok"

    assert asyncio.run(rs.call_resilient(flaky)) == "ok" and calls["n"] == 3


def test_persistent_connection_failure_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(rs.settings, "llm_retry_backoff_seconds", 0.0)
    monkeypatch.setattr(rs.settings, "llm_retry_attempts", 3)

    async def down():
        raise APIConnectionError("Connection error.")

    with pytest.raises(rs.TransientLLMError, match="connection problem"):
        asyncio.run(rs.call_resilient(down))


def test_real_errors_are_not_retried():
    calls = {"n": 0}

    async def bad():
        calls["n"] += 1
        raise ValueError("bad json")

    with pytest.raises(ValueError):
        asyncio.run(rs.call_resilient(bad))
    assert calls["n"] == 1


def test_concurrency_is_limited(monkeypatch):
    monkeypatch.setattr(rs.settings, "llm_max_concurrency", 2)
    live = {"now": 0, "max": 0}

    async def work():
        live["now"] += 1; live["max"] = max(live["max"], live["now"])
        await asyncio.sleep(0.01)
        live["now"] -= 1

    async def main():
        await asyncio.gather(*[rs.call_resilient(work) for _ in range(8)])

    asyncio.run(main())
    assert live["max"] == 2
