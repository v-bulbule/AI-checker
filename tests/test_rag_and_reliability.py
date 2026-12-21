import asyncio
import pytest

from ai_service.common import metrics, singleflight
from ai_service.config import settings
from ai_service.llm import resilience
from ai_service.rag import rerank as rr
from ai_service.rag.query_expansion import expand_query, expansion_terms
from ai_service.validation.confidence import calibrate


class C:
    def __init__(self, id, text): self.id, self.text = id, text


def test_query_expansion_adds_synonyms_and_keeps_original():
    q = "AE severity and SBP value"
    out = expand_query(q)
    assert out.startswith(q)
    assert "adverse event" in out and "systolic blood pressure" in out
    assert expansion_terms("nothing clinical here") == []


def test_section_aware_rerank_prefers_matching_section():
    excl = C("a", "5.2 Exclusion Criteria\nPatients with prior steroid use are excluded.")
    other = C("b", "9.1 Statistics\nThe exclusion of outliers is described in the statistical plan.")
    ranked = rr.rerank("exclusion criteria prior steroid", [(other, 0.03), (excl, 0.03)])
    assert ranked[0].chunk.id == "a" and ranked[0].section_match


def test_filter_drops_duplicates_and_returns_nothing_when_all_irrelevant():
    a = C("a", "Dose must not exceed 20 mg daily for adults.")
    dup = C("b", "Dose must not exceed 20 mg daily for adults.")
    kept = rr.filter_context(rr.rerank("dose 20 mg", [(a, 0.03), (dup, 0.02)]))
    assert [s.chunk.id for s in kept] == ["a"]
    junk = rr.rerank("zzz qqq", [(C("x", "unrelated text"), 0.01)])
    assert rr.filter_context(junk) == []        # "nothing relevant" is a real answer (evidence NONE), not "use the best of a bad lot"


def test_compress_keeps_relevant_sentences_only():
    text = "Intro text about logistics. " * 20 + "The maximum dose is 20 mg per day. " + "Closing remarks about storage. " * 20
    out = rr.compress(text, "maximum dose 20 mg", 200)
    assert "maximum dose is 20 mg" in out and len(out) <= 200
    assert rr.compress("short", "x", 200) == "short"


def test_calibration_ignores_overconfident_model():
    weak = calibrate(model_confidence=1.0, evidence_count=0, guardrail_notes=2)
    strong = calibrate(model_confidence=0.5, evidence_count=2, retrieval_coverage=0.9, cites_verified_rule=True)
    assert strong > weak and weak < 0.5 and 0.05 <= strong <= 0.95
    assert calibrate(model_confidence=0.99, evidence_count=2, verdict="UNABLE_TO_VERIFY") == 0.2


@pytest.mark.asyncio
async def test_singleflight_runs_once_for_concurrent_callers():
    calls = 0

    async def work():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return "ok"
    res = await asyncio.gather(*[singleflight.run("k", work) for _ in range(5)])
    assert res == ["ok"] * 5 and calls == 1
    await singleflight.run("k", work)      # finished entry is gone: a later request runs again
    assert calls == 2


@pytest.mark.asyncio
async def test_backpressure_rejects_when_queue_full(monkeypatch):
    monkeypatch.setattr(settings, "llm_max_concurrency", 1)
    monkeypatch.setattr(settings, "llm_queue_max_waiting", 0)
    resilience._semaphores.clear()
    gate = asyncio.Event()

    async def slow():
        await gate.wait()
    first = asyncio.ensure_future(resilience.call_resilient(slow))
    await asyncio.sleep(0.01)
    with pytest.raises(resilience.BackpressureError):
        await resilience.call_resilient(slow)
    gate.set()
    await first
    resilience._semaphores.clear()


def test_metrics_snapshot():
    metrics.reset()
    metrics.incr("x")
    metrics.observe("t", 10)
    snap = metrics.snapshot()
    assert snap["counters"]["x"] == 1 and snap["timings"]["t"]["count"] == 1
