"""Merged build: v5 validation engine + the v4 speed/noise rules that were kept
(required-empty and out-of-range decided in code; nothing to compare = no model call; capped output)."""
import asyncio
import json
from pathlib import Path

import pytest
from nanoid import generate as nanoid

from ai_service.contracts import FormDef, QuestionValidation, Submission
from ai_service.checker import ai_checker as ac
from tests.support import FakeHost

FIX = Path(__file__).parent / "fixtures"
WEIGHT = "cec05627-f19e-4c89-822c-ea17202ad506"
DIARY = "16f095f7-33cb-409d-990c-24d5bde83436"


class LLM:
    model = "stub"
    def __init__(self): self.calls, self.max_tokens = 0, None
    async def chat_structured(self, messages, schema, name, max_tokens=None):
        self.calls, self.max_tokens = self.calls + 1, max_tokens
        return schema(status="NO_ISSUE", confidence=0.9, reason="ok", evidence=[])


def build(question_id, ai=None, value=None):
    raw = json.loads((FIX / "form.json").read_text(encoding="utf-8"))
    sraw = json.loads((FIX / "submission.json").read_text(encoding="utf-8"))
    sfx = nanoid(size=6)
    raw["id"] = "F" + sfx
    idmap = {}
    for sec in raw["sections"]:
        for q in sec["questions"]:
            idmap[q["id"]] = q["id"] + sfx
            q["id"] = idmap[q["id"]]
    for sec in raw["sections"]:
        for q in sec["questions"]:
            if q["id"] == idmap[question_id]:
                q["aiChecker"] = {"enabled": True, "prompt": "", "strictness": "medium", "confidenceThreshold": 0.7,
                                  "knowledgeBaseIds": [], **(ai or {})}
    sraw["id"] = "S" + sfx
    form = FormDef.model_validate(raw)
    sub = Submission.model_validate(sraw).model_copy(update={"form_id": form.id, "status": "submitted"})
    sub.answers = [a.model_copy(update={"question_id": idmap[a.question_id]}) for a in sub.answers]
    for a in sub.answers:
        if a.question_id == idmap[question_id] and value is not None:
            a.value = value
    return form, sub, idmap[question_id]


@pytest.fixture
def env(monkeypatch):
    llm = LLM()
    monkeypatch.setattr(ac, "get_llm_provider", lambda: llm)
    return llm, monkeypatch


def run(env, qid, form, sub):
    return asyncio.run(ac.run_ai_check(form, sub, qid, host=FakeHost()))


def test_number_outside_the_form_range_is_decided_in_code(env):
    form, sub, qid = build(WEIGHT, value="9999")
    for sec in form.sections:
        for q in sec.questions:
            if q.id == qid:
                q.validation = QuestionValidation(min=30, max=200)
    r = run(env, qid, form, sub)
    assert (r.verdict, r.model, r.query_eligible) == ("FAIL", "rule:numeric_range", True)
    assert env[0].calls == 0


def test_required_empty_field_is_a_code_finding(env):
    form, sub, qid = build(DIARY, value="")
    for s in form.sections:
        for q in s.questions:
            if q.id == qid:
                q.required = True
    r = run(env, qid, form, sub)
    assert (r.verdict, r.model, r.query_eligible) == ("FAIL", "rule:required_missing", True)
    assert env[0].calls == 0


def test_field_with_no_rule_or_protocol_gets_a_general_review_not_not_applicable(env):
    """A field nobody wrote a rule for is still reviewed on its own merits (form data only), and says so."""
    form, sub, qid = build(DIARY, value="Yes")
    r = run(env, qid, form, sub)
    assert r.verdict == "PASS" and r.review_mode == "general" and r.raised_by == "CDA"
    assert r.reason.startswith("General review only") and env[0].calls == 1


def test_field_with_a_rule_calls_the_model_with_a_capped_answer(env):
    form, sub, qid = build(DIARY, ai={"prompt": "Describe any discomfort factually."}, value="Yes")
    run(env, qid, form, sub)
    assert env[0].calls == 1
    assert env[0].max_tokens == ac.settings.ai_check_max_output_tokens


# ---- Admin toggle "Reuse previous results" ------------------------------------------------------------------------

def _two_runs(env, reuse):
    llm, mp = env
    mp.setattr(ac, "reuse_previous_results", lambda: reuse)
    form, sub, qid = build(DIARY, ai={"prompt": "Describe any discomfort factually."}, value="Yes")
    host = FakeHost()                       # one host = one result store, so the second run can find the first
    first = asyncio.run(ac.run_ai_check(form, sub, qid, host=host))
    second = asyncio.run(ac.run_ai_check(form, sub, qid, host=host))
    return llm, first, second


def test_toggle_on_reuses_the_previous_result_for_an_unchanged_field(env):
    llm, first, second = _two_runs(env, reuse=True)
    assert llm.calls == 1
    assert (first.reused_from_cache, second.reused_from_cache) == (False, True)


def test_toggle_off_evaluates_every_run_afresh(env):
    llm, first, second = _two_runs(env, reuse=False)
    assert llm.calls == 2
    assert (first.reused_from_cache, second.reused_from_cache) == (False, False)


@pytest.mark.parametrize("reuse,model_called", [(True, False), (False, True)])
def test_toggle_controls_whether_a_reviewer_rejection_is_reused(env, reuse, model_called):
    llm, mp = env
    mp.setattr(ac, "reuse_previous_results", lambda: reuse)
    form, sub, qid = build(DIARY, ai={"prompt": "Describe any discomfort factually."}, value="Yes")
    r = asyncio.run(ac.run_ai_check(form, sub, qid, host=FakeHost(rejected=True)))
    assert (llm.calls == 1) is model_called
    assert (r.model == "cache:rejected") is (not model_called)
