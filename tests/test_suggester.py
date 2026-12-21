"""AI suggester: protocol-grounded entry hints under each field. A hint is dropped unless it is verifiable; never invented."""
import asyncio
from types import SimpleNamespace

import pytest

from ai_service.contracts import Evidence, FormDef, FormSection
from ai_service.suggester import suggester as sg
from tests.test_p0_critical import FORM, Q

PASSAGE = "Visit 2 must take place within 7 days of the Day 1 visit. Unless the participant is hospitalised."


class Host:
    def __init__(self, status="FOUND", docs=None, shown=PASSAGE):
        self.status, self.shown = status, shown
        self.docs = docs or [{"id": "D", "sha256": "s1"}]

    async def retrieve_ex(self, query, ids, top_k, *, focus=None):
        ev = [] if self.status == "NONE" else [Evidence(document="Protocol.pdf", page=12, protocol_version="2.0", snippet=self.shown[:280], shown=self.shown)]
        return SimpleNamespace(context="[Source 1]\n" + self.shown if ev else "", evidence=ev, status=self.status, notes=[])

    def describe_documents(self, ids):
        return self.docs


class LLM:
    model = "stub"

    def __init__(self, **kw):
        self.kw, self.calls = kw, 0

    async def chat_structured(self, messages, schema, name, max_tokens=None):
        self.calls += 1
        if self.kw.get("boom"):
            raise RuntimeError("down")
        return schema(**{k: v for k, v in self.kw.items() if k != "boom"})


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    sg._CACHE.clear()
    return monkeypatch


def _run(form, q, host, llm, monkeypatch, **kw):
    monkeypatch.setattr(sg, "get_llm_provider", lambda: llm)
    return asyncio.run(sg.suggest_for_field(form, q, host, **kw))


def _form():
    f = FORM(Q("v2", "Visit 2 date", "date"))
    f.protocol_document_ids = ["D"]
    return f, f.sections[0].questions[0]


GOOD = dict(hint="Enter a date within 7 days of the Day 1 visit.", source=1, quote="Visit 2 must take place within 7 days of the Day 1 visit.")


def test_a_verified_hint_is_suggested_with_a_citation(_fresh):
    f, q = _form()
    s = _run(f, q, Host(), LLM(**GOOD), _fresh)
    assert s.status == "SUGGESTED" and s.text == GOOD["hint"] and s.citation == "Protocol v2.0, p.12 (Protocol.pdf)" and s.page == 12


def test_no_protocol_selected_means_no_hint_and_no_model_call(_fresh):
    f = FORM(Q("v2", "Visit 2 date", "date"))
    llm = LLM(**GOOD)
    s = _run(f, f.sections[0].questions[0], Host(), llm, _fresh)
    assert s.status == "NONE" and llm.calls == 0


def test_nothing_relevant_or_conflicting_means_no_hint(_fresh):
    f, q = _form()
    llm = LLM(**GOOD)
    assert _run(f, q, Host("NONE"), llm, _fresh).status == "NONE"
    assert _run(f, q, Host("CONFLICTING"), llm, _fresh).status == "CONFLICTING" and llm.calls == 0


def test_an_invented_figure_or_unverifiable_quote_is_dropped(_fresh):
    f, q = _form()
    invented = _run(f, q, Host(), LLM(hint="Enter a date within 14 days of the Day 1 visit.", source=1, quote=GOOD["quote"]), _fresh)
    assert invented.status == "NONE" and "14" in invented.note
    sg._CACHE.clear()
    fake_quote = _run(f, q, Host(), LLM(hint=GOOD["hint"], source=1, quote="Visit 2 must be within 3 days of Day 1."), _fresh)
    assert fake_quote.status == "NONE" and "quote" in fake_quote.note


def test_a_null_hint_and_a_model_failure_never_block_publishing(_fresh):
    f, q = _form()
    assert _run(f, q, Host(), LLM(hint=None), _fresh).status == "NONE"
    sg._CACHE.clear()
    assert _run(f, q, Host(), LLM(boom=True), _fresh).status == "UNAVAILABLE"


def test_dynamic_hint_may_use_an_entered_value_but_not_invent_one(_fresh):
    from ai_service.contracts import Submission
    f = FORM(Q("d1", "Day 1 date", "date"), Q("v2", "Visit 2 date", "date"))
    f.protocol_document_ids = ["D"]
    sub = Submission.model_validate({"id": "s", "formId": "F1", "formVersionTitle": "t", "customerId": "c", "createdAt": "x",
                                     "answers": [{"questionId": "d1", "value": "2026-03-01"}]})
    q = f.sections[0].questions[1]
    ok = _run(f, q, Host(), LLM(hint="Enter a date within 7 days after the Day 1 date entered (2026-03-01).", source=1, quote=GOOD["quote"]), _fresh, submission=sub)
    assert ok.status == "SUGGESTED"
    sg._CACHE.clear()
    bad = _run(f, q, Host(), LLM(hint="Enter a date by 2026-03-08.", source=1, quote=GOOD["quote"]), _fresh, submission=sub)
    assert bad.status == "NONE"        # 2026-03-08 is in neither the protocol text nor the entered answers


def test_form_run_isolates_failures_and_covers_every_field(_fresh):
    f = FORM(Q("v2", "Visit 2 date", "date"), Q("note", "Notes"))
    f.protocol_document_ids = ["D"]
    _fresh.setattr(sg, "get_llm_provider", lambda: LLM(**GOOD))
    out = asyncio.run(sg.suggest_for_form(f, Host()))
    assert {s.question_id for s in out} == {"v2", "note"}
