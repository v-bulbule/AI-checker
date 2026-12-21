"""P0 backlog regression tests (one section per backlog item).

  P0-1  form rules and protocol rules are separate        P0-6  protocol exceptions
  P0-2  deterministic validation                          P0-7  no contradictory AI results
  P0-3  age / dates                                       P0-8  no unsupported queries
  P0-4  cross-field validation                            P0-9  stale rejections / stale verdicts
  P0-5  conditional logic
Everything runs without a real model or protocol: a stub LLM, in-memory repos, synthetic forms."""
import asyncio
from datetime import date
from types import SimpleNamespace

import pytest

from ai_service.contracts import (
    AICheckerConfig, AICheckResult, Answer, FormDef, FormSection, Question, QuestionConditional,
    QuestionOption, QuestionValidation, Submission,
)
from ai_service.checker import ai_checker as ac
from ai_service.checker import revalidation
from tests.support import FakeHost
from ai_service.validation import consistency
from ai_service.validation.clinical import age_on, check_clinical, classify_eligibility
from ai_service.validation.context import FormContext
from ai_service.validation.evidence import rules_block
from ai_service.validation.fingerprint import make_fingerprint, stale_reasons
from ai_service.validation.form_rules import FormView, check_field, validate_conditional_config, validate_form_level
from ai_service.validation.layers import run_rules
from ai_service.validation.models import EffectiveRule, Finding, ProtocolRule, RuleException, RuleSource
from ai_service.validation.rulebook import RulePack, RoleSpec



# --------------------------------------------------------------------------- builders
def Q(qid, title, type="short_text", *, required=False, options=None, validation=None, conditional=None, ai=False,
      aliases=(), kb=()):
    return Question(
        id=qid, type=type, title=title, required=required, aliases=list(aliases), conditional=conditional,
        options=[QuestionOption(id=f"{qid}-{i}", label=l) for i, l in enumerate(options)] if options else None,
        validation=QuestionValidation(**validation) if validation else None,
        ai_checker=AICheckerConfig(enabled=ai, prompt="Check it." if ai else "", knowledge_base_ids=list(kb)))


def FORM(*qs, title="Screening visit"):
    return FormDef(id="F1", title=title, status="published", created_by="u1", created_at="2026-01-01", updated_at="2026-01-01",
                   sections=[FormSection(id="s1", title="Section 1", questions=list(qs))])


def SUB(**answers):
    return Submission(id="S1", form_id="F1", form_version_title="t", customer_id="c1", created_at="2026-01-01",
                      submitted_at="2026-11-05T00:00:00Z", answers=[Answer(question_id=k, value=v) for k, v in answers.items()])


def findings(form, sub, qid=None):
    res = validate_form_level(form, sub)
    return res.by_field.get(qid, []) if qid else res


class MemRepo:
    def __init__(self, obj=None):
        self.obj, self.rows = obj, []
    def find_by_id(self, i):
        return next((r for r in self.rows if getattr(r, "id", None) == i), self.obj)
    def create(self, x): self.rows.append(x)
    def find_where(self, fn): return [r for r in self.rows if fn(r)]
    def find_all(self): return list(self.rows)


class StubLLM:
    model = "stub"
    def __init__(self, **kw): self.kw, self.calls = kw, 0
    async def chat_structured(self, messages, schema, name, max_tokens=None):
        self.calls += 1
        return schema(**{"status": "NO_ISSUE", "confidence": 0.9, "reason": "ok", "evidence": [], **self.kw})


@pytest.fixture
def env(monkeypatch):
    # `state.host` is the in-memory CheckerHost: it keeps recorded verdicts (result cache), canned protocol text, and
    # the "a reviewer rejected this" flag, which tests flip through `state.rejected`.
    class State:
        def __init__(self):
            self.llm, self.host = StubLLM(), FakeHost()
        rejected = property(lambda self: self.host.rejected, lambda self, v: setattr(self.host, "rejected", v))

    state = State()
    monkeypatch.setattr(ac, "get_llm_provider", lambda: state.llm)

    def run(form, sub, qid, llm=None):
        if llm is not None:
            state.llm = llm
        return asyncio.run(ac.run_ai_check(form, sub, qid, host=state.host))
    state.run = run
    return state


# =========================================================================== P0-1 form rules vs protocol rules
def test_dropdown_option_is_decided_by_the_form_not_the_protocol_or_model(env):
    form = FORM(Q("sev", "Severity", "dropdown", options=["Mild", "Moderate", "Severe"], ai=True, kb=["PROTO"]))
    r = env.run(form, SUB(sev="Catastrophic"), "sev")
    assert r.verdict == "FAIL" and r.rule_id == "FORM-OPTION" and r.model == "rule:form_definition"
    assert env.llm.calls == 0                                    # no model, no protocol retrieval involved
    assert r.protocol_reference == {"type": "form_definition", "ruleId": "FORM-OPTION"}


@pytest.mark.parametrize("claim", [
    "The protocol says this field should be mandatory.",
    "The dropdown options are missing a value for 'Other'.",
    "This field should be a date picker, not free text.",
    "Please make the screen failure reason required.",
])
def test_model_observations_about_form_configuration_are_discarded(env, claim):
    form = FORM(Q("n", "Notes", ai=True))
    r = env.run(form, SUB(n="stable"), "n", StubLLM(status="POTENTIAL_ISSUE", reason=claim, suggested_query=f"Please act: {claim}"))
    # a discarded observation is amber (UNABLE_TO_VERIFY), never green, and raises no query
    assert r.verdict == "UNABLE_TO_VERIFY" and r.status != "NO_ISSUE" and r.suggested_query is None and r.query_eligible is False
    assert any("out of scope" in n for n in r.guardrail_notes)


def test_real_protocol_concern_is_not_mistaken_for_form_configuration():
    assert consistency.out_of_scope_reason("30 mg exceeds the 20 mg/day protocol maximum.", "Please confirm 30 mg.") is None


# =========================================================================== P0-2 deterministic validation
@pytest.mark.parametrize("qtype,value,rule", [
    ("number", "abc", "FORM-TYPE-NUMBER"),
    ("date", "2026-02-30", "FORM-TYPE-DATE"),
    ("date", "yesterday", "FORM-TYPE-DATE"),
    ("time", "25:99", "FORM-TYPE-TIME"),
    ("email", "not-an-email", "FORM-TYPE-EMAIL"),
    ("yes_no", "maybe", "FORM-TYPE-YESNO"),
])
def test_data_types_are_checked_in_code(qtype, value, rule):
    f = findings(FORM(Q("x", "Field", qtype)), SUB(x=value), "x")
    assert [(x.rule_id, x.status) for x in f] == [(rule, "FAIL")]
    assert f[0].query_eligible and f[0].validation_layer == "LAYER_1_DETERMINISTIC"


@pytest.mark.parametrize("qtype,value", [("number", "50"), ("number", "50 kg"), ("number", "-3.5"), ("date", "2026-03-14"),
                                         ("date", "2026-03-14 10:15"), ("date", "14 Mar 2026"), ("time", "14:30"),
                                         ("time", "2:30 PM"), ("email", "a@b.org"), ("yes_no", "Yes")])
def test_valid_values_produce_no_finding(qtype, value):
    assert findings(FORM(Q("x", "Field", qtype)), SUB(x=value), "x") == []


def test_ambiguous_slash_date_is_a_review_not_a_guess():
    (f,) = findings(FORM(Q("d", "Visit date", "date")), SUB(d="03/04/2026"), "d")
    assert f.status == "NEEDS_REVIEW" and "2026-03-04" in f.reason and "2026-04-03" in f.reason
    assert findings(FORM(Q("d", "Visit date", "date")), SUB(d="13/04/2026"), "d") == []   # only one reading is a real date


def test_number_range_and_bounded_values():
    form = FORM(Q("w", "Weight", "number", validation={"min": 30, "max": 200, "unit": "kg"}))
    (f,) = findings(form, SUB(w="9999"), "w")
    assert f.rule_id == "FORM-RANGE" and "30 to 200" in f.reason
    assert findings(form, SUB(w="75"), "w") == []
    (g,) = findings(form, SUB(w="<5"), "w")
    assert g.rule_id == "FORM-TYPE-NUMBER" and g.status == "NEEDS_REVIEW"          # a bounded value is not silently a number


def test_dropdown_multiselect_and_option_codes():
    form = FORM(Q("a", "Score", "dropdown", options=["0 - Normal", "1 - Mild", "2 - Marked"]),
                Q("c", "Symptoms", "checkboxes", options=["Cough", "Fever", "Rash"]))
    assert findings(form, SUB(a="1 - Mild", c=["Cough", "Fever"])).by_field == {}
    assert findings(form, SUB(a="1", c=[])).by_field == {}                      # stored code of "1 - Mild"
    assert [f.rule_id for f in findings(form, SUB(a="1 - Mild", c=["Cough", "Nausea"]), "c")] == ["FORM-OPTION"]
    assert [f.rule_id for f in findings(form, SUB(a="3 - Severe"), "a")] == ["FORM-OPTION"]


def test_text_length_and_pattern():
    form = FORM(Q("t", "Subject ID", validation={"min_length": 5, "max_length": 8, "pattern": r"[A-Z]{2}-\d{3}"}))
    assert {f.rule_id for f in findings(form, SUB(t="x"), "t")} == {"FORM-LENGTH", "FORM-PATTERN"}
    assert findings(form, SUB(t="AB-123"), "t") == []


def test_required_empty_field_fails_in_code_and_is_blank_safe():
    form = FORM(Q("r", "Visit date", "date", required=True))
    for blank in (None, "", "   ", []):
        (f,) = findings(form, SUB(r=blank), "r")
        assert f.rule_id == "FORM-REQUIRED" and f.status == "FAIL"
    assert findings(FORM(Q("o", "Optional note")), SUB(o=""), "o") == []


def test_unreadable_pattern_never_becomes_a_finding():
    assert findings(FORM(Q("t", "Code", validation={"pattern": "([unclosed"})), SUB(t="anything"), "t") == []


# =========================================================================== P0-3 age and dates
def test_age_uses_completed_years_on_the_reference_date():
    assert age_on(date(1990, 6, 15), date(2020, 6, 14)) == 29       # day before the birthday
    assert age_on(date(1990, 6, 15), date(2020, 6, 15)) == 30       # on the birthday
    assert age_on(date(2000, 2, 29), date(2021, 2, 28)) == 20       # leap-day birthday: reached on 1 March
    assert age_on(date(2000, 2, 29), date(2021, 3, 1)) == 21
    assert age_on(date(2000, 2, 29), date(2024, 2, 29)) == 24
    assert age_on(date(2020, 1, 1), date(2019, 12, 31)) is None     # reference before birth


def age_form(**kw):
    return FORM(Q("dob", "Date of birth", "date"), Q("scr", "Screening date", "date"), Q("age", "Age", "number"),
                Q("con", "Informed consent date", "date"), **kw)


def test_age_is_measured_at_the_screening_date_never_today():
    form = age_form()
    ok = check_clinical(form, SUB(dob="1990-06-15", scr="2020-06-14", age="29", con="2020-06-10"))
    assert [f.status for f in ok.by_field["age"]] == ["PASS"]
    # 36 would be correct if "today" (2026) were used: it must be reported as wrong for the screening date
    bad = check_clinical(form, SUB(dob="1990-06-15", scr="2020-06-14", age="36", con="2020-06-10"))
    (f,) = [x for x in bad.by_field["age"] if x.status != "PASS"]
    assert f.status == "FAIL" and f.severity == "MAJOR" and "29 completed year" in f.reason and "2020-06-14" in f.reason
    assert "29 completed year" in f.suggested_query


def test_age_without_screening_date_is_unable_to_verify_not_checked_against_today():
    res = check_clinical(age_form(), SUB(dob="1990-06-15", age="36"))
    (f,) = res.by_field["age"]
    assert f.status == "UNABLE_TO_VERIFY" and f.suggested_query is None and "current date is deliberately not used" in f.reason


def test_age_vs_dob_edge_cases():
    form = age_form()
    for dob, scr, age, expect in [("2000-03-01", "2018-02-28", "17", "PASS"), ("2000-03-01", "2018-03-01", "18", "PASS"),
                                  ("2000-03-01", "2018-03-01", "17", "FAIL"), ("2000-03-01", "2018-02-28", "18", "FAIL")]:
        st = [x.status for x in check_clinical(form, SUB(dob=dob, scr=scr, age=age)).by_field["age"]]
        assert st == [expect], (dob, scr, age)


def test_decimal_age_compares_on_whole_years_and_text_age_is_left_to_the_type_check():
    form = age_form()
    assert [x.status for x in check_clinical(form, SUB(dob="1990-06-15", scr="2020-06-14", age="29.5")).by_field["age"]] == ["PASS"]
    assert "age" not in check_clinical(form, SUB(dob="1990-06-15", scr="2020-06-14", age="thirty")).by_field


def test_ai_checker_receives_age_as_a_computed_fact():
    from ai_service.validation.clinical import computed_facts
    (fact,) = computed_facts(age_form(), SUB(dob="1990-06-15", scr="2020-06-14"))
    assert "29 completed year" in fact and "never against today" in fact


# =========================================================================== P0-4 cross-field validation
def test_consent_after_screening_is_a_major_failure_raised_once():
    form = age_form()
    res = check_clinical(form, SUB(dob="1990-06-15", scr="2020-06-14", age="29", con="2020-06-20"))
    (f,) = [x for x in res.by_field["con"] if x.status == "FAIL"]
    assert f.rule_id == "CLIN-CONSENT-SCREENING" and f.severity == "MAJOR"
    assert "scr" in res.covered                                       # the other side is not queried a second time


def test_same_day_consent_and_screening_is_allowed():
    res = check_clinical(age_form(), SUB(dob="1990-06-15", scr="2020-06-14", age="29", con="2020-06-14"))
    assert not [x for fs in res.by_field.values() for x in fs if x.status in ("FAIL", "NEEDS_REVIEW")]


def test_dob_after_other_dates_and_enrolment_before_screening():
    form = FORM(Q("dob", "Date of birth", "date"), Q("scr", "Screening date", "date"), Q("enr", "Randomization date", "date"),
                Q("dx", "Date of diagnosis", "date"))
    res = check_clinical(form, SUB(dob="2021-01-01", scr="2020-06-14", enr="2020-06-01", dx="2020-07-01"))
    ids = {f.rule_id for fs in res.by_field.values() for f in fs if f.status in ("FAIL", "NEEDS_REVIEW")}
    assert {"CLIN-DOB-SCREENING", "CLIN-SCREENING-ENROLMENT", "CLIN-DIAGNOSIS-SCREENING"} <= ids
    dx = [f for f in res.by_field["dx"] if f.rule_id == "CLIN-DIAGNOSIS-SCREENING"][0]
    assert dx.status == "NEEDS_REVIEW"                                 # unusual, not impossible


def test_ambiguous_or_missing_dates_never_create_a_finding():
    res = check_clinical(age_form(), SUB(dob="03/04/1990", scr="2020-06-14", age="30", con=""))
    assert [x.status for x in res.by_field.get("age", [])] in ([], ["UNABLE_TO_VERIFY"])
    assert "con" not in res.by_field


def test_roles_resolve_only_by_exact_label():
    from ai_service.validation.clinical import resolve_roles
    form = FORM(Q("a", "Date of birth", "date"), Q("b", "Birth date of mother", "date"), Q("c", "Age", "number"),
                Q("d", "Age", "number"))
    roles, amb = resolve_roles(form)
    assert roles["dob"] == "a" and "age" not in roles and set(amb["age"]) == {"c", "d"}   # ambiguous = unmapped


# =========================================================================== P0-5 conditional logic
def elig_form(reason_required=True):
    return FORM(Q("el", "Eligibility status", "dropdown", options=["Eligible", "Not Eligible"], required=True),
                Q("sfr", "Screen failure reason", "long_text", required=reason_required))


def test_eligible_participant_needs_no_screen_failure_reason():
    form = elig_form()
    assert findings(form, SUB(el="Eligible", sfr=""), "sfr") == []
    assert FormView(form).effective_required(form.sections[0].questions[1], {"el": "Eligible"})[0] is False


def test_not_eligible_participant_still_needs_the_reason_when_the_form_says_so():
    (f,) = findings(elig_form(), SUB(el="Not Eligible", sfr=""), "sfr")
    assert f.rule_id == "FORM-REQUIRED" and f.status == "FAIL"


def test_unanswered_eligibility_does_not_make_the_reason_a_failure():
    assert findings(elig_form(), SUB(el="", sfr=""), "sfr") == []


def test_reason_given_for_an_eligible_participant_is_a_review_item():
    res = check_clinical(elig_form(), SUB(el="Eligible", sfr="Low haemoglobin"))
    (f,) = res.by_field["sfr"]
    assert f.status == "NEEDS_REVIEW" and f.rule_id == "CLIN-ELIGIBLE-WITH-FAILURE-REASON"


def test_ai_check_of_the_reason_field_for_an_eligible_participant_is_not_a_failure(env):
    form = elig_form()
    form.sections[0].questions[1].ai_checker = AICheckerConfig(enabled=True)
    r = env.run(form, SUB(el="Eligible", sfr=""), "sfr")
    assert r.verdict != "FAIL" and r.rule_id != "FORM-REQUIRED" and r.query_eligible is False


def test_explicit_conditional_logic_on_any_field():
    cond = QuestionConditional(required_when=[{"field": "ae", "op": "eq", "value": "Yes"}])
    form = FORM(Q("ae", "Adverse event?", "yes_no"), Q("desc", "AE description", "long_text", conditional=cond))
    assert findings(form, SUB(ae="No", desc=""), "desc") == []
    assert findings(form, SUB(ae="", desc=""), "desc") == []                      # cannot tell -> never mandatory
    (f,) = findings(form, SUB(ae="Yes", desc=""), "desc")
    assert f.rule_id == "FORM-REQUIRED" and 'because "Adverse event?" is "Yes"' in f.reason
    nr = QuestionConditional(not_required_when=[{"field": "ae", "op": "eq", "value": "No"}])
    form2 = FORM(Q("ae", "Adverse event?", "yes_no"), Q("desc", "AE description", required=True, conditional=nr))
    assert findings(form2, SUB(ae="No", desc=""), "desc") == []
    assert [f.rule_id for f in findings(form2, SUB(ae="Yes", desc=""), "desc")] == ["FORM-REQUIRED"]


def test_dangling_conditional_logic_is_refused():
    bad = QuestionConditional(required_when=[{"field": "ghost", "op": "eq", "value": "x"}, {"field": "q", "op": "weird"}])
    errs = validate_conditional_config(list(FORM(Q("q", "Q", conditional=bad)).sections[0].questions))
    assert any("unknown field" in e for e in errs) and any("depend on itself" in e for e in errs) and any("unknown operator" in e for e in errs)


@pytest.mark.parametrize("text,expected", [("Eligible", True), ("Yes", True), ("Not Eligible", False), ("Screen failure", False),
                                           ("Pending", None), ("", None)])
def test_eligibility_values(text, expected):
    assert classify_eligibility(text) is expected


# =========================================================================== P0-6 protocol exceptions
def pack_and_ctx(rule_kwargs, answers):
    form = FORM(Q("dose", "Prednisone dose", "number", validation={"unit": "mg"}), Q("flare", "Flare rescue therapy", "yes_no"),
                title="Concomitant medication")
    pack = RulePack(pack_id="p", protocol_id="P", protocol_version="1", roles={
        "dose": RoleSpec(labels=["Prednisone dose"]), "flare": RoleSpec(labels=["Flare rescue therapy"])})
    rule = ProtocolRule(rule_id="R1", title="Max prednisone", layer="LAYER_1_DETERMINISTIC", kind="numeric_limit",
                        roles={"dose": ""}, params={"max": 20, "requirement": "Prednisone must not exceed 20 mg/day."},
                        source=RuleSource(protocol_id="P", protocol_version="1", section="5.2", page=7,
                                          source_text="Prednisone must not exceed 20 mg/day."), **rule_kwargs)
    ctx = FormContext.build(form, SUB(**answers), pack)
    return ctx, EffectiveRule(rule=rule, verified=True, document_name="P.pdf")


def test_violation_without_exceptions_still_fails():
    ctx, eff = pack_and_ctx({}, {"dose": "30", "flare": "No"})
    (res,) = run_rules(ctx, [eff])
    assert res.status == "FAIL" and res.finding.query_eligible


def test_machine_checkable_permitted_exception_turns_the_violation_into_a_pass():
    exc = RuleException(text="Up to 40 mg/day is permitted for flare rescue.", kind="permitted_exception",
                        when=[{"role": "flare", "op": "truthy"}])
    ctx, eff = pack_and_ctx({"exceptions": [exc]}, {"dose": "30", "flare": "Yes"})
    (res,) = run_rules(ctx, [eff])
    assert res.status == "PASS" and "permitted exception applies" in res.finding.reason and res.finding.suggested_query is None


def test_exception_that_does_not_hold_leaves_the_failure():
    exc = RuleException(text="Flare rescue.", when=[{"role": "flare", "op": "truthy"}])
    ctx, eff = pack_and_ctx({"exceptions": [exc]}, {"dose": "30", "flare": "No"})
    assert run_rules(ctx, [eff])[0].status == "FAIL"


def test_exception_stated_only_in_words_goes_to_a_human_without_a_query():
    exc = RuleException(text="Unless the investigator documents a medical need.", kind="permitted_exception")
    ctx, eff = pack_and_ctx({"exceptions": [exc]}, {"dose": "30", "flare": "No"})
    (res,) = run_rules(ctx, [eff])
    assert res.status == "NEEDS_REVIEW" and res.finding.exception_documented and res.finding.suggested_query is None
    assert "medical need" in res.finding.reason


def test_exception_with_unreadable_condition_is_not_assumed_to_apply():
    exc = RuleException(text="Flare rescue.", when=[{"role": "flare", "op": "truthy"}])
    ctx, eff = pack_and_ctx({"exceptions": [exc]}, {"dose": "30", "flare": ""})
    assert run_rules(ctx, [eff])[0].status == "NEEDS_REVIEW"


@pytest.mark.parametrize("cls", ["permitted_exception", "supportive_procedure"])
def test_a_permission_is_never_a_confirmed_failure(cls):
    ctx, eff = pack_and_ctx({"classification": cls}, {"dose": "30", "flare": "No"})
    (res,) = run_rules(ctx, [eff])
    assert res.status == "NEEDS_REVIEW" and any(cls.replace("_", " ") in n for n in res.finding.guardrail_notes)


def test_llm_sees_rule_kind_and_exceptions():
    exc = RuleException(text="Up to 40 mg for flare.", kind="permitted_exception")
    _, eff = pack_and_ctx({"classification": "exclusion", "exceptions": [exc]}, {"dose": "1", "flare": "No"})
    block = rules_block([eff])
    assert "EXCLUSION criterion" in block and "EXCEPTION (permitted exception): Up to 40 mg for flare." in block


def test_llm_finding_citing_a_supportive_procedure_is_withheld(env, monkeypatch):
    from ai_service.validation.rulebook import ActivePack
    form = FORM(Q("dose", "Prednisone dose", "number", ai=True, kb=["DOC"]), Q("flare", "Flare rescue therapy", "yes_no"),
                Q("note", "Note", "long_text", ai=True, kb=["DOC"]))
    _, eff = pack_and_ctx({"classification": "supportive_procedure"}, {"dose": "1", "flare": "No"})
    pack = RulePack(pack_id="p", protocol_id="P", protocol_version="1", roles={"dose": RoleSpec(labels=["Prednisone dose"])},
                    rules=[eff.rule])
    from ai_service.validation import engine
    sv = engine.SubmissionValidation(packs=[ActivePack(pack=pack, document_id="DOC", document_name="P.pdf", effective=[eff])])
    sv.contexts = [FormContext.build(form, SUB(dose="25", flare="No"), pack)]
    monkeypatch.setattr(ac, "validate_deterministic", lambda *a, **k: sv)
    llm = StubLLM(status="POTENTIAL_ISSUE", reason="Prednisone given outside the permitted setting.", rule_id="R1",
                  suggested_query='"Prednisone dose" was entered as 25. Please confirm the dose.')
    r = env.run(form, SUB(dose="25", flare="No"), "dose", llm)
    assert r.verdict != "FAIL" and r.suggested_query is None and r.query_eligible is False


# =========================================================================== P0-7 no contradictory results
def test_pass_can_never_carry_a_query_even_when_constructed_that_way():
    for status in ("PASS", "UNABLE_TO_VERIFY", "NOT_APPLICABLE"):
        f = Finding(field_id="a", field_name="A", status=status, validation_layer="SYSTEM", suggested_query="Please confirm.",
                    query_eligible=True, severity="MAJOR")
        assert f.suggested_query is None and f.query_eligible is False and f.severity is None
    r = AICheckResult(id="1", submission_id="s", question_id="q", status="NO_ISSUE", verdict="PASS", confidence=1, reason="fine",
                      suggested_query="Please confirm.", query_eligible=True, severity="HIGH", severity_label="MAJOR", model="m", created_at="t")
    assert r.suggested_query is None and not r.query_eligible and r.severity is None and r.severity_label is None


def test_actionable_results_keep_their_query():
    r = AICheckResult(id="1", submission_id="s", question_id="q", status="CONFIRMED_ISSUE", verdict="FAIL", confidence=1, reason="bad",
                      suggested_query="Please confirm.", query_eligible=True, severity="HIGH", severity_label="MAJOR", model="m", created_at="t")
    assert r.suggested_query == "Please confirm." and r.query_eligible and r.severity == "HIGH"


def test_a_stored_pre_v5_pass_with_a_query_loads_without_one():
    r = AICheckResult.model_validate({"id": "1", "submissionId": "s", "questionId": "q", "status": "NO_ISSUE", "confidence": 1,
                                      "reason": "ok", "suggestedQuery": "Please confirm.", "model": "m", "createdAt": "t"})
    assert r.suggested_query is None


def test_model_saying_no_issue_while_describing_a_violation_is_not_trusted(env):
    form = FORM(Q("n", "Notes", ai=True))
    r = env.run(form, SUB(n="x"), "n", StubLLM(status="NO_ISSUE", reason="The dose of 30 mg exceeds the 20 mg limit.",
                                               suggested_query="Please confirm 30 mg."))
    assert r.verdict == "UNABLE_TO_VERIFY" and r.suggested_query is None and r.query_eligible is False
    assert "contradicted itself" in r.reason


def test_model_flagging_an_issue_while_saying_the_answer_is_valid_is_not_trusted(env):
    form = FORM(Q("n", "Notes", ai=True))
    r = env.run(form, SUB(n="x"), "n", StubLLM(status="CONFIRMED_ISSUE", reason="The answer is valid and consistent with the protocol.",
                                               suggested_query="Please confirm."))
    assert r.verdict == "UNABLE_TO_VERIFY" and r.suggested_query is None


def test_negated_wording_is_not_mistaken_for_a_contradiction():
    assert consistency.llm_self_contradiction("NO_ISSUE", "The 15 mg dose does not exceed the 20 mg limit and is consistent.", None) is None
    assert consistency.llm_self_contradiction("NO_ISSUE", "It does not violate or contradict any other answer.", None) is None
    assert consistency.llm_self_contradiction("POTENTIAL_ISSUE", "No contradiction found, but the entry is unclear.", None) is None


def test_no_issue_with_a_stray_query_returns_pass_without_it(env):
    form = FORM(Q("n", "Notes", ai=True))
    r = env.run(form, SUB(n="x"), "n", StubLLM(status="NO_ISSUE", reason="Plain note, nothing to flag.", suggested_query="Please confirm."))
    assert r.verdict == "PASS" and r.suggested_query is None and not r.query_eligible


# =========================================================================== P0-8 no protocol evidence -> UNABLE_TO_VERIFY
def test_unverified_protocol_rule_is_unable_to_verify_without_a_query():
    ctx, eff = pack_and_ctx({}, {"dose": "30", "flare": "No"})
    eff = eff.model_copy(update={"verified": False, "verification_note": "page 7 not found"})
    (res,) = run_rules(ctx, [eff])
    assert res.status == "UNABLE_TO_VERIFY" and res.finding.suggested_query is None and not res.finding.query_eligible
    assert "30" in res.finding.reason                                    # the observation stays visible to a reviewer


def test_system_rules_do_not_need_protocol_evidence():
    ctx, eff = pack_and_ctx({"system": True}, {"dose": "30", "flare": "No"})
    eff = eff.model_copy(update={"verified": False})
    assert run_rules(ctx, [eff])[0].status == "FAIL"


def test_a_finding_that_relies_on_unverified_protocol_text_is_downgraded_at_the_gate():
    r = AICheckResult(id="1", submission_id="s", question_id="q", status="CONFIRMED_ISSUE", verdict="FAIL", confidence=1, reason="x",
                      suggested_query="Please confirm.", query_eligible=True, severity_label="MAJOR", model="m", created_at="t",
                      protocol_reference={"protocolId": "P", "ruleId": "R1", "verified": False}, rule_verified=False)
    out = consistency.normalise_result(r)
    assert out.verdict == "UNABLE_TO_VERIFY" and out.suggested_query is None and not out.query_eligible
    assert any("no verified evidence" in n for n in out.guardrail_notes)


def test_form_and_clinical_findings_are_not_downgraded_for_lacking_a_protocol_page():
    form = FORM(Q("x", "Count", "number"))
    (f,) = findings(form, SUB(x="abc"), "x")
    r = AICheckResult(id="1", submission_id="s", question_id="x", status="CONFIRMED_ISSUE", verdict="FAIL", confidence=1, reason=f.reason,
                      suggested_query=f.suggested_query, query_eligible=True, severity_label="MINOR", model="m", created_at="t",
                      protocol_reference=f.protocol_reference, rule_verified=True)
    assert consistency.normalise_result(r).verdict == "FAIL"


def test_protocol_derived_configured_rule_without_evidence_raises_no_query(env):
    from ai_service.contracts import ConsistencyRule
    form = FORM(Q("a", "Start", "date", ai=True), Q("b", "End", "date", ai=True))
    form.consistency_rules = [ConsistencyRule(id="C1", kind="date_order", fields=["a", "b"], origin="protocol", attribute_to="b")]
    r = env.run(form, SUB(a="2026-05-02", b="2026-05-01"), "b")
    assert r.verdict == "UNABLE_TO_VERIFY" and r.suggested_query is None and not r.query_eligible


def test_ai_observation_without_protocol_evidence_is_not_a_query(env):
    form = FORM(Q("n", "Notes", ai=True))
    r = env.run(form, SUB(n="x"), "n", StubLLM(status="POTENTIAL_ISSUE", reason="Looks unusual for this population.",
                                               suggested_query='"Notes" was entered as "x". Please confirm.'))
    assert r.verdict == "UNABLE_TO_VERIFY" and r.suggested_query is None and not r.query_eligible


# =========================================================================== P0-9 stale rejections and stale verdicts
def test_a_changed_protocol_pack_changes_the_context_fingerprint():
    from ai_service.validation.engine import SubmissionValidation
    from ai_service.validation.rulebook import ActivePack
    form = FORM(Q("dose", "Prednisone dose", "number", ai=True))
    sub = SUB(dose="10")
    _, eff = pack_and_ctx({}, {"dose": "10", "flare": "No"})

    def sv(version, verified=True):
        pack = RulePack(pack_id="p", protocol_id="P", protocol_version=version, rules=[eff.rule])
        return SubmissionValidation(packs=[ActivePack(pack=pack, document_id="DOC", document_name="P.pdf",
                                                      effective=[eff.model_copy(update={"verified": verified})])])
    q = form.sections[0].questions[0]
    a, b, c = (make_fingerprint(form, q, sub, s, "v6") for s in (sv("1.0"), sv("2.0"), sv("1.0", verified=False)))
    assert a["context"] != b["context"] and a["context"] != c["context"]
    assert a == make_fingerprint(form, q, sub, sv("1.0"), "v6")                                          # deterministic
    q.required = True
    assert make_fingerprint(form, q, sub, sv("1.0"), "v6")["context"] != a["context"]                    # form configuration
    assert make_fingerprint(form, q, sub, sv("1.0"), "v7")["context"] != a["context"]                    # checker version


def test_stale_reasons_say_what_changed():
    base = {"answers": {"own": "a", "all": "x"}, "context": "c"}
    assert stale_reasons(base, base) == []
    assert "answer changed" in stale_reasons(base, {**base, "answers": {"own": "b", "all": "y"}})[0]
    assert "related answer" in stale_reasons(base, {**base, "answers": {"own": "a", "all": "y"}})[0]
    assert "protocol version" in stale_reasons(base, {**base, "context": "d"})[0]
    assert "predates change tracking" in stale_reasons(None, base)[0]


def test_a_verdict_goes_stale_when_a_related_answer_changes_and_is_current_again_after_rerun(env, monkeypatch):
    form = FORM(Q("dob", "Date of birth", "date"), Q("scr", "Screening date", "date"), Q("age", "Age", "number", ai=True))
    sub = SUB(dob="1990-06-15", scr="2020-06-14", age="29")
    first = env.run(form, sub, "age")
    assert first.verdict == "PASS" and first.fingerprint
    assert not revalidation.annotate_stale(form, sub, [first])[0].stale

    edited = SUB(dob="1990-06-15", scr="2021-06-14", age="29")                                           # screening date corrected
    (flag,) = revalidation.annotate_stale(form, edited, [first])
    assert flag.stale and "related answer" in flag.stale_reasons[0]
    assert revalidation.stale_questions(form, edited, [first]) == {"age": flag.stale_reasons}

    second = env.run(form, edited, "age")                                                                # re-run: now a real finding
    assert second.verdict == "FAIL" and second.rule_id == "CLIN-AGE-FROM-DOB"
    assert not revalidation.annotate_stale(form, edited, [second])[0].stale


def test_revalidate_stale_reruns_only_stale_fields(env, monkeypatch):
    form = FORM(Q("a", "First", "number", ai=True), Q("b", "Second", "number", ai=True))
    sub = SUB(a="1", b="2")
    r1 = [env.run(form, sub, "a"), env.run(form, sub, "b")]
    assert revalidation.stale_questions(form, sub, r1) == {}
    changed = SUB(a="1", b="3")
    async def rerun(qid):
        return await ac.run_ai_check(form, changed, qid, host=env.host)
    fresh, skipped = asyncio.run(revalidation.revalidate_stale(form, changed, r1, rerun))
    assert {r.question_id for r in fresh} == {"a", "b"} and skipped == {}                                # any answer is a possible input of any field
    assert revalidation.stale_questions(form, changed, r1 + fresh) == {}


def test_rejection_does_not_hide_a_code_decided_failure(env):
    env.rejected = True
    form = FORM(Q("sev", "Severity", "dropdown", options=["Mild", "Severe"], ai=True))
    r = env.run(form, SUB(sev="Bogus"), "sev")
    assert r.verdict == "FAIL" and any("previously rejected a query" in n for n in r.guardrail_notes)


def test_rejection_still_suppresses_an_unchanged_ai_observation(env):
    env.rejected = True
    form = FORM(Q("n", "Notes", ai=True))
    r = env.run(form, SUB(n="x"), "n", StubLLM(status="POTENTIAL_ISSUE", reason="Odd.", suggested_query="Please confirm x."))
    assert r.verdict == "PASS" and r.model == "cache:rejected" and env.llm.calls == 0


def test_result_cache_does_not_survive_a_form_configuration_change(env):
    form = FORM(Q("n", "Notes", ai=True))
    env.run(form, SUB(n="x"), "n")
    env.run(form, SUB(n="x"), "n")
    assert env.llm.calls == 1                                                                            # identical inputs: cached
    form.sections[0].questions[0].ai_checker.prompt = "A different rule."
    env.run(form, SUB(n="x"), "n")
    assert env.llm.calls == 2


# =========================================================================== protocol text unavailable
def test_missing_protocol_text_is_unable_to_verify_not_an_error(env, monkeypatch):
    form = FORM(Q("n", "Notes", ai=True, kb=["GONE"]))
    r = env.run(form, SUB(n="x"), "n")                 # the host knows no document called GONE
    assert r.verdict == "UNABLE_TO_VERIFY" and r.suggested_query is None and env.llm.calls == 0
    assert "Re-upload or re-index" in r.reason and "document not found" in r.reason


def test_unindexed_document_is_searched_from_the_stored_file(tmp_path):
    from ai_service.rag import KnowledgeBase, StoredDocument
    f = tmp_path / "p.txt"
    f.write_text("Prednisone must not exceed 20 mg per day during the study.", encoding="utf-8")
    library = SimpleNamespace(locate=lambda i: StoredDocument(id="D1", filename="p.txt", mime_type="text/plain", path=str(f),
                                                              status="failed", error="embed down"))
    empty_store = SimpleNamespace(list_by_document_ids=lambda ids: [], similarity_search=lambda *a: [])
    ctx, ev = asyncio.run(KnowledgeBase(store=empty_store, library=library).retrieve("prednisone dose 20 mg", ["D1"]))
    assert "Prednisone" in ctx and ev and ev[0].document == "p.txt"


def test_prompt_is_shortened_to_fit_the_model_context_window(env, monkeypatch):
    seen = {}

    class Small(StubLLM):
        async def get_capabilities(self): return SimpleNamespace(context_window=8192)
        async def chat_structured(self, messages, schema, name, max_tokens=None):
            seen["chars"] = sum(len(m.content) for m in messages)
            return await super().chat_structured(messages, schema, name, max_tokens)

    # many realistic passages (each retrieval passage is <= 2000 chars): the LOWEST-ranked ones are dropped whole
    passages = "\n\n---\n\n".join(f"[Source {i}] Document: P\n" + "protocol text " * 100 for i in range(1, 31))

    async def big(*a, **k): return passages, []
    env.host._retrieve = big
    form = FORM(Q("n", "Notes", ai=True, kb=["D"]))
    r = env.run(form, SUB(n="x"), "n", Small(checked_against=[1]))
    assert seen["chars"] <= (8192 - ac.settings.ai_check_max_output_tokens - 300) * 2.6 + 100
    # evidence was reduced to fit, so "no issue" is NOT accepted as a completed check
    assert r.verdict == "UNABLE_TO_VERIFY" and r.evidence_status == "INCOMPLETE"


# =========================================================================== follow-up: false "self-contradiction", retry, BP, none-reports
def test_list_negation_is_not_a_contradiction():
    r = "The answer 'not happened' is a valid response. There is no protocol rule violated or contradiction with other answers."
    assert consistency.llm_self_contradiction("NO_ISSUE", r, None) is None
    assert consistency.llm_self_contradiction("NO_ISSUE", "Neither a violation nor a contradiction was found.", None) is None


def test_a_real_violation_after_a_but_is_still_caught():
    assert consistency.llm_self_contradiction("NO_ISSUE", "No issue, but 30 mg exceeds the 20 mg limit.", None)


class _FlipLLM(StubLLM):
    """Contradicts itself on the first call, coherent on the second."""
    async def chat_structured(self, messages, schema, name, max_tokens=None):
        self.calls += 1
        if self.calls == 1:
            return schema(status="NO_ISSUE", confidence=0.9, reason="The dose of 30 mg exceeds the 20 mg limit.", evidence=[])
        return schema(status="NO_ISSUE", confidence=0.9, reason="Plain note, nothing to flag.", evidence=[])


def test_a_contradicting_answer_is_retried_once_and_recovers(env):
    form = FORM(Q("n", "Notes", ai=True))
    llm = _FlipLLM()
    r = env.run(form, SUB(n="x"), "n", llm)
    assert llm.calls == 2 and r.verdict == "PASS"


def test_a_second_contradiction_is_given_up_on(env):
    form = FORM(Q("n", "Notes", ai=True))
    llm = StubLLM(status="NO_ISSUE", reason="The dose of 30 mg exceeds the 20 mg limit.")
    r = env.run(form, SUB(n="x"), "n", llm)
    assert llm.calls == 2 and r.verdict == "UNABLE_TO_VERIFY" and r.suggested_query is None


def test_diastolic_not_lower_than_systolic_fails_in_code(env):
    form = FORM(Q("s", "Systolic BP (mmHg)", "number", ai=True), Q("d", "Diastolic BP (mmHg)", "number", ai=True))
    llm = StubLLM()
    r = env.run(form, SUB(s="114", d="130"), "d", llm)
    assert r.verdict == "FAIL" and r.rule_id == "CLIN-BP-DIA-LT-SYS" and llm.calls == 0
    ok = env.run(form, SUB(s="120", d="80"), "d", StubLLM())
    assert ok.verdict != "FAIL"


def test_plain_none_on_an_event_field_makes_no_model_call(env):
    form = FORM(Q("a", "Adverse events since last visit", ai=True))
    form.sections[0].questions[0].ai_checker.none_means_nothing = True      # explicit opt-in by the form designer
    llm = StubLLM()
    r = env.run(form, SUB(a="not happened"), "a", llm)
    assert r.verdict == "PASS" and llm.calls == 0 and r.model == "rules:none_reported"
    r2 = env.run(form, SUB(a="mild headache on 3 Nov"), "a", StubLLM())
    assert r2.model != "rules:none_reported"


@pytest.mark.parametrize("title,qtype", [("Adverse events since last visit", "short_text"),
                                         ("Was study medication taken as directed?", "yes_no"),
                                         ("Was the SAE reported to the sponsor within 24 h?", "yes_no")])
def test_a_no_is_never_auto_passed_from_the_field_title(env, title, qtype):
    """Audit C3: the title used to decide. Without the explicit opt-in a "No"/"None" goes to the normal checks."""
    form = FORM(Q("a", title, qtype, ai=True))
    llm = StubLLM()
    r = env.run(form, SUB(a="No" if qtype == "yes_no" else "none"), "a", llm)
    assert r.model != "rules:none_reported"


# =========================================================================== audit fixes: accuracy
def test_numbers_are_compared_by_value():
    from ai_service.validation.guardrails import unsupported_numbers as u
    assert u("Visit on 4 Nov 2026", ["Visit date: 2026-11-04"]) == []
    assert u("limit of 5 mg", ["limit 5.0 mg"]) == [] and u("1000 mg", ["1,000 mg"]) == []
    assert u("limit of 7 mg", ["limit 5.0 mg"]) == ["7"]


def test_protocol_words_mandatory_optional_and_permitted_lists_are_not_form_configuration():
    assert consistency.out_of_scope_reason("Stopping is mandatory after a Grade 3 AE.", None) is None
    assert consistency.out_of_scope_reason("Prednisolone is not in the list of permitted medications.", None) is None
    assert consistency.out_of_scope_reason("This field should be mandatory.", None)
    assert consistency.out_of_scope_reason("Please add an option to the dropdown.", None)


def test_changing_the_check_rule_does_not_return_a_cached_verdict(env):
    form = FORM(Q("n", "Notes", ai=True))
    llm = StubLLM()
    env.run(form, SUB(n="x"), "n", llm)
    form.sections[0].questions[0].ai_checker.prompt = "A different rule."
    env.run(form, SUB(n="x"), "n", llm)
    assert llm.calls == 2
