"""FORM-DEFINITION validation: what the form itself says about each field.

This is the ONLY place that decides
  * whether a field is mandatory (static `required` flag, or its conditional logic),
  * whether an answer has the right data type (number, date, time, e-mail, yes/no),
  * whether a dropdown / multiple-choice / checkbox answer is one of the configured options,
  * whether a number is inside the entry range, and text length / pattern limits.

It is plain code over the form definition. The protocol is NOT consulted and the language model is
never asked. Protocol retrieval (RAG) and the model may not decide, comment on or "correct" any of
the above - see consistency.out_of_scope_reason(), which discards such observations.

Findings are UNKNOWN-safe: a value that cannot be read produces a data-type finding, never a guess,
and a condition that cannot be evaluated never makes a field mandatory."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ai_service.checker.rule_engine import _cond
from ai_service.common.comparators import _date_readings, _to_bool
from ai_service.common.value_utils import normalize_alnum
from ai_service.validation.builders import FORM_DEFINITION, as_text, blank, make_finding
from ai_service.validation.clinical import check_clinical, classify_eligibility, resolve_roles
from ai_service.validation.models import Finding

_NUMBER = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*([A-Za-z%][\w%/.\-]{0,13})?\s*$")
_COMPARATOR = re.compile(r"^\s*(<=|>=|<|>|≤|≥)\s*[-+]?\d")
_TIME = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([AaPp][Mm])?\s*$")
_EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_ISO_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}(?=[ T]|$)")
_SELECTABLE = ("dropdown", "multiple_choice", "checkboxes")


# ------------------------------------------------------------------ the form as a validator sees it
class FormView:
    """Questions, answers and resolved clinical roles of one form, plus the mandatory-field logic."""

    def __init__(self, form):
        self.form = form
        self.questions = {q.id: q for s in form.sections for q in s.questions}
        self.roles, _ = resolve_roles(form)
        self._qid_role = {qid: role for role, qid in self.roles.items()}

    def effective_required(self, q, values: dict[str, Any]) -> tuple[bool, str]:
        """-> (is this field mandatory for THIS submission?, why).

        Order of authority: the question's own conditional logic, then the built-in
        screen-failure-reason rule, then the plain `required` flag."""
        cond = getattr(q, "conditional", None)
        if cond is not None and (cond.required_when or cond.not_required_when):
            for c in cond.not_required_when:
                if self._holds(c, values) is True:
                    return False, f'not mandatory because "{self._title(c)}" is "{self._shown(c, values)}"'
            if cond.required_when:
                res = [self._holds(c, values) for c in cond.required_when]
                if all(r is True for r in res):
                    return True, "mandatory because " + " and ".join(f'"{self._title(c)}" is "{self._shown(c, values)}"' for c in cond.required_when)
                return False, "conditionally mandatory; its condition is not met (or cannot be evaluated)"
            return bool(q.required), "mandatory (required flag)" if q.required else "optional"
        if self._qid_role.get(q.id) == "screen_failure_reason" and q.required and "eligibility" in self.roles:
            elig = classify_eligibility(values.get(self.roles["eligibility"]))
            if elig is True:
                return False, "a screen-failure reason is not mandatory for a participant recorded as eligible"
            if elig is None:
                return False, "eligibility is not answered, so it cannot be decided whether a screen-failure reason is needed"
        return bool(q.required), "mandatory (required flag)" if q.required else "optional"

    # -- condition plumbing
    def _holds(self, c: dict, values) -> Optional[bool]:
        q = self.questions.get(c.get("field"))
        return None if q is None else _cond(q, values.get(q.id), c.get("op", ""), c.get("value"))

    def _title(self, c: dict) -> str:
        q = self.questions.get(c.get("field"))
        return q.title if q else str(c.get("field"))

    def _shown(self, c: dict, values) -> str:
        return as_text(values.get(c.get("field"))).strip() or "(blank)"


# ------------------------------------------------------------------ per-field checks
def _fail(q, value, rule_id, reason, query, *, status="FAIL", related=None, values=None) -> Finding:
    return make_finding(q, value, status=status, rule_id=rule_id, source=FORM_DEFINITION, reason=reason, query=query,
                        related=related, related_values=values)


def _check_number(q, value) -> list[Finding]:
    text = as_text(value).strip()
    m = _NUMBER.match(text)
    unit = (q.validation.unit if q.validation else None) or ""
    if not m:
        if _COMPARATOR.match(text):
            return [_fail(q, value, "FORM-TYPE-NUMBER", f'"{text}" is a bounded value (with < or >), not a single number.',
                          f'"{q.title}" is entered as "{text}". This field takes one number{f" in {unit}" if unit else ""}. '
                          "Please enter the measured value, or confirm how a value outside the measuring range should be recorded.",
                          status="NEEDS_REVIEW")]
        return [_fail(q, value, "FORM-TYPE-NUMBER", f'"{text}" is not a number.',
                      f'"{q.title}" is entered as "{text}", but this field takes a number{f" in {unit}" if unit else ""}. Please enter the numeric value.')]
    n = float(m.group(1))
    v = q.validation
    if not v or (v.min is None and v.max is None):
        return []
    if (v.min is not None and n < v.min) or (v.max is not None and n > v.max):
        bounds = (f"{v.min:g} to {v.max:g}" if v.min is not None and v.max is not None
                  else f"at least {v.min:g}" if v.min is not None else f"at most {v.max:g}")
        u = f" {unit}" if unit else ""
        return [_fail(q, value, "FORM-RANGE", f"{n:g}{u} is outside the expected range ({bounds}{u}). (Range check, evaluated in code.)",
                      f'"{q.title}" was entered as {n:g}{u}, but the expected range is {bounds}{u}. Please confirm the value or correct the entry.')]
    return []


def _check_date(q, value) -> list[Finding]:
    text = as_text(value).strip()
    readings = _date_readings(text)
    if not readings and _ISO_PREFIX.match(text):
        readings = _date_readings(text[:10])
    if not readings:
        return [_fail(q, value, "FORM-TYPE-DATE", f'"{text}" is not a readable calendar date.',
                      f'"{q.title}" is entered as "{text}", which is not a valid calendar date. Please enter the date (for example 2026-03-14).')]
    if len(readings) > 1:
        a, b = (d.isoformat() for d in readings)
        return [_fail(q, value, "FORM-DATE-AMBIGUOUS", f'"{text}" can be read as {a} or {b} (day/month order).',
                      f'"{q.title}" is entered as "{text}", which can be read as {a} or {b}. Please confirm the correct date.',
                      status="NEEDS_REVIEW")]
    if not 1900 <= readings[0].year <= 2100:
        return [_fail(q, value, "FORM-TYPE-DATE", f"{readings[0].isoformat()} has an implausible year.",
                      f'"{q.title}" is entered as {readings[0].isoformat()}. Please confirm the year.')]
    return []


def _check_time(q, value) -> list[Finding]:
    text = as_text(value).strip()
    m = _TIME.match(text)
    ok = bool(m) and int(m.group(2)) < 60 and (int(m.group(1)) <= 12 if m.group(4) else int(m.group(1)) <= 23) \
        and (m.group(3) is None or int(m.group(3)) < 60)
    return [] if ok else [_fail(q, value, "FORM-TYPE-TIME", f'"{text}" is not a valid time.',
                                f'"{q.title}" is entered as "{text}", which is not a valid time (for example 14:30). Please correct it.')]


def _check_email(q, value) -> list[Finding]:
    text = as_text(value).strip()
    return [] if _EMAIL.match(text) else [_fail(q, value, "FORM-TYPE-EMAIL", f'"{text}" is not a valid e-mail address.',
                                                f'"{q.title}" is entered as "{text}", which is not a valid e-mail address. Please correct it.')]


def _option_keys(q) -> set[str]:
    keys: set[str] = set()
    for o in q.options or []:
        keys |= {normalize_alnum(o.label), normalize_alnum(o.id)}
        code = re.split(r"\s+[-–—:]\s+", o.label.strip(), maxsplit=1)
        if len(code) == 2:
            keys.add(normalize_alnum(code[0]))        # "2 - Obvious blood" may be stored as "2"
    keys.discard("")
    return keys


def _check_options(q, value) -> list[Finding]:
    if not q.options:
        return []                                      # no configured list = nothing to validate against
    chosen = [x for x in (value if isinstance(value, list) else [value]) if not blank(x)]
    keys = _option_keys(q)
    bad = [as_text(c).strip() for c in chosen if normalize_alnum(as_text(c)) not in keys]
    if not bad:
        return []
    labels = ", ".join(o.label.strip() for o in q.options)
    return [_fail(q, value, "FORM-OPTION", f'{", ".join(f"{b!r}" for b in bad)} is not one of the options configured for this field.',
                  f'"{q.title}" is entered as {", ".join(f"{b!r}" for b in bad)}, which is not one of the available options ({labels}). '
                  "Please select one of the available options.")]


def _check_yes_no(q, value) -> list[Finding]:
    text = as_text(value).strip()
    return [] if _to_bool(text) is not None else [_fail(q, value, "FORM-TYPE-YESNO", f'"{text}" is not Yes or No.',
                                                        f'"{q.title}" is entered as "{text}". Please answer Yes or No.')]


def _check_text(q, value) -> list[Finding]:
    v = q.validation
    if not isinstance(value, str):
        return []
    text = value.strip()
    out: list[Finding] = []
    if re.search(r"[\x00-\x08\x0b-\x1f\x7f]", value) or "\t" in value or "\n" in value and q.type == "short_text":
        out.append(_fail(q, value, "FORM-WHITESPACE", "The answer contains a tab/line-break/control character.",
                         f'"{q.title}" contains a hidden tab or control character. Please re-enter the value without it.'))
    elif value != value.strip() and q.type == "short_text":
        out.append(_fail(q, value, "FORM-WHITESPACE", "The answer has leading or trailing spaces.",
                         f'"{q.title}" has leading or trailing spaces. Please re-enter the value without them.', status="NEEDS_REVIEW"))
    if not v:
        return out
    if v.min_length is not None and len(text) < v.min_length:
        out.append(_fail(q, value, "FORM-LENGTH", f"The answer has {len(text)} characters; at least {v.min_length} are required.",
                         f'"{q.title}" has {len(text)} characters; at least {v.min_length} are needed. Please complete the entry.'))
    if v.max_length is not None and len(text) > v.max_length:
        out.append(_fail(q, value, "FORM-LENGTH", f"The answer has {len(text)} characters; at most {v.max_length} are allowed.",
                         f'"{q.title}" has {len(text)} characters; at most {v.max_length} are allowed. Please shorten the entry.'))
    if v.pattern:
        try:
            if not re.fullmatch(v.pattern, text):
                out.append(_fail(q, value, "FORM-PATTERN", "The answer does not match the format this field requires.",
                                 f'"{q.title}" is entered as "{text}", which does not match the required format. Please correct it.'))
        except re.error:
            pass                                       # a broken pattern is a form-design problem, never a finding on the data
    return out


def check_field(view: FormView, q, values: dict[str, Any]) -> list[Finding]:
    """Every form-definition finding for one field (empty list = the field is fine as configured)."""
    value = values.get(q.id)
    if blank(value):
        required, why = view.effective_required(q, values)
        if not required:
            return []
        cond = getattr(q, "conditional", None)
        rel = [view.questions[c["field"]] for c in (cond.required_when if cond else []) if c.get("field") in view.questions]
        reason = "This required field has no answer. (Evaluated in code.)" + ("" if why.startswith("mandatory (required") else f" It is {why}.")
        return [_fail(q, None, "FORM-REQUIRED", reason,
                      f'"{q.title}" is required but has no answer. Please provide the value, or state why it is not available.',
                      related=rel, values=values)]
    if q.type == "number":
        return _check_number(q, value)
    if q.type == "date":
        return _check_date(q, value)
    if q.type == "time":
        return _check_time(q, value)
    if q.type == "email":
        return _check_email(q, value)
    if q.type in _SELECTABLE:
        return _check_options(q, value)
    if q.type == "yes_no":
        return _check_yes_no(q, value)
    if q.type in ("short_text", "long_text"):
        return _check_text(q, value)
    return []


# ------------------------------------------------------------------ whole submission
@dataclass
class FormLevelResult:
    by_field: dict[str, list[Finding]] = field(default_factory=dict)
    covered: dict[str, str] = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)


def validate_form_level(form, submission) -> FormLevelResult:
    """Form-definition findings for every field PLUS the clinical date / age / eligibility checks.
    Code only: needs no protocol and no model. Only non-PASS outcomes are recorded for form-definition
    checks (a PASS here means "nothing wrong with the configured entry rules", which is not news)."""
    view = FormView(form)
    values = {a.question_id: a.value for a in submission.answers}
    res = FormLevelResult()
    for q in view.questions.values():
        for f in check_field(view, q, values):
            res.by_field.setdefault(q.id, []).append(f)
            res.trace.append({"ruleId": f.rule_id, "layer": f.validation_layer, "status": f.status, "note": f.reason[:160], "verified": True})
    clin = check_clinical(form, submission)
    for qid, fs in clin.by_field.items():
        res.by_field.setdefault(qid, []).extend(fs)
    for qid, title in clin.covered.items():
        res.covered.setdefault(qid, title)
    res.trace += clin.trace
    # a field with its own finding is not "covered"
    for qid in list(res.covered):
        if any(f.status in ("FAIL", "NEEDS_REVIEW") for f in res.by_field.get(qid, [])):
            del res.covered[qid]
    return res


def validate_conditional_config(questions: list) -> list[str]:
    """Errors for conditional-mandatory configuration that points nowhere (unknown field, unknown operator,
    a field conditioned on itself). Used before a form is saved, so bad logic is refused with the reason."""
    from ai_service.checker.rule_engine import OPS

    by_id = {q.id for q in questions}
    errs: list[str] = []
    for q in questions:
        cond = getattr(q, "conditional", None)
        if cond is None:
            continue
        for kind, items in (("required_when", cond.required_when), ("not_required_when", cond.not_required_when)):
            for c in items:
                if c.get("field") not in by_id:
                    errs.append(f'"{q.title}" {kind}: unknown field id {c.get("field")!r}')
                elif c.get("field") == q.id:
                    errs.append(f'"{q.title}" {kind}: a field cannot depend on itself')
                if c.get("op") not in OPS:
                    errs.append(f'"{q.title}" {kind}: unknown operator {c.get("op")!r}')
    return errs
