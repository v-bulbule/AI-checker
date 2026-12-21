"""Clinical dates, age and eligibility logic. Pure code, no model, no protocol retrieval.

Hard rules implemented here
  * AGE IS NEVER COMPUTED AGAINST "TODAY". Age is the number of completed years between the date of
    birth and the SCREENING date (the date the participant was actually assessed). If the screening date
    or the date of birth is missing/unreadable, the age check is UNABLE_TO_VERIFY - the clock is not used
    as a fallback, because that would make a correct record "wrong" a year later.
  * Field roles (DOB, age, screening date, ...) are resolved ONLY by exact normalised label / alias on
    the form; zero or several candidates leave the role unmapped and every check needing it is skipped.
  * An ambiguous slash date (03/04/2026) is never guessed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Optional

from ai_service.common.value_utils import normalize_alnum, parse_date
from ai_service.validation.builders import CLINICAL_CONSISTENCY, as_text, blank, make_finding
from ai_service.validation.models import Finding

# role -> accepted labels (compared after normalize_alnum, so punctuation / case / spacing do not matter)
ROLE_LABELS: dict[str, list[str]] = {
    "dob": ["date of birth", "dob", "birth date", "birthdate", "participant date of birth", "subject date of birth"],
    "age": ["age", "age years", "age in years", "age (years)", "subject age", "participant age", "age at screening",
            "age at screening years"],
    "screening_date": ["screening date", "date of screening", "screening visit date", "screening visit date & time",
                       "screening visit date and time", "date of screening visit"],
    "consent_date": ["informed consent date", "date of informed consent", "consent date", "date of consent",
                     "informed consent date & time", "informed consent date and time", "date informed consent signed"],
    "diagnosis_date": ["diagnosis date", "date of diagnosis", "date of diagnosis of disease", "disease diagnosis date"],
    "enrolment_date": ["enrolment date", "enrollment date", "date of enrolment", "date of enrollment",
                       "randomization date", "randomisation date", "date of randomization", "date of randomisation",
                       "day 1 / randomization date", "day 1 date"],
    "eligibility": ["eligibility", "eligibility status", "participant eligibility", "subject eligibility", "eligible",
                    "eligibility outcome", "screening outcome", "screening status", "eligibility decision",
                    "eligible for enrolment", "eligible for enrollment", "eligibility determination"],
    "systolic_bp": ["systolic bp", "systolic bp mmhg", "systolic blood pressure", "systolic blood pressure mmhg", "sbp"],
    "diastolic_bp": ["diastolic bp", "diastolic bp mmhg", "diastolic blood pressure", "diastolic blood pressure mmhg", "dbp"],
    "screen_failure_reason": ["screen failure reason", "screening failure reason", "reason for screen failure",
                              "reason for screening failure", "reason for ineligibility", "reason not eligible",
                              "screen failure reason if applicable", "reason for screen failure if applicable"],
}
_ROLE_TYPES = {
    "dob": {"date", "short_text"}, "age": {"number", "short_text"},
    "screening_date": {"date", "short_text"}, "consent_date": {"date", "short_text"},
    "diagnosis_date": {"date", "short_text"}, "enrolment_date": {"date", "short_text"},
    "eligibility": {"dropdown", "multiple_choice", "yes_no", "short_text"},
    "screen_failure_reason": {"short_text", "long_text", "dropdown", "multiple_choice"},
    "systolic_bp": {"number", "short_text"}, "diastolic_bp": {"number", "short_text"},
}

# Eligibility answers, compared as normalised alphanumerics. Anything else = "cannot tell".
_ELIGIBLE = {normalize_alnum(x) for x in ("eligible", "yes", "y", "true", "screening passed", "screen pass", "passed",
                                          "eligible for enrolment", "eligible for enrollment", "eligible to enrol")}
_NOT_ELIGIBLE = {normalize_alnum(x) for x in ("not eligible", "ineligible", "no", "n", "false", "screen failure",
                                              "screen failed", "screening failed", "failed", "not eligible for enrolment",
                                              "not eligible for enrollment", "screen fail")}


def resolve_roles(form) -> tuple[dict[str, str], dict[str, list[str]]]:
    """-> (role -> question id for UNIQUE exact matches, role -> candidate ids when ambiguous)."""
    qs = [q for s in form.sections for q in s.questions]
    found: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    for role, labels in ROLE_LABELS.items():
        wanted = {normalize_alnum(x) for x in labels}
        hits = []
        for q in qs:
            names = {normalize_alnum(q.title)} | {normalize_alnum(a) for a in (q.aliases or [])}
            if wanted & names and q.type in _ROLE_TYPES[role]:
                hits.append(q.id)
        if len(hits) == 1:
            found[role] = hits[0]
        elif len(hits) > 1:
            ambiguous[role] = hits
    return found, ambiguous


# ------------------------------------------------------------------ value readers
_ISO_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}(?=[ T]|$)")


def read_date(value: Any) -> Optional[date]:
    """An unambiguous calendar date (ISO, 'dd Mon yyyy', ...) or the date part of an ISO date-time."""
    t = as_text(value).strip()
    if not t:
        return None
    d = parse_date(t)
    if d is None and _ISO_PREFIX.match(t):
        d = parse_date(t[:10])
    return d


def read_whole_number(value: Any) -> Optional[float]:
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*(?:y|yr|yrs|year|years)?\s*$", as_text(value), re.I)
    return float(m.group(1)) if m else None


def age_on(dob: date, on: date) -> Optional[int]:
    """Completed years on the date `on`. A 29 Feb birthday is reached on 1 Mar in non-leap years.
    Returns None when `on` is before the date of birth. Never reads the system clock."""
    if on < dob:
        return None
    return on.year - dob.year - ((on.month, on.day) < (dob.month, dob.day))


def classify_eligibility(value: Any) -> Optional[bool]:
    """True = eligible, False = not eligible, None = blank / not recognisable."""
    n = normalize_alnum(as_text(value))
    if not n:
        return None
    if n in _ELIGIBLE:
        return True
    if n in _NOT_ELIGIBLE:
        return False
    return None


# ------------------------------------------------------------------ the checks
@dataclass
class ClinicalResult:
    by_field: dict[str, list[Finding]] = field(default_factory=dict)
    covered: dict[str, str] = field(default_factory=dict)   # qid -> title of the field that raises the conflict
    trace: list[dict] = field(default_factory=list)

    def add(self, f: Finding, covers: list = ()):
        self.by_field.setdefault(f.field_id, []).append(f)
        if f.status in ("FAIL", "NEEDS_REVIEW"):
            for q in covers:
                if q.id != f.field_id:
                    self.covered.setdefault(q.id, f.field_name)
        self.trace.append({"ruleId": f.rule_id, "layer": f.validation_layer, "status": f.status, "note": f.reason[:160],
                           "verified": True})


def check_clinical(form, submission) -> ClinicalResult:
    """DOB / age / screening / consent / diagnosis / enrolment consistency and the eligibility conditional."""
    out = ClinicalResult()
    qs = {q.id: q for s in form.sections for q in s.questions}
    vals = {a.question_id: a.value for a in submission.answers}
    roles, _amb = resolve_roles(form)
    Q = lambda r: qs[roles[r]] if r in roles else None  # noqa: E731
    D = lambda r: read_date(vals.get(roles[r])) if r in roles else None  # noqa: E731
    shown = lambda r: as_text(vals.get(roles[r])).strip() or "(blank)"  # noqa: E731

    dob, scr, con, dx, enr = D("dob"), D("screening_date"), D("consent_date"), D("diagnosis_date"), D("enrolment_date")

    def ordered(rule_id, early_role, late_role, early, late, *, status, impact, blame, root, what):
        """`early` must not be after `late`. One finding, attributed to `blame` (a role)."""
        if early is None or late is None or early <= late:
            return
        qe, ql = Q(early_role), Q(late_role)
        target = Q(blame)
        reason = (f'"{qe.title}" ({early.isoformat()}) is after "{ql.title}" ({late.isoformat()}); {what}')
        query = (f'"{target.title}" is entered as {shown(blame)}. "{qe.title}" is {early.isoformat()} and "{ql.title}" is '
                 f'{late.isoformat()}, so the dates cannot both be correct. Please confirm the correct date(s) and their source.')
        out.add(make_finding(target, vals.get(target.id), status=status, rule_id=rule_id, source=CLINICAL_CONSISTENCY,
                             reason=reason, query=query, related=[qe, ql], related_values=vals, impact=impact, root=root),
                covers=[qe, ql])

    # --- date of birth must precede every other date
    for role, rid in (("screening_date", "CLIN-DOB-SCREENING"), ("consent_date", "CLIN-DOB-CONSENT"),
                      ("diagnosis_date", "CLIN-DOB-DIAGNOSIS"), ("enrolment_date", "CLIN-DOB-ENROLMENT")):
        later = D(role)
        if dob is not None and later is not None and role in roles and "dob" in roles:
            ordered(rid, "dob", role, dob, later, status="FAIL", impact="eligibility", blame="dob",
                    root=f"clin-dob-order:{roles['dob']}", what="a date of birth cannot be after a clinical event.")

    # --- consent -> screening -> enrolment (same day is allowed)
    if "consent_date" in roles and "screening_date" in roles:
        ordered("CLIN-CONSENT-SCREENING", "consent_date", "screening_date", con, scr, status="FAIL", impact="consent",
                blame="consent_date", root=f"clin-order:{roles['consent_date']}:{roles['screening_date']}",
                what="informed consent has to be given on or before the screening assessment.")
    if "screening_date" in roles and "enrolment_date" in roles:
        ordered("CLIN-SCREENING-ENROLMENT", "screening_date", "enrolment_date", scr, enr, status="FAIL", impact="eligibility",
                blame="enrolment_date", root=f"clin-order:{roles['screening_date']}:{roles['enrolment_date']}",
                what="enrolment / Day 1 cannot precede the screening assessment.")
    if "consent_date" in roles and "enrolment_date" in roles:
        ordered("CLIN-CONSENT-ENROLMENT", "consent_date", "enrolment_date", con, enr, status="FAIL", impact="consent",
                blame="consent_date", root=f"clin-order:{roles['consent_date']}:{roles['enrolment_date']}",
                what="informed consent has to be given before enrolment.")
    # --- diagnosis after screening / enrolment is unusual, not impossible (confirmed during screening): review
    if "diagnosis_date" in roles and "screening_date" in roles:
        ordered("CLIN-DIAGNOSIS-SCREENING", "diagnosis_date", "screening_date", dx, scr, status="NEEDS_REVIEW", impact="eligibility",
                blame="diagnosis_date", root=f"clin-order:{roles['diagnosis_date']}:{roles['screening_date']}",
                what="a diagnosis dated after the screening assessment needs confirming.")

    # --- age = completed years between DOB and the SCREENING date (never today)
    if "age" in roles:
        qa = Q("age")
        raw_age = vals.get(qa.id)
        if not blank(raw_age):
            entered = read_whole_number(raw_age)
            if "dob" not in roles or "screening_date" not in roles:
                pass                                   # form has no DOB/screening date: nothing to compare against
            elif entered is None:
                pass                                   # an unreadable age is reported by the data-type check
            elif dob is None or scr is None:
                missing = " and ".join(n for n, d in (("date of birth", dob), ("screening date", scr)) if d is None)
                out.add(make_finding(qa, raw_age, status="UNABLE_TO_VERIFY", rule_id="CLIN-AGE-FROM-DOB",
                                     source=CLINICAL_CONSISTENCY, related=[Q("dob"), Q("screening_date")], related_values=vals,
                                     reason=f"Age could not be cross-checked: the {missing} is missing or not an unambiguous date. "
                                            "The current date is deliberately not used as a substitute."))
            elif scr < dob:
                pass                                   # already raised by CLIN-DOB-SCREENING
            else:
                calc = age_on(dob, scr)
                whole = int(entered // 1)
                if whole != calc:
                    reason = (f"Age is entered as {as_text(raw_age).strip()}, but the date of birth ({dob.isoformat()}) and the "
                              f"screening date ({scr.isoformat()}) give {calc} completed year(s) at screening.")
                    query = (f'"{qa.title}" is entered as {as_text(raw_age).strip()}. The date of birth is {dob.isoformat()} and the '
                             f"screening date is {scr.isoformat()}, which gives {calc} completed year(s). "
                             "Please confirm the correct age, date of birth and screening date.")
                    out.add(make_finding(qa, raw_age, status="FAIL", rule_id="CLIN-AGE-FROM-DOB", source=CLINICAL_CONSISTENCY,
                                         reason=reason, query=query, related=[Q("dob"), Q("screening_date")], related_values=vals,
                                         impact="eligibility", root=f"clin-age:{qa.id}"),
                            covers=[Q("dob"), Q("screening_date")])
                else:
                    out.add(make_finding(qa, raw_age, status="PASS", rule_id="CLIN-AGE-FROM-DOB", source=CLINICAL_CONSISTENCY,
                                         related=[Q("dob"), Q("screening_date")], related_values=vals,
                                         reason=f"Age {calc} matches the date of birth at the screening date."))

    # --- blood pressure: diastolic must be lower than systolic (equal or higher is a data-entry error, e.g. swapped values)
    if "systolic_bp" in roles and "diastolic_bp" in roles:
        qs_, qd_ = Q("systolic_bp"), Q("diastolic_bp")
        sys_v, dia_v = read_whole_number(vals.get(qs_.id)), read_whole_number(vals.get(qd_.id))
        if sys_v is not None and dia_v is not None and dia_v >= sys_v:
            reason = (f'"{qd_.title}" ({as_text(vals.get(qd_.id)).strip()}) is not lower than "{qs_.title}" '
                      f'({as_text(vals.get(qs_.id)).strip()}); diastolic pressure is always lower than systolic.')
            query = (f'Diastolic BP is entered as {as_text(vals.get(qd_.id)).strip()} and systolic BP as {as_text(vals.get(qs_.id)).strip()}. '
                     "Diastolic pressure must be lower than systolic. Please confirm both readings (they may be swapped or mistyped).")
            out.add(make_finding(qd_, vals.get(qd_.id), status="FAIL", rule_id="CLIN-BP-DIA-LT-SYS", source=CLINICAL_CONSISTENCY,
                                 reason=reason, query=query, related=[qs_], related_values=vals, impact="data_integrity",
                                 root=f"clin-bp:{qs_.id}:{qd_.id}"), covers=[qs_])

    # --- eligibility vs screen-failure reason (the reason is only meaningful for a participant who failed)
    if "eligibility" in roles and "screen_failure_reason" in roles:
        qe, qr = Q("eligibility"), Q("screen_failure_reason")
        elig = classify_eligibility(vals.get(qe.id))
        if elig is True and not blank(vals.get(qr.id)):
            reason = (f'"{qe.title}" is "{as_text(vals.get(qe.id)).strip()}", but "{qr.title}" contains '
                      f'"{as_text(vals.get(qr.id)).strip()[:120]}".')
            query = (f'"{qr.title}" is entered as "{as_text(vals.get(qr.id)).strip()[:120]}" while "{qe.title}" is '
                     f'"{as_text(vals.get(qe.id)).strip()}". Please confirm which entry is correct.')
            out.add(make_finding(qr, vals.get(qr.id), status="NEEDS_REVIEW", rule_id="CLIN-ELIGIBLE-WITH-FAILURE-REASON",
                                 source=CLINICAL_CONSISTENCY, reason=reason, query=query, related=[qe], related_values=vals,
                                 impact="eligibility", root=f"clin-elig:{qr.id}"), covers=[qe])
    return out


def computed_facts(form, submission) -> list[str]:
    """Facts derived in code that are handed to the model as authoritative (so it never does date maths)."""
    roles, _ = resolve_roles(form)
    vals = {a.question_id: a.value for a in submission.answers}
    if "dob" not in roles or "screening_date" not in roles:
        return []
    dob, scr = read_date(vals.get(roles["dob"])), read_date(vals.get(roles["screening_date"]))
    if dob is None or scr is None:
        return []
    n = age_on(dob, scr)
    if n is None:
        return []
    return [f"SYSTEM-VERIFIED FACT (computed in code, authoritative): a participant born on {dob.isoformat()} is {n} completed "
            f"year(s) old on the screening date {scr.isoformat()}. Age is always measured at the screening date, never against "
            "today's date; do not recompute it."]
