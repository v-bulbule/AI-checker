"""Layer 1 (deterministic protocol validation) and Layer 2 (cross-field validation).

Everything here is plain code over typed values. A rule that cannot be evaluated
(role not mapped, value missing/unreadable) yields NOT_APPLICABLE or UNABLE_TO_VERIFY,
never a finding. A FAIL is only ever produced by a VERIFIED rule (or a configured
system rule); an unverified rule that fires is routed to NEEDS_REVIEW instead."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Callable, Optional

from ai_service.contracts import Evidence
from ai_service.common.value_utils import normalize_alnum
from ai_service.validation.context import FormContext, as_text
from ai_service.validation.models import (
    EffectiveRule, Finding, RelatedField, VerdictStatus, severity_for,
)
from ai_service.validation.narrative import indicates


@dataclass
class RuleResult:
    rule_id: str
    layer: str
    status: str            # PASS | FAIL | NEEDS_REVIEW | UNABLE_TO_VERIFY | NOT_APPLICABLE
    note: str = ""
    finding: Optional[Finding] = None
    covers: list[str] = field(default_factory=list)   # question ids whose conflict is raised on another field


# --------------------------------------------------------------------------- helpers
def _shown(ctx: FormContext, role: str) -> str:
    return ctx.text(role) or "(blank)"


def _related(ctx: FormContext, roles: list[str], skip: str = "") -> list[RelatedField]:
    seen, out = set(), []
    for r in roles:
        if r == skip or not ctx.mapped(r) or ctx.role_to_qid[r] in seen:
            continue
        seen.add(ctx.role_to_qid[r])
        out.append(RelatedField(field_id=ctx.role_to_qid[r], field_name=ctx.title(r), value=ctx.text(r) or None))
    return out


def _protocol_ref(eff: EffectiveRule) -> Optional[dict]:
    r = eff.rule
    if r.system:
        return {"type": "system_validation", "ruleId": r.rule_id}
    s = r.source
    return {"protocolId": s.protocol_id, "protocolVersion": s.protocol_version, "section": s.section,
            "page": s.page, "sourceText": s.source_text, "ruleId": r.rule_id, "verified": eff.verified}


def _evidence(eff: EffectiveRule) -> list[Evidence]:
    r = eff.rule
    if r.system or not r.source.source_text:
        return []
    return [Evidence(document=eff.document_name or r.source.protocol_id, document_id=eff.document_id,
                     page=r.source.page, section=r.source.section, snippet=r.source.source_text,
                     protocol_version=r.source.protocol_version)]


def _query(ctx: FormContext, eff: EffectiveRule, role: str, discrepancy: str, ask: str = "") -> str:
    """Site-safe, self-contained query: the entered value, the discrepancy, the
    requirement restated in plain words, and a request to CONFIRM. It never
    proposes what the answer should be."""
    req = eff.rule.params.get("requirement") or ""
    req_txt = f" Requirement ({eff.rule.rule_id}): {req}" if req else ""
    ask = ask or "Please confirm whether the entry is correct, or provide the corrected value together with its source."
    return f'"{ctx.title(role)}" is entered as "{_shown(ctx, role)}". {discrepancy}{req_txt} {ask}'.strip()


def _make(ctx: FormContext, eff: EffectiveRule, status: str, role: str, reason: str, query: Optional[str],
          related_roles: list[str], *, exception: bool = False, root: str = "", layer: Optional[str] = None,
          confidence: float = 1.0) -> Finding:
    r = eff.rule
    notes: list[str] = []
    final: str = status
    # A permitted exception / supportive procedure DEFINES what is allowed. Not matching it is a point for
    # a reviewer, never a confirmed failure of the study restriction.
    if final == "FAIL" and r.classification in ("permitted_exception", "supportive_procedure"):
        final = "NEEDS_REVIEW"
        notes.append(f"Rule {r.rule_id} is a {r.classification.replace('_', ' ')}, not a restriction; routed for review instead of FAIL.")
    # No verified protocol evidence = no basis to claim a finding. UNABLE_TO_VERIFY, no query (the observed
    # discrepancy stays in the reason so a reviewer can still look at it).
    if final in ("FAIL", "NEEDS_REVIEW") and not (eff.verified or r.system):
        final = "UNABLE_TO_VERIFY"
        notes.append(f"Rule {r.rule_id} could not be verified against the selected protocol ({eff.verification_note}); "
                     "no query is raised without verified protocol evidence.")
        reason = f"{reason} (The rule text could not be verified against the selected protocol, so this is not raised as a finding or a query.)"
    actionable = final in ("FAIL", "NEEDS_REVIEW")
    return Finding(
        field_id=ctx.role_to_qid[role], field_name=ctx.title(role), entered_value=ctx.text(role) or None,
        status=final, validation_layer="SYSTEM" if r.system else (layer or r.layer), rule_id=r.rule_id,
        severity=severity_for(r.clinical_impact) if actionable else None,
        confidence=confidence, protocol_reference=_protocol_ref(eff), evidence=_evidence(eff),
        reason=reason, suggested_query=query if actionable else None,
        related_fields=_related(ctx, related_roles, skip=role),
        root_cause_key=root or f"{r.rule_id}:{ctx.role_to_qid[role]}",
        rule_verified=bool(eff.verified or r.system), exception_documented=exception,
        query_eligible=actionable and bool(query), guardrail_notes=notes,
    )


def _pass(ctx, eff, role, reason, related_roles=()):
    return RuleResult(eff.rule.rule_id, eff.rule.layer, "PASS", reason,
                      _make(ctx, eff, "PASS", role, reason, None, list(related_roles)))


def _na(eff, note):
    return RuleResult(eff.rule.rule_id, eff.rule.layer, "NOT_APPLICABLE", note)


def _unable(ctx, eff, role, reason, related_roles=()):
    return RuleResult(eff.rule.rule_id, eff.rule.layer, "UNABLE_TO_VERIFY", reason,
                      _make(ctx, eff, "UNABLE_TO_VERIFY", role, reason, None, list(related_roles)))


def _apply_exception(ctx, eff, role, reason, related_roles) -> Optional[RuleResult]:
    """A violation of a rule that carries protocol EXCEPTIONS is not automatically a failure.
      * an exception whose machine condition is fully met by the data  -> PASS (the permitted case);
      * an exception stated only in words, or whose condition cannot be read -> NEEDS_REVIEW, no query:
        a reviewer decides whether it applies. The data alone never proves an exception."""
    exceptions = eff.rule.exceptions
    if not exceptions:
        return None
    undecided = None
    for exc in exceptions:
        if exc.when:
            res = [ctx.cond(c) for c in exc.when]
            if all(x is True for x in res):
                kind = exc.kind.replace("_", " ")
                return _pass(ctx, eff, role, f"{reason} A protocol {kind} applies, so this is not a violation: {exc.text}", related_roles)
            if None in res and False not in res:
                undecided = undecided or exc
        else:
            undecided = undecided or exc
    if undecided is None:
        return None
    msg = (f"{reason} The protocol states an exception ({undecided.text}); the entered data cannot show whether it applies, "
           "so a reviewer should confirm.")
    return _violation_as(ctx, eff, "NEEDS_REVIEW", role, msg, None, related_roles, exception=True)


def _violation(ctx, eff, role, reason, query, related_roles, **kw) -> RuleResult:
    handled = _apply_exception(ctx, eff, role, reason, related_roles)
    if handled is not None:
        return handled
    f = _make(ctx, eff, eff.rule.outcome_on_violation, role, reason, query, related_roles, **kw)
    covers = [q for q in (ctx.role_to_qid[r] for r in related_roles if ctx.mapped(r)) if q != f.field_id]
    return RuleResult(eff.rule.rule_id, eff.rule.layer, f.status, reason, f, covers)


def _roles_missing(ctx: FormContext, eff: EffectiveRule) -> Optional[str]:
    miss = [r for r in eff.rule.roles if not ctx.mapped(r)]
    return f"role(s) not present on this form: {', '.join(miss)}" if miss else None


def _target(eff: EffectiveRule) -> str:
    return eff.rule.attribute_to or next(iter(eff.rule.roles))


def _iso(x) -> str:
    return x.isoformat(sep=" ") if hasattr(x, "hour") else x.isoformat()


def _delta(day: int) -> int:        # study day -> offset from Day 1
    return day - 1 if day > 0 else day


def _day(delta: int) -> int:        # offset from Day 1 -> study day (there is no Day 0)
    return delta + 1 if delta >= 0 else delta


# --------------------------------------------------------------------------- Layer 1
def k_allowed_values(ctx, eff):
    role = _target(eff)
    if ctx.is_blank(role):
        return _na(eff, "no value entered")
    allowed = eff.rule.params["allowed"]
    text = ctx.text(role)
    cands = {normalize_alnum(text)}
    if " - " in text:
        cands.add(normalize_alnum(text.split(" - ", 1)[1]))
    if cands & {normalize_alnum(a) for a in allowed}:
        note = (eff.rule.params.get("pass_note") or '"{value}" is a protocol-permitted value.').format(value=text)
        return _pass(ctx, eff, role, note)
    return _violation(ctx, eff, role, f'"{text}" is not one of the protocol-permitted values ({", ".join(allowed)}).',
                      _query(ctx, eff, role, f'The protocol permits only: {", ".join(allowed)}.'), [role])


def k_numeric_limit(ctx, eff):
    role = _target(eff)
    if ctx.is_blank(role):
        return _na(eff, "no value entered")
    p = eff.rule.params
    if p.get("unit_basis") == "xULN" and "uln" not in ctx.unit(role).lower():
        return _unable(ctx, eff, role, f'The protocol limit is a multiple of the local ULN, but "{ctx.title(role)}" records an '
                       f'absolute value ({ctx.unit(role) or "no unit"}) and no local ULN is captured on this form. '
                       "The limit cannot be checked without it; no reference range was assumed.")
    n = ctx.number(role)
    if n is None:
        return _unable(ctx, eff, role, f'"{_shown(ctx, role)}" could not be read as a number, so the limit was not checked.')
    lo, hi = p.get("min"), p.get("max")
    bad = (lo is not None and (n < lo if p.get("min_inclusive", True) else n <= lo)) or \
          (hi is not None and (n > hi if p.get("max_inclusive", True) else n >= hi))
    unit = ctx.unit(role)
    bounds = " and ".join(x for x in (f">= {lo:g}" if lo is not None else "", f"<= {hi:g}" if hi is not None else "") if x)
    if not bad:
        return _pass(ctx, eff, role, f"{n:g} {unit} satisfies the protocol limit ({bounds}).".replace("  ", " "),
                     p.get("related", []))
    reason = f"{n:g} {unit} is outside the protocol limit ({bounds}).".replace("  ", " ")
    return _violation(ctx, eff, role, reason, _query(ctx, eff, role, f"The protocol limit is {bounds}."),
                      [role] + p.get("related", []))


def k_mandatory_when(ctx, eff):
    role = _target(eff)
    when = eff.rule.params["when_role"]
    if ctx.is_blank(when):
        return _na(eff, "condition not met (nothing recorded)")
    if not ctx.is_blank(role):
        return _pass(ctx, eff, role, f'"{ctx.title(role)}" is recorded as required.', [when])
    return _violation(ctx, eff, role, f'"{ctx.title(role)}" is blank although "{ctx.title(when)}" is recorded.',
                      _query(ctx, eff, role, f'It is blank while "{ctx.title(when)}" is "{_shown(ctx, when)}".',
                             "Please provide the value."), [role, when])


def k_visit_window(ctx, eff):
    p = eff.rule.params
    anchor, visit = p["anchor_role"], p["visit_role"]
    a, v = ctx.date(anchor), ctx.date(visit)
    if a is None or v is None:
        return _unable(ctx, eff, visit, "A date needed for the window calculation is missing or not an unambiguous date.", [anchor]) \
            if not ctx.is_blank(visit) else _na(eff, "no visit date entered")
    nominal = p["nominal_day"]
    day = _day((v - a).days)                     # Day 1 is the anchor day
    lo, hi = nominal - p.get("window_minus", 0), nominal + p.get("window_plus", 0)
    target = a + timedelta(days=_delta(nominal))
    status_role = p.get("status_role")
    deviation = bool(status_role and ctx.mapped(status_role) and normalize_alnum(ctx.text(status_role)) in
                     {normalize_alnum(x) for x in p.get("deviation_values", [])})
    rel = [anchor] + ([status_role] if status_role and ctx.mapped(status_role) else [])
    inside = lo <= day <= hi
    if inside and not deviation:
        return _pass(ctx, eff, visit, f"Study day {day} is inside the allowed window (Day {lo}-{hi}; nominal Day {nominal} = {target.isoformat()}).", rel)
    if inside and deviation:
        reason = f"Study day {day} is inside Day {lo}-{hi}, but the visit status says it was out of window."
        return _violation_as(ctx, eff, "NEEDS_REVIEW", visit, reason, _query(ctx, eff, visit, reason), rel)
    reason = (f"{v.isoformat()} is study day {day} (Day 1 = {a.isoformat()}); allowed window is Day {lo}-{hi} "
              f"({(a + timedelta(days=_delta(lo))).isoformat()} to {(a + timedelta(days=_delta(hi))).isoformat()}), nominal {target.isoformat()}.")
    if p.get("ambiguous_window"):
        reason += " The protocol window wording could not be aligned to a single rule, so this is routed for review."
        return _violation_as(ctx, eff, "NEEDS_REVIEW", visit, reason, _query(ctx, eff, visit, reason), rel)
    if deviation:
        reason += " A deviation is recorded in the visit status, so this goes to a reviewer."
        return _violation_as(ctx, eff, "NEEDS_REVIEW", visit, reason, _query(ctx, eff, visit, reason), rel, exception=True)
    return _violation(ctx, eff, visit, reason, _query(ctx, eff, visit, reason), [visit] + rel)


def _violation_as(ctx, eff, status, role, reason, query, related, **kw) -> RuleResult:
    if not kw.get("exception"):
        handled = _apply_exception(ctx, eff, role, reason, related)
        if handled is not None:
            return handled
    f = _make(ctx, eff, status, role, reason, query, related, **kw)
    return RuleResult(eff.rule.rule_id, eff.rule.layer, f.status, reason, f,
                      [ctx.role_to_qid[r] for r in related if ctx.mapped(r) and ctx.role_to_qid[r] != f.field_id])


def k_target_date(ctx, eff):
    """The entered target date must equal Day 1 + (nominal day - 1)."""
    p = eff.rule.params
    a, t = ctx.date(p["anchor_role"]), ctx.date(p["target_role"])
    if a is None or t is None:
        return _na(eff, "anchor or target date missing")
    exp = a + timedelta(days=_delta(p["nominal_day"]))
    if t == exp:
        return _pass(ctx, eff, p["target_role"], f"Target date {t.isoformat()} equals Day {p['nominal_day']} calculated from Day 1.", [p["anchor_role"]])
    reason = f"Target date {t.isoformat()} differs from Day {p['nominal_day']} calculated from Day 1 ({exp.isoformat()})."
    return _violation(ctx, eff, p["target_role"], reason, _query(ctx, eff, p["target_role"], reason), [p["target_role"], p["anchor_role"]])


def k_future_date(ctx, eff):
    role = _target(eff)
    d = ctx.date(role)
    if d is None:
        return _na(eff, "no readable date")
    ref = ctx.reference_date()
    if d <= ref:
        return _pass(ctx, eff, role, f"{d.isoformat()} is not after the submission date ({ref.isoformat()}).")
    reason = f"{d.isoformat()} is after the date this form was submitted ({ref.isoformat()})."
    return _violation(ctx, eff, role, reason, _query(ctx, eff, role, reason), [role])


# --------------------------------------------------------------------------- Layer 2
def k_date_order(ctx, eff):
    earlier, later = eff.rule.params["earlier_role"], eff.rule.params["later_role"]
    a, b = ctx.datetime(earlier), ctx.datetime(later)
    if a is None or b is None:
        a, b = ctx.date(earlier), ctx.date(later)
    if a is None or b is None:
        return _na(eff, "one of the dates is blank or not an unambiguous date")
    if b >= a:
        return _pass(ctx, eff, later, f"{_iso(b)} is on or after {_iso(a)}.", [earlier])
    reason = f'"{ctx.title(later)}" ({_iso(b)}) is before "{ctx.title(earlier)}" ({_iso(a)}).'
    return _violation(ctx, eff, later, reason, _query(ctx, eff, later,
                      f'"{ctx.title(earlier)}" is entered as {_iso(a)}, so the two dates cannot both be correct.'),
                      [earlier, later], root=f"date-order:{ctx.role_to_qid[earlier]}:{ctx.role_to_qid[later]}")


def k_sum_equals(ctx, eff):
    p = eff.rule.params
    tgt, parts = p["target"], p["parts"]
    vals = [ctx.number(x) for x in parts]
    tv = ctx.number(tgt)
    if tv is None or any(v is None for v in vals):
        return _na(eff, "total or a component is blank/unreadable")
    total = sum(vals)
    if abs(tv - total) <= p.get("tolerance", 0):
        return _pass(ctx, eff, tgt, f"{tv:g} equals the sum of its components ({total:g}).", parts)
    comp = " + ".join(f"{v:g}" for v in vals)
    reason = f'"{ctx.title(tgt)}" is {tv:g}, but its components sum to {comp} = {total:g}.'
    return _violation(ctx, eff, tgt, reason, _query(ctx, eff, tgt, f"The component scores entered ({comp}) sum to {total:g}."),
                      [tgt] + parts + p.get("related", []))


def k_ratio_pct(ctx, eff):
    p = eff.rule.params
    pct, num, den = ctx.number(p["pct"]), ctx.number(p["num"]), ctx.number(p["den"])
    if pct is None or num is None or den is None or den == 0:
        return _na(eff, "a value is blank/unreadable or the denominator is zero")
    calc = num / den * 100
    if abs(pct - calc) <= p.get("tolerance", 0.5):
        return _pass(ctx, eff, p["pct"], f"{pct:g}% matches {num:g}/{den:g}.", [p["num"], p["den"]])
    reason = f'"{ctx.title(p["pct"])}" is {pct:g}%, but {num:g} completed / {den:g} expected = {calc:.1f}%.'
    return _violation(ctx, eff, p["pct"], reason, _query(ctx, eff, p["pct"], reason), [p["pct"], p["num"], p["den"]])


def k_conditional(ctx, eff):
    """when ALL `when` conditions hold, none of `violate_any` may hold."""
    p = eff.rule.params
    whens = [ctx.cond(c) for c in p["when"]]
    if any(w is False for w in whens):  # definitively not triggered: nothing to contradict
        return RuleResult(eff.rule.rule_id, eff.rule.layer, "PASS", "precondition not met")
    if any(w is None for w in whens):
        return _na(eff, "precondition cannot be evaluated (blank/unmapped)")
    viol = [(c, ctx.cond(c)) for c in p["violate_any"]]
    tgt = _target(eff)
    rel_roles = [c["role"] for c in p["when"]] + [c["role"] for c in p["violate_any"]] + p.get("related", [])
    hit = [c for c, r in viol if r is True]
    if not hit:
        if any(r is None for _, r in viol):
            return _unable(ctx, eff, tgt, "A value needed to complete this check is blank or unreadable.", rel_roles)
        return _pass(ctx, eff, tgt, p.get("pass_note") or "No contradiction found.", rel_roles)
    # documented exception (e.g. an explicit rationale) -> a human decides
    exc_role = p.get("exception_role")
    if exc_role and ctx.mapped(exc_role) and not ctx.is_blank(exc_role):
        reason = f'{_describe(ctx, p)} A rationale is documented in "{ctx.title(exc_role)}", so a reviewer should confirm it.'
        return _violation_as(ctx, eff, "NEEDS_REVIEW", tgt, reason, None, rel_roles + [exc_role], exception=True,
                             root=p.get("root_cause", "") and f'{p["root_cause"]}:{ctx.role_to_qid[tgt]}')
    reason = _describe(ctx, p)
    return _violation(ctx, eff, tgt, reason, _query(ctx, eff, tgt, reason, p.get("ask", "")), rel_roles,
                      root=p.get("root_cause", "") and f'{p["root_cause"]}:{ctx.role_to_qid[tgt]}')


def _describe(ctx: FormContext, p: dict) -> str:
    ants = " and ".join(f'"{ctx.title(c["role"])}" = {_shown(ctx, c["role"])}' for c in p["when"])
    viol = " / ".join(f'"{ctx.title(c["role"])}" = {_shown(ctx, c["role"])}' for c in p["violate_any"] if ctx.cond(c) is True)
    return p.get("describe_template", "{ants} conflicts with {viol}.").format(ants=ants, viol=viol)


def k_narrative(ctx, eff):
    """Free text states a concept (un-negated) that conflicts with a structured field."""
    p = eff.rule.params
    nrole, tgt = p["narrative_role"], _target(eff)
    if ctx.is_blank(nrole):
        return _na(eff, "no narrative entered")
    flag = ctx.cond(p["flag"])
    if flag is None:
        return _na(eff, "structured field blank/unreadable")
    clause = indicates(ctx.text(nrole), p["concept"])
    if not flag or clause is None:
        return _pass(ctx, eff, tgt, p.get("pass_note") or "The narrative does not conflict with the structured field.", [nrole])
    reason = p["describe_template"].format(clause=clause, value=_shown(ctx, tgt), narrative=ctx.title(nrole))
    return _violation(ctx, eff, tgt, reason, _query(ctx, eff, tgt, reason, p.get("ask", "")), [tgt, nrole] + p.get("related", []),
                      root=p.get("root_cause", "") and f'{p["root_cause"]}:{ctx.role_to_qid[tgt]}')


def k_any_of(ctx, eff):
    """At least one of several alternative conditions must hold (e.g. one qualifying sign)."""
    p = eff.rule.params
    tgt = _target(eff)
    res = [ctx.cond(c) for c in p["any_of"]]
    rel = [c["role"] for c in p["any_of"]]
    if any(r is True for r in res):
        return _pass(ctx, eff, tgt, p.get("pass_note") or "At least one qualifying criterion is met.", rel)
    if any(r is None for r in res):
        return _unable(ctx, eff, tgt, "Not every qualifying criterion could be evaluated (blank or unreadable values).", rel)
    reason = p.get("fail_text", "None of the alternative qualifying criteria is met.")
    return _violation(ctx, eff, tgt, reason, _query(ctx, eff, tgt, reason), rel)


def k_report_timing(ctx, eff):
    p = eff.rule.params
    flag = _target(eff)
    if not ctx.cond({"role": flag, "op": "truthy"}):
        return _na(eff, "reporting not recorded as done")
    a_role, r_role = p["awareness_role"], p["report_role"]
    if not (ctx.mapped(a_role) and ctx.mapped(r_role)) or ctx.datetime(a_role) is None or ctx.datetime(r_role) is None:
        return _unable(ctx, eff, flag, f'"{ctx.title(flag)}" is recorded as {_shown(ctx, flag)}, but the date/time of site awareness and of '
                       f"the report to the safety process are not recorded on this form, so the {p['hours']}-hour timeframe cannot be verified.")
    hrs = (ctx.datetime(r_role) - ctx.datetime(a_role)).total_seconds() / 3600
    if 0 <= hrs <= p["hours"]:
        return _pass(ctx, eff, flag, f"Reported {hrs:.1f} h after awareness (limit {p['hours']} h).", [a_role, r_role])
    reason = f"The report was made {hrs:.1f} h after site awareness (limit {p['hours']} h)."
    return _violation(ctx, eff, flag, reason, _query(ctx, eff, flag, reason), [flag, a_role, r_role])


LAYER1: dict[str, Callable] = {
    "allowed_values": k_allowed_values, "numeric_limit": k_numeric_limit, "mandatory_when": k_mandatory_when,
    "visit_window": k_visit_window, "target_date": k_target_date, "future_date": k_future_date, "any_of": k_any_of,
}
LAYER2: dict[str, Callable] = {
    "date_order": k_date_order, "sum_equals": k_sum_equals, "ratio_pct": k_ratio_pct,
    "conditional": k_conditional, "narrative": k_narrative, "report_timing": k_report_timing, "any_of": k_any_of,
}


def run_rules(ctx: FormContext, effective: list[EffectiveRule]) -> list[RuleResult]:
    out: list[RuleResult] = []
    title = (getattr(ctx.form, "title", "") or "").lower()
    for eff in effective:
        r = eff.rule
        fn = (LAYER1 if r.layer == "LAYER_1_DETERMINISTIC" else LAYER2).get(r.kind)
        if fn is None:
            out.append(RuleResult(r.rule_id, r.layer, "NOT_APPLICABLE", f"unknown rule kind '{r.kind}' (ignored)"))
            continue
        if r.form_title_any and not any(w.lower() in title for w in r.form_title_any):
            out.append(_na(eff, "rule is scoped to other forms"))
            continue
        miss = _roles_missing(ctx, eff)
        if miss:
            out.append(_na(eff, miss))
            continue
        try:
            out.append(fn(ctx, eff))
        except Exception as e:  # a broken rule must never become a finding
            out.append(RuleResult(r.rule_id, r.layer, "UNABLE_TO_VERIFY", f"rule could not be evaluated: {e}"))
    return out
