"""Runs Layers 1 + 2 once for a whole submission and consolidates the result.

One root cause = one finding (duplicates are merged, their evidence unioned);
independent violations on the same field stay separate findings but are written
into ONE consolidated query. Related fields whose conflict is raised elsewhere
are marked 'covered' so the same contradiction is never queried twice."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ai_service.contracts import Evidence
from ai_service.validation.context import FormContext
from ai_service.validation.layers import RuleResult, run_rules
from ai_service.validation.models import EffectiveRule, Finding, worst
from ai_service.validation.protocol_text import ProtocolTextProvider, NoProtocolText
from ai_service.validation.rulebook import ActivePack, RulePack, active_packs_for_documents


@dataclass
class SubmissionValidation:
    packs: list[ActivePack] = field(default_factory=list)
    contexts: list[FormContext] = field(default_factory=list)
    results: list[RuleResult] = field(default_factory=list)
    by_field: dict[str, list[Finding]] = field(default_factory=dict)   # consolidated findings per question id
    covered: dict[str, str] = field(default_factory=dict)              # qid -> title of the field that raises it
    trace: list[dict] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return bool(self.packs)

    def effective_rules(self) -> list[EffectiveRule]:
        return [e for ap in self.packs for e in ap.effective]

    def context_for(self, qid: str) -> Optional[FormContext]:
        return next((c for c in self.contexts if qid in c.questions), None)

    def field_verdict(self, qid: str) -> str:
        return worst([f.status for f in self.by_field.get(qid, [])])


def _merge(a: Finding, b: Finding) -> Finding:
    """Same root cause found by two rules: keep the stronger finding, union the rest."""
    first, second = (a, b) if _order(a) >= _order(b) else (b, a)
    ev = list(first.evidence)
    for e in second.evidence:
        if all((e.page, e.snippet) != (x.page, x.snippet) for x in ev):
            ev.append(e)
    rel = {r.field_id: r for r in first.related_fields}
    for r in second.related_fields:
        rel.setdefault(r.field_id, r)
    extra = f" (Also supported by {second.rule_id}: {second.reason})" if second.reason and second.reason not in first.reason else ""
    return first.model_copy(update={"evidence": ev, "related_fields": list(rel.values()),
                                    "reason": first.reason + extra,
                                    "guardrail_notes": first.guardrail_notes + second.guardrail_notes})


def _order(f: Finding) -> int:
    return {"FAIL": 4, "NEEDS_REVIEW": 3, "UNABLE_TO_VERIFY": 2, "PASS": 1}.get(f.status, 0)


def validate_deterministic(form, submission, provider: Optional[ProtocolTextProvider] = None,
                           packs: Optional[list[RulePack]] = None) -> SubmissionValidation:
    sv = SubmissionValidation()
    doc_ids = [i for s in form.sections for q in s.questions for i in q.ai_checker.knowledge_base_ids]
    if not doc_ids:
        return sv
    sv.packs = active_packs_for_documents(doc_ids, provider or NoProtocolText(), packs)
    raw: dict[str, dict[str, Finding]] = {}   # qid -> root_cause_key -> finding
    covers: list[tuple[str, str]] = []        # (covered qid, raising qid)
    for ap in sv.packs:
        ctx = FormContext.build(form, submission, ap.pack)
        sv.contexts.append(ctx)
        results = run_rules(ctx, ap.effective)
        sv.results += results
        for r in results:
            sv.trace.append({"ruleId": r.rule_id, "layer": r.layer, "status": r.status, "note": r.note[:160],
                             "verified": next((e.verified for e in ap.effective if e.rule.rule_id == r.rule_id), False)})
            if r.finding is None:
                continue
            bucket = raw.setdefault(r.finding.field_id, {})
            key = r.finding.root_cause_key
            bucket[key] = _merge(bucket[key], r.finding) if key in bucket else r.finding
            if r.finding.status in ("FAIL", "NEEDS_REVIEW"):
                covers += [(q, r.finding.field_id) for q in r.covers]
    sv.by_field = {q: list(b.values()) for q, b in raw.items()}
    for qid, raiser in covers:
        own = [f for f in sv.by_field.get(qid, []) if f.status in ("FAIL", "NEEDS_REVIEW")]
        if not own and raiser in {c.questions[raiser].id for c in sv.contexts if raiser in c.questions}:
            ctx = sv.context_for(raiser)
            sv.covered.setdefault(qid, ctx.questions[raiser].title if ctx else raiser)
    return sv


def consolidated_query(findings: list[Finding]) -> Optional[str]:
    """One query per field. Independent violations are kept as separate numbered points."""
    qs = [f.suggested_query for f in findings if f.query_eligible and f.suggested_query]
    if not qs:
        return None
    if len(qs) == 1:
        return qs[0]
    return "Several separate points need confirmation:\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1))
