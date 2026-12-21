"""Small helpers that build `Finding` objects for the code-only (form-definition / clinical) validators.

These findings are not protocol statements: they carry no protocol page and never claim one. Their
`protocol_reference` says where the rule came from (`form_definition` or `clinical_consistency`), so a
reviewer can always see what a finding rests on."""
from __future__ import annotations

from typing import Any, Optional

from ai_service.validation.models import Finding, RelatedField, severity_for

FORM_DEFINITION = "form_definition"          # decided by the form's own configuration
CLINICAL_CONSISTENCY = "clinical_consistency"  # decided by arithmetic / ordering over entered values


def blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, list) and not v)


def as_text(v: Any) -> str:
    if v is None:
        return ""
    return ", ".join(map(str, v)) if isinstance(v, list) else str(v)


def make_finding(q, value: Any, *, status: str, rule_id: str, source: str, reason: str,
                 query: Optional[str] = None, related: Optional[list] = None, related_values: Optional[dict] = None,
                 impact: str = "data_integrity", root: str = "", note: str = "") -> Finding:
    """One finding about question `q`. `related` is a list of Question objects that took part."""
    actionable = status in ("FAIL", "NEEDS_REVIEW")
    rel = [RelatedField(field_id=r.id, field_name=r.title, value=as_text((related_values or {}).get(r.id)) or None)
           for r in (related or []) if r.id != q.id]
    return Finding(
        field_id=q.id, field_name=q.title, entered_value=as_text(value) or None, status=status,
        validation_layer="LAYER_1_DETERMINISTIC" if source == FORM_DEFINITION else "LAYER_2_CROSS_FIELD",
        rule_id=rule_id, severity=severity_for(impact) if actionable else None, confidence=1.0,
        confidence_basis="computed_in_code", protocol_reference={"type": source, "ruleId": rule_id},
        evidence=[], reason=reason, suggested_query=query if actionable else None, related_fields=rel,
        root_cause_key=root or f"{rule_id}:{q.id}", rule_verified=True, exception_documented=False,
        query_eligible=actionable and bool(query), guardrail_notes=[note] if note else [],
    )
