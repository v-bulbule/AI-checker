"""Typed records shared by every validation layer."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import Field, model_validator

from ai_service.contracts import CamelModel
from ai_service.contracts import Evidence

VerdictStatus = Literal["PASS", "FAIL", "NEEDS_REVIEW", "UNABLE_TO_VERIFY", "NOT_APPLICABLE"]
LayerName = Literal["LAYER_1_DETERMINISTIC", "LAYER_2_CROSS_FIELD", "LAYER_3_SEMANTIC", "SYSTEM"]
SeverityLabel = Literal["MAJOR", "MINOR"]
# VERIFIED  = rule text was located on the cited page of the protocol that is actually selected.
# UNVERIFIED = authored but its cited text/page could not be confirmed -> can never produce FAIL.
Verification = Literal["VERIFIED", "UNVERIFIED"]

# AI08 (protocol 9.3): a contradiction is MAJOR only when it can change one of these.
MAJOR_IMPACTS = {"eligibility", "dosing", "safety_reporting", "primary_efficacy", "consent"}

# Rank used to pick the "worst" verdict for a field. UNABLE_TO_VERIFY ranks below
# NEEDS_REVIEW on purpose: not knowing is not evidence of a problem.
_RANK = {"FAIL": 4, "NEEDS_REVIEW": 3, "UNABLE_TO_VERIFY": 2, "PASS": 1, "NOT_APPLICABLE": 0}


def worst(statuses: list[str]) -> str:
    return max(statuses, key=lambda s: _RANK[s]) if statuses else "NOT_APPLICABLE"


def severity_for(impact: str) -> SeverityLabel:
    """Severity comes from the rule's clinical impact, never from model confidence."""
    return "MAJOR" if impact in MAJOR_IMPACTS else "MINOR"


class RuleSource(CamelModel):
    protocol_id: str = ""
    protocol_version: str = ""
    section: str = ""
    page: Optional[int] = None
    source_text: str = ""
    # Short, genuinely verbatim fragments that must all appear on `page`.
    verify_fragments: list[str] = Field(default_factory=list)


# What KIND of statement a protocol rule is. A permitted exception or a supportive procedure is the
# opposite of a restriction: finding one in the data is never, by itself, a violation.
RuleClass = Literal["inclusion", "exclusion", "permitted_exception", "supportive_procedure", "procedural", "other"]


class RuleException(CamelModel):
    """An exception the protocol attaches to a rule (e.g. "unless ... is documented")."""

    text: str
    kind: Literal["permitted_exception", "supportive_procedure"] = "permitted_exception"
    # Machine-checkable condition (same grammar as rule conditions, using the pack's ROLES).
    # ALL must hold for the exception to be shown to apply. Empty = the exception is only stated in
    # words, so the data cannot prove it applies and a human has to decide.
    when: list[dict] = Field(default_factory=list)


class ProtocolRule(CamelModel):
    """A structured, version-specific protocol rule record."""

    rule_id: str
    title: str
    layer: Literal["LAYER_1_DETERMINISTIC", "LAYER_2_CROSS_FIELD"]
    kind: str
    # Field ROLES (not question ids) the rule needs. A rule only runs when every
    # required role resolves to exactly one question in the form.
    roles: dict[str, str] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    # Restricts the rule to forms whose title contains one of these words.
    form_title_any: list[str] = Field(default_factory=list)
    attribute_to: str = ""            # role that receives the finding
    outcome_on_violation: Literal["FAIL", "NEEDS_REVIEW"] = "FAIL"
    clinical_impact: str = "data_integrity"
    source: RuleSource = Field(default_factory=RuleSource)
    # True = an explicitly configured system validation (e.g. "no future dates"),
    # not a protocol statement. It needs no protocol page, and never claims one.
    system: bool = False
    classification: RuleClass = "other"
    exceptions: list[RuleException] = Field(default_factory=list)


class EffectiveRule(CamelModel):
    rule: ProtocolRule
    verified: bool
    verification_note: str = ""
    document_id: Optional[str] = None
    document_name: Optional[str] = None


class RelatedField(CamelModel):
    field_id: str
    field_name: str
    value: Optional[str] = None


class Finding(CamelModel):
    """One validated statement about one field. Every required key is present."""

    field_id: str
    field_name: str
    entered_value: Optional[str] = None
    status: VerdictStatus
    validation_layer: LayerName
    rule_id: Optional[str] = None
    severity: Optional[SeverityLabel] = None
    confidence: float = 1.0
    confidence_basis: Literal["computed_in_code", "model_estimate"] = "computed_in_code"
    protocol_reference: Optional[dict] = None
    evidence: list[Evidence] = Field(default_factory=list)
    reason: str = ""
    suggested_query: Optional[str] = None
    related_fields: list[RelatedField] = Field(default_factory=list)
    # Identity of the underlying contradiction; two findings with the same key are one issue.
    root_cause_key: str = ""
    rule_verified: bool = False
    exception_documented: bool = False
    query_eligible: bool = False
    guardrail_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _only_a_finding_carries_a_query(self):
        """PASS / UNABLE_TO_VERIFY / NOT_APPLICABLE never recommend a query or carry a severity."""
        if self.status not in ("FAIL", "NEEDS_REVIEW"):
            self.suggested_query = None
            self.query_eligible = False
            self.severity = None
        return self
