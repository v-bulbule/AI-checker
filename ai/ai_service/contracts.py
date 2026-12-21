"""Contracts: the data shapes the AI service consumes and produces.

These are the ONLY models the AI service shares with its host application (forms, submissions,
verdicts, evidence, source-document fields). The host app re-exports them and adds its own
(users, queries, storage records) on top. JSON on the wire is camelCase, Python is snake_case.
"""
from __future__ import annotations
from typing import Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    """Base for every schema. Python code uses snake_case attributes (form_id, ai_checker, ...); only the
    JSON on the wire is camelCase. `populate_by_name=True` accepts either spelling on input."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, from_attributes=True)


# ---- Forms ----
QuestionType = Literal[
    "short_text",
    "long_text",
    "number",
    "email",
    "date",
    "time",
    "dropdown",
    "multiple_choice",
    "checkboxes",
    "yes_no",
    "file_upload",
]


CheckType = Literal["compliance", "consistency", "factual", "custom"]


Strictness = Literal["low", "medium", "high"]


class AICheckerConfig(CamelModel):
    enabled: bool = False
    prompt: str = ""
    check_type: CheckType = "compliance"
    strictness: Strictness = "medium"
    confidence_threshold: float = 0.7
    knowledge_base_ids: list[str] = Field(default_factory=list)
    # Explicit opt-in: a plain "None / No / N/A" answer to THIS field means "nothing occurred" and needs no check.
    # Never inferred from the field title (a "No" to "Was study medication taken as directed?" is a finding).
    none_means_nothing: bool = False


class QuestionOption(CamelModel):
    id: str
    label: str


class QuestionValidation(CamelModel):
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    min: Optional[float] = None
    max: Optional[float] = None
    pattern: Optional[str] = None
    # Explicit unit for numeric questions (e.g. "kg", "cm", "years"). When set,
    # the AI Checker treats a bare number as already being in this unit and
    # never flags it for "missing units" — the unit lives on the question,
    # not something the customer has to repeat in every answer.
    unit: Optional[str] = None


class QuestionConditional(CamelModel):
    """Conditional-mandatory logic stored on the FORM (never derived from the protocol).

    A condition is {"field": <question id>, "op": eq|ne|in|not_in|gt|ge|lt|le|truthy|falsy|empty|not_empty,
    "value": ...} (same grammar as consistency rules).
      * required_when     - field is mandatory ONLY while ALL of these hold (the static `required`
                            flag is then ignored).
      * not_required_when - field is NOT mandatory while ANY of these holds (overrides `required`).
    A condition that cannot be evaluated (blank / unreadable answer) never makes a field mandatory."""

    required_when: list[dict] = Field(default_factory=list)
    not_required_when: list[dict] = Field(default_factory=list)


class Question(CamelModel):
    id: str
    type: QuestionType
    title: str
    description: Optional[str] = None
    required: bool = False
    options: Optional[list[QuestionOption]] = None
    validation: Optional[QuestionValidation] = None
    ai_checker: AICheckerConfig
    # Other names this field goes by in source documents (e.g. a lab's own
    # label). Used only to help map a source field to this question.
    aliases: list[str] = Field(default_factory=list)
    # Optional conditional-mandatory logic (see QuestionConditional). Absent = `required` is absolute.
    conditional: Optional[QuestionConditional] = None


class FormSection(CamelModel):
    id: str
    title: str
    description: Optional[str] = None
    questions: list[Question] = Field(default_factory=list)


FormStatus = Literal["draft", "published", "archived"]


class RuleEvidence(CamelModel):
    """Where a rule came from in the protocol (required for protocol-derived rules)."""

    document: Optional[str] = None
    document_id: Optional[str] = None
    page: Optional[int] = None
    snippet: Optional[str] = None
    protocol_version: Optional[str] = None


class ConsistencyRule(CamelModel):
    """
    A declarative cross-field rule. Data, not code: see services/rule_engine.py
    for the kinds and their parameters. Only status="active" rules are executed;
    protocol-derived rules arrive as "proposed" and need approval.
    """

    id: str
    kind: str
    fields: list[str] = Field(default_factory=list)
    params: dict = Field(default_factory=dict)
    severity: Literal["LOW", "MEDIUM", "HIGH"] = "HIGH"
    message: Optional[str] = None
    attribute_to: Optional[str] = None
    status: Literal["active", "proposed", "disabled"] = "active"
    origin: Literal["manual", "protocol", "migrated"] = "manual"
    evidence: Optional[RuleEvidence] = None


class RulesProposalInfo(CamelModel):
    """Record of the one-time rule-suggestion pass (done when the form is published, not on every screen load)."""
    status: Literal["done", "skipped", "failed"]
    added: int = 0
    notes: list[str] = Field(default_factory=list)
    generated_at: str = ""
    # Fingerprint of what the suggestions were made from (fields + protocol documents). Unchanged = not asked again.
    input_key: str = ""


class EditCheckNote(CamelModel):
    """An edit check of the source system (ProCTTH `editChecks`) kept as plain context: its expression is read by the AI, never executed."""
    id: str
    name: str = ""
    question_ids: list[str] = Field(default_factory=list)
    expression: str = ""
    message: Optional[str] = None


class FormDef(CamelModel):
    id: str
    title: str
    description: Optional[str] = None
    sections: list[FormSection] = Field(default_factory=list)
    status: FormStatus = "draft"
    created_by: str
    created_at: str
    updated_at: str
    # Study-setup admin can require the filler to attach a source document
    # (photo/PDF of the underlying record) before a submission on this form
    # can be finalized. Enforced client-side at submit time and available for
    # CRA's later AI-SDV pass on the same document.
    require_source_document: bool = False
    consistency_rules: list[ConsistencyRule] = Field(default_factory=list)
    rules_proposal: Optional[RulesProposalInfo] = None
    # Protocol documents selected for the WHOLE form (ids of uploaded documents). The AI suggester reads them to write the
    # entry hint under each field; a question's own aiChecker.knowledgeBaseIds, when set, wins for that question.
    protocol_document_ids: list[str] = Field(default_factory=list)
    edit_checks: list[EditCheckNote] = Field(default_factory=list)      # the source system's edit checks, as context for the AI

    @model_validator(mode="after")
    def _one_protocol_for_the_whole_form(self):
        """ONE protocol document is selected for the FORM (not per question). When it is set it is the knowledge base of every
        question, whatever an older form still carries on a question: no field can be left pointing at a deleted or re-uploaded
        document. A form without `protocolDocumentIds` keeps its question-level ids (older forms)."""
        ids = list(dict.fromkeys(i for i in (self.protocol_document_ids or []) if i))
        if len(ids) > 1:
            raise ValueError("Select ONE protocol document for the form (protocolDocumentIds has %d)." % len(ids))
        self.protocol_document_ids = ids
        if ids:
            for section in self.sections:
                for q in section.questions:
                    if list(q.ai_checker.knowledge_base_ids) != ids:
                        q.ai_checker = q.ai_checker.model_copy(update={"knowledge_base_ids": ids})
        return self
    # Denormalized display-only field — populated on read by submissions.py
    # (via form_repo + user_repo), never persisted. Lets the submissions list
    # show "created by" without a second round-trip.
    created_by_name: Optional[str] = None


# ---- Submissions ----
SubmissionStatus = Literal[
    "in_progress",
    "submitted",
    "under_review",
    "query_pending",
    "query_sent",
    "resolved",
    "cda_reconciled",
]


class Answer(CamelModel):
    question_id: str
    value: Union[str, list[str], None] = None
    file_refs: Optional[list[str]] = None


class Submission(CamelModel):
    id: str
    form_id: str
    form_version_title: str
    customer_id: str
    answers: list[Answer] = Field(default_factory=list)
    status: SubmissionStatus = "in_progress"
    created_at: str
    submitted_at: Optional[str] = None
    # Denormalized display-only fields — populated on read by submissions.py
    # (via user_repo/form_repo), never persisted. Fixes the "who submitted
    # this / who made this form" gap in the submissions list.
    submitted_by_name: Optional[str] = None
    form_created_by_name: Optional[str] = None


# ---- AI Checker results ----
CheckStatus = Literal[
    "NO_ISSUE",
    "POTENTIAL_ISSUE",
    "CONFIRMED_ISSUE",
    "QUERY_REQUIRED",
    "INSUFFICIENT_INFORMATION",
]


Severity = Literal["LOW", "MEDIUM", "HIGH"]


class Evidence(CamelModel):
    document: str
    document_id: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    snippet: Optional[str] = None
    protocol_version: Optional[str] = None
    # Set when this evidence is a structured protocol rule (not just a similar passage).
    rule_id: Optional[str] = None
    verified: Optional[bool] = None
    # ---- provenance of a retrieved passage (audit trail) ----
    chunk_id: Optional[str] = None
    document_sha256: Optional[str] = None
    coverage: Optional[float] = None          # share of the question's terms found in the passage (0-1)
    # The exact text the model was shown for this passage (not serialised: used by the guardrails only).
    shown: Optional[str] = Field(default=None, exclude=True)


class AICheckResult(CamelModel):
    id: str
    submission_id: str
    question_id: str
    status: CheckStatus
    confidence: float
    reason: str
    evidence: list[Evidence] = Field(default_factory=list)
    suggested_query: Optional[str] = None
    severity: Optional[Severity] = None
    model: str
    created_at: str
    # Populated so repeated identical answers can be served from cache
    # instead of re-invoking the LLM — see services/ai_checker.py's cache
    # short-circuit and services/rejection_history.py's hashing.
    entered_value_hash: Optional[str] = None
    reused_from_cache: bool = False
    # Set when a deterministic rule produced this result.
    rule_id: Optional[str] = None
    involved_field_ids: list[str] = Field(default_factory=list)
    # ---- v5 standardized result (all optional: results stored before v5 still load) ----
    # PASS | FAIL | NEEDS_REVIEW | UNABLE_TO_VERIFY | NOT_APPLICABLE. `status` above stays as the
    # legacy projection of this value so existing screens and APIs keep working.
    verdict: Optional[str] = None
    validation_layer: Optional[str] = None
    field_name: Optional[str] = None
    entered_value: Optional[str] = None
    severity_label: Optional[str] = None            # MAJOR | MINOR (from clinical impact, never confidence)
    confidence_basis: Optional[str] = None          # computed_in_code | model_estimate | calibrated_from_evidence
    protocol_reference: Optional[dict] = None
    related_fields: list[dict] = Field(default_factory=list)
    findings: list[dict] = Field(default_factory=list)   # every independent finding on this field
    query_eligible: bool = False
    rule_verified: bool = False
    exception_documented: bool = False
    guardrail_notes: list[str] = Field(default_factory=list)
    rules_evaluated: list[dict] = Field(default_factory=list)
    evidence_notes: list[str] = Field(default_factory=list)   # conflicting / incomplete evidence
    rule_pack: Optional[str] = None
    # FOUND | PARTIAL | INCOMPLETE | NONE | CONFLICTING (how good the protocol evidence behind a model verdict was)
    evidence_status: Optional[str] = None
    # Who raises this kind of query: the AI Checker works like a Clinical Data Associate (CDA); source-data verification is the CRA's.
    raised_by: Optional[str] = None
    # CDA query type for an issue ("Missing data query", "Out-of-range value query", "Protocol compliance query", ...).
    query_category: Optional[str] = None
    # "protocol" = checked against protocol text; "general" = no protocol text was found/attached: the entry was reviewed on its own merits.
    review_mode: Optional[str] = None
    # Audit bundle: request id, prompt hash, model + digest, seed, retrieved chunk ids/scores, raw-output hash.
    trace: Optional[dict] = None
    # HMAC issued by the API so a returned verdict cannot be forged when the caller sends it back for reuse.
    integrity: Optional[str] = None
    # ---- P0: what this verdict was computed from, so a stale verdict can be detected ----
    # {"answers": <hash of this field + the fields it depends on>, "context": <hash of protocol pack
    #  versions, rule set, form configuration, prompt version>, "deps": [question ids]}
    fingerprint: Optional[dict] = None
    # Computed on read (never trusted from storage): the inputs changed after this verdict was made.
    stale: bool = False
    stale_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _no_query_without_a_finding(self):
        """A result that is not an actionable finding can never carry a query, a severity or query
        eligibility. This is what makes "PASS + recommended query" impossible to represent, including
        for results stored by older versions."""
        actionable = (self.verdict in ("FAIL", "NEEDS_REVIEW")) if self.verdict is not None \
            else self.status in ("POTENTIAL_ISSUE", "CONFIRMED_ISSUE", "QUERY_REQUIRED")
        legacy_review = self.verdict is None and self.status == "INSUFFICIENT_INFORMATION" and bool(self.suggested_query)
        if not actionable and not legacy_review:
            self.suggested_query = None
            self.query_eligible = False
            self.severity = None
            self.severity_label = None
        return self


class VectorChunk(CamelModel):
    id: str
    document_id: str
    document_name: str
    page: Optional[int] = None
    section: Optional[str] = None
    text: str
    embedding: list[float]
    embedding_model: Optional[str] = None      # the model that made `embedding`: vectors of different models are never compared
    document_sha256: Optional[str] = None
    document_version: Optional[str] = None
    protocol_number: Optional[str] = None
    effective_date: Optional[str] = None


class ExtractedField(CamelModel):
    """
    One key-value pair pulled out of a source document by the LLM — the
    schema is intentionally flexible (just a name + value) rather than a
    fixed set of properties, because a source document can be any kind of
    clinical/compliance report (pregnancy screening, lab panel, intake form,
    etc.) with completely different fields each time. This is what makes the
    extraction usable for "any structure of any clinical report" rather than
    one hardcoded document type.
    """

    field_name: str
    value: str  # exactly as extracted; never normalised in place
    section: Optional[str] = None  # nearest heading / table row label, if the extractor gave one
    page: Optional[int] = None


class MappingProposal(CamelModel):
    """The AI's proposal of which source field is the same item as a form field.
    A proposal only: code (source_mapping.resolve) still validates it."""

    question_id: str
    source_field_name: Optional[str] = None
    source_value_found: Optional[str] = None
    confidence: float = 0.0
    note: str = ""


# NOT_FOUND_IN_SOURCE = missing in source; UNCLEAR = unreadable scan. The rest are
# the explicit "cannot decide" outcomes: nothing is forced into MATCH/MISMATCH.
ReconciliationVerdict = Literal[
    "MATCH", "MISMATCH", "NOT_FOUND_IN_SOURCE", "UNCLEAR",
    "MISSING_IN_SUBMISSION", "AMBIGUOUS", "NOT_COMPARABLE", "NEEDS_MAPPING_REVIEW",
]


class ReconciliationFieldResult(CamelModel):
    question_id: str
    question_title: str
    submitted_value: str
    source_value_found: Optional[str] = None
    verdict: ReconciliationVerdict
    confidence: float
    note: str
    # Provenance: which source field this was compared with, and how.
    source_field_name: Optional[str] = None
    source_original: Optional[str] = None  # the source value exactly as extracted
    source_unit: Optional[str] = None
    mapping_status: Optional[str] = None
    mapping_confidence: Optional[float] = None
    comparison_basis: Optional[str] = None


# ---- AI suggester: the one-line entry hint shown under a field ----
SuggestionStatus = Literal["SUGGESTED", "NONE", "CONFLICTING", "UNAVAILABLE"]


class FieldSuggestion(CamelModel):
    """A short, protocol-grounded hint for the investigator ("Visit window: 7 days either side of Day 1 (Protocol v2.0, p.16)").
    Only `SUGGESTED` carries `text`. NONE = the protocol says nothing about this field; CONFLICTING = several versions of the
    protocol are selected; UNAVAILABLE = the model could not run. A hint is never invented: it is dropped unless its quote exists
    verbatim in the passage the model was shown and every figure in it is in that quote."""
    question_id: str
    status: SuggestionStatus
    text: Optional[str] = None
    citation: Optional[str] = None
    quote: Optional[str] = None
    document: Optional[str] = None
    document_id: Optional[str] = None
    page: Optional[int] = None
    protocol_version: Optional[str] = None
    evidence_status: Optional[str] = None
    source: Optional[str] = None            # "protocol" = from the protocol text; "form" = from the field's own setup (unit, range, options, instructions)
    note: Optional[str] = None
    model: Optional[str] = None
    generated_at: str
    fingerprint: Optional[str] = None       # hash of what the hint was made from (documents' sha256, field wording, version)
