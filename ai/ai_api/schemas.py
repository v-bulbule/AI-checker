"""Request / response bodies of the HTTP API. JSON is camelCase; Python is snake_case (either is accepted on input)."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import Field

from ai_service.contracts import (
    FieldSuggestion,
    AICheckResult, CamelModel, ConsistencyRule, Evidence, ExtractedField, FormDef, MappingProposal, ReconciliationFieldResult, Submission,
)
from ai_api.adapters.proctth import ConversionResult, ConvertOptions


# ---- system ---------------------------------------------------------------------------------------------------
class HealthResponse(CamelModel):
    status: Literal["ok"] = "ok"
    version: str
    time: str


class CheckStatus(CamelModel):
    ok: bool
    detail: str = ""


class ReadyResponse(CamelModel):
    status: Literal["ready", "degraded"]
    checks: dict[str, CheckStatus]


class VersionResponse(CamelModel):
    version: str
    prompt_version: str
    environment: str


# ---- AI Check -------------------------------------------------------------------------------------------------
class Rejection(CamelModel):
    """A reviewer's earlier rejection, kept by the caller. Honoured only while the situation and context are unchanged."""
    question_id: str
    value_hash: str = Field(description="`valueHash` stored when the rejection was recorded.")
    context_fingerprint: Optional[str] = None
    signature: Optional[str] = Field(default=None, description="HMAC the backend computes with AI_RESULT_SIGNING_KEY: see ai_api/integrity.py. Unsigned rejections are ignored when a key is configured (always in production).")


class CheckFieldRequest(CamelModel):
    form: FormDef
    submission: Submission
    question_id: str = Field(description="The question to check. Its `aiChecker.enabled` must be true.")
    previous_results: list[AICheckResult] = Field(default_factory=list, description="Earlier verdicts for this question, so an unchanged answer can reuse one.")
    rejections: list[Rejection] = Field(default_factory=list, description="Earlier reviewer rejections for this form.")


class CheckSubmissionRequest(CamelModel):
    form: FormDef
    submission: Submission
    question_ids: Optional[list[str]] = Field(default=None, description="Only these questions. Omit = every AI-enabled question.")
    include_form_level: bool = Field(default=True, description="Also run the code-only form checks (required, type, range, options, dates) on questions that are NOT AI-enabled.")
    previous_results: list[AICheckResult] = Field(default_factory=list)
    rejections: list[Rejection] = Field(default_factory=list)


class FormLevelFinding(CamelModel):
    question_id: str
    field_name: str
    verdict: str
    layer: str
    rule_id: Optional[str] = None
    severity_label: Optional[str] = None
    entered_value: Optional[str] = None
    reason: str
    suggested_query: Optional[str] = None


class SkippedQuestion(CamelModel):
    question_id: str
    reason: str


class Coverage(CamelModel):
    """What was and was not looked at, so 'no findings' can never be mistaken for 'everything was checked'."""
    total_questions: int
    ai_enabled: int
    checked_by_ai: int
    checked_in_code_only: int
    not_checked: int
    required_blank: int
    warnings: list[str] = Field(default_factory=list)


class CheckSubmissionResponse(CamelModel):
    results: list[AICheckResult]
    form_level: list[FormLevelFinding] = Field(default_factory=list)
    summary: dict[str, int] = Field(description="Number of AI results per verdict.")
    coverage: Coverage
    skipped: list[SkippedQuestion] = Field(default_factory=list)
    duration_ms: int


class ProctthCheckRequest(CamelModel):
    proctth_form: dict[str, Any] = Field(description="The ProCTTH form export (the JSON with `fields`).")
    form_values: dict[str, Any] = Field(default_factory=dict, description="Saved values keyed by ProCTTH field id.")
    options: ConvertOptions = Field(default_factory=ConvertOptions)
    submission_id: str = "proctth-submission"
    submitted_at: Optional[str] = Field(default=None, description="ISO time of submission; used by 'date not in the future' rules. Default: now.")
    question_ids: Optional[list[str]] = None
    include_form_level: bool = True
    field_id: Optional[str] = Field(default=None, description="The ProCTTH field id the user triggered the check on. ONLY this field (all its matrix rows) is checked: no other field is sent to the model.")


class ProctthCheckResponse(CheckSubmissionResponse):
    conversion_warnings: list[str] = Field(default_factory=list)
    field_map: list[dict] = Field(default_factory=list)


class StaleRequest(CamelModel):
    form: FormDef
    submission: Submission
    results: list[AICheckResult]
    rejections: list[Rejection] = Field(default_factory=list)
    legacy_is_stale: bool = Field(default=True, description="Treat verdicts without a stored fingerprint as stale (annotate only).")


class StaleResponse(CamelModel):
    stale: dict[str, list[str]] = Field(description="question id -> why the earlier verdict is out of date")


class AnnotateResponse(CamelModel):
    results: list[AICheckResult] = Field(description="The same results with `stale` and `staleReasons` filled in.")


class RevalidateResponse(CamelModel):
    results: list[AICheckResult]
    skipped: dict[str, str] = Field(default_factory=dict)


# ---- forms ----------------------------------------------------------------------------------------------------
class ValidateFormRequest(CamelModel):
    form: FormDef


class ValidateFormResponse(CamelModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)


class ProposeRulesRequest(CamelModel):
    form: FormDef


class ProposeRulesResponse(CamelModel):
    rules: list[ConsistencyRule]
    notes: list[str] = Field(default_factory=list)


class ConvertProctthRequest(CamelModel):
    proctth_form: dict[str, Any]
    form_values: Optional[dict[str, Any]] = None
    options: ConvertOptions = Field(default_factory=ConvertOptions)


ConvertProctthResponse = ConversionResult


# ---- documents (protocol knowledge base) ------------------------------------------------------------------------
class DocumentOut(CamelModel):
    id: str
    filename: str
    mime_type: str
    size_bytes: int
    status: Literal["processing", "indexed", "indexed_partial", "failed"]
    chunk_count: int = 0
    uploaded_at: str
    error: Optional[str] = None
    sha256: Optional[str] = None
    protocol_number: Optional[str] = None
    protocol_version: Optional[str] = None
    effective_date: Optional[str] = None
    superseded: bool = False
    unread_pages: Optional[list[int]] = Field(default=None, description="Pages with no readable text. Present when status is indexed_partial: checks against this document cannot be reported as complete.")


class SearchRequest(CamelModel):
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResponse(CamelModel):
    context: str
    passages: list[Evidence]


# ---- AI-SDV ---------------------------------------------------------------------------------------------------
class SdvExtractResult(CamelModel):
    ocr_text: str
    reliability_percent: int
    extraction_method: str
    handwriting_suspected: bool
    warnings: list[str] = Field(default_factory=list)
    extracted_fields: list[ExtractedField] = Field(default_factory=list)
    fields_read_by: str = ""
    timings: dict[str, float] = Field(default_factory=dict)


class SdvJobOut(CamelModel):
    id: str
    status: Literal["queued", "processing", "done", "failed"]
    stage: Optional[str] = None
    filename: str
    created_at: str
    updated_at: str
    error: Optional[str] = None
    result: Optional[SdvExtractResult] = None


class MappingIn(CamelModel):
    status: Optional[str] = None
    key: Optional[str] = None
    proposals: list[MappingProposal] = Field(default_factory=list)


class ExtractFieldsRequest(CamelModel):
    ocr_text: str
    force_llm: bool = False
    only_labels: list[str] = Field(default_factory=list, description="Field-level SDV: read ONLY these source labels (the form field titles being verified). The text around each label is cut out first, so the model reads a few lines instead of the whole page.")
    previous_fields: list[ExtractedField] = Field(default_factory=list, description="Merged into the result so a re-read never loses a field.")


class ExtractFieldsResponse(CamelModel):
    fields: list[ExtractedField]
    how: str


class MappingRequest(CamelModel):
    form: FormDef
    extracted_fields: list[ExtractedField]
    question_ids: list[str] = Field(default_factory=list, description="Field-level SDV: match only these questions (empty = every field).")


class MappingResponse(CamelModel):
    proposals: list[MappingProposal]
    key: str
    status: str
    by_code: int = 0
    by_llm: int = 0
    complete: bool = True
    error: Optional[str] = None
    seconds: float = 0.0


class ReconcileRequest(CamelModel):
    form: FormDef
    submission: Submission
    ocr_text: str
    extracted_fields: list[ExtractedField] = Field(default_factory=list)
    reliability_percent: Optional[int] = None
    handwriting_suspected: bool = False
    confirmed_labels: dict[str, list[str]] = Field(default_factory=dict, description="question id -> source labels a reviewer confirmed for it")
    stored_mapping: Optional[MappingIn] = Field(default=None, description="The mapping returned by /v1/sdv/mapping or an earlier reconcile; reused when still valid.")
    question_ids: list[str] = Field(default_factory=list, description="Field-level SDV: reconcile ONLY these questions (empty = every answered field).")


class DraftedQuery(CamelModel):
    raised_by: str = "CRA"                          # source data verification is the CRA's task (the AI Checker's queries are the CDA's)
    category: str = "Source data verification (SDV) query"
    question_id: str
    text: str
    severity: Literal["HIGH", "MEDIUM"]


class ReconcileResponse(CamelModel):
    fields: list[ReconciliationFieldResult]
    drafted_queries: list[DraftedQuery] = Field(default_factory=list)
    reliable: bool
    model: str
    extracted_fields: list[ExtractedField] = Field(default_factory=list)
    extraction_retried: bool = False
    new_mapping: Optional[MappingIn] = Field(default=None, description="Set when a mapping was (re)computed: store it and send it back next time.")
    mapping_error: Optional[str] = None


# ---- chat -----------------------------------------------------------------------------------------------------
class ChatHistoryItem(CamelModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(CamelModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[ChatHistoryItem] = Field(default_factory=list, max_length=40)
    document_ids: list[str] = Field(default_factory=list, description="Protocol documents the assistant may search.")
    role: str = Field(default="user", max_length=40)


class ChatResponse(CamelModel):
    reply: str
    sources: list[Evidence] = Field(default_factory=list)


# ---- models ---------------------------------------------------------------------------------------------------
class VisionConfig(CamelModel):
    enabled: bool
    mode: str
    provider: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    own_server: bool = False


class ModelConfigResponse(CamelModel):
    llm_provider: str
    llm_model: str
    llm_base_url: str
    temperature: float
    context_window: int
    max_output_tokens: int
    embedding_provider: str
    embedding_model: str
    vision: VisionConfig
    ocr_detection_model: str
    ocr_recognition_model: str
    langsmith_tracing: bool


class ModelProbeResponse(CamelModel):
    reachable: bool
    models: list[str] = Field(default_factory=list)
    detail: str = ""
    context_window_reported: Optional[int] = None


class MetricsResponse(CamelModel):
    metrics: dict[str, Any]


class SuggestFormRequest(CamelModel):
    form: FormDef = Field(description="The form being published. `protocolDocumentIds` (or each question's `aiChecker.knowledgeBaseIds`) selects the protocol the hints are written from.")
    submission: Optional[Submission] = Field(default=None, description="Optional current answers: makes the hints dynamic (a rule that depends on an entered value says so).")
    question_ids: Optional[list[str]] = Field(default=None, description="Only these fields. Omit = every field of the form.")


class SuggestFieldRequest(CamelModel):
    form: FormDef
    question_id: str
    submission: Optional[Submission] = None


class SuggestFormResponse(CamelModel):
    form_id: str
    generated_at: str
    protocol_documents: list[dict] = Field(default_factory=list, description="[{id, sha256}] the hints were made from: store with the published form version; regenerate when it changes.")
    suggestions: list[FieldSuggestion]
    counts: dict[str, int] = Field(default_factory=dict)


class SuggestProctthRequest(CamelModel):
    proctth_form: dict[str, Any] = Field(description="The ProCTTH form template JSON, exactly as exported ({formValues, fields, rules, editChecks}).")
    form_values: dict[str, Any] = Field(default_factory=dict, description="Optional saved values keyed by ProCTTH field id: makes a hint dynamic.")
    options: ConvertOptions = Field(default_factory=ConvertOptions, description="`knowledgeBaseIds`: the ONE protocol document of the form. `title`: the form/visit name.")
    field_id: Optional[str] = Field(default=None, description="Only this ProCTTH field (all its matrix rows). Omit = every field of the form.")
    field_ids: Optional[list[str]] = None


class SuggestProctthResponse(CamelModel):
    form_id: str
    generated_at: str
    by_field_id: dict[str, list[FieldSuggestion]] = Field(description="ProCTTH field id -> its hint(s) (a matrix field has one per row).")
    suggestions: list[FieldSuggestion]
    counts: dict[str, int] = Field(default_factory=dict)
    conversion_warnings: list[str] = Field(default_factory=list)
