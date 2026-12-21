"""AI suggester endpoints: protocol-grounded entry hints under each field.

Typical use: when the backend PUBLISHES a study/form it calls POST /v1/suggest/form once and stores `suggestions` with the
published version (the UI shows `text` + `citation` under each field). While data is being entered the UI may call
POST /v1/suggest/field with the current answers to refresh one hint dynamically."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from ai_service.contracts import FieldSuggestion
from ai_service.suggester import suggest_for_field, suggest_for_form
from ai_api.context import AppContext, StatelessCheckerHost
from ai_api.deps import get_ctx, heavy
from ai_api.errors import ApiError
from ai_api.schemas import SuggestFieldRequest, SuggestFormRequest, SuggestFormResponse
from ai_api.security import Principal

router = APIRouter(prefix="/v1/suggest", tags=["AI Suggester"])


@router.post("/form", response_model=SuggestFormResponse, summary="Entry hints for every field of a form (call on publish)",
             description="Reads the protocol document(s) selected for the form and returns one short, cited hint per field where the protocol states a requirement. "
                         "Fields the protocol says nothing about get status NONE (no hint). Hints are never invented: each is verified against the protocol passage it quotes.")
async def suggest_form(body: SuggestFormRequest, who: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    questions = {q.id for s in body.form.sections for q in s.questions}
    unknown = [i for i in (body.question_ids or []) if i not in questions]
    if unknown:
        raise ApiError(422, "unknown_question", f"Unknown question id(s): {', '.join(unknown)}")
    host = StatelessCheckerHost(ctx, who.name)
    items = await suggest_for_form(body.form, host, submission=body.submission, question_ids=body.question_ids,
                                   concurrency=max(1, ctx.settings.check_batch_concurrency))
    ids = sorted({i for s in body.form.sections for q in s.questions for i in (q.ai_checker.knowledge_base_ids or body.form.protocol_document_ids)})
    docs = [{"id": d["id"], "sha256": d.get("sha256"), "version": d.get("version"), "status": d.get("status")} for d in host.describe_documents(ids)]
    return SuggestFormResponse(form_id=body.form.id, generated_at=datetime.now(timezone.utc).isoformat(), protocol_documents=docs,
                               suggestions=items, counts=dict(Counter(i.status for i in items)))


@router.post("/field", response_model=FieldSuggestion, summary="Refresh the hint of one field with the current answers")
async def suggest_field(body: SuggestFieldRequest, who: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    q = next((q for s in body.form.sections for q in s.questions if q.id == body.question_id), None)
    if q is None:
        raise ApiError(404, "question_not_found", "Question not found.")
    return await suggest_for_field(body.form, q, StatelessCheckerHost(ctx, who.name), submission=body.submission)
