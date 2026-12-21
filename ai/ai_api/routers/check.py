from __future__ import annotations

import asyncio
import time
from collections import Counter
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from ai_service.checker import revalidation
from ai_service.checker.ai_checker import run_ai_check
from ai_service.contracts import AICheckResult, FormDef, Submission
from ai_service.validation.builders import blank
from ai_service.validation.form_rules import FormView, validate_form_level
from ai_api.adapters import proctth
from ai_api.context import AppContext, StatelessCheckerHost
from ai_api.deps import get_ctx, heavy, light
from ai_api.errors import ApiError
from ai_api.integrity import sign_result
from ai_api.schemas import (
    CheckFieldRequest, CheckSubmissionRequest, CheckSubmissionResponse, Coverage, FormLevelFinding, ProctthCheckRequest,
    ProctthCheckResponse, AnnotateResponse, RevalidateResponse, SkippedQuestion, StaleRequest, StaleResponse,
)
from ai_api.security import Principal

router = APIRouter(prefix="/v1/check", tags=["AI Check"])


async def check_one(ctx: AppContext, who: Principal, form: FormDef, submission: Submission, question_id: str,
                    previous=None, rejections=None) -> AICheckResult:
    try:
        res = await run_ai_check(form, submission, question_id, host=StatelessCheckerHost(ctx, who.name, previous, rejections),
                                 protocol_provider=ctx.protocol_text)
        key = ctx.settings.result_signing_key
        return res.model_copy(update={"integrity": sign_result(key, res)}) if key else res
    except TimeoutError as e:
        raise ApiError(504, "timeout", str(e)) from e
    except ValueError as e:
        msg = str(e)
        raise ApiError(404 if "not found" in msg.lower() else 422, "invalid_check_request", msg) from e


async def check_many(ctx: AppContext, who: Principal, form: FormDef, submission: Submission, question_ids: list[str] | None,
                     include_form_level: bool, previous=None, rejections=None) -> CheckSubmissionResponse:
    started = time.perf_counter()
    questions = {q.id: q for s in form.sections for q in s.questions}
    unknown = [i for i in (question_ids or []) if i not in questions]
    if unknown:
        raise ApiError(422, "unknown_question", f"Unknown question id(s): {', '.join(unknown)}")
    wanted = question_ids if question_ids is not None else list(questions)
    ai_ids = [i for i in wanted if questions[i].ai_checker.enabled]
    skipped: list[SkippedQuestion] = []
    sem = asyncio.Semaphore(max(1, ctx.settings.check_batch_concurrency))
    results: dict[str, AICheckResult] = {}

    async def one(qid: str):
        async with sem:
            try:
                results[qid] = await check_one(ctx, who, form, submission, qid, previous, rejections)
            except ApiError as e:
                skipped.append(SkippedQuestion(question_id=qid, reason=e.message))

    await asyncio.gather(*(one(i) for i in ai_ids))
    ordered = [results[i] for i in ai_ids if i in results]

    form_level: list[FormLevelFinding] = []
    code_only = [i for i in wanted if i not in ai_ids]
    if include_form_level and code_only:
        fl = validate_form_level(form, submission)
        values = {a.question_id: a.value for a in submission.answers}
        for qid in code_only:
            for f in fl.by_field.get(qid, []):
                if f.status == "PASS":
                    continue
                form_level.append(FormLevelFinding(
                    question_id=qid, field_name=f.field_name, verdict=f.status, layer=f.validation_layer, rule_id=f.rule_id,
                    severity_label=f.severity, entered_value=f.entered_value, reason=f.reason, suggested_query=f.suggested_query))
        del values
    view = FormView(form)
    values = {a.question_id: a.value for a in submission.answers}
    required_blank = sum(1 for i in wanted if view.effective_required(questions[i], values)[0] and blank(values.get(i)))
    checked_code = len(code_only) if include_form_level else 0
    not_checked = len(wanted) - len(ordered) - checked_code
    warnings: list[str] = []
    if not ai_ids:
        warnings.append("No question has the AI Checker enabled, so no AI Check ran; only code-based form checks were applied.")
    if not any(questions[i].ai_checker.knowledge_base_ids for i in ai_ids):
        warnings.append("No protocol document is linked to any checked question: protocol rules and retrieval did not run.")
    if not include_form_level and code_only:
        warnings.append(f"{len(code_only)} question(s) were not AI-enabled and form-level checks were switched off: they were not checked.")
    if skipped:
        warnings.append(f"{len(skipped)} question(s) could not be checked (see `skipped`).")
    if required_blank:
        warnings.append(f"{required_blank} required question(s) are blank.")
    summary = dict(Counter(r.verdict or "UNKNOWN" for r in ordered))
    return CheckSubmissionResponse(
        results=ordered, form_level=form_level, summary=summary, skipped=skipped,
        coverage=Coverage(total_questions=len(wanted), ai_enabled=len(ai_ids), checked_by_ai=len(ordered), checked_in_code_only=checked_code,
                          not_checked=max(0, not_checked), required_blank=required_blank, warnings=warnings),
        duration_ms=int((time.perf_counter() - started) * 1000))


@router.post("/field", response_model=AICheckResult, summary="Check one answer",
             description="Runs the full AI Check (code layers, rule packs, protocol retrieval, model) for one question. The question's `aiChecker.enabled` must be true.")
async def check_field(body: CheckFieldRequest, who: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    return await check_one(ctx, who, body.form, body.submission, body.question_id, body.previous_results, body.rejections)


@router.post("/submission", response_model=CheckSubmissionResponse, summary="Check a whole submission",
             description="Checks every AI-enabled question (or the listed ones) and runs the code-only form checks on the rest. "
                         "`coverage` says exactly what was and was not looked at.")
async def check_submission(body: CheckSubmissionRequest, who: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    return await check_many(ctx, who, body.form, body.submission, body.question_ids, body.include_form_level, body.previous_results, body.rejections)


@router.post("/proctth", response_model=ProctthCheckResponse, summary="Check a ProCTTH form export directly",
             description="Converts the ProCTTH form JSON and its saved values (see /v1/forms/convert/proctth) and checks the submission in one call.")
async def check_proctth(body: ProctthCheckRequest, who: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    try:
        conv = proctth.convert(body.proctth_form, body.form_values, body.options)
    except ValueError as e:
        raise ApiError(422, "invalid_proctth_form", str(e)) from e
    submission = Submission(id=body.submission_id, form_id=conv.form.id, form_version_title=conv.form.title, customer_id=who.name,
                            answers=conv.answers, status="submitted", created_at=datetime.now(timezone.utc).isoformat(),
                            submitted_at=body.submitted_at or datetime.now(timezone.utc).isoformat())
    question_ids, include_form_level = body.question_ids, body.include_form_level
    if body.field_id:
        # Field-level: the user triggered ONE field. Only that field (and its matrix rows) is checked; nothing else goes to the model.
        entry = next((m for m in conv.field_map if m.source_field_id == str(body.field_id)), None)
        if entry is None or not entry.question_ids:
            raise ApiError(422, "field_not_checkable", f"Field {body.field_id} was not found in the form, or it is a layout / computed field that is not checked.")
        question_ids, include_form_level = list(entry.question_ids), False
    res = await check_many(ctx, who, conv.form, submission, question_ids, include_form_level)
    return ProctthCheckResponse(**res.model_dump(), conversion_warnings=conv.warnings, field_map=[m.model_dump(by_alias=True) for m in conv.field_map])


@router.post("/stale", response_model=StaleResponse, summary="Which earlier verdicts are out of date",
             description="Send the stored results back with the CURRENT form and submission. A verdict is stale when its answers, protocol, rules or form configuration changed.",
             dependencies=[Depends(light)])
async def stale(body: StaleRequest, ctx: AppContext = Depends(get_ctx)):
    return StaleResponse(stale=revalidation.stale_questions(body.form, body.submission, body.results, protocol_provider=ctx.protocol_text))


@router.post("/annotate", response_model=AnnotateResponse, dependencies=[Depends(light)], summary="Mark each stored verdict stale or current",
             description="Returns the same results with `stale` / `staleReasons` computed now against the current form, submission, protocol and rules.")
async def annotate(body: StaleRequest, ctx: AppContext = Depends(get_ctx)):
    return AnnotateResponse(results=revalidation.annotate_stale(body.form, body.submission, body.results, protocol_provider=ctx.protocol_text,
                                                                legacy_is_stale=body.legacy_is_stale))


@router.post("/revalidate", response_model=RevalidateResponse, summary="Re-run only the stale fields")
async def revalidate(body: StaleRequest, who: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    async def run(qid: str):
        return await check_one(ctx, who, body.form, body.submission, qid, body.results, body.rejections)
    try:
        fresh, skipped = await revalidation.revalidate_stale(body.form, body.submission, body.results, run, protocol_provider=ctx.protocol_text)
    except ApiError:
        raise
    return RevalidateResponse(results=fresh, skipped=skipped)
