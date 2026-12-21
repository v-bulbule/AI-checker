from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile

from ai_service.sdv import pipeline as sdv
from ai_api.context import AppContext
from ai_api.deps import get_ctx, heavy, sid
from ai_api.errors import ApiError
from ai_api.routers.documents import save_upload
from ai_service.sdv.pipeline import DocumentReading, StoredMapping
from ai_service.sdv.text_fields import merge_fields
from ai_api.schemas import (
    DraftedQuery, ExtractFieldsRequest, ExtractFieldsResponse, MappingIn, MappingRequest, MappingResponse, ReconcileRequest,
    ReconcileResponse, SdvExtractResult, SdvJobOut,
)
from ai_api.security import Principal
from ai_api.storage import JobRecord

log = logging.getLogger("ai_api")
router = APIRouter(prefix="/v1/sdv", tags=["AI SDV (source document check)"])

IMAGE_TYPES = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".tif": "image/tiff", ".tiff": "image/tiff"}
_sem: asyncio.Semaphore | None = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def out(j: JobRecord) -> SdvJobOut:
    return SdvJobOut(id=j.id, status=j.status, stage=j.stage, filename=j.filename, created_at=j.created_at, updated_at=j.updated_at,
                     error=j.error, result=SdvExtractResult(**j.result) if j.result else None)


async def run_job(ctx: AppContext, job_id: str, path: str, mime: str, mode: str, previous: dict | None = None, extract: bool = True) -> None:
    global _sem
    if _sem is None:
        _sem = asyncio.Semaphore(max(1, ctx.settings.sdv_max_concurrent_jobs))
    import pathlib
    try:
        async with _sem:
            ctx.jobs.save(ctx.jobs.get(job_id).model_copy(update={"status": "processing", "stage": "ocr", "updated_at": now()}))
            if mode == "vision" and previous:
                prev = DocumentReading(previous.get("text", ""), int(previous.get("reliability") or 0), previous.get("method") or "ocr_image",
                                       bool(previous.get("handwritingSuspected")), list(previous.get("warnings") or []))
                reading = await sdv.read_document(path, mime, "vision", prev)
            else:
                first = await sdv.read_document(path, mime, "ocr" if mode == "ocr" else "auto")
                reading = await sdv.read_document(path, mime, "vision", first) if mode == "vision" else first
            fields, how = [], ""
            if extract:
                ctx.jobs.save(ctx.jobs.get(job_id).model_copy(update={"stage": "extracting_fields", "updated_at": now()}))
                fields, how = await sdv.extract_fields(reading.text)
            result = SdvExtractResult(ocr_text=reading.text, reliability_percent=reading.reliability, extraction_method=reading.method,
                                      handwriting_suspected=reading.handwriting_suspected, warnings=reading.warnings,
                                      extracted_fields=fields, fields_read_by=how, timings=reading.timings)
            ctx.jobs.save(ctx.jobs.get(job_id).model_copy(update={"status": "done", "stage": None, "updated_at": now(),
                                                                  "result": result.model_dump(by_alias=True)}))
    except Exception as e:  # noqa: BLE001
        log.exception("sdv job %s failed", job_id)
        ctx.jobs.save(ctx.jobs.get(job_id).model_copy(update={"status": "failed", "stage": None, "updated_at": now(),
                                                              "error": f"{type(e).__name__}: {str(e)[:300]}"}))
    finally:
        pathlib.Path(path).unlink(missing_ok=True)      # the source document is not kept after reading


@router.post("/jobs", response_model=SdvJobOut, status_code=202, summary="Read a source document (OCR, optional vision model)",
             description="Upload a PDF or image. Reading runs in the background; poll `GET /v1/sdv/jobs/{id}`. `mode`: `auto` (OCR, vision model only "
                         "if handwriting/poor scan is detected), `ocr` (re-scan with enhancement), `vision` (force the vision model, e.g. MedGemma). "
                         "The uploaded file is deleted after reading.")
async def create_job(file: UploadFile = File(...), mode: Literal["auto", "ocr", "vision"] = Form("auto"),
                     previous: Optional[str] = Form(default=None, description="JSON of an earlier reading {text, reliability, method, handwritingSuspected, warnings}; with mode=vision the OCR step is skipped."),
                     extract: bool = Form(default=True, description="false = only read the text; call /v1/sdv/extract-fields yourself."),
                     who: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    if importlib.util.find_spec("paddleocr") is None:
        raise ApiError(503, "ocr_unavailable", "OCR is not installed on this server (install the `ocr` extra / build the image with INSTALL_OCR=true).")
    if mode == "vision" and not sdv.vision_available():
        raise ApiError(409, "vision_not_configured", "No vision model is configured. Set OCR_VISION_MODEL (and OCR_VISION_PROVIDER) in .env.")
    prev = None
    if previous:
        try:
            prev = json.loads(previous)
            assert isinstance(prev, dict)
        except Exception:  # noqa: BLE001
            raise ApiError(422, "invalid_previous", "`previous` must be a JSON object.") from None
    name = (file.filename or "document").replace("\\", "/").split("/")[-1]
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in IMAGE_TYPES:
        raise ApiError(415, "unsupported_type", f"Allowed types: {', '.join(IMAGE_TYPES)}")
    job_id = uuid.uuid4().hex
    dest = ctx.root / "uploads" / f"sdv-{job_id}{ext}"
    await save_upload(file, dest, ctx.settings.max_upload_mb * 1024 * 1024)
    job = ctx.jobs.save(JobRecord(id=job_id, filename=name, mime_type=IMAGE_TYPES[ext], created_at=now(), updated_at=now(), owner=who.name))
    task = asyncio.create_task(run_job(ctx, job_id, str(dest), IMAGE_TYPES[ext], mode, prev, extract))
    ctx.background.add(task)
    task.add_done_callback(ctx.background.discard)
    return out(job)


@router.get("/jobs/{job_id}", response_model=SdvJobOut, summary="Status and result of a reading job")
def get_job(job_id: str, who: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    j = ctx.jobs.get(sid(job_id))
    if not j or (j.owner and j.owner != who.name and who.scope != "admin"):
        raise ApiError(404, "job_not_found", "No such job.")
    return out(j)


@router.post("/extract-fields", response_model=ExtractFieldsResponse, summary="Read key-value fields from OCR text",
             description="`forceLlm=true` always asks the model. `previousFields` are merged into the result so a re-read never loses a field.")
async def extract_fields(body: ExtractFieldsRequest, _: Principal = Depends(heavy)):
    fields, how = await sdv.extract_fields(body.ocr_text, force_llm=body.force_llm, only_labels=body.only_labels or None)
    if body.previous_fields:
        fields = merge_fields(fields, body.previous_fields)
    return ExtractFieldsResponse(fields=fields, how=how)


@router.post("/mapping", response_model=MappingResponse, summary="Propose which source field matches which form question",
             description="Store `proposals`, `key` and `status` and send them back to /v1/sdv/reconcile as `storedMapping`.")
async def mapping(body: MappingRequest, _: Principal = Depends(heavy)):
    questions = [q for q in sdv.mappable_questions(body.form) if not body.question_ids or q.id in body.question_ids]
    res = await sdv.compute_mapping(questions, body.extracted_fields)
    return MappingResponse(proposals=res.proposals, key=sdv.mapping_key(questions, body.extracted_fields), status=sdv.mapping_status(res),
                           by_code=res.by_code, by_llm=res.by_llm, complete=res.complete, error=res.error, seconds=res.seconds)


@router.post("/reconcile", response_model=ReconcileResponse, summary="Compare submitted values with a source document",
             description="Send the `ocrText` / `extractedFields` returned by a job together with the form and submission. Verdicts are decided in code; "
                         "the model only proposes which source label matches which question.")
async def reconcile(body: ReconcileRequest, _: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    questions = [q for s in body.form.sections for q in s.questions]
    answers = {a.question_id: a.value for a in body.submission.answers}
    outcome = await sdv.reconcile(questions=questions, answers=answers, ocr_text=body.ocr_text, extracted_fields=body.extracted_fields,
                                  reliability_percent=body.reliability_percent, handwriting_suspected=body.handwriting_suspected,
                                  stored_mapping=(StoredMapping(body.stored_mapping.status, body.stored_mapping.key, list(body.stored_mapping.proposals))
                                                  if body.stored_mapping else None), confirmed_labels={k: set(v) for k, v in body.confirmed_labels.items()}, form=body.form,
                                  only_question_ids=set(body.question_ids) or None)
    questions = [q for q in questions if not body.question_ids or q.id in body.question_ids]
    titles = {q.id: q.title for q in questions}
    drafted: list[DraftedQuery] = []
    if outcome.reliable:
        for f in outcome.fields:
            text = sdv.draft_query_text(f, titles.get(f.question_id, f.question_title))
            if text:
                drafted.append(DraftedQuery(question_id=f.question_id, text=text, severity="HIGH" if f.verdict == "MISMATCH" else "MEDIUM"))
    new_mapping = (MappingIn(status=outcome.new_mapping_status, key=outcome.new_mapping_key, proposals=outcome.new_mapping)
                   if outcome.new_mapping is not None else None)
    return ReconcileResponse(fields=outcome.fields, drafted_queries=drafted, reliable=outcome.reliable, model=outcome.model,
                             extracted_fields=outcome.extracted_fields, extraction_retried=outcome.extraction_retried,
                             new_mapping=new_mapping, mapping_error=outcome.mapping_error)
