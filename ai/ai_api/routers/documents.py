from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile

from ai_api.context import AppContext
from ai_api.deps import get_ctx, heavy, light, sid
from ai_api.errors import ApiError
from ai_api.schemas import DocumentOut, SearchRequest, SearchResponse
from ai_api.security import Principal, require_admin
from ai_api.storage import DocumentRecord

log = logging.getLogger("ai_api")
router = APIRouter(prefix="/v1/documents", tags=["Protocol documents"])

ALLOWED = {".pdf": "application/pdf", ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
           ".txt": "text/plain", ".md": "text/markdown", ".csv": "text/csv", ".json": "application/json"}


def out(d: DocumentRecord) -> DocumentOut:
    return DocumentOut(id=d.id, filename=d.filename, mime_type=d.mime_type, size_bytes=d.size_bytes, status=d.status,
                       chunk_count=d.chunk_count, uploaded_at=d.uploaded_at, error=d.error, sha256=d.sha256,
                       protocol_number=d.protocol_number, protocol_version=d.protocol_version, effective_date=d.effective_date,
                       superseded=d.superseded, unread_pages=d.unread_pages)


async def save_upload(file: UploadFile, dest, max_bytes: int) -> int:
    size = 0
    with open(dest, "wb") as fh:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                fh.close()
                dest.unlink(missing_ok=True)
                raise ApiError(413, "file_too_large", f"File is larger than {max_bytes // (1024 * 1024)} MB.")
            fh.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise ApiError(422, "empty_file", "The uploaded file is empty.")
    return size


def sniff_ok(path, ext: str) -> bool:
    """The bytes must look like the extension says (an .exe renamed .pdf, or a binary named .txt, is refused)."""
    with open(path, "rb") as f:
        head = f.read(8192)
    if ext == ".pdf":
        return head.lstrip().startswith(b"%PDF-")
    if ext == ".docx":
        return head.startswith(b"PK\x03\x04")
    return b"\x00" not in head


async def index(ctx: AppContext, doc: DocumentRecord) -> None:
    try:
        res = await ctx.kb.ingest_ex(doc.id, doc.stored_path, doc.mime_type, doc.filename,
                                     protocol_version=doc.protocol_version, effective_date=doc.effective_date,
                                     expected_protocol_number=doc.declared_protocol_number)
        base = dict(chunk_count=res.chunks, sha256=res.sha256, protocol_number=res.protocol_number or doc.declared_protocol_number,
                    protocol_version=res.protocol_version, effective_date=res.effective_date)
        unread = sorted(res.report.get("empty_pages") or [])
        if res.chunks == 0:
            # Nothing readable (scanned / image-only, and OCR could not read it). NEVER "indexed": a check against it
            # would look like "not in the protocol" when the truth is "never read".
            ctx.documents.update(doc.id, status="failed", unread_pages=unread or None, **{**base, "chunk_count": 0},
                                 error="No readable text was found (scanned or image-only document?). Upload a text-based copy or install OCR.")
        elif unread:
            ctx.documents.update(doc.id, status="indexed_partial", unread_pages=unread, error=None, **base)
        else:
            ctx.documents.update(doc.id, status="indexed", unread_pages=None, error=None, **base)
    except Exception as e:  # noqa: BLE001
        log.exception("indexing failed for %s", doc.id)
        ctx.documents.update(doc.id, status="failed", error=f"{type(e).__name__}: {str(e)[:300]}")


@router.post("", response_model=DocumentOut, status_code=202, summary="Upload a protocol document (admin)",
             description="PDF, DOCX, TXT, MD, CSV or JSON (content is checked against the extension). Optional form fields: `documentId` (letters, digits, - and _), `protocolNumber` (the upload is REJECTED if the document says another protocol number), `protocolVersion`, `effectiveDate`. Indexing runs in the background: poll `GET /v1/documents/{id}` until `status` is `indexed` (all pages read), `indexed_partial` (some pages had no readable text: see `unreadPages`; checks against it cannot be reported as complete) or `failed`.")
async def upload(file: UploadFile = File(...), document_id: Optional[str] = Form(default=None, alias="documentId"),
                 protocol_number: Optional[str] = Form(default=None, alias="protocolNumber"),
                 protocol_version: Optional[str] = Form(default=None, alias="protocolVersion"),
                 effective_date: Optional[str] = Form(default=None, alias="effectiveDate"), who: Principal = Depends(require_admin), ctx: AppContext = Depends(get_ctx)):
    name = (file.filename or "document").replace("\\", "/").split("/")[-1]
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in ALLOWED:
        raise ApiError(415, "unsupported_type", f"Allowed types: {', '.join(ALLOWED)}")
    doc_id = sid(document_id) if document_id else uuid.uuid4().hex
    if document_id and ctx.documents.get(doc_id):
        raise ApiError(409, "document_exists", "A document with this id already exists.")
    dest = ctx.root / "uploads" / f"{doc_id}{ext}"
    size = await save_upload(file, dest, ctx.settings.max_upload_mb * 1024 * 1024)
    if not sniff_ok(dest, ext):
        dest.unlink(missing_ok=True)
        raise ApiError(415, "content_mismatch", f"The file content does not look like a {ext} file.")
    doc = ctx.documents.save(DocumentRecord(id=doc_id, filename=name, mime_type=ALLOWED[ext], size_bytes=size, stored_path=str(dest),
                                            uploaded_by=who.name, uploaded_at=datetime.now(timezone.utc).isoformat(),
                                            declared_protocol_number=(protocol_number or "").strip() or None,
                                            protocol_version=(protocol_version or "").strip() or None,
                                            effective_date=(effective_date or "").strip() or None))
    task = asyncio.create_task(index(ctx, doc))
    ctx.background.add(task)
    task.add_done_callback(ctx.background.discard)
    return out(doc)


@router.get("/{document_id}/chunks", dependencies=[Depends(light)], summary="Inspect the chunks of a document",
            description="The chunks are stored separately from the uploaded file. Returns each chunk's id, page, section, text and size (no embeddings) so you can see exactly what the AI can read.")
def document_chunks(document_id: str, limit: int = 200, offset: int = 0, ctx: AppContext = Depends(get_ctx)):
    d = ctx.documents.get(sid(document_id))
    if not d:
        raise ApiError(404, "document_not_found", "No such document.")
    chunks = ctx.store.list_by_document_ids([d.id])
    page = chunks[max(0, offset):max(0, offset) + max(1, min(limit, 500))]
    return {"documentId": d.id, "total": len(chunks), "offset": max(0, offset),
            "chunks": [{"id": c.id, "page": c.page, "section": c.section, "chars": len(c.text), "text": c.text} for c in page]}


@router.post("/{document_id}/reindex", response_model=DocumentOut, status_code=202, dependencies=[Depends(require_admin)],
             summary="Rebuild the chunks from the stored upload (admin)",
             description="Re-reads the stored file and replaces ONLY this document's chunks (new chunking rules, OCR now installed, embedding model changed). The uploaded file is not touched and need not be uploaded again.")
async def reindex_document(document_id: str, ctx: AppContext = Depends(get_ctx)):
    d = ctx.documents.get(sid(document_id))
    if not d:
        raise ApiError(404, "document_not_found", "No such document.")
    d = ctx.documents.update(d.id, status="processing", error=None)
    task = asyncio.create_task(index(ctx, d))
    ctx.background.add(task)
    task.add_done_callback(ctx.background.discard)
    return out(d)


@router.post("/{document_id}/supersede", response_model=DocumentOut, dependencies=[Depends(require_admin)],
             summary="Mark a protocol version as superseded (or current again) (admin)",
             description="A superseded document can no longer be the basis of a check: checks that select it return UNABLE_TO_VERIFY (evidence CONFLICTING) until a current version is selected.")
def supersede_document(document_id: str, superseded: bool = True, ctx: AppContext = Depends(get_ctx)):
    d = ctx.documents.update(sid(document_id), superseded=superseded)
    if not d:
        raise ApiError(404, "document_not_found", "No such document.")
    return out(d)


@router.get("", response_model=list[DocumentOut], dependencies=[Depends(light)], summary="List protocol documents")
def list_documents(ctx: AppContext = Depends(get_ctx)):
    return [out(d) for d in ctx.documents.list()]


@router.get("/{document_id}", response_model=DocumentOut, dependencies=[Depends(light)], summary="Get one document and its indexing status")
def get_document(document_id: str, ctx: AppContext = Depends(get_ctx)):
    d = ctx.documents.get(sid(document_id))
    if not d:
        raise ApiError(404, "document_not_found", "No such document.")
    return out(d)


@router.delete("/{document_id}", status_code=204, dependencies=[Depends(require_admin)], summary="Delete a document and its index (admin)")
def delete_document(document_id: str, ctx: AppContext = Depends(get_ctx)):
    d = ctx.documents.get(sid(document_id))
    if not d:
        raise ApiError(404, "document_not_found", "No such document.")
    ctx.store.delete_by_document_id(d.id)
    try:
        import pathlib
        pathlib.Path(d.stored_path).unlink(missing_ok=True)
    except OSError:
        pass
    ctx.documents.delete(d.id)


@router.post("/search", response_model=SearchResponse, summary="Search inside protocol documents",
             description="Hybrid (keyword + vector) retrieval scoped to the given documents.")
async def search(body: SearchRequest, _: Principal = Depends(heavy), ctx: AppContext = Depends(get_ctx)):
    context, passages = await ctx.retrieve(body.query, body.document_ids, body.top_k)
    return SearchResponse(context=context, passages=passages)
