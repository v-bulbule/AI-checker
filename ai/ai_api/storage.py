"""File-based storage for the three things the service keeps: protocol documents (+ their vector index) and SDV jobs.

Everything lives under DATA_DIR, so one persistent volume is enough. Writes are atomic (temp file + rename) so a crash
never leaves a half-written record. For several replicas, swap these classes for a shared store (S3 / Postgres / pgvector):
the AI package only sees the `VectorStore` and `DocumentLibrary` interfaces."""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import fcntl
except ImportError:      # Windows: single-process only
    fcntl = None

from ai_service.contracts import CamelModel, VectorChunk
from ai_service.rag import StoredDocument
from ai_service.rag.vector_store import VectorStore

_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def safe_id(value: str) -> str:
    """Ids come from the URL: refuse anything that could leave the data folder."""
    if not _ID.match(value or ""):
        raise ValueError("invalid id")
    return value


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class DocumentRecord(CamelModel):
    id: str
    filename: str
    mime_type: str
    size_bytes: int
    stored_path: str
    status: str = "processing"      # processing | indexed | indexed_partial | failed
    chunk_count: int = 0
    uploaded_by: str = ""
    uploaded_at: str = ""
    error: Optional[str] = None
    sha256: Optional[str] = None
    protocol_number: Optional[str] = None
    protocol_version: Optional[str] = None
    effective_date: Optional[str] = None
    declared_protocol_number: Optional[str] = None     # what the admin said this file is; a different number inside = rejected
    superseded: bool = False
    unread_pages: Optional[list[int]] = None


class DocumentRepository:
    def __init__(self, root: Path):
        self.dir = root / "documents"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _file(self, doc_id: str) -> Path:
        return self.dir / f"{safe_id(doc_id)}.json"

    def save(self, doc: DocumentRecord) -> DocumentRecord:
        with self._lock:
            atomic_write_text(self._file(doc.id), doc.model_dump_json(indent=2))
        return doc

    def get(self, doc_id: str) -> Optional[DocumentRecord]:
        try:
            f = self._file(doc_id)
        except ValueError:
            return None
        if not f.exists():
            return None
        try:
            return DocumentRecord.model_validate_json(f.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def update(self, doc_id: str, **patch) -> Optional[DocumentRecord]:
        with self._lock:
            doc = self.get(doc_id)
            if not doc:
                return None
            doc = doc.model_copy(update=patch)
            atomic_write_text(self._file(doc_id), doc.model_dump_json(indent=2))
            return doc

    def list(self) -> list[DocumentRecord]:
        out = []
        for f in sorted(self.dir.glob("*.json")):
            try:
                out.append(DocumentRecord.model_validate_json(f.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return sorted(out, key=lambda d: d.uploaded_at, reverse=True)

    def delete(self, doc_id: str) -> None:
        with self._lock:
            self._file(doc_id).unlink(missing_ok=True)

    def fail_interrupted(self) -> int:
        """Start-up recovery: a restart kills background indexing, so mark those documents failed (re-upload)."""
        n = 0
        for d in self.list():
            if d.status == "processing":
                self.update(d.id, status="failed", error="Indexing was interrupted by a server restart. Upload the document again.")
                n += 1
        return n


class FileDocumentLibrary:
    """Tells the AI package where each stored upload lives (the DocumentLibrary port)."""

    def __init__(self, repo: DocumentRepository, root: Path):
        self.repo, self.root = repo, root

    def locate(self, document_id: str) -> Optional[StoredDocument]:
        doc = self.repo.get(document_id)
        if not doc:
            return None
        path = Path(doc.stored_path)
        if not path.exists():
            alt = self.root / "uploads" / path.name
            path = alt if alt.exists() else path
        return StoredDocument(id=doc.id, filename=doc.filename, mime_type=doc.mime_type, path=str(path),
                              status=doc.status, error=doc.error, sha256=doc.sha256, protocol_number=doc.protocol_number,
                              protocol_version=doc.protocol_version, effective_date=doc.effective_date,
                              superseded=doc.superseded, unread_pages=doc.unread_pages)


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)[:120]


class JsonVectorStore(VectorStore):
    """Chunk store, SEPARATE from the uploaded documents: `uploads/` holds the files, `chunks/<documentId>.json` holds the
    chunks (text + embedding + page/section/version) of each one. A document's chunks can be inspected, rebuilt from the
    stored upload, or deleted without touching the file or any other document, and a write only ever rewrites ONE
    document's chunk file (no shared file that two workers can clobber). Cosine similarity runs in numpy: fine for a few
    protocols; use pgvector beyond that.

    Writers take an exclusive file lock, readers reload a document's file when it changed on disk, so several worker
    processes on one machine are safe. Several MACHINES sharing one volume still need a real database."""

    def __init__(self, root: Path):
        self._dir = root / "chunks"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lockfile = self._dir / ".lock"
        self._cache: dict[str, tuple[int, list[VectorChunk]]] = {}      # document id -> (mtime_ns, chunks)
        self._lock = threading.RLock()
        self._migrate_legacy(root / "vectorstore" / "chunks.json")

    # ---- plumbing
    @contextlib.contextmanager
    def _exclusive(self):
        with self._lock:
            fh = open(self._lockfile, "a+")
            try:
                if fcntl is not None:
                    fcntl.flock(fh, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    if fcntl is not None:
                        fcntl.flock(fh, fcntl.LOCK_UN)
                finally:
                    fh.close()

    def _path(self, document_id: str) -> Path:
        return self._dir / f"{_safe_id(document_id)}.json"

    def _migrate_legacy(self, legacy: Path) -> None:
        """One-time: split the old single chunks.json into one file per document, then keep it as chunks.json.migrated."""
        if not legacy.exists():
            return
        with self._exclusive():
            if not legacy.exists():
                return
            by_doc: dict[str, list[VectorChunk]] = {}
            for c in json.loads(legacy.read_text("utf-8")):
                chunk = VectorChunk.model_validate(c)
                by_doc.setdefault(chunk.document_id, []).append(chunk)
            for did, chunks in by_doc.items():
                if not self._path(did).exists():
                    atomic_write_text(self._path(did), json.dumps([c.model_dump() for c in chunks]))
            legacy.rename(legacy.with_suffix(".json.migrated"))

    def _read(self, document_id: str) -> list[VectorChunk]:
        p = self._path(document_id)
        try:
            mt = p.stat().st_mtime_ns
        except FileNotFoundError:
            self._cache.pop(document_id, None)
            return []
        hit = self._cache.get(document_id)
        if hit and hit[0] == mt:
            return hit[1]
        chunks = [VectorChunk.model_validate(c) for c in json.loads(p.read_text("utf-8"))]
        self._cache[document_id] = (mt, chunks)
        return chunks

    def _doc_ids(self) -> list[str]:
        return [p.stem for p in self._dir.glob("*.json")]

    # ---- VectorStore interface
    def upsert(self, chunks: list[VectorChunk]) -> None:
        by_doc: dict[str, list[VectorChunk]] = {}
        for c in chunks:
            by_doc.setdefault(c.document_id, []).append(c)
        with self._exclusive():
            for did, new in by_doc.items():
                merged = {c.id: c for c in self._read(did)}
                merged.update({c.id: c for c in new})
                atomic_write_text(self._path(did), json.dumps([c.model_dump() for c in merged.values()]))
                self._cache.pop(did, None)

    def delete_by_document_id(self, document_id: str) -> None:
        with self._exclusive():
            self._path(document_id).unlink(missing_ok=True)
            self._cache.pop(document_id, None)

    def list_by_document_ids(self, document_ids: list[str] | None = None) -> list[VectorChunk]:
        with self._lock:
            ids = document_ids if document_ids is not None else self._doc_ids()
            return [c for did in ids for c in self._read(did)]

    def similarity_search(self, query_embedding: list[float], k: int, document_ids: list[str] | None = None):
        scoped = self.list_by_document_ids(document_ids)
        if not scoped:
            return []
        q = np.array(query_embedding, dtype=np.float32)
        qn = np.linalg.norm(q) or 1.0
        scored = []
        for c in scoped:
            v = np.array(c.embedding, dtype=np.float32)
            scored.append((c, float(np.dot(q, v) / (qn * (np.linalg.norm(v) or 1.0)))))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


class JobRecord(CamelModel):
    id: str
    kind: str = "sdv_extract"
    status: str = "queued"          # queued | processing | done | failed
    stage: Optional[str] = None     # ocr | extracting_fields
    filename: str = ""
    mime_type: str = ""
    created_at: str = ""
    updated_at: str = ""
    error: Optional[str] = None
    result: Optional[dict] = None
    owner: str = ""


class JobRepository:
    def __init__(self, root: Path):
        self.dir = root / "jobs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _file(self, job_id: str) -> Path:
        return self.dir / f"{safe_id(job_id)}.json"

    def save(self, job: JobRecord) -> JobRecord:
        with self._lock:
            atomic_write_text(self._file(job.id), job.model_dump_json())
        return job

    def get(self, job_id: str) -> Optional[JobRecord]:
        try:
            f = self._file(job_id)
        except ValueError:
            return None
        if not f.exists():
            return None
        try:
            return JobRecord.model_validate_json(f.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def all(self) -> list[JobRecord]:
        out = []
        for f in self.dir.glob("*.json"):
            try:
                out.append(JobRecord.model_validate_json(f.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return out

    def fail_interrupted(self) -> int:
        n = 0
        for j in self.all():
            if j.status in ("queued", "processing"):
                j.status, j.stage, j.error = "failed", None, "Processing was interrupted by a server restart. Upload the document again."
                self.save(j)
                n += 1
        return n

    def purge_older_than(self, hours: int, uploads_dir: Path) -> int:
        cutoff = time.time() - hours * 3600
        n = 0
        for f in list(self.dir.glob("*.json")):
            if f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
                for u in uploads_dir.glob(f"{f.stem}__*"):
                    u.unlink(missing_ok=True)
                n += 1
        return n
