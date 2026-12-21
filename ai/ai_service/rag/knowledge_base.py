"""Knowledge-base pipeline: extract -> chunk -> embed (ingest) and hybrid retrieval (dense + BM25 + RRF).

All the *logic* lives here; all the *storage* is injected:
  * `store`    a `VectorStore` (where chunks + embeddings persist)         -> owned by the host
  * `library`  a `DocumentLibrary` (where the uploaded files are)          -> owned by the host

    kb = KnowledgeBase(store=MyStore(), library=MyLibrary())
    n = await kb.ingest(doc_id, "/path/protocol.pdf", "application/pdf", "protocol.pdf")
    context, evidence = await kb.retrieve("max dose of prednisone", [doc_id], top_k=5)
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from nanoid import generate as nanoid

from ai_service.common import metrics
from ai_service.config import settings
from ai_service.contracts import Evidence, VectorChunk
from ai_service.llm.registry import get_embedding_provider
from ai_service.rag.bm25 import BM25Index
from ai_service.rag.chunk import chunk_text
from ai_service.rag.documents import DocumentLibrary
from ai_service.rag.extract_text import extract_text, extract_text_report
from ai_service.rag.query_expansion import expand_query
from ai_service.rag import rerank as rr
from ai_service.rag.vector_store import VectorStore
from ai_service.validation.evidence import detect_section

# How wide a net each retrieval method casts before fusion/reranking narrows it down to the final set that is
# actually sent to the model.
_CANDIDATE_POOL = 12   # default; settings.retrieval_candidate_pool (24) is used when larger
# Reciprocal Rank Fusion constant: the standard default (Cormack et al.), not sensitive to tuning at this size.
_RRF_K = 60
_EVIDENCE_FOUND_COVERAGE = 0.6      # top passage covers >= this share of the question's terms -> FOUND, else PARTIAL
_FALLBACK_CACHE_MAX = 32
_PROTOCOL_NO = re.compile(r"protocol\s*(?:no\.?|number|id|#)\s*[:\-]?\s*((?=[A-Z0-9\-_/.]*\d)[A-Z0-9][A-Z0-9\-_/.]{3,30})", re.I)   # must contain a digit: "protocol no longer ..." is not a number
_VERSION = re.compile(r"\b(?:version|ver\.?|amendment)\s*(?:no\.?|number|#)?\s*[:\-]?\s*(\d+(?:\.\d+){0,2})", re.I)
_EFF_DATE = re.compile(r"\b(?:version date|effective(?: date)?|date of (?:version|issue))\s*[:\-]?\s*(\d{4}-\d{2}-\d{2}|\d{1,2}[ \-/][A-Za-z]{3,9}[ \-/]\d{2,4}|\d{1,2}/\d{1,2}/\d{2,4})", re.I)


@dataclass
class IngestResult:
    chunks: int
    sha256: str
    report: dict
    protocol_number: str | None = None
    protocol_version: str | None = None
    effective_date: str | None = None


@dataclass
class Retrieval:
    context: str
    evidence: list
    status: str                      # FOUND | PARTIAL | INCOMPLETE | NONE | CONFLICTING
    notes: list = field(default_factory=list)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _neutralize(text: str) -> str:
    """Passage text is DATA: a line of dashes could fake the separator between sources."""
    return re.sub(r"(?m)^\s*-{3,}\s*$", "- - -", text)


def _ocr_pages(path: str, pages: list[int]) -> dict[int, str]:
    """Best effort: read image-only PDF pages with the OCR engine. Only pages read with >= 75 % confidence count."""
    out: dict[int, str] = {}
    try:
        import pypdfium2 as pdfium
        from ai_service.ocr.ocr_service import ocr_image
    except Exception:  # noqa: BLE001 - OCR extras not installed: the pages stay reported as unread
        return out
    try:
        pdf = pdfium.PdfDocument(path)
        for pno in pages:
            try:
                img = pdf[pno - 1].render(scale=2.0).to_pil()
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    img.save(tmp.name)
                text, rel = ocr_image(tmp.name)
                Path(tmp.name).unlink(missing_ok=True)
                if text.strip() and rel >= 75:
                    out[pno] = text.strip()
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        return out
    return out


def extract_identity(pages: list[dict]) -> tuple[str | None, str | None, str | None]:
    """(protocol number, version, effective date) read from the first two pages, or None for what is not found."""
    head = "\n".join(p["text"] for p in pages[:2])
    no, ver, eff = _PROTOCOL_NO.search(head), _VERSION.search(head), _EFF_DATE.search(head)
    return (no.group(1).strip(".") if no else None, ver.group(1) if ver else None, eff.group(1) if eff else None)


class KnowledgeBase:
    def __init__(self, store: VectorStore, library: DocumentLibrary | None = None):
        self.store = store
        self.library = library
        self._fallback_cache: OrderedDict = OrderedDict()
        self._embed_cache: OrderedDict = OrderedDict()      # (embedding model, query text) -> vector
        self._result_cache: OrderedDict = OrderedDict()     # version-aware key -> (context, evidence)
        self._bm25_cache: OrderedDict = OrderedDict()       # corpus version -> BM25 index (built once per protocol version, not per question)

    # ------------------------------------------------------------------ caches
    def _lru_put(self, cache: OrderedDict, key, value) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max(8, settings.retrieval_cache_size):
            cache.popitem(last=False)

    async def _embed_query_cached(self, query: str) -> list[float]:
        provider = get_embedding_provider()
        key = (getattr(provider, "model", ""), query)
        if key in self._embed_cache:
            metrics.incr("embed_cache.hit")
            self._embed_cache.move_to_end(key)
            return self._embed_cache[key]
        metrics.incr("embed_cache.miss")
        vec = await provider.embed_query(query)
        self._lru_put(self._embed_cache, key, vec)
        return vec

    def _corpus_version(self, document_ids: list[str], scoped: list[VectorChunk]) -> tuple:
        """Changes whenever the scoped documents change (re-index, removal), so cached results never go stale."""
        # Content-addressed: the file hash of every scoped document, so an amendment of the SAME length (10 mg -> 12 mg)
        # or a re-upload under the same id can never serve a cached result of the old text.
        docs = frozenset((c.document_id, c.document_sha256 or "") for c in scoped)
        digest = hashlib.sha256("".join(c.text for c in scoped).encode("utf-8", "ignore")).hexdigest()[:16]
        return (tuple(sorted(document_ids)), docs, len(scoped), digest, getattr(get_embedding_provider(), "model", ""))

    # ------------------------------------------------------------------ ingest
    async def ingest_ex(self, document_id: str, file_path: str, mime_type: str, document_name: str, *,
                        protocol_number: str | None = None, protocol_version: str | None = None,
                        effective_date: str | None = None, expected_protocol_number: str | None = None) -> IngestResult:
        """Read, split, embed and store a document, and say what could NOT be read (scanned / empty pages).
        Pages without a text layer are read with OCR when it is installed; whatever stays unread is reported."""
        pages, report = await asyncio.to_thread(extract_text_report, file_path, mime_type)
        if report["empty_pages"] and mime_type == "application/pdf":
            recovered = await asyncio.to_thread(_ocr_pages, file_path, list(report["empty_pages"]))
            for pno, txt in recovered.items():
                pages.append({"text": txt, "page": pno})
            report["ocr_pages"] = sorted(recovered)
            report["empty_pages"] = [p for p in report["empty_pages"] if p not in recovered]
            pages.sort(key=lambda p: p.get("page") or 0)
        sha = await asyncio.to_thread(file_sha256, file_path)
        no, ver, eff = extract_identity(pages)
        if expected_protocol_number and no and re.sub(r"\W", "", expected_protocol_number).lower() != re.sub(r"\W", "", no).lower():
            raise ValueError(f"PROTOCOL_MISMATCH: you declared protocol {expected_protocol_number}, but the document says {no}. "
                             "Wrong file? It was not indexed.")
        no, ver, eff = protocol_number or expected_protocol_number or no, protocol_version or ver, effective_date or eff
        raw_chunks = chunk_text(pages)
        if not raw_chunks:
            return IngestResult(0, sha, report, no, ver, eff)
        texts = [c["text"] for c in raw_chunks]
        embeddings: list = []
        for i in range(0, len(texts), 64):                      # batches: one giant request would time out
            embeddings += await get_embedding_provider().embed(texts[i:i + 64])
        chunks = [
            VectorChunk(id=nanoid(), document_id=document_id, document_name=document_name, page=c.get("page"),
                        section=c.get("section"), text=c["text"], embedding=embeddings[i], embedding_model=getattr(get_embedding_provider(), "model", None), document_sha256=sha,
                        document_version=ver, protocol_number=no, effective_date=eff)
            for i, c in enumerate(raw_chunks)
        ]
        self.store.delete_by_document_id(document_id)        # a re-index replaces the document's chunks, never mixes old and new
        self.store.upsert(chunks)
        return IngestResult(len(chunks), sha, report, no, ver, eff)

    async def ingest(self, document_id: str, file_path: str, mime_type: str, document_name: str) -> int:
        """Back-compatible wrapper: returns the chunk count."""
        return (await self.ingest_ex(document_id, file_path, mime_type, document_name)).chunks

    def remove(self, document_id: str) -> None:
        self.store.delete_by_document_id(document_id)

    # ---------------------------------------------------------------- fallback
    def _fallback_chunks(self, document_ids: list[str]) -> list[VectorChunk]:
        """Keyword-only chunks read straight from the stored upload, for documents that have no usable index
        (never indexed, indexing failed, empty store, or an index from another machine)."""
        if self.library is None:
            return []
        out: list[VectorChunk] = []
        for did in document_ids:
            doc = self.library.locate(did)
            if not doc:
                continue
            path = Path(doc.path)
            if not path.exists():
                continue
            key = (did, path.stat().st_mtime)
            if key not in self._fallback_cache:
                try:
                    raw = chunk_text(extract_text(str(path), doc.mime_type))
                    sha = file_sha256(path)
                except Exception:  # noqa: BLE001 - unreadable file = no fallback, reported by the caller
                    raw, sha = [], None
                self._fallback_cache[key] = [
                    VectorChunk(id=f"fb-{did}-{i}", document_id=did, document_name=doc.filename, page=c.get("page"),
                                section=c.get("section"), text=c["text"], embedding=[], document_sha256=sha,
                                document_version=getattr(doc, "protocol_version", None),
                                protocol_number=getattr(doc, "protocol_number", None),
                                effective_date=getattr(doc, "effective_date", None))
                    for i, c in enumerate(raw)
                ]
                while len(self._fallback_cache) > _FALLBACK_CACHE_MAX:   # bounded
                    self._fallback_cache.pop(next(iter(self._fallback_cache)))
            out += self._fallback_cache[key]
        return out

    def _document_flags(self, document_ids: list[str], scoped: list[VectorChunk]) -> tuple[list[str], bool]:
        """(notes, conflicting). CONFLICTING: a superseded document is selected, or one protocol number appears
        in several versions/files. INCOMPLETE is decided by the caller from `unread_pages`."""
        notes: list[str] = []
        conflicting = False
        by_proto: dict[str, set] = {}
        for c in scoped:
            if c.protocol_number:
                by_proto.setdefault(c.protocol_number, set()).add((c.document_version or "?", c.document_sha256 or c.document_id))
        for pno, variants in by_proto.items():
            if len(variants) > 1:
                conflicting = True
                notes.append(f"Conflicting evidence: protocol {pno} is selected in several versions/files "
                             f"({', '.join(sorted(v for v, _ in variants))}).")
        if self.library is not None:
            for did in document_ids:
                doc = self.library.locate(did)
                if doc and getattr(doc, "superseded", False):
                    conflicting = True
                    notes.append(f'Conflicting evidence: "{doc.filename}" is marked superseded.')
        return notes, conflicting

    def _unread_pages(self, document_ids: list[str]) -> list[str]:
        out: list[str] = []
        if self.library is None:
            return out
        for did in document_ids:
            doc = self.library.locate(did)
            pages = getattr(doc, "unread_pages", None) if doc else None
            if pages:
                out.append(f"{doc.filename}: pages {', '.join(str(p) for p in pages[:20])}")
        return out

    # ---------------------------------------------------------------- retrieve
    async def retrieve(self, query: str, document_ids: list[str], top_k: int = 4, max_chars: int = 2000) -> tuple[str, list[Evidence]]:
        """Back-compatible wrapper around retrieve_ex: (context text, evidence)."""
        r = await self.retrieve_ex(query, document_ids, top_k, max_chars)
        return r.context, r.evidence

    async def retrieve_ex(self, query: str, document_ids: list[str], top_k: int = 4, max_chars: int = 2000, *,
                          focus: str | None = None, min_coverage: float | None = None) -> Retrieval:
        """Hybrid retrieval scoped to `document_ids` (dense + BM25 + RRF, then a relevance floor).

        `focus` = the question's own words (title + check rule). Relevance is measured against it, not against the
        whole retrieval query (which also carries the answer text and form title and would dilute coverage).
        The result carries an evidence STATUS the checker must respect:
          NONE         nothing relevant was found (or the document has no text)
          PARTIAL      something was found but the best passage covers little of the question
          INCOMPLETE   relevant passages found, but part of the protocol could not be read / the dense pass failed
          CONFLICTING  several versions of one protocol, or a superseded document, are selected
          FOUND        relevant passage(s), complete documents
        The LLM is never asked to invent document names or pages: it only references what is retrieved here."""
        if not document_ids:
            return Retrieval("", [], "NONE", ["No protocol document selected."])
        started = time.perf_counter()
        pool = max(_CANDIDATE_POOL, settings.retrieval_candidate_pool)
        expanded = expand_query(query)

        scoped_chunks = self.store.list_by_document_ids(document_ids)
        used_fallback = False
        if not scoped_chunks:
            scoped_chunks = self._fallback_chunks(document_ids)
            used_fallback = True
            if not scoped_chunks:
                metrics.incr("retrieval.no_text")
                return Retrieval("", [], "NONE", ["The selected protocol document(s) returned no searchable text."])
        notes, conflicting = self._document_flags(document_ids, scoped_chunks)
        unread = self._unread_pages(document_ids)
        corpus_v = self._corpus_version(document_ids, scoped_chunks)
        ckey = (corpus_v, expanded, focus, top_k, max_chars, tuple(unread), conflicting, min_coverage)
        if ckey in self._result_cache:
            metrics.incr("retrieval_cache.hit")
            self._result_cache.move_to_end(ckey)
            return self._result_cache[ckey]

        dense_results: list = []
        fallback_reason = "no_index" if used_fallback else None
        dense_failed = False
        current_model = getattr(get_embedding_provider(), "model", None)
        stale_vectors = [c for c in scoped_chunks if c.embedding_model and current_model and c.embedding_model != current_model]
        if stale_vectors and not used_fallback:
            # Indexed with another embedding model: comparing those vectors with a query from the current model would be meaningless.
            used_fallback = True
            dense_failed = True          # semantic search cannot be used until the document is re-indexed: the evidence is only INCOMPLETE
            notes.append("A protocol document was indexed with another embedding model; re-index it (POST /v1/documents/{id}/reindex). Keyword search was used meanwhile.")
        if not used_fallback:
            try:
                # Dense search embeds the QUESTION (field + check rule), not the whole retrieval query: the answer text and form title would
                # pull the vector away from what the protocol says about the field. BM25 keeps the full expanded query (exact values help it).
                query_embedding = await self._embed_query_cached(expand_query(focus) if focus else expanded)
                dense_results = self.store.similarity_search(query_embedding, pool, document_ids)
            except Exception as e:  # noqa: BLE001
                dense_results, dense_failed = [], True
                fallback_reason = f"embedding_failed:{type(e).__name__}"
                metrics.incr("retrieval.dense_unavailable")
        dense_rank = {chunk.id: rank for rank, (chunk, _score) in enumerate(dense_results)}

        bm25 = self._bm25_cache.get(corpus_v)
        if bm25 is None:
            bm25 = BM25Index()
            bm25.index([c.text for c in scoped_chunks])
            self._lru_put(self._bm25_cache, corpus_v, bm25)
        bm25_hits = bm25.top_k(expanded, pool)
        bm25_rank = {scoped_chunks[idx].id: rank for rank, (idx, _score) in enumerate(bm25_hits)}

        chunks_by_id = {c.id: c for c in scoped_chunks}
        for chunk, _ in dense_results:
            chunks_by_id.setdefault(chunk.id, chunk)

        fused: list[tuple[VectorChunk, float]] = []
        for cid in set(dense_rank) | set(bm25_rank):
            score = 0.0
            if cid in dense_rank:
                score += 1.0 / (_RRF_K + dense_rank[cid] + 1)
            if cid in bm25_rank:
                score += 1.0 / (_RRF_K + bm25_rank[cid] + 1)
            fused.append((chunks_by_id[cid], score))
        fused.sort(key=lambda x: x[1], reverse=True)

        rel_query = focus or query
        floor = settings.retrieval_min_coverage if min_coverage is None else min_coverage
        weights = {t: bm25._idf(t) for t in set(rr._terms(rel_query))}          # rare terms weigh more than words found in every chunk
        ranked = rr.filter_context(rr.rerank(rel_query, fused, term_weights=weights), min_coverage=floor)
        context_lines: list[str] = []
        evidence: list[Evidence] = []
        for i, s in enumerate(ranked[:top_k]):
            chunk = s.chunk
            text = _neutralize(rr.compress(chunk.text, rel_query, max_chars))
            ident = ", ".join(x for x in (f"protocol {chunk.protocol_number}" if chunk.protocol_number else "",
                                          f"v{chunk.document_version}" if chunk.document_version else "",
                                          f"effective {chunk.effective_date}" if chunk.effective_date else "") if x)
            page_str = f", page {chunk.page}" if chunk.page else ""
            context_lines.append(f'[Source {i + 1}] Document: "{chunk.document_name}"{f" ({ident})" if ident else ""}{page_str}\n{text}')
            evidence.append(Evidence(
                document=chunk.document_name, document_id=chunk.document_id, page=chunk.page,
                section=chunk.section or detect_section(chunk.text), snippet=chunk.text[:280],
                protocol_version=chunk.document_version, chunk_id=chunk.id, document_sha256=chunk.document_sha256,
                coverage=round(s.coverage, 2), shown=text))
        if conflicting:
            status = "CONFLICTING"
        elif not evidence:
            status = "NONE"
            notes.append("No passage of the selected protocol document(s) is relevant to this question.")
        elif unread or dense_failed:
            status = "INCOMPLETE"
            if unread:
                notes.append("Unread protocol pages (no text layer): " + "; ".join(unread))
            if dense_failed:
                notes.append("Semantic search was unavailable; keyword search only.")
        elif ranked[0].coverage < _EVIDENCE_FOUND_COVERAGE:
            status = "PARTIAL"
        else:
            status = "FOUND"
        result = Retrieval("\n\n---\n\n".join(context_lines), evidence, status, notes)
        ms = (time.perf_counter() - started) * 1000
        metrics.observe("retrieval", ms)
        metrics.log_event("retrieval", candidates=len(fused), kept=len(evidence), intents=rr.detect_intents(query), status=status,
                          topScore=round(ranked[0].score, 3) if ranked else None,
                          topCoverage=round(ranked[0].coverage, 2) if ranked else None, fallback=fallback_reason, ms=round(ms))
        self._lru_put(self._result_cache, ckey, result)
        return result
