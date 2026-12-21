"""Application context: the storage objects and the AI package's knowledge base, wired together once at start-up,
and the `CheckerHost` the AI package needs. The API is stateless about verdicts: the caller (backend / frontend) keeps
results, reviewer rejections and queries; this host never caches or reuses an earlier verdict."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ai_service.config import settings as ai_settings
from ai_service.contracts import AICheckResult, Evidence
from ai_service.rag import KnowledgeBase
from ai_service.validation.protocol_text import LibraryProtocolText

from ai_api.integrity import verify_rejection, verify_result
from ai_api.settings import ApiSettings
from ai_api.storage import DocumentRepository, FileDocumentLibrary, JobRepository, JsonVectorStore

log = logging.getLogger("ai_api")


@dataclass
class AppContext:
    settings: ApiSettings
    root: Path
    documents: DocumentRepository
    jobs: JobRepository
    library: FileDocumentLibrary
    store: JsonVectorStore
    kb: KnowledgeBase
    protocol_text: LibraryProtocolText
    background: set = field(default_factory=set)      # strong references to running background tasks

    @classmethod
    def build(cls, settings: ApiSettings) -> "AppContext":
        root = settings.data_path
        (root / "uploads").mkdir(parents=True, exist_ok=True)
        documents, jobs, store = DocumentRepository(root), JobRepository(root), JsonVectorStore(root)
        library = FileDocumentLibrary(documents, root)
        if not ai_settings.protocol_rules_dir:
            ai_settings.protocol_rules_dir = str(root / "protocol_rules")
        return cls(settings=settings, root=root, documents=documents, jobs=jobs, library=library, store=store,
                   kb=KnowledgeBase(store=store, library=library), protocol_text=LibraryProtocolText(library))

    async def retrieve(self, query: str, document_ids: list[str], top_k: int = 4, max_chars: int = 2000):
        return await self.kb.retrieve(query, document_ids, top_k, max_chars)

    async def retrieve_ex(self, query: str, document_ids: list[str], top_k: int = 4, max_chars: int = 2000, *, focus: str | None = None,
                          min_coverage: float | None = None):
        return await self.kb.retrieve_ex(query, document_ids, top_k, max_chars, focus=focus, min_coverage=min_coverage)


class StatelessCheckerHost:
    """ai_service.checker.ai_checker.CheckerHost without storage: nothing is cached or reused between calls."""

    def __init__(self, ctx: AppContext, caller: str = "", previous: list | None = None, rejections: list | None = None):
        self.ctx, self.caller = ctx, caller
        previous, rejections = list(previous or []), list(rejections or [])
        key = ctx.settings.result_signing_key
        if key:        # only verdicts this service signed and rejections the backend signed may be reused
            kept_p = [r for r in previous if verify_result(key, r)]
            kept_r = [r for r in rejections if verify_rejection(key, r)]
        elif ctx.settings.is_production:      # no key in production: reuse is OFF (nothing can be trusted)
            kept_p, kept_r = [], []
        else:
            kept_p, kept_r = previous, rejections
        if len(kept_p) != len(previous) or len(kept_r) != len(rejections):
            log.warning("ignored unsigned/forged reuse data", extra={"verdicts": len(previous) - len(kept_p), "rejections": len(rejections) - len(kept_r)})
        self.previous, self.rejections = kept_p, kept_r

    async def retrieve(self, query: str, document_ids: list[str], top_k: int):
        return await self.ctx.retrieve(query, document_ids, top_k)

    async def retrieve_ex(self, query: str, document_ids: list[str], top_k: int, *, focus: str | None = None, min_coverage: float | None = None):
        return await self.ctx.retrieve_ex(query, document_ids, top_k, focus=focus, min_coverage=min_coverage)

    def describe_documents(self, document_ids: list[str]) -> list[dict]:
        docs = [self.ctx.documents.get(i) for i in document_ids]
        return [{"id": d.id, "filename": d.filename, "status": d.status, "error": d.error, "sha256": d.sha256,
                 "protocolNumber": d.protocol_number, "version": d.protocol_version, "superseded": d.superseded,
                 "unreadPages": d.unread_pages} for d in docs if d]

    def find_cached_result(self, question_id: str, cache_hash: str) -> Optional[AICheckResult]:
        hits = [r for r in self.previous if r.question_id == question_id and r.entered_value_hash == cache_hash and not r.reused_from_cache]
        return hits[-1] if hits else None

    def was_previously_rejected(self, form_id: str, question_id: str, situation: dict, context_fingerprint: str) -> bool:
        from ai_service.checker.rejection import hash_value
        target = hash_value(situation)
        return any(r.question_id == question_id and r.value_hash == target
                   and (context_fingerprint is None or r.context_fingerprint == context_fingerprint) for r in self.rejections)

    def record_result(self, result: AICheckResult, action: str, meta: dict) -> None:
        log.info("check %s", action, extra={"submission": result.submission_id, "field": result.question_id,
                                             "verdict": result.verdict, "ruleId": result.rule_id, "caller": self.caller})


def evidence_to_dicts(evidence: list[Evidence]) -> list[dict]:
    return [e.model_dump(by_alias=True) for e in evidence]
