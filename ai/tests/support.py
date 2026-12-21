"""Test doubles for the AI service's ports: an in-memory CheckerHost (what a real application implements)."""
import asyncio
from typing import Optional

from ai_service.checker import ai_checker as ac


class FakeHost:
    """In-memory `CheckerHost`: remembers every recorded verdict (so the result cache works), can pretend a
    reviewer rejected the finding, and serves canned protocol passages."""

    def __init__(self, retrieve=None, rejected: bool = False, docs: Optional[dict] = None):
        self.results: list = []
        self.actions: list = []
        self.rejected = rejected
        self._retrieve = retrieve
        self.docs = docs or {}

    async def retrieve(self, query, document_ids, top_k):
        if self._retrieve is not None:
            return await self._retrieve(query, document_ids, top_k)
        return "", []

    def describe_documents(self, document_ids):
        return [self.docs[i] for i in document_ids if i in self.docs]

    def find_cached_result(self, question_id, cache_hash):
        hits = [r for r in self.results if r.question_id == question_id and r.entered_value_hash == cache_hash
                and not r.reused_from_cache]
        return hits[-1] if hits else None

    def was_previously_rejected(self, form_id, question_id, situation, context_fingerprint):
        return self.rejected

    def record_result(self, result, action, meta):
        self.results.append(result)
        self.actions.append((action, meta))


def run_check(form, sub, qid, host=None, **kw):
    return asyncio.run(ac.run_ai_check(form, sub, qid, host=host or FakeHost(), **kw))
