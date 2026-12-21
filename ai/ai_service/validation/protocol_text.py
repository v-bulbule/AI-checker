"""Page-accurate protocol text, used ONLY to verify that a structured rule's
cited text really exists on the cited page of the protocol that is selected."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Optional, Protocol



def norm(text: str) -> str:
    """Whitespace-collapsed, case-folded, unicode-normalised. Symbols such as
    '<', '>=', '-' are KEPT: '<9.0' and '>=9.0' must never compare equal."""
    t = unicodedata.normalize("NFKC", text or "")
    t = t.replace("\u2010", "-").replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    t = t.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", t).strip().lower()


class ProtocolDoc:
    def __init__(self, document_id: str, filename: str, pages: dict[int, str]):
        self.document_id = document_id
        self.filename = filename
        self.pages = pages
        self._norm = {p: norm(t) for p, t in pages.items()}

    def page_has(self, page: int, fragment: str) -> bool:
        return norm(fragment) in self._norm.get(page, "")

    def first_pages_text(self, n: int = 2) -> str:
        return " ".join(self._norm.get(p, "") for p in sorted(self.pages)[:n])


class ProtocolTextProvider(Protocol):
    def get(self, document_id: str) -> Optional[ProtocolDoc]: ...


class LibraryProtocolText:
    """Default provider: reads the stored file of a knowledge-base document through the host's `DocumentLibrary`."""

    _cache: dict[tuple[str, float], ProtocolDoc] = {}

    def __init__(self, library):
        self.library = library

    def get(self, document_id: str) -> Optional[ProtocolDoc]:
        from ai_service.rag.extract_text import extract_text

        doc = self.library.locate(document_id)
        if not doc or doc.status not in ("indexed", "indexed_partial"):
            return None
        path = Path(doc.path)
        if not path.exists():
            return None
        key = (document_id, path.stat().st_mtime)
        if key not in self._cache:
            pages = {p["page"]: p["text"] for p in extract_text(str(path), doc.mime_type) if p.get("page")}
            self._cache[key] = ProtocolDoc(document_id, doc.filename, pages)
            while len(self._cache) > 16:                        # bounded
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def kb_signature(self, document_ids) -> list[list[str]]:
        """[[document id, sha256]] of the selected documents that exist (same shape the checker puts in its fingerprint)."""
        out = []
        for did in document_ids or []:
            doc = self.library.locate(did)
            if doc:
                out.append([did, getattr(doc, "sha256", None) or ""])
        return sorted(out)


class NoProtocolText:
    """No protocol text available: rule packs cannot be matched, so only form-level checks apply."""

    def get(self, document_id: str) -> Optional[ProtocolDoc]:
        return None


class StaticProtocolText:
    """In-memory provider (tests, offline verification)."""

    def __init__(self, docs: dict[str, ProtocolDoc]):
        self.docs = docs

    def get(self, document_id: str) -> Optional[ProtocolDoc]:
        return self.docs.get(document_id)
