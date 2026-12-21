"""The document-library PORT: how the AI service finds the stored file behind a knowledge-base document.

The host application owns uploads and their metadata. It implements `DocumentLibrary.locate()` and the AI
service uses it (read-only) for two things: keyword search over a document that has no usable vector index, and
page-accurate protocol text for rule verification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass
class StoredDocument:
    id: str
    filename: str
    mime_type: str
    path: str                      # where the file can be read from right now
    status: str = "indexed"        # "processing" | "indexed" | "indexed_partial" | "failed"
    error: Optional[str] = None
    sha256: Optional[str] = None
    protocol_number: Optional[str] = None
    protocol_version: Optional[str] = None
    effective_date: Optional[str] = None
    superseded: bool = False
    unread_pages: Optional[list] = None      # pages with no readable text (scanned and OCR-less / unreadable)


class DocumentLibrary(Protocol):
    def locate(self, document_id: str) -> Optional[StoredDocument]: ...
