"""Request id carried through every log line and into each verdict's audit bundle."""
from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Optional

request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "requestId", None):
            record.requestId = request_id.get()
        return True
