"""
Deterministic value helpers shared by the AI Checker and AI-SDV reconciliation.

A 1-2B local model is unreliable at date parsing and digit-by-digit comparison,
and every wrong guess becomes a spurious query a person has to review. So
anything that CAN be decided in plain code is decided here, and the model is
only asked for the judgment that actually needs language understanding.
"""
import re
from datetime import date, datetime
from typing import Optional

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d-%b-%Y",
    "%d %B %Y",
    "%B %d, %Y",
    "%b %d, %Y",
)


def parse_date(text: Optional[str]) -> Optional[date]:
    """Parses unambiguous date formats only. Slash dates like 03/04/2026 are
    deliberately NOT guessed (day-first vs month-first) — returning None is
    safer than silently comparing the wrong day."""
    if not text:
        return None
    s = text.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    m = re.search(r"\d{4}-\d{2}-\d{2}", s)
    if m:
        try:
            return datetime.strptime(m.group(), "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def extract_numbers(text: Optional[str]) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text or "")]


def normalize_alnum(text: Optional[str]) -> str:
    """Lowercase letters/digits only — makes 'Mild disease', 'mild  disease.'
    and 'MILD-DISEASE' compare equal."""
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def word_tokens(text: Optional[str]) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))
