"""
Code-based field extraction from document text: reads the "Label: value" and
"Label   value" (OCR keeps a label and its value on one row, separated by 3+ spaces)
patterns without any model. It is instant, exact (values are copied from the text,
never generated), and lets the slow LLM extraction run only when it is really needed.
"""
import re
from dataclasses import dataclass

from ai_service.contracts import ExtractedField

# A label: starts with a letter, 1-8 words, no sentence punctuation.
_LABEL = r"[A-Za-z][A-Za-z0-9 ()/'’#.&%+\-–—]{0,70}?"
_COLON = re.compile(rf"^\s*({_LABEL})\s*:\s*(\S.*?)\s*$")
_SPACED = re.compile(rf"^\s*({_LABEL})\s{{3,}}(\S.*?)\s*$")
_HEADER_LIKE = {"field", "source value", "value", "result", "assessment", "item", "parameter"}


@dataclass
class TextFieldResult:
    fields: list[ExtractedField]
    coverage: float  # share of non-empty lines that became a field (0-1)
    # Lines that were NOT read as "Label: value" and are not plain headings. Any of these that
    # contain a digit may be data (a label with its value on the next line, a checkbox row, a table
    # row), so their presence means code alone has not read the whole document.
    unread_data_lines: int = 0


def _clean_value(v: str) -> str:
    return v.strip().strip("|").strip().rstrip(",;")


def _is_label(label: str) -> bool:
    words = label.split()
    return 0 < len(words) <= 8 and len(label) <= 70 and label.lower().strip() not in _HEADER_LIKE


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    words = s.split()
    return 1 <= len(words) <= 6 and not re.search(r"[:.;,]$", s) and not re.search(r"\d{3,}", s) and s[:1].isalpha()


def _parse_line(ln: str) -> tuple[str, str] | None:
    m = _COLON.match(ln) or _SPACED.match(ln)
    if m and _is_label(m.group(1)):
        value = _clean_value(m.group(2))
        if value:
            return m.group(1).strip(), value
    return None


def extract_fields_from_text(text: str) -> TextFieldResult:
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return TextFieldResult([], 0.0, 0)
    parsed = [_parse_line(ln) for ln in lines]

    fields: list[ExtractedField] = []
    seen: set[tuple[str, str]] = set()
    section: str | None = None
    for i, (ln, pair) in enumerate(zip(lines, parsed)):
        if pair is None:
            # A heading only counts when a field line follows right after it
            # (otherwise label-only lines of a two-line table would become "sections").
            nxt = parsed[i + 1] if i + 1 < len(lines) else None
            if nxt is not None and _looks_like_heading(ln):
                section = ln.strip()
            continue
        label, value = pair
        key = (re.sub(r"[^a-z0-9]+", "", label.lower()), re.sub(r"[^a-z0-9]+", "", value.lower()))
        if key not in seen:
            seen.add(key)
            fields.append(ExtractedField(field_name=label, value=value, section=section))
    unread = sum(
        1 for ln, pair in zip(lines, parsed)
        if pair is None and re.search(r"\d", ln) and not _looks_like_heading(ln)
    )
    # Coverage ignores plain heading lines ("Visit Summary"): they carry no field, so they must not
    # make a perfectly read page look half read.
    considered = [pair for ln, pair in zip(lines, parsed) if pair is not None or not _looks_like_heading(ln)]
    coverage = (sum(1 for p in considered if p) / len(considered)) if considered else 0.0
    return TextFieldResult(fields, coverage, unread)


def merge_fields(*groups: list[ExtractedField]) -> list[ExtractedField]:
    """Concatenate field lists, dropping exact duplicates (same label AND value)."""
    out: list[ExtractedField] = []
    seen: set[tuple[str, str]] = set()
    for group in groups:
        for f in group:
            key = (re.sub(r"[^a-z0-9]+", "", f.field_name.lower()), re.sub(r"[^a-z0-9]+", "", f.value.lower()))
            if key[0] and key not in seen:
                seen.add(key)
                out.append(f)
    return out
