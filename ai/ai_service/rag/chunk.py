"""Structure-aware chunker.

Never cuts a sentence in half where it can be avoided, keeps a section heading with its text, keeps table blocks
whole (up to 2x the size), and never separates a rule from the "Exception / Unless / Provided that / Note / footnote"
paragraph that qualifies it. Every chunk starts with its section heading, so a passage is never anonymous.
Returns [{"text", "page", "section"}]."""
import re

from ai_service.config import settings

_HEADING = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[A-Z][^\n]{2,100}|[A-Z][A-Z0-9 \-/&,()]{6,100})\s*$")
_CONTINUATION = re.compile(r"^\s*(exception|except\b|unless\b|provided\b|note\b|notes\b|footnote|however\b|\*|\u2020|\u2021|\(\w\)\s)", re.I)
_TABLE = re.compile(r"(\|.+\|)|(\t.+\t)|(\s{3,}\S+\s{3,}\S+)")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def _hard_split(text: str, size: int) -> list[str]:
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut > start else end
        out.append(text[start:end].strip())
        start = end
    return [o for o in out if o]


def _split_unit(unit: str, size: int) -> list[str]:
    """One paragraph larger than `size`: split on sentence boundaries, hard-split only a single huge sentence."""
    pieces, cur = [], ""
    for s in _SENT.split(unit):
        if len(s) > size:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.extend(_hard_split(s, size))
        elif cur and len(cur) + 1 + len(s) > size:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_text(pages: list[dict], chunk_size: int | None = None, overlap: int | None = None) -> list[dict]:
    size = chunk_size or settings.rag_chunk_size          # read at call time, not frozen at import
    overlap = settings.rag_chunk_overlap if overlap is None else overlap
    chunks: list[dict] = []

    for p in pages:
        raw = p.get("text") or ""
        paras = [s.strip() for s in re.split(r"\n{2,}", raw) if s.strip()]
        if len(paras) <= 1 and "\n" in raw:                # text with single line breaks only
            paras = [s.strip() for s in raw.split("\n") if s.strip()]
        # glue qualifying paragraphs (Exception / Unless / footnote ...) to the rule they qualify
        units: list[str] = []
        glued: list[bool] = []
        for para in paras:
            if units and _CONTINUATION.match(para):
                units[-1] += "\n" + para
                glued[-1] = True
            else:
                units.append(para)
                glued.append(False)

        heading, cur, cur_len = "", [], 0

        def flush():
            nonlocal cur, cur_len
            body = "\n\n".join(cur).strip()
            if body:
                text = body if (not heading or body.startswith(heading)) else f"{heading}\n{body}"
                chunks.append({"text": text, "page": p.get("page"), "section": heading or None})
            cur, cur_len = [], 0

        for idx, unit in enumerate(units):
            first_line = unit.split("\n", 1)[0]
            if _HEADING.match(first_line) and "\n" not in unit and len(unit) <= 110:
                flush()
                heading = unit.strip()
                continue
            cap = size * 2 if (_TABLE.search(unit) or glued[idx]) else size     # a rule + its exception may use 2x, never split
            parts = [unit] if len(unit) <= cap else _split_unit(unit, size)
            for part in parts:
                if cur and cur_len + len(part) + 2 > cap:
                    tail = cur[-1] if len(cur[-1]) <= overlap else ""   # a short last paragraph is repeated as overlap
                    flush()
                    if tail:
                        cur, cur_len = [tail], len(tail)
                cur.append(part)
                cur_len += len(part) + 2
        flush()
    return chunks
