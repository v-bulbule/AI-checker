"""Guardrails between the LLM and the reviewer.

The model may PROPOSE an observation. Code decides what survives:
  * it can never produce FAIL (only a verified rule can);
  * evidence is replaced by the retrieved passage it points at (by [Source n]), so a model-invented
    document / page / quote cannot reach the screen;
  * a finding must carry a VERBATIM quote that exists in the text the model was actually shown;
  * the limit in that quote is compared with the entered value IN CODE (direction and unit): a finding the cited
    text contradicts is withheld, an invented limit is withheld;
  * every figure claimed as a limit must exist in the cited text; every other number must exist in the entered
    values or the cited text;
  * NO_ISSUE is not free: when a protocol is attached it must name the passage(s) it was checked against and the
    evidence must be complete (status FOUND/PARTIAL), otherwise the answer is UNABLE_TO_VERIFY, never PASS;
  * confidence never changes a status; severity of an AI-only finding is always MINOR;
  * if nothing survives, the answer is UNABLE_TO_VERIFY (no query), not a guess."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ai_service.contracts import Evidence
from ai_service.common.value_utils import normalize_alnum
from ai_service.validation.protocol_text import norm

_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


@dataclass
class Guarded:
    status: str                      # NEEDS_REVIEW | UNABLE_TO_VERIFY | PASS
    reason: str
    evidence: list[Evidence] = field(default_factory=list)
    query: Optional[str] = None
    notes: list[str] = field(default_factory=list)


_STOP = frozenset("""this that with from have been were will would should could there their which what when where about answer entered value
field question protocol study please confirm correct entry given provided stated states states required requires specified
participant subject patient site data form record recorded information""".split())


def _text_of(e: Evidence) -> str:
    """The text the model actually saw for this passage (falls back to the short snippet for stored/legacy evidence)."""
    return e.shown or e.snippet or ""


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", (text or "").lower()) if w not in _STOP}


def _supports(reason_text: str, snippet: str) -> bool:
    """The cited passage must actually be ABOUT what the observation says: share a number (also "v2.0"), a distinctive
    word (5+ letters), or at least two content words. Existence of a retrieved passage is not support: any answer
    retrieves five passages."""
    nums = lambda t: {str(int(float(n))) if float(n) == int(float(n)) else n for n in re.findall(r"\d+(?:\.\d+)?", t or "")}  # noqa: E731
    if nums(reason_text) & nums(snippet):
        return True
    shared = {w.rstrip("s") for w in _content_words(reason_text)} & {w.rstrip("s") for w in _content_words(snippet)}
    return len(shared) >= 2 or any(len(w) >= 5 for w in shared)


def ground_evidence(model_evidence: list[Evidence], candidates: list[Evidence]) -> tuple[list[Evidence], list[str]]:
    """Keep a model-cited evidence item only if its document AND page match something that
    was really retrieved; return the RETRIEVED item (never the model's own page/snippet)."""
    kept: list[Evidence] = []
    notes: list[str] = []
    for m in model_evidence:
        same_doc = [c for c in candidates if normalize_alnum(c.document) == normalize_alnum(m.document)]
        match = next((c for c in same_doc if m.page is not None and c.page == m.page), None)
        if match is None and m.page is None and same_doc:
            # No page given: take the passage that best matches what the model quoted, never just "the first of that document".
            mw = _content_words(m.snippet or "")
            best = max(same_doc, key=lambda c: len(mw & _content_words(_text_of(c))))
            match = best if mw and len(mw & _content_words(_text_of(best))) >= 2 else None
        if match is None:
            notes.append(f'Dropped evidence "{m.document}"' + (f" p.{m.page}" if m.page else "") +
                         ": it was not among the retrieved protocol passages.")
        elif all(match.snippet != k.snippet or match.page != k.page for k in kept):
            kept.append(match)
    return kept, notes


def _canon_numbers(text: str) -> set[str]:
    """Numbers in `text`, compared by VALUE: "04" == "4", "5.0" == "5", "1,000" == "1000"."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text or "")
    out = set()
    for n in _NUM.findall(text):
        f = float(n)
        out.add(str(int(f)) if f == int(f) else repr(f))
    return out


def unsupported_numbers(text: str, allowed_sources: list[str]) -> list[str]:
    pool: set[str] = set()
    for s in allowed_sources:
        pool |= _canon_numbers(s)
    return sorted(_canon_numbers(text) - pool)


# --------------------------------------------------------------------------- limits decided in code
_OPS = [
    ("<=", r"<=|\u2264|no more than|not more than|not greater than|at most|maximum of|maximum|max\.?|up to|not exceed(?:ing)?|within"),
    (">=", r">=|\u2265|at least|no less than|not less than|minimum of|minimum|min\.?"),
    ("<", r"<|less than|below|under|fewer than"),
    (">", r">|greater than|more than|above|over|exceed(?:s|ing)?"),
]
_LIMIT = re.compile(
    r"(?P<le>" + _OPS[0][1] + r")|(?P<ge>" + _OPS[1][1] + r")|(?P<lt>" + _OPS[2][1] + r")|(?P<gt>" + _OPS[3][1] + r")", re.I)
_LIMIT_NUM = re.compile(r"(?:\s*(?:of|to|than)\b)?\s*(\d+(?:[.,]\d+)?)\s*([A-Za-z%\u00b5]+(?:/[A-Za-z]+)?)?")
_EXCLUSION_WORDS = re.compile(r"\b(exclu\w*|ineligible|not eligible|prohibit\w*|not permitted|must not|may not|disqualif\w*)\b", re.I)
_UNIT_ALIASES = {"mg": "mg", "milligram": "mg", "milligrams": "mg", "g": "g", "ml": "ml", "kg": "kg", "years": "y", "year": "y",
                 "yrs": "y", "days": "d", "day": "d", "hours": "h", "hour": "h", "hrs": "h", "h": "h", "d": "d", "y": "y"}


def _unit(u: Optional[str]) -> Optional[str]:
    u = (u or "").lower().strip()
    return _UNIT_ALIASES.get(u, u or None)


def extract_limits(text: str) -> list[tuple[str, float, Optional[str]]]:
    """[(operator, number, unit)] for each "<comparator> <number>" in `text` (e.g. "< 100 x10^9/L", "at least 18 years")."""
    out = []
    for m in _LIMIT.finditer(text or ""):
        n = _LIMIT_NUM.match(text, m.end())
        if not n:
            continue
        op = "<=" if m.group("le") else ">=" if m.group("ge") else "<" if m.group("lt") else ">"
        out.append((op, float(n.group(1).replace(",", ".")), _unit(n.group(2))))
    return out


def _holds(op: str, limit: float, x: float) -> bool:
    return {"<=": x <= limit, ">=": x >= limit, "<": x < limit, ">": x > limit}[op]


def _entered_number(entered_value: str) -> tuple[Optional[float], Optional[str]]:
    m = re.fullmatch(r"\s*(-?\d+(?:[.,]\d+)?)\s*([A-Za-z%\u00b5]+(?:/[A-Za-z]+)?)?\s*", entered_value or "")
    return (float(m.group(1).replace(",", ".")), _unit(m.group(2))) if m else (None, None)


def limit_verdict(quote: str, entered_value: str, context: str = "") -> Optional[str]:
    """Compare the entered number with the limit(s) in the cited quote. "VIOLATES" | "SATISFIES" | None (cannot decide
    in code: no number entered, no comparator in the quote, units differ, or the quote's meaning is ambiguous)."""
    x, xu = _entered_number(entered_value)
    limits = extract_limits(quote)
    if x is None or not limits:
        return None
    if any(u and xu and u != xu for _, _, u in limits):      # 2 g vs 1500 mg: never decide across units
        return None
    held = [_holds(op, lim, x) for op, lim, _ in limits]
    as_requirement = not all(held)          # a criterion to MEET is broken when any limit fails
    as_exclusion = any(held)                # an exclusion is broken when a limit holds
    if _EXCLUSION_WORDS.search(f"{quote} {context}"):
        violated = as_exclusion
    elif as_requirement == as_exclusion:
        violated = as_requirement           # both readings agree
    else:
        return None                         # ambiguous: leave it to a human
    return "VIOLATES" if violated else "SATISFIES"


_LIMIT_WORD_NUMBER = re.compile(
    r"\b(?:limit(?:s|ed)?|maximum|minimum|max|min|at most|at least|threshold|cap(?:ped)?|restrict(?:s|ed)?|require[sd]?|allow(?:s|ed)?|permit(?:s|ted)?)"
    r"\W+(?:\w+\W+){0,4}?(\d+(?:\.\d+)?)", re.I)


def claimed_limit_numbers(text: str) -> set[str]:
    """Figures the AI presents AS A PROTOCOL LIMIT ("limits the dose to 30 mg", "maximum of 20"). They must exist in the cited
    protocol text - the entered value does not count, otherwise an invented limit that happens to equal the entry passes."""
    return _canon_numbers(" ".join(m.group(1) for m in _LIMIT_WORD_NUMBER.finditer(text or "")))


def _quote_in(quote: str, shown: str) -> bool:
    q, s = norm(quote), norm(shown)
    return bool(q) and (q in s or normalize_alnum(quote) in normalize_alnum(shown))


def guard_llm_output(*, llm_status: str, reason: str, query: Optional[str], model_evidence: list[Evidence],
                     candidates: list[Evidence], entered_texts: list[str], applicable_rule_text: list[str],
                     entered_value: str, pack_active: bool = False, cited_rule_id: Optional[str] = None,
                     rule_evidence_by_id: Optional[dict] = None,
                     source: Optional[int] = None, quote: Optional[str] = None, checked_against: Optional[list[int]] = None,
                     evidence_status: Optional[str] = None, n_sources: Optional[int] = None,
                     require_evidence: bool = False, strict_quote: bool = False,
                     general_mode: bool = False, general_text: str = "") -> Guarded:
    notes: list[str] = []
    n = n_sources if n_sources is not None else len(candidates)
    if llm_status == "NO_ISSUE":
        if not require_evidence:                       # no protocol attached: judged against the check text only
            return Guarded("PASS", reason, [], None, notes)
        valid = [i for i in dict.fromkeys(checked_against or []) if 1 <= i <= n]
        rule_basis = bool(cited_rule_id and cited_rule_id in (rule_evidence_by_id or {}))
        if evidence_status in ("NONE", "CONFLICTING", "INCOMPLETE"):
            notes.append(f"NO_ISSUE not accepted: the protocol evidence is {evidence_status}.")
            return Guarded("UNABLE_TO_VERIFY",
                           f"The AI found no problem, but the protocol evidence was {evidence_status.lower()}, so this is not reported as checked. AI note: {reason}",
                           [], None, notes)
        if not (valid or rule_basis):
            notes.append("NO_ISSUE not accepted: it named no protocol passage or verified rule it was checked against.")
            return Guarded("UNABLE_TO_VERIFY",
                           f"The AI found no problem but did not name the protocol text it compared the answer with, so this is not reported as checked. AI note: {reason}",
                           [], None, notes)
        return Guarded("PASS", reason, [candidates[i - 1] for i in valid], None, notes)
    if llm_status == "INSUFFICIENT_INFORMATION":
        return Guarded("UNABLE_TO_VERIFY", reason, [], None, ["Model reported insufficient information."])

    if general_mode:
        # No protocol text exists for this field. The model may still point out a concrete data-quality concern, but only one it can
        # show IN THE FORM DATA: its quote must be copied from the answer, the other answers or the field's own text, and every
        # figure it states must come from those too. It can never claim a protocol rule, and it is at most NEEDS_REVIEW.
        basis = " ".join(entered_texts + [general_text])
        if not quote or not _quote_in(quote, basis):
            notes.append("General review: the quoted words are not in the entered data or the field text; observation withheld.")
            return Guarded("UNABLE_TO_VERIFY",
                           f"A possible data concern was noticed but could not be tied to the entered data, so it was not raised. AI note: {reason}",
                           [], None, notes)
        bad = unsupported_numbers(f"{reason} {query or ''}", entered_texts + [general_text])
        if bad:
            notes.append(f"General review: figure(s) {bad} are not in the entered data or the field text; observation withheld.")
            return Guarded("UNABLE_TO_VERIFY", f"A possible data concern used figure(s) ({', '.join(bad)}) that are not in the form data, so it was not raised.",
                           [], None, notes)
        q = query
        if q and not (normalize_alnum(entered_value) and normalize_alnum(entered_value) in normalize_alnum(q)):
            first = re.split(r"(?<=[.!?])\s", (reason or "").strip(), maxsplit=1)[0][:240]
            q = f'The entry "{entered_value}" needs confirmation. {first} Please verify against the source record and confirm or correct the entry.'
            notes.append("Query rebuilt so it quotes the actual entered value.")
        return Guarded("NEEDS_REVIEW", reason, [], q, notes)

    if pack_active:
        # A structured protocol is loaded: protocol-based support can come ONLY from a verified rule
        # that applies to this field. A merely similar-looking passage does not count.
        rule_evidence_by_id = rule_evidence_by_id or {}
        if cited_rule_id in rule_evidence_by_id:
            grounded = [rule_evidence_by_id[cited_rule_id]]
        else:
            grounded = []
            notes.append(f"Cited rule {cited_rule_id!r} is not a verified rule applying to this field." if cited_rule_id
                         else "AI observation cites no verified protocol rule.")
    else:
        if source is not None and 1 <= source <= n:
            grounded = [candidates[source - 1]]
        else:
            grounded, ev_notes = ground_evidence(model_evidence, candidates[:n] if n_sources is not None else candidates)
            notes += ev_notes
    if not grounded:
        notes.append("AI observation has no supporting protocol evidence among the retrieved passages; "
                     "it is not raised as a query (it cannot become a FAIL).")
        return Guarded("UNABLE_TO_VERIFY",
                       f"AI observation not supported by retrieved protocol evidence, so it was not raised. AI note: {reason}",
                       [], None, notes)

    shown = " ".join(_text_of(e) for e in grounded)
    if strict_quote and not pack_active:
        if not quote or not _quote_in(quote, shown):
            notes.append("Withheld: the quoted rule text does not appear verbatim in the passage the AI was shown.")
            return Guarded("UNABLE_TO_VERIFY",
                           f"AI observation withheld because the protocol wording it relies on could not be found in the passage shown. AI note: {reason}",
                           grounded, None, notes)
    elif not pack_active and not any(_supports(f"{reason} {query or ''}", _text_of(e)) for e in grounded):
        notes.append("Withheld: the cited protocol passage is not about what the AI observation says.")
        return Guarded("UNABLE_TO_VERIFY", f"AI observation not supported by the cited protocol passage, so it was not raised. AI note: {reason}",
                       [], None, notes)

    protocol_pool = [_text_of(e) for e in grounded] + applicable_rule_text + ([quote] if quote else [])
    invented = sorted(claimed_limit_numbers(f"{reason} {query or ''}") - set().union(*[_canon_numbers(s) for s in protocol_pool]))
    if invented and not pack_active:
        notes.append(f"Withheld: the AI states figure(s) {invented} as a protocol limit, but they are not in the cited protocol text.")
        return Guarded("UNABLE_TO_VERIFY",
                       f"AI observation withheld because it states a limit ({', '.join(invented)}) that is not in the protocol text shown.",
                       grounded, None, notes)
    sources = entered_texts + protocol_pool
    bad = unsupported_numbers(f"{reason} {query or ''}", sources)
    if bad:
        notes.append(f"Withheld: the AI text contains figure(s) {bad} found in neither the entered data nor the cited protocol text.")
        return Guarded("UNABLE_TO_VERIFY",
                       f"AI observation withheld because it relies on figure(s) {', '.join(bad)} that are not in the protocol text shown.",
                       grounded, None, notes)

    if not pack_active and quote:
        ctx = " ".join(filter(None, (g.section for g in grounded)))
        lv = limit_verdict(quote, entered_value, ctx)
        if lv == "SATISFIES":
            notes.append("Withheld: the entered value satisfies the limit in the quoted protocol text (checked in code).")
            return Guarded("UNABLE_TO_VERIFY",
                           "AI observation withheld: the entered value satisfies the protocol limit it quotes, so the cited text does not support a problem. "
                           f"AI note: {reason}", grounded, None, notes)

    q = query
    if q and not (normalize_alnum(entered_value) and normalize_alnum(entered_value) in normalize_alnum(q)):
        # A query must restate the value actually entered; otherwise rebuild it.
        first = re.split(r"(?<=[.!?])\s", (reason or "").strip(), maxsplit=1)[0][:240]
        q = f'The entry "{entered_value}" needs confirmation. {first} Please confirm or correct this entry.'
        notes.append("Query rebuilt so it quotes the actual entered value.")
    return Guarded("NEEDS_REVIEW", reason, grounded, q, notes)
