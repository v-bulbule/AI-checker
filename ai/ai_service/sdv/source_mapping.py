"""
Source-field mapping: decide WHICH source field corresponds to a form field
before any value is compared.

Never maps by list position or by value similarity. A proposed mapping (from
the LLM) is accepted only when the source field's own label is supported by the
form field's configured label, description or aliases, weighting each word by
how distinctive it is across the form (a word that appears in several field
labels, like "date", proves little). Otherwise the result is
NEEDS_MAPPING_REVIEW / AMBIGUOUS and no verdict is forced.

An explicit, audited human confirmation (confirmed_labels) always wins.
"""
import re
from dataclasses import dataclass
from typing import Optional

_STOP = {"of", "the", "a", "an", "and", "for", "in", "at", "to", "is", "on", "by", "with", "or"}


@dataclass
class QuestionMeta:
    id: str
    title: str
    description: Optional[str] = None
    aliases: tuple[str, ...] = ()
    kind: str = "short_text"
    unit: Optional[str] = None


@dataclass
class SourceField:
    name: str
    value: str                      # original text, never normalised in place
    section: Optional[str] = None
    page: Optional[int] = None


@dataclass
class Mapping:
    status: str                     # CONFIRMED | PLAUSIBLE | AMBIGUOUS | NEEDS_MAPPING_REVIEW | NONE
    field: Optional[SourceField]
    confidence: float
    reason: str


def norm_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def tokens(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if w in _STOP:
            continue
        out.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return out


def token_doc_freq(labels: list[str]) -> dict[str, int]:
    df: dict[str, int] = {}
    for label in labels:
        for t in tokens(label):
            df[t] = df.get(t, 0) + 1
    return df


def _w(token: str, df: dict[str, int]) -> float:
    return 1.0 / max(1, df.get(token, 1))


def label_score(q: QuestionMeta, source_label: str, df: dict[str, int]) -> float:
    """Weighted Dice between the source label and the best of the form field's
    title / title+description / each alias."""
    s = tokens(source_label)
    if not s:
        return 0.0
    # Also try the title without bracketed parts: "Body weight (kg)" -> "Body weight",
    # so units and notes in the form label do not dilute the match.
    bare_title = re.sub(r"\([^)]*\)", " ", q.title)
    candidates = [tokens(q.title), tokens(bare_title), tokens(q.title) | tokens(q.description or "")]
    candidates += [tokens(a) for a in q.aliases if a.strip()]
    best = 0.0
    for c in candidates:
        if not c:
            continue
        inter = c & s
        wi = sum(_w(t, df) for t in inter)
        wc, ws = sum(_w(t, df) for t in c), sum(_w(t, df) for t in s)
        best = max(best, 2 * wi / (wc + ws) if (wc + ws) else 0.0)
    return best


def resolve(
    q: QuestionMeta,
    proposed_name: Optional[str],
    proposed_value: Optional[str],
    llm_confidence: float,
    source_fields: list[SourceField],
    df: dict[str, int],
    confirmed_labels: frozenset[str] = frozenset(),
) -> Mapping:
    # 1. A person already confirmed this mapping (audited): it wins outright.
    hits = [f for f in source_fields if norm_label(f.name) in confirmed_labels]
    if hits:
        if len({h.value for h in hits}) == 1 or len(hits) == 1:
            return Mapping("CONFIRMED", hits[0], 1.0, "Mapping confirmed by an authorised reviewer.")
        return Mapping("AMBIGUOUS", None, 0.0, f'Confirmed label appears {len(hits)} times with different values (repeated rows?); pick one.')

    if not proposed_name and not proposed_value:
        return Mapping("NONE", None, 0.0, "No source field was proposed for this item.")
    if not proposed_name:
        return Mapping("AMBIGUOUS", None, 0.0, "A value was quoted without naming the labelled source field it came from.")

    cand = [f for f in source_fields if norm_label(f.name) == norm_label(proposed_name)]
    if not cand:
        return Mapping("NEEDS_MAPPING_REVIEW", None, 0.0, f'Proposed source field "{proposed_name}" is not among the extracted fields.')
    if len(cand) > 1 and proposed_value:
        narrowed = [f for f in cand if norm_label(f.value) == norm_label(proposed_value)]
        cand = narrowed or cand
    if len(cand) > 1 and len({norm_label(f.value) for f in cand}) > 1:
        return Mapping("AMBIGUOUS", None, 0.0, f'Label "{proposed_name}" appears {len(cand)} times with different values (repeated rows or visits); cannot tell which applies.')
    chosen = cand[0]

    score = label_score(q, chosen.name, df)
    best_other = max(((label_score(q, f.name, df), f) for f in source_fields if f is not chosen), key=lambda t: t[0], default=(0.0, None))
    if best_other[1] is not None and best_other[0] >= 0.5 and best_other[0] - score >= 0.3:
        return Mapping(
            "AMBIGUOUS", None, 0.0,
            f'"{chosen.name}" was proposed, but "{best_other[1].name}" matches this field\'s label much better.',
        )
    if score >= 0.5:
        return Mapping("PLAUSIBLE", chosen, round(min(0.95, 0.5 + 0.5 * score), 2), f'Label "{chosen.name}" matches the form field\'s label.')
    if score > 0 and llm_confidence >= 0.8:
        return Mapping("PLAUSIBLE", chosen, 0.55, f'Weak label support for "{chosen.name}"; treat as unconfirmed.')
    return Mapping("NEEDS_MAPPING_REVIEW", chosen, 0.0, f'"{chosen.name}" is not clearly the same item as this field; confirm the mapping to proceed.')


def propose_by_label(
    questions: list,
    source_fields: list[SourceField],
    df: dict[str, int],
    min_score: float = 0.75,
    margin: float = 0.15,
) -> dict[str, "ProposedMatch"]:
    """Code-only mapping: a form field whose label clearly equals one extracted source
    label (and clearly beats every other source label) is mapped without any LLM call.
    Anything less clear is left to the LLM, and resolve() still validates both."""
    out: dict[str, ProposedMatch] = {}
    if not source_fields:
        return out
    for q in questions:
        unit = getattr(getattr(q, "validation", None), "unit", None)
        meta = QuestionMeta(q.id, q.title, q.description, tuple(getattr(q, "aliases", None) or ()), q.type, unit)
        best_by_label: dict[str, tuple[float, SourceField]] = {}
        for f in source_fields:
            sc, key = label_score(meta, f.name, df), norm_label(f.name)
            if key and (key not in best_by_label or sc > best_by_label[key][0]):
                best_by_label[key] = (sc, f)
        ranked = sorted(best_by_label.values(), key=lambda t: -t[0])
        if not ranked:
            continue
        s1, f1 = ranked[0]
        s2 = ranked[1][0] if len(ranked) > 1 else 0.0
        if s1 >= min_score and s1 - s2 >= margin:
            out[q.id] = ProposedMatch(f1.name, f1.value, round(s1, 2))
    return out


@dataclass
class ProposedMatch:
    source_field_name: str
    source_value: str
    label_score: float
