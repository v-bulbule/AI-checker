"""Second-stage retrieval: section-aware reranking, context filtering and compression.

Stage 1 (dense + BM25 + RRF, in `KnowledgeBase`) casts a wide net. This module narrows it to what the model sees:

  * section intent   - the query says "exclusion", "schedule", "safety"... -> chunks from that kind of section rise
  * rerank           - fused score + query-term coverage + exact-phrase hits + section match (deterministic; a
                       cross-encoder can replace `rerank` later without touching callers)
  * filter           - drop near-duplicate chunks and chunks with no query overlap at all
  * compress         - keep only the sentences that matter (plus neighbours) instead of whole 2000-char chunks"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ai_service.rag.bm25 import _STOPWORDS, _stem  # same tokenisation as retrieval, so "overlap" means what BM25 means

_TOK = re.compile(r"[a-z0-9]+")

# intent -> (words in the QUERY that signal it, words in a chunk's HEADING / first lines that confirm it)
SECTION_INTENTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "inclusion": (("inclusion", "eligible", "eligibility", "criteria", "age", "consent"), ("inclusion", "eligibility")),
    "exclusion": (("exclusion", "exclude", "ineligible", "prohibited", "criteria"), ("exclusion",)),
    "schedule": (("visit", "window", "schedule", "day", "week", "timepoint", "assessment", "soa"),
                 ("schedule", "visit", "assessments", "activities", "timeline")),
    "safety": (("adverse", "ae", "sae", "safety", "toxicity", "discontinu", "stopping", "withdraw", "dose", "reduction"),
               ("safety", "adverse", "toxicity", "discontinuation", "withdrawal", "dose modification")),
    "medication": (("medication", "concomitant", "drug", "prohibited", "permitted", "dose", "treatment"),
                   ("concomitant", "prohibited", "medication", "treatment", "dosing", "investigational")),
    "laboratory": (("lab", "laboratory", "alt", "ast", "creatinine", "haemoglobin", "hemoglobin", "platelet", "egfr", "range", "limit"),
                   ("laboratory", "clinical", "assessments", "safety")),
}
_TABLE_LINE = re.compile(r"(\|.+\|)|(\t.+\t)|(\s{3,}\S+\s{3,}\S+)")


def _terms(text: str) -> list[str]:
    return [_stem(t) for t in _TOK.findall((text or "").lower()) if t not in _STOPWORDS and len(t) > 1]


def detect_intents(query: str) -> list[str]:
    q = (query or "").lower()
    return [name for name, (signals, _) in SECTION_INTENTS.items() if any(re.search(rf"\b{re.escape(s)}", q) for s in signals)]


def _heading(text: str) -> str:
    return " ".join((text or "").strip().splitlines()[:2])[:200].lower()


@dataclass
class Scored:
    chunk: object
    score: float          # final rerank score
    fused: float          # stage-1 RRF score
    coverage: float       # share of query terms present in the chunk (0-1)
    section_match: bool


def rerank(query: str, fused: list[tuple[object, float]], *, intents: list[str] | None = None,
           term_weights: dict[str, float] | None = None) -> list[Scored]:
    """`fused` = [(VectorChunk, rrf_score)]. Higher score = better. Pure and deterministic.
    `term_weights` (term -> IDF in the selected protocol) makes `coverage` count RARE terms: "tumour" matching means something,
    "participant" or "study" (in every chunk) hardly counts. Without it every term weighs the same."""
    q_terms = set(_terms(query))
    w = (lambda t: term_weights.get(t, 1.0)) if term_weights else (lambda t: 1.0)
    q_total = sum(w(t) for t in q_terms)
    intents = detect_intents(query) if intents is None else intents
    top = max((s for _, s in fused), default=0.0) or 1.0
    out: list[Scored] = []
    for chunk, rrf in fused:
        text = chunk.text
        c_terms = set(_terms(text))
        coverage = (sum(w(t) for t in q_terms & c_terms) / q_total) if q_total else 0.0
        head = _heading(text)
        section_match = any(h in head for i in intents for h in SECTION_INTENTS[i][1])
        phrase = 0.0
        words = [w for w in _TOK.findall(query.lower()) if w not in _STOPWORDS]
        for a, b in zip(words, words[1:]):                  # an adjacent query word pair appearing verbatim
            if f"{a} {b}" in text.lower():
                phrase = min(phrase + 0.05, 0.15)
        table_boost = 0.05 if ("schedule" in intents or "laboratory" in intents) and _TABLE_LINE.search(text) else 0.0
        score = 0.5 * (rrf / top) + 0.35 * coverage + phrase + (0.12 if section_match else 0.0) + table_boost
        out.append(Scored(chunk, score, rrf, coverage, section_match))
    out.sort(key=lambda s: (-s.score, getattr(s.chunk, "id", "")))
    return out


def filter_context(scored: list[Scored], *, min_coverage: float = 0.25, dup_overlap: float = 0.85) -> list[Scored]:
    """Drop chunks that are not about the question (relevance floor) and near-duplicates of a kept chunk.
    MAY RETURN []: "nothing relevant was found" is a real answer and must reach the checker as NONE - the single
    best chunk no longer survives by default. A section-heading match only rescues a chunk that also shares
    some terms with the question."""
    kept: list[Scored] = []
    kept_terms: list[set[str]] = []
    for s in scored:
        terms = set(_terms(s.chunk.text))
        if s.coverage < min_coverage and not (s.section_match and s.coverage >= 0.15):
            continue
        if any(terms and len(terms & k) / len(terms | k) >= dup_overlap for k in kept_terms):
            continue
        kept.append(s)
        kept_terms.append(terms)
    return kept


SHORTENED_MARK = " [...shortened]"
# Sentences that qualify a rule. They are kept whenever their neighbour is kept, before any plain filler.
PROTECT = re.compile(r"\b(not|no|never|except|unless|only|provided|however|must|shall|prohibited|permitted|footnote|note)\b|^\s*[*\u2020\u2021]", re.I)


def compress(text: str, query: str, max_chars: int) -> str:
    """Fit `text` into `max_chars` by keeping the sentences that overlap the query plus the sentences that QUALIFY
    them (negations, exceptions, footnotes, "unless / provided that"), in original order. A chunk that already
    fits is returned unchanged; a condensed one ends with ` [...shortened]` so the model and the guardrails know
    the passage is not complete."""
    if len(text) <= max_chars:
        return text
    budget = max_chars - len(SHORTENED_MARK)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    q = set(_terms(query))
    score = [len(q & set(_terms(s))) for s in sentences]
    keep: set[int] = set()
    used = 0

    def add(j: int) -> None:
        nonlocal used
        if 0 <= j < len(sentences) and j not in keep and used + len(sentences[j]) + 1 <= budget:
            keep.add(j)
            used += len(sentences[j]) + 1

    for i in sorted(range(len(sentences)), key=lambda i: (-score[i], i)):
        if score[i] == 0 and keep:
            break
        add(i)
        for j in (i - 2, i - 1, i + 1, i + 2):               # qualifying neighbours first
            if 0 <= j < len(sentences) and PROTECT.search(sentences[j]):
                add(j)
        for j in (i - 1, i + 1):
            add(j)
    if not keep:
        return text[:budget] + SHORTENED_MARK
    out = " ".join(sentences[i] for i in sorted(keep))
    return (out if len(out) <= budget else out[:budget]) + SHORTENED_MARK
