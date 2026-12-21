"""Query expansion for protocol retrieval: add the clinical synonyms / abbreviations a protocol may use instead of
the words in the form ("SBP" vs "systolic blood pressure", "AE" vs "adverse event").

Deterministic on purpose (no model call): same query -> same expansion, no latency, nothing to hallucinate.
The ORIGINAL query is always kept first; expansions are appended as extra terms, so they can only add recall."""
from __future__ import annotations

import re

# Each group lists terms that mean the same thing. Matching is whole-word, case-insensitive.
_GROUPS: list[tuple[str, ...]] = [
    ("adverse event", "ae", "aes", "adverse experience", "side effect"),
    ("serious adverse event", "sae", "saes"),
    ("concomitant medication", "con med", "conmed", "concomitant therapy", "prior and concomitant"),
    ("inclusion criteria", "inclusion criterion"),
    ("exclusion criteria", "exclusion criterion", "ineligible", "not eligible"),
    ("informed consent", "icf", "consent form"),
    ("systolic blood pressure", "sbp", "systolic bp"),
    ("diastolic blood pressure", "dbp", "diastolic bp"),
    ("blood pressure", "bp"),
    ("heart rate", "hr", "pulse"),
    ("body mass index", "bmi"),
    ("electrocardiogram", "ecg", "ekg"),
    ("alanine aminotransferase", "alt", "sgpt"),
    ("aspartate aminotransferase", "ast", "sgot"),
    ("estimated glomerular filtration rate", "egfr", "gfr", "renal function", "creatinine clearance"),
    ("haemoglobin", "hemoglobin", "hb", "hgb"),
    ("white blood cell", "wbc", "leukocyte"),
    ("platelet", "plt", "thrombocyte"),
    ("visit window", "visit schedule", "schedule of assessments", "schedule of activities", "soa", "study day"),
    ("screening", "screen"),                                 # NOT "baseline": a different visit
    ("randomization", "randomisation", "randomized", "randomised"),
    ("date of birth", "dob", "birth date"),
    ("dose", "dosage", "dosing", "dose level"),
    ("discontinuation", "early termination", "et visit"),     # NOT "withdrawal": consent withdrawal is another concept
    ("withdrawal of consent", "consent withdrawal", "withdraw consent"),
    ("pregnancy", "pregnant", "hcg", "childbearing potential", "wocbp"),
    ("laboratory", "lab", "labs", "clinical chemistry", "haematology", "hematology"),
    ("principal investigator", "pi", "investigator"),
    ("investigational product", "ip", "study drug", "study medication", "imp"),
    ("safety", "toxicity", "tolerability"),
]


def _build() -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for group in _GROUPS:
        for term in group:
            index.setdefault(term, [])
            index[term] += [t for t in group if t != term and t not in index[term]]
    return index


_INDEX = _build()
_NEGATED = re.compile(r"\b(?:not|no|non|without|never)[\s-]+$")
_PATTERNS = [(term, re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", re.I)) for term in sorted(_INDEX, key=len, reverse=True)]


def expansion_terms(query: str, limit: int = 12) -> list[str]:
    """Synonyms/abbreviations for the clinical terms found in `query`, minus anything already in it."""
    lowered = (query or "").lower()
    out: list[str] = []
    for term, pat in _PATTERNS:
        m = pat.search(lowered)
        if m and not _NEGATED.search(lowered[:m.start()]):   # "not <term>" must not pull in the term's synonyms
            for syn in _INDEX[term]:
                if syn not in lowered and syn not in out:
                    out.append(syn)
        if len(out) >= limit:
            break
    return out[:limit]


def expand_query(query: str, limit: int = 12) -> str:
    extra = expansion_terms(query, limit)
    return f"{query}\n{' '.join(extra)}" if extra else query
