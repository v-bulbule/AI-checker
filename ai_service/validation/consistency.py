"""The last gate before a result reaches a reviewer: it must not contradict itself.

Three independent protections
  1. llm_self_contradiction()  - the model's verdict and its own reasoning must agree. "NO_ISSUE" with a
     reason that describes a broken rule (or an issue whose reason says the answer is fine) is an unreliable
     answer, so it becomes UNABLE_TO_VERIFY with no query - never a silent PASS and never a query.
  2. out_of_scope_reason()     - protocol retrieval / the model may not decide form configuration
     (mandatory fields, dropdown option lists, field types). Such observations are discarded.
  3. normalise_result()        - PASS / UNABLE_TO_VERIFY / NOT_APPLICABLE never carry a query, a severity or
     query eligibility, and an actionable finding that rests on protocol evidence nobody could verify is
     downgraded to UNABLE_TO_VERIFY (no protocol evidence is not a FAIL, and not a query).
"""
from __future__ import annotations

import re
from typing import Optional

# --------------------------------------------------------------------------- 1. verdict vs. reasoning
_NEG = r"(?:\b(?:no|not|never|without|neither|nor|nothing)|n't)"
# Wording that says "a rule is broken / the answer conflicts".
_VIOLATION = re.compile(
    r"\b(violat\w*|breach\w*|exceed\w*|contradict\w*|inconsistent with|conflicts? with|does not (?:meet|satisfy|comply)|"
    r"fails? to (?:meet|satisfy|comply)|not (?:permitted|allowed|eligible|within)|outside (?:the )?(?:permitted|allowed|protocol|range|limit|window)|"
    r"is (?:below|above) the (?:minimum|maximum|limit)|excluded by|is an exclusion|ineligible|"
    r"(?:does not|doesn't|do not|don't) (?:match|equal|agree|correspond|conform)|not (?:matching|equal to|the same as|in line with|in agreement|"
    r"consistent|correct|valid for|as required|as specified)|differs? (?:from|than)|different from|mismatch\w*|discrepan\w+|incorrect|wrong|"
    r"(?:lower|less|smaller|higher|greater|larger|more) than the (?:minimum|maximum|required|permitted|allowed|specified|protocol)|"
    r"(?:below|above|under|over) the (?:minimum|maximum|required|permitted|allowed|specified|protocol)|"
    r"differing)\b", re.I)
# Wording that says "this is fine".
_ALL_FINE = re.compile(
    r"\b(no (?:issue|problem|violation|contradiction|concern|discrepanc\w+|conflict)s?|is valid|are valid|is consistent|"
    r"are consistent|consistent with|complies|compliant|within (?:the )?(?:permitted|allowed|protocol|range|limit|window)|"
    r"meets? (?:the )?(?:criteria|requirement\w*)|is acceptable|does not (?:violate|break|contradict|conflict)|"
    r"no rule is (?:broken|violated))\b", re.I)


# Clauses end at . ; ! ? , and at but/however/although/though/yet/whereas/so/which/therefore/thus/hence/because: a negation
# ("There is NO exception documented, so the dose EXCEEDS the maximum") must not reach across them.
_CLAUSE_SPLIT = re.compile(r"(?<=[.;!?,])\s+|\b(?:but|however|although|though|yet|whereas|so|which|therefore|thus|hence|because)\b", re.I)
# A negation binds only the next few words, not the whole rest of the clause.
_NEG_WORD = re.compile(rf"{_NEG}(?:\W+\w+){{0,5}}\W*$", re.I)


def _asserted(pattern: re.Pattern, text: str) -> Optional[str]:
    """First match of `pattern` that is not negated earlier in the SAME clause.

    A negation covers the whole rest of its clause, so "There is no protocol rule violated or contradiction"
    is negated for both words (the old 24-character window missed the second one). Clauses end at a full stop,
    a semicolon, or "but / however / although / yet / whereas", so "No issue, but 30 mg exceeds the limit"
    is still caught."""
    for clause in _CLAUSE_SPLIT.split(text or ""):
        if not clause:
            continue
        for m in pattern.finditer(clause):
            if _NEG_WORD.search(clause[:m.start()]):
                continue
            return m.group(0)
    return None


def llm_self_contradiction(llm_status: str, reason: str, query: Optional[str]) -> Optional[str]:
    """Why the model's own output contradicts itself, or None when it is coherent.

    NO_ISSUE + a reason that asserts a violation  -> contradiction.
    An issue status + a reason that only says the answer is fine -> contradiction."""
    text = reason or ""
    if llm_status == "NO_ISSUE":
        hit = _asserted(_VIOLATION, text)
        if hit:
            return f'the AI answered "no issue" but its own reason says "{hit}"'
    elif llm_status in ("POTENTIAL_ISSUE", "CONFIRMED_ISSUE", "QUERY_REQUIRED"):
        fine, broken = _asserted(_ALL_FINE, text), _asserted(_VIOLATION, text)
        # "no contradiction, but the entry is unclear / incomplete" is a coherent reason for an issue.
        unclear = re.search(r"\b(unclear|ambiguous|incomplete|illegible|missing|unreadable|cannot|unable|unspecified|vague)\b", text, re.I)
        if fine and not broken and not unclear:
            return f'the AI flagged an issue but its own reason says "{fine}"'
    return None


# --------------------------------------------------------------------------- 2. form configuration is not the protocol's business
_CONFIG_CLAIMS = [
    # "mandatory" / "optional" are ordinary PROTOCOL words ("stopping is mandatory after Grade 3"); only a claim about the
    # form field itself is configuration.
    re.compile(r"\b(?:field|question|item)\b[^.]{0,40}\b(?:is|be|being|as|should be|must be)\s+(?:required|compulsory|mandatory|optional)\b(?!\s+to\b)", re.I),   # "is required TO BE REPORTED within 24 h" is a protocol requirement, not a form-configuration claim
    re.compile(r"\b(?:make|making|set|mark)\s+(?:it|this(?:\s+\w+){0,3}|the(?:\s+\w+){1,4})\s+(?:as\s+)?(?:required|mandatory|optional)\b", re.I),
    re.compile(r"\bdrop-?\s?down\b[^.]{0,40}\b(?:option|list|value|choice|configur\w+)", re.I),
    re.compile(r"\b(?:option list|list of options|available options|missing option|add(?:ing)? (?:an? )?(?:new )?option|"
               r"not (?:in|among|one of) the (?:available|configured|dropdown|form) (?:options|choices|list))\b", re.I),
    re.compile(r"\b(?:field type|input type|should be (?:a |an )?(?:dropdown|date picker|number field|text field|checkbox)|"
               r"input format|data type|form (?:design|configuration|setup))\b", re.I),
]


def out_of_scope_reason(reason: str, query: Optional[str]) -> Optional[str]:
    """Why an AI/RAG observation is about FORM CONFIGURATION (and therefore discarded), or None."""
    text = f"{reason or ''} {query or ''}"
    for rx in _CONFIG_CLAIMS:
        m = rx.search(text)
        if m:
            return (f'it concerns form configuration ("{m.group(0).strip()}"). Mandatory fields, dropdown options and field types are '
                    "decided only by the form definition, never by the protocol text or the AI")
    return None


# --------------------------------------------------------------------------- 3. the result itself
def normalise_result(result):
    """Return `result` made internally consistent. Works on an AICheckResult (duck-typed)."""
    upd: dict = {}
    notes = list(result.guardrail_notes or [])
    verdict = result.verdict
    actionable = verdict in ("FAIL", "NEEDS_REVIEW")

    # (a) a finding that rests on a protocol rule nobody could verify, with no evidence at all
    ref = result.protocol_reference or {}
    protocol_based = bool(ref.get("protocolId"))
    if actionable and protocol_based and not result.rule_verified and not result.evidence and not result.exception_documented:
        upd.update(verdict="UNABLE_TO_VERIFY", status="INSUFFICIENT_INFORMATION")
        notes.append("Downgraded to UNABLE_TO_VERIFY: the finding relies on a protocol rule with no verified evidence, so no query is raised.")
        actionable = False
        verdict = "UNABLE_TO_VERIFY"

    # (b) only an actionable finding may carry a query / severity / eligibility
    if not actionable and verdict is not None:
        if result.suggested_query or result.query_eligible or result.severity or result.severity_label:
            notes.append(f"A {verdict} result cannot recommend a query; the query was removed.")
        upd.update(suggested_query=None, query_eligible=False, severity=None, severity_label=None)
    if upd:
        upd["guardrail_notes"] = notes
        return result.model_copy(update=upd)
    return result
