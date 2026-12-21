"""
The AI-SDV decision for one form field, as a pure function.

1) MAP    which source field is this item?  (source_mapping.resolve — never by
           value similarity or list position)
2) COMPARE with the comparator chosen by the field's configured type/unit/options
           (comparators.compare)
Anything that cannot be decided safely is returned as AMBIGUOUS /
NEEDS_MAPPING_REVIEW / NOT_COMPARABLE rather than forced into MATCH/MISMATCH.
This module only REPORTS match / mismatch. It never raises a query: that is the CRA's manual
"Raise Query" action, exactly as in AI-Checker.
The source value is reported exactly as extracted. Mapping confidence and
extraction confidence are separate inputs to the final figure.
"""
from dataclasses import dataclass
from typing import Optional

from ai_service.common.comparators import FieldMeta, compare
from ai_service.sdv.source_mapping import QuestionMeta, SourceField, resolve
from ai_service.common.value_utils import normalize_alnum


@dataclass
class JudgedField:
    question_id: str
    question_title: str
    submitted_value: str
    source_value_found: Optional[str]
    verdict: str
    confidence: float
    note: str
    source_field_name: Optional[str] = None
    source_original: Optional[str] = None
    source_unit: Optional[str] = None
    mapping_status: Optional[str] = None
    mapping_confidence: Optional[float] = None
    comparison_basis: Optional[str] = None


HANDWRITING_NOTE = (
    "This source looks handwritten or low quality, so the AI result is not relied on. "
    "Check the paper source."
)


def judge(q, submitted: str, proposal, source_fields: list[SourceField], df: dict[str, int],
          confirmed: frozenset[str], reliability: Optional[int], corpus_norm: str,
          unreliable: bool = False) -> Optional[JudgedField]:
    """`unreliable`: the source document looks handwritten / poorly scanned. Such a
    document is never relied on: a difference is UNCLEAR (so no query is raised) and
    even a match is only reported with capped confidence."""
    unit = getattr(getattr(q, "validation", None), "unit", None)
    meta = QuestionMeta(q.id, q.title, q.description, tuple(getattr(q, "aliases", None) or ()), q.type, unit)
    m = resolve(meta, proposal.source_field_name, proposal.source_value_found, proposal.confidence, source_fields, df, confirmed)
    extraction = (reliability / 100) if reliability is not None else 0.5   # unknown scan quality is NOT 80 %

    def out(verdict, conf, note, field=None, comp=None):
        return JudgedField(
            question_id=q.id, question_title=q.title, submitted_value=submitted,
            source_value_found=field.value if field else None, verdict=verdict,
            confidence=round(max(0.0, min(1.0, conf)), 2), note=note,
            source_field_name=field.name if field else None,
            source_original=field.value if field else None,
            source_unit=comp.source_unit if comp else None,
            mapping_status=m.status, mapping_confidence=round(m.confidence, 2),
            comparison_basis=comp.basis if comp else None,
        )

    blank = not submitted.strip()
    if m.status == "NONE":
        if blank:
            return None  # nothing submitted and nothing found: no discrepancy to report
        # Do not claim "not found in source" when the value is plainly in the text: the
        # document may hold it under a label we could not tie to this field.
        sv = normalize_alnum(submitted)
        if len(sv) >= 4 and sv in corpus_norm:
            return out("AMBIGUOUS", 0.0, "The submitted value appears in the document text, but it could not be tied to a "
                                          "labelled field for this item. Please check it manually.")
        return out("NOT_FOUND_IN_SOURCE", 0.5 * extraction,
                   f"None of the {len(source_fields)} fields read from the source document matches this item.")
    if m.status in ("AMBIGUOUS", "NEEDS_MAPPING_REVIEW"):
        return out(m.status, 0.0, m.reason, field=m.field)

    field = m.field
    # An extraction that invented a value must not be trusted: it has to be in the document text.
    if normalize_alnum(field.value) and normalize_alnum(field.value) not in corpus_norm:
        return out("AMBIGUOUS", 0.0, f'The extracted value "{field.value}" is not found in the document text.', field=field)
    if blank:
        return out("MISSING_IN_SUBMISSION", m.confidence * extraction, f'The source shows "{field.value}" but nothing was submitted.', field=field)

    comp = compare(FieldMeta(q.type, unit, [o.label for o in (q.options or [])]), submitted, field.value)
    verdict, note = comp.outcome, comp.basis
    low_scan = reliability is not None and reliability < 60
    if verdict == "MISMATCH" and (low_scan or unreliable):
        verdict = "UNCLEAR"
        note = (f"Values differ. {HANDWRITING_NOTE} ({comp.basis})" if unreliable else
                f"Values differ, but this scan is only {reliability}% accurate, so it may be a misread. "
                f"Check the paper source. ({comp.basis})")
    if m.status == "PLAUSIBLE" and m.confidence < 0.7 and verdict in ("MATCH", "MISMATCH"):
        note += " Field mapping is unconfirmed."
    # Not 100% just because two strings agree: bounded by how sure the mapping and the scan are.
    confidence = m.confidence * extraction
    if unreliable and verdict == "MATCH":
        # "5" misread as "6" matches in both directions: a handwritten / model-read source can never CONFIRM a value.
        verdict = "UNCLEAR"
        note = f"The values look the same, but the source is handwritten or model-read, so this is not confirmed. {HANDWRITING_NOTE} ({comp.basis})"
        confidence = min(confidence, 0.6)
    return out(verdict, confidence, note, field=field, comp=comp)
