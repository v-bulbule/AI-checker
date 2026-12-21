"""Confidence calibration: the model's own "0.93" is a guess, so it is NOT used as the confidence.

Confidence is computed from things the code can check:
  evidence   - how many retrieved passages support the finding, and how well they match the question
  validation - whether guardrails had to withdraw/rebuild anything, and whether a verified rule is cited
  model      - the model's number, capped to a small weight so it can nudge but never decide

Result is in [0.05, 0.95]; only code-decided verdicts (rules) are reported as 1.0 elsewhere."""
from __future__ import annotations


def calibrate(*, model_confidence: float | None, evidence_count: int, retrieval_coverage: float | None = None,
              guardrail_notes: int = 0, cites_verified_rule: bool = False, verdict: str = "NEEDS_REVIEW") -> float:
    if verdict in ("UNABLE_TO_VERIFY",):
        return 0.2
    mc = 0.5 if model_confidence is None else min(max(float(model_confidence), 0.0), 1.0)
    score = 0.30 * mc                                        # the model's opinion: at most 30 %
    score += 0.30 if cites_verified_rule else 0.0            # structured, verified rule behind it
    score += 0.20 * min(evidence_count, 2) / 2               # supporting passages (2+ = full credit)
    score += 0.20 * (retrieval_coverage if retrieval_coverage is not None else 0.5)   # how well passages match
    score -= 0.10 * min(guardrail_notes, 3)                  # each withdrawn/rebuilt part lowers trust
    if verdict == "PASS":
        score = min(score, 0.85)                             # a model-only PASS is never near-certain
    if verdict == "PASS" and evidence_count == 0:
        score = min(score, 0.6)                              # "no issue" with nothing retrieved is weak
    return round(min(max(score, 0.05), 0.95), 2)
