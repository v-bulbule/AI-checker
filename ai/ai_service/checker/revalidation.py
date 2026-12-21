"""Stale-verdict handling: detect verdicts whose inputs changed, and re-run them.

A verdict is stale when (a) any answer in its submission changed after it was made, or (b) the protocol
version / rule pack, the rule set, the form configuration or the checker version changed. A stale verdict
may not become a query (see query_workflow) and is flagged so a reviewer - or POST /api/checker/revalidate -
re-runs it. The code-only layers re-run instantly; only AI-layer results cost a model call."""
from __future__ import annotations

import logging
from typing import Optional
from typing import Awaitable, Callable

from ai_service.contracts import AICheckResult, Submission
from ai_service.checker.ai_checker import PROMPT_VERSION
from ai_service.validation.engine import validate_deterministic
from ai_service.validation.fingerprint import make_fingerprint, stale_reasons

log = logging.getLogger("proctth.validation")


def _current_fingerprints(form, submission, protocol_provider=None, rule_packs=None) -> Optional[dict[str, dict]]:
    """question id -> current fingerprint, or None when the protocol layer could not be evaluated."""
    try:
        sv = validate_deterministic(form, submission, protocol_provider, rule_packs)
    except Exception as e:  # noqa: BLE001 - a broken protocol must not hide stale answers
        log.warning("staleness: protocol context unavailable (%s)", type(e).__name__)
        return None
    sig = getattr(protocol_provider, "kb_signature", None)       # same [[id, sha256]] the checker puts in its fingerprint
    return {q.id: make_fingerprint(form, q, submission, sv, PROMPT_VERSION,
                                   kb_docs=sig(q.ai_checker.knowledge_base_ids) if (sig and q.ai_checker.knowledge_base_ids) else None)
            for s in form.sections for q in s.questions}


def annotate_stale(form, submission, results: list[AICheckResult], protocol_provider=None, rule_packs=None,
                   legacy_is_stale: bool = True) -> list[AICheckResult]:
    """The same results with `stale` / `staleReasons` filled in (computed now, never trusted from storage)."""
    current = _current_fingerprints(form, submission, protocol_provider, rule_packs)
    out = []
    for r in results:
        if r.fingerprint is None and not legacy_is_stale:
            out.append(r.model_copy(update={"stale": False, "stale_reasons": []}))
            continue
        if current is None:
            if r.fingerprint is None:
                reasons = stale_reasons(None, {"answers": {}, "context": ""})
            else:  # protocol context unknown: judge by the answers alone
                from ai_service.validation.fingerprint import answers_part
                reasons = stale_reasons(r.fingerprint, {"answers": answers_part(submission, r.question_id),
                                                        "context": r.fingerprint.get("context")})
        else:
            cur = current.get(r.question_id)
            reasons = stale_reasons(r.fingerprint, cur) if cur else ["This field is no longer on the form."]
        out.append(r.model_copy(update={"stale": bool(reasons), "stale_reasons": reasons}))
    return out


def latest_per_question(results: list[AICheckResult]) -> dict[str, AICheckResult]:
    latest: dict[str, AICheckResult] = {}
    for r in sorted(results, key=lambda x: x.created_at):
        latest[r.question_id] = r
    return latest


def stale_questions(form, submission, results: list[AICheckResult], **kw) -> dict[str, list[str]]:
    """question id -> reasons, for fields whose LATEST verdict is out of date."""
    annotated = annotate_stale(form, submission, list(latest_per_question(results).values()), **kw)
    return {r.question_id: r.stale_reasons for r in annotated if r.stale}


async def revalidate_stale(
    form, submission: Submission, results: list[AICheckResult],
    run_check: Callable[[str], Awaitable[AICheckResult]], **kw
) -> tuple[list[AICheckResult], dict[str, str]]:
    """Re-run every field whose latest verdict is stale. `run_check(question_id)` re-runs one field (the host
    supplies it, so permissions and storage stay with the host).
    -> (new results, {question id: why it could not be re-run})."""
    fresh: list[AICheckResult] = []
    skipped: dict[str, str] = {}
    for qid in stale_questions(form, submission, results, **kw):
        try:
            fresh.append(await run_check(qid))
        except (ValueError, PermissionError) as e:
            skipped[qid] = str(e)
    return fresh, skipped
