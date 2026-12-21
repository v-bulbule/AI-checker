"""What a verdict was computed FROM, so a verdict (or a reviewer's rejection of it) cannot outlive its inputs.

A fingerprint has two parts
  answers  hash of this field's answer ("own") and of every answer in the submission ("all"). A finding can
           depend on any other answer (cross-field rules, conditional mandatory fields, the AI's OTHER
           ANSWERS block), so any answer changing makes earlier verdicts stale. Over-invalidating is
           deliberate: re-running the code-only layers is free, and a stale "PASS" is the expensive mistake.
  context  hash of everything else the verdict used: the protocol pack(s) and document(s) in force, which
           rules were verified, the form's configuration for this field and its consistency rules, the
           knowledge-base documents and the prompt version.
A rejection is only honoured while BOTH are unchanged."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional


def _h(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def _dump(model) -> Any:
    return model.model_dump(mode="json") if hasattr(model, "model_dump") else model


def pack_summary(sv) -> list[dict]:
    """Which protocol packs / documents / rules were in force (empty when no pack applies)."""
    out = []
    for ap in getattr(sv, "packs", []) or []:
        out.append({"pack": ap.pack.pack_id, "protocol": ap.pack.protocol_id, "version": ap.pack.protocol_version,
                    "document": ap.document_id,
                    "rules": sorted((e.rule.rule_id, bool(e.verified), e.rule.classification, len(e.rule.exceptions))
                                    for e in ap.effective)})
    return out


def context_hash(form, question, sv, prompt_version: str, kb_docs=None) -> str:
    rules = [{"id": r.id, "kind": r.kind, "status": r.status, "params": r.params, "fields": r.fields}
             for r in (getattr(form, "consistency_rules", None) or [])]
    cfg = {
        "type": question.type, "required": question.required, "options": _dump(question.options),
        "validation": _dump(question.validation), "conditional": _dump(getattr(question, "conditional", None)),
        "ai": {"enabled": question.ai_checker.enabled, "prompt": question.ai_checker.prompt,
               "kb": sorted(question.ai_checker.knowledge_base_ids), "strictness": question.ai_checker.strictness,
               "none": bool(getattr(question.ai_checker, "none_means_nothing", False))},
        # sibling configuration can change what is mandatory / which options exist for this field's rules
        "form": _h([[q.id, q.type, q.required, _dump(getattr(q, "conditional", None))] for s in form.sections for q in s.questions]),
    }
    # kb_docs = [[document id, sha256]]: the CONTENT of the selected protocol documents. Without it a document re-uploaded
    # under the same id (an amendment) would keep every old verdict and reviewer rejection "current".
    return _h({"cfg": cfg, "packs": pack_summary(sv), "rules": rules, "prompt": prompt_version, "kb_docs": kb_docs or []})


def answers_part(submission, question_id: str) -> dict:
    own = next((a.value for a in submission.answers if a.question_id == question_id), None)
    return {"own": _h(own), "all": _h(sorted((a.question_id, json.dumps(a.value, sort_keys=True, default=str))
                                             for a in submission.answers))}


def make_fingerprint(form, question, submission, sv, prompt_version: str, kb_docs=None) -> dict:
    return {"answers": answers_part(submission, question.id), "context": context_hash(form, question, sv, prompt_version, kb_docs)}


def stale_reasons(old: Optional[dict], new: dict) -> list[str]:
    """Human-readable reasons the stored verdict no longer matches the current inputs ([] = still current)."""
    if not old:
        return ["This verdict predates change tracking, so its inputs cannot be confirmed; re-run it."]
    reasons = []
    oa, na = old.get("answers") or {}, new["answers"]
    if oa.get("own") != na["own"]:
        reasons.append("This field's answer changed after the check ran.")
    elif oa.get("all") != na["all"]:
        reasons.append("A related answer in this submission changed after the check ran.")
    if old.get("context") != new["context"]:
        reasons.append("The protocol version, rules, form configuration or checker version changed after the check ran.")
    return reasons
