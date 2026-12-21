"""HMAC integrity for verdicts and reviewer rejections that travel through the caller.

The service is stateless: the backend stores verdicts and sends them back so an unchanged answer can reuse one, and sends
reviewer rejections so a dismissed finding is not re-raised. Neither may be forgeable. Every verdict this service returns
carries `integrity`; a rejection must carry `signature`, computed by the backend with the same key (AI_RESULT_SIGNING_KEY):

    verdict.integrity   = HMAC_SHA256(key, "id|submissionId|questionId|verdict|status|entryHash|reason|model")  (hex)
    rejection.signature = HMAC_SHA256(key, "questionId|valueHash|contextFingerprint")                          (hex)"""
from __future__ import annotations

import hashlib
import hmac
from typing import Optional


def _mac(key: str, message: str) -> str:
    return hmac.new(key.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def result_message(r) -> str:
    return "|".join(str(x) for x in (r.id, r.submission_id, r.question_id, r.verdict, r.status, r.entered_value_hash or "", r.reason, r.model))


def sign_result(key: str, r) -> str:
    return _mac(key, result_message(r))


def verify_result(key: str, r) -> bool:
    return bool(r.integrity) and hmac.compare_digest(r.integrity, sign_result(key, r))


def rejection_message(rej) -> str:
    return f"{rej.question_id}|{rej.value_hash}|{rej.context_fingerprint or ''}"


def sign_rejection(key: str, rej) -> str:
    return _mac(key, rejection_message(rej))


def verify_rejection(key: str, rej) -> bool:
    sig: Optional[str] = getattr(rej, "signature", None)
    return bool(sig) and hmac.compare_digest(sig, sign_rejection(key, rej))
