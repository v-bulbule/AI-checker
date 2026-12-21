"""Pure helpers that decide WHAT a rejected or cached verdict is about (no storage here)."""
import hashlib
import json


def hash_value(value) -> str:
    """Stable hash of an answer value (str or list[str]) so a materially
    unchanged answer hashes the same way on every run, and a corrected
    answer hashes differently."""
    normalized = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def situation_key(submission, question_id: str, value):
    """
    What a rejection or a cached verdict is really about: this field's answer
    AND the other answers it was judged against. Keying on the field's value
    alone was wrong for cross-field findings: rejecting "SAE = No" when
    hospitalization was No would later wrongly suppress "SAE = No" when
    hospitalization was Yes.
    """
    others = sorted(
        (a.question_id, json.dumps(a.value, sort_keys=True, default=str))
        for a in submission.answers
        if a.question_id != question_id
    )
    return {"value": value, "others": others}
