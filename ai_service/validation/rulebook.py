"""Version-specific rule packs: load, match to the selected protocol, verify.

A pack is a JSON file in data/protocol_rules/. It is matched to a form only through
the protocol document(s) selected on the form's fields (never by guesswork), and each
rule is VERIFIED only if every verbatim fragment is found on the cited page of that
very document. Anything else is UNVERIFIED and can never produce a FAIL."""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field

from ai_service.config import settings
from ai_service.contracts import CamelModel
from ai_service.validation.models import EffectiveRule, ProtocolRule
from ai_service.validation.protocol_text import ProtocolDoc, ProtocolTextProvider, norm

log = logging.getLogger("proctth.validation")


class RoleSpec(CamelModel):
    labels: list[str] = Field(default_factory=list)
    types: list[str] = Field(default_factory=list)


class RulePack(CamelModel):
    pack_id: str
    protocol_id: str
    protocol_version: str
    description: str = ""
    # All of these strings must appear on the first pages of a document for it to be this protocol.
    identify_all_of: list[str] = Field(default_factory=list)
    roles: dict[str, RoleSpec] = Field(default_factory=dict)
    # form_id -> {role: question_id}: explicit mapping that beats label matching.
    field_overrides: dict[str, dict[str, str]] = Field(default_factory=dict)
    rules: list[ProtocolRule] = Field(default_factory=list)


class ActivePack(CamelModel):
    pack: RulePack
    document_id: str
    document_name: str
    effective: list[EffectiveRule]


def rules_dir() -> Optional[Path]:
    """Folder of rule packs, from PROTOCOL_RULES_DIR. None = not configured (hosts then pass `packs` in)."""
    return Path(settings.protocol_rules_dir) if settings.protocol_rules_dir else None


def load_packs(directory: Optional[Path] = None) -> list[RulePack]:
    d = directory or rules_dir()
    packs: list[RulePack] = []
    if d is None or not d.exists():
        return packs
    for f in sorted(d.glob("*.json")):
        try:
            packs.append(RulePack.model_validate(json.loads(f.read_text(encoding="utf-8"))))
        except Exception as e:  # a broken pack must not take the checker down; it just doesn't apply
            log.error("rule pack %s rejected: %s", f.name, e)
    return packs


def verify_rule(rule: ProtocolRule, doc: ProtocolDoc) -> tuple[bool, str]:
    """VERIFIED only if the cited page exists and every verbatim fragment is on it."""
    page = rule.source.page
    if not page:
        return False, "no page recorded for this rule"
    if page not in doc.pages:
        return False, f"page {page} is not in the selected protocol document"
    frags = rule.source.verify_fragments or ([rule.source.source_text] if rule.source.source_text else [])
    if not frags:
        return False, "rule has no source text to verify"
    missing = [f for f in frags if not doc.page_has(page, f)]
    if missing:
        return False, f"cited text not found on page {page}: {missing[0][:60]!r}"
    return True, f"source text confirmed on page {page} of {doc.filename}"


def match_pack(doc: ProtocolDoc, packs: list[RulePack]) -> Optional[RulePack]:
    head = doc.first_pages_text(2)
    hits = [p for p in packs if p.identify_all_of and all(norm(s) in head for s in p.identify_all_of)]
    return hits[0] if len(hits) == 1 else None  # two candidates = ambiguous = no pack


def active_packs_for_documents(
    document_ids: list[str], provider: ProtocolTextProvider, packs: Optional[list[RulePack]] = None
) -> list[ActivePack]:
    packs = packs if packs is not None else load_packs()
    out: list[ActivePack] = []
    for did in sorted(set(document_ids)):
        doc = provider.get(did)
        if not doc:
            continue
        pack = match_pack(doc, packs)
        if not pack:
            continue
        eff = []
        for r in pack.rules:
            ok, note = (True, "configured system validation") if r.system else verify_rule(r, doc)
            eff.append(EffectiveRule(rule=r, verified=ok, verification_note=note, document_id=did, document_name=doc.filename))
        out.append(ActivePack(pack=pack, document_id=did, document_name=doc.filename, effective=eff))
    return out
