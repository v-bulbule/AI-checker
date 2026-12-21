"""Evidence-based retrieval: verified structured rules first, semantic passages second,
and an explicit statement when the evidence conflicts or is incomplete."""
from __future__ import annotations

import re
from typing import Optional

from ai_service.contracts import Evidence
from ai_service.validation.context import FormContext
from ai_service.validation.models import EffectiveRule
from ai_service.validation.rulebook import ActivePack

_SECTION = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][^\n]{2,80})", re.M)


def detect_section(text: str) -> Optional[str]:
    """Section heading found at the start of a chunk, e.g. '8.3 Safety consistency checks'."""
    m = _SECTION.search((text or "")[:400])
    return f"{m.group(1)} {m.group(2).strip()}" if m else None


def rules_for_field(packs: list[ActivePack], ctx: FormContext, qid: str) -> list[EffectiveRule]:
    """Rules that name this field's role, plus rules of fields it depends on / is related to."""
    roles = set(ctx.qid_to_role.get(qid, []))
    if not roles:
        return []
    out = []
    for ap in packs:
        for eff in ap.effective:
            r = eff.rule
            related = set(r.roles) | set(r.params.get("related", []))
            if roles & related:
                out.append(eff)
    return out


def rule_evidence(eff: EffectiveRule) -> Optional[Evidence]:
    r = eff.rule
    if r.system or not r.source.source_text:
        return None
    return Evidence(document=eff.document_name or r.source.protocol_id, document_id=eff.document_id, page=r.source.page,
                    section=r.source.section, snippet=r.source.source_text, protocol_version=r.source.protocol_version)


def detect_conflicts(packs: list[ActivePack], effs: list[EffectiveRule]) -> list[str]:
    notes: list[str] = []
    by_proto: dict[str, set[str]] = {}
    for ap in packs:
        by_proto.setdefault(ap.pack.protocol_id, set()).add(ap.pack.protocol_version)
    for pid, versions in by_proto.items():
        if len(versions) > 1:
            notes.append(f"Conflicting evidence: several versions of {pid} are selected ({', '.join(sorted(versions))}).")
    limits: dict[str, list[tuple[str, Optional[float], Optional[float]]]] = {}
    for e in effs:
        if e.rule.kind == "numeric_limit":
            limits.setdefault(next(iter(e.rule.roles), ""), []).append((e.rule.rule_id, e.rule.params.get("min"), e.rule.params.get("max")))
    for role, items in limits.items():
        for i, (ra, lo_a, hi_a) in enumerate(items):
            for rb, lo_b, hi_b in items[i + 1:]:
                lo = max([x for x in (lo_a, lo_b) if x is not None], default=None)
                hi = min([x for x in (hi_a, hi_b) if x is not None], default=None)
                if lo is not None and hi is not None and lo > hi:
                    notes.append(f"Conflicting evidence: rules {ra} and {rb} give incompatible limits for the same field.")
    for e in effs:
        if not e.verified and not e.rule.system:
            notes.append(f"Incomplete evidence: rule {e.rule.rule_id} is not verified ({e.verification_note}).")
    return notes


_CLASS_LABEL = {"inclusion": "INCLUSION criterion", "exclusion": "EXCLUSION criterion",
                "permitted_exception": "PERMITTED EXCEPTION (allowed, not a restriction)",
                "supportive_procedure": "SUPPORTIVE PROCEDURE (allowed, not a restriction)",
                "procedural": "PROCEDURAL requirement", "other": ""}


def rules_block(effs: list[EffectiveRule]) -> str:
    """Structured, verified rules rendered first in the LLM context (authoritative). Each rule says what
    KIND of statement it is and lists its exceptions, so the model can tell a restriction from a permission."""
    lines = []
    for e in effs:
        if not e.verified or e.rule.system:
            continue
        r = e.rule
        kind = _CLASS_LABEL.get(r.classification, "")
        line = (f'[{r.rule_id}]{f" ({kind})" if kind else ""} {e.document_name}, v{r.source.protocol_version}, '
                f'section {r.source.section}, page {r.source.page}: "{r.source.source_text}"')
        for x in r.exceptions:
            line += f'\n    EXCEPTION ({x.kind.replace("_", " ")}): {x.text}'
        lines.append(line)
    return "VERIFIED PROTOCOL RULES (authoritative; only these may be cited as rule IDs):\n" + "\n".join(lines) if lines else ""
