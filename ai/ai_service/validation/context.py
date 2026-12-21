"""Per-submission view used by the validators: which form field plays which
protocol role, and typed, read-only access to the entered values.

Role mapping is strict. A role resolves only through (1) an explicit override
stored in the rule pack, or (2) EXACT normalised label/alias equality. Zero or
several candidates -> the role is unmapped and every rule needing it simply does
not apply (guardrail 3: never apply a rule to an unrelated field)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Optional

from ai_service.common.comparators import _to_bool, parse_quantity
from ai_service.common.value_utils import normalize_alnum, parse_date
from ai_service.validation.rulebook import RulePack


def blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, list) and not v)


def as_text(v: Any) -> str:
    if v is None:
        return ""
    return ", ".join(map(str, v)) if isinstance(v, list) else str(v)


@dataclass
class FormContext:
    form: Any
    submission: Any
    pack: RulePack
    questions: dict[str, Any] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)
    role_to_qid: dict[str, str] = field(default_factory=dict)
    qid_to_role: dict[str, list[str]] = field(default_factory=dict)
    ambiguous_roles: dict[str, list[str]] = field(default_factory=dict)

    # ---- construction
    @classmethod
    def build(cls, form, submission, pack: RulePack) -> "FormContext":
        qs = {q.id: q for s in form.sections for q in s.questions}
        ctx = cls(form=form, submission=submission, pack=pack, questions=qs,
                  values={a.question_id: a.value for a in submission.answers})
        overrides = pack.field_overrides.get(form.id, {})
        for role, spec in pack.roles.items():
            if role in overrides and overrides[role] in qs:
                ctx.role_to_qid[role] = overrides[role]
                continue
            wanted = {normalize_alnum(x) for x in spec.labels}
            hits = []
            for q in qs.values():
                names = {normalize_alnum(q.title)} | {normalize_alnum(a) for a in (q.aliases or [])}
                if wanted & names and (not spec.types or q.type in spec.types):
                    hits.append(q.id)
            if len(hits) == 1:
                ctx.role_to_qid[role] = hits[0]
            elif len(hits) > 1:
                ctx.ambiguous_roles[role] = hits
        for role, qid in ctx.role_to_qid.items():
            ctx.qid_to_role.setdefault(qid, []).append(role)
        return ctx

    # ---- access by role
    def mapped(self, role: str) -> bool:
        return role in self.role_to_qid

    def q(self, role: str):
        return self.questions[self.role_to_qid[role]]

    def raw(self, role: str):
        return self.values.get(self.role_to_qid.get(role, ""))

    def text(self, role: str) -> str:
        return as_text(self.raw(role)).strip()

    def is_blank(self, role: str) -> bool:
        return blank(self.raw(role))

    def title(self, role: str) -> str:
        return self.q(role).title

    def number(self, role: str) -> Optional[float]:
        """Numeric value of the field. Dropdown options like '2 - Obvious blood'
        yield their leading integer; '<5' style comparators are not numbers."""
        t = self.text(role)
        if not t:
            return None
        if self.q(role).type in ("dropdown", "multiple_choice"):
            m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\b", t)
            return float(m.group(1)) if m else None
        n, _u, comp = parse_quantity(t)
        return None if comp else n

    def date(self, role: str) -> Optional[date]:
        t = self.text(role)
        d = parse_date(t)
        if d is None and re.match(r"^\d{4}-\d{2}-\d{2}[ T]", t):  # ISO date-time: use its date part
            d = parse_date(t[:10])
        return d

    def datetime(self, role: str) -> Optional[datetime]:
        t = self.text(role)
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(t, fmt)
            except ValueError:
                continue
        return None

    def boolean(self, role: str) -> Optional[bool]:
        t = self.text(role)
        return _to_bool(t) if t else None

    def reference_date(self) -> date:
        raw = getattr(self.submission, "submitted_at", None)
        if raw:
            try:
                return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).date()
            except ValueError:
                pass
        return datetime.now(timezone.utc).date()

    def unit(self, role: str) -> str:
        v = getattr(self.q(role), "validation", None)
        return (getattr(v, "unit", None) or "") if v else ""

    # ---- tri-state condition: True / False / None (cannot tell)
    def cond(self, c: dict) -> Optional[bool]:
        role, op, exp = c["role"], c["op"], c.get("value")
        if not self.mapped(role):
            return None
        if op == "empty":
            return self.is_blank(role)
        if op == "not_empty":
            return not self.is_blank(role)
        if self.is_blank(role):
            return None
        if op in ("truthy", "falsy"):
            b = self.boolean(role)
            return None if b is None else (b if op == "truthy" else not b)
        if op in ("gt", "ge", "lt", "le"):
            n = self.number(role)
            if n is None:
                return None
            return {"gt": n > exp, "ge": n >= exp, "lt": n < exp, "le": n <= exp}[op]
        got = normalize_alnum(self.text(role))
        exps = [normalize_alnum(str(e)) for e in (exp if isinstance(exp, list) else [exp])]
        if op in ("eq", "in"):
            return got in exps
        if op in ("ne", "not_in"):
            return got not in exps
        if op == "contains":
            return any(e in got for e in exps)
        if op == "not_contains":
            return not any(e in got for e in exps)
        return None
