"""
Declarative cross-field rule engine.

A rule is DATA attached to a form (field IDs + parameters), not code that knows
what a field is called. Rules come from a data admin, from protocol extraction
(proposed, then approved), or from a migration; only status == "active" rules
run. Nothing here mentions any study, field label or score.

Kinds
  date_order                 fields [earlier, later]  params: min_gap_days=0, max_gap_days=None
  date_not_after_submission  fields [date]            params: tolerance_days=0
  conditional                params: when=[cond..], when_mode="all"|"any", then=cond
  numeric_compare            fields [a, b]            params: op in lt|le|gt|ge|eq|ne, tolerance=0
  formula_equals             fields [target]          params: expression, variables{name: field_id}, tolerance=0

A condition is {"field": id, "op": eq|ne|in|not_in|gt|ge|lt|le|truthy|falsy|empty|not_empty, "value": ...}.
Anything that cannot be evaluated (missing or unreadable inputs) is skipped,
never turned into a finding: uncertainty is not a violation.

Duck-typed on form.sections[].questions[], submission.answers[], rule objects.
"""
import ast
import math
import operator
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from ai_service.common.comparators import _option_index, _classify, parse_quantity, _date_readings, _to_bool
from ai_service.common.value_utils import normalize_alnum

KINDS = {"date_order", "date_not_after_submission", "conditional", "numeric_compare", "formula_equals"}
OPS = {"eq", "ne", "in", "not_in", "gt", "ge", "lt", "le", "truthy", "falsy", "empty", "not_empty"}
COMPARE_OPS = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge, "eq": operator.eq, "ne": operator.ne}


@dataclass
class RuleFinding:
    question_id: str
    rule_id: str
    severity: str
    reason: str
    query: str
    involved: list[str] = field(default_factory=list)
    evidence: Any = None


@dataclass
class RuleOutcome:
    findings: dict[str, RuleFinding] = field(default_factory=dict)
    covered: dict[str, str] = field(default_factory=dict)
    already_raised: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ value access
def _blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, list) and not v)


def _as_text(v) -> str:
    return ", ".join(map(str, v)) if isinstance(v, list) else ("" if v is None else str(v))


def _date_of(v) -> Optional[date]:
    r = _date_readings(_as_text(v))
    return r[0] if len(r) == 1 else None  # an ambiguous date is not evaluated


def _num_of(v) -> Optional[float]:
    n, _u, comp = parse_quantity(_as_text(v))
    return None if comp else n


def _reference_date(submission) -> date:
    raw = getattr(submission, "submitted_at", None)
    if raw:
        try:
            return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).date()
        except ValueError:
            pass
    return datetime.now(timezone.utc).date()


def _cond(q, value, op: str, expected) -> Optional[bool]:
    """Evaluate one condition against a question's answer. None = cannot tell."""
    if op == "empty":
        return _blank(value)
    if op == "not_empty":
        return not _blank(value)
    if _blank(value):
        return None
    kind = q.type
    if op in ("truthy", "falsy"):
        b = _to_bool(_as_text(value))
        return None if b is None else (b if op == "truthy" else not b)
    if op in ("gt", "ge", "lt", "le"):
        if kind == "date":
            a, b = _date_of(value), _date_of(expected)
        else:
            a, b = _num_of(value), _num_of(expected)
        return None if a is None or b is None else COMPARE_OPS[op](a, b)
    exp_list = expected if isinstance(expected, list) else [expected]
    if kind == "yes_no":
        a = _to_bool(_as_text(value))
        hits = [_to_bool(str(e)) for e in exp_list]
        if a is None or None in hits:
            return None
        res = a in hits
    elif kind == "number":
        a = _num_of(value)
        hits = [_num_of(e) for e in exp_list]
        if a is None or None in hits:
            return None
        res = any(math.isclose(a, h, abs_tol=1e-9) for h in hits)
    elif kind == "date":
        a = _date_of(value)
        hits = [_date_of(e) for e in exp_list]
        if a is None or None in hits:
            return None
        res = a in hits
    else:
        labels = [o.label for o in (q.options or [])]
        if labels:
            index = _option_index(labels)
            got = _classify(_as_text(value), index)
            want = [x for e in exp_list for x in _classify(str(e), index)]
            if len(got) != 1 or not want:
                return None
            res = got[0] in want
        else:
            res = normalize_alnum(_as_text(value)) in {normalize_alnum(str(e)) for e in exp_list}
    return (not res) if op in ("ne", "not_in") else res


# ------------------------------------------------------------------ safe formulas
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def eval_formula(expression: str, variables: dict[str, float]) -> Optional[float]:
    """Arithmetic only: + - * / parentheses, numbers and named variables. No
    calls, attributes or names outside `variables`, so a model-written formula
    can never execute anything."""
    def go(n):
        if isinstance(n, ast.Expression):
            return go(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in variables:
            return variables[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = go(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](go(n.left), go(n.right))
        raise ValueError("unsupported expression")
    try:
        return go(ast.parse(expression, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError, KeyError):
        return None


def _formula_names(expression: str) -> Optional[set[str]]:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    for n in ast.walk(tree):
        if not isinstance(n, (ast.Expression, ast.Constant, ast.Name, ast.UnaryOp, ast.BinOp, ast.Load,
                              ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)):
            return None
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


# ------------------------------------------------------------------ validation
def validate_rules(questions: list, rules: list) -> list[str]:
    """Errors for rules that are malformed or reference unknown / incompatible
    fields. Used before saving and before accepting model-proposed rules."""
    by_id = {q.id: q for q in questions}
    errs: list[str] = []
    seen: set[str] = set()
    for r in rules:
        tag = f"rule {getattr(r, 'id', '?')}"
        if r.id in seen:
            errs.append(f"{tag}: duplicate id")
        seen.add(r.id)
        if r.kind not in KINDS:
            errs.append(f"{tag}: unknown kind '{r.kind}'")
            continue
        for fid in r.fields:
            if fid not in by_id:
                errs.append(f"{tag}: unknown field id '{fid}'")
        p = r.params or {}
        if r.kind == "date_order":
            if len(r.fields) != 2 or any(by_id.get(f) and by_id[f].type != "date" for f in r.fields):
                errs.append(f"{tag}: date_order needs exactly two date fields")
        elif r.kind == "date_not_after_submission":
            if len(r.fields) != 1 or (by_id.get(r.fields[0]) and by_id[r.fields[0]].type != "date"):
                errs.append(f"{tag}: needs exactly one date field")
        elif r.kind == "numeric_compare":
            if len(r.fields) != 2 or p.get("op") not in COMPARE_OPS:
                errs.append(f"{tag}: numeric_compare needs two fields and op in {sorted(COMPARE_OPS)}")
            elif any(by_id.get(f) and by_id[f].type not in ("number", "date") for f in r.fields):
                errs.append(f"{tag}: numeric_compare needs number or date fields")
        elif r.kind == "conditional":
            conds = list(p.get("when") or []) + ([p["then"]] if p.get("then") else [])
            if not p.get("when") or not p.get("then"):
                errs.append(f"{tag}: conditional needs 'when' and 'then'")
            for c in conds:
                if c.get("field") not in by_id:
                    errs.append(f"{tag}: unknown condition field '{c.get('field')}'")
                if c.get("op") not in OPS:
                    errs.append(f"{tag}: unknown op '{c.get('op')}'")
        elif r.kind == "formula_equals":
            vars_ = p.get("variables") or {}
            names = _formula_names(str(p.get("expression", "")))
            if len(r.fields) != 1 or names is None:
                errs.append(f"{tag}: formula_equals needs one target field and a plain arithmetic expression")
            else:
                for n in names:
                    if n not in vars_:
                        errs.append(f"{tag}: expression variable '{n}' is not mapped to a field")
                for n, fid in vars_.items():
                    if fid not in by_id:
                        errs.append(f"{tag}: variable '{n}' maps to unknown field '{fid}'")
        if r.attribute_to and r.attribute_to not in by_id:
            errs.append(f"{tag}: attribute_to references unknown field")
    return errs


# ------------------------------------------------------------------ evaluation
def evaluate(form, submission, enabled_ids: set[str]) -> RuleOutcome:
    questions = [q for s in form.sections for q in s.questions]
    by_id = {q.id: q for q in questions}
    values = {a.question_id: a.value for a in submission.answers}
    out = RuleOutcome()
    title = lambda fid: by_id[fid].title
    show = lambda fid: _as_text(values.get(fid)) or "(blank)"

    def add(rule, qid: str, reason: str, query: str, involved: list[str]):
        # Findings attach only to fields that have AI Check on (else they would
        # be silently lost) and one field keeps one finding.
        if qid not in enabled_ids or qid in out.findings:
            return
        out.findings[qid] = RuleFinding(qid, rule.id, rule.severity or "HIGH", reason, rule.message or query, involved, rule.evidence)
        out.already_raised.append(f'"{title(qid)}": {reason}')
        for f in involved:
            if f != qid:
                out.covered.setdefault(f, title(qid))

    for rule in getattr(form, "consistency_rules", None) or []:
        if getattr(rule, "status", "active") != "active" or rule.kind not in KINDS:
            continue
        if any(f not in by_id for f in rule.fields):
            continue
        p = rule.params or {}
        target = rule.attribute_to

        if rule.kind == "date_order":
            a, b = (_date_of(values.get(f)) for f in rule.fields)
            if a is None or b is None:
                continue
            lo = timedelta(days=p.get("min_gap_days") or 0)
            hi = p.get("max_gap_days")
            if b - a < lo or (hi is not None and b - a > timedelta(days=hi)):
                fa, fb = rule.fields
                add(rule, target or fb,
                    f'"{title(fb)}" ({b.isoformat()}) is not in the required order relative to "{title(fa)}" ({a.isoformat()}).',
                    f'"{title(fb)}" is entered as {b.isoformat()} and "{title(fa)}" as {a.isoformat()}, which breaks the required date order. Please confirm which date is correct.',
                    list(rule.fields))

        elif rule.kind == "date_not_after_submission":
            fid = rule.fields[0]
            d = _date_of(values.get(fid))
            ref = _reference_date(submission)
            if d is not None and d > ref + timedelta(days=p.get("tolerance_days") or 0):
                add(rule, target or fid,
                    f'"{title(fid)}" ({d.isoformat()}) is after the date this form was submitted ({ref.isoformat()}).',
                    f'"{title(fid)}" is entered as {d.isoformat()}, which is after the date this form was submitted ({ref.isoformat()}). Please confirm the date.',
                    [fid])

        elif rule.kind == "conditional":
            whens = [_cond(by_id[c["field"]], values.get(c["field"]), c["op"], c.get("value")) for c in p.get("when", []) if c.get("field") in by_id]
            if not whens or None in whens:
                continue
            fired = any(whens) if p.get("when_mode") == "any" else all(whens)
            then = p.get("then") or {}
            if not fired or then.get("field") not in by_id:
                continue
            ok = _cond(by_id[then["field"]], values.get(then["field"]), then["op"], then.get("value"))
            if ok is False:
                # Only the conditions that actually held took part in the conflict.
                ants = [c["field"] for c, w in zip([c for c in p["when"] if c.get("field") in by_id], whens) if w]
                ant_txt = " and ".join(f'"{title(f)}" = {show(f)}' for f in ants)
                add(rule, target or then["field"],
                    f'{ant_txt} requires "{title(then["field"])}" to satisfy the configured condition, but it is {show(then["field"])}.',
                    f'{ant_txt}, but "{title(then["field"])}" is recorded as {show(then["field"])}. Please confirm the answer or document the rationale.',
                    ants + [then["field"]])

        elif rule.kind == "numeric_compare":
            a, b = (_num_of(values.get(f)) if by_id[f].type == "number" else _date_of(values.get(f)) for f in rule.fields)
            if a is None or b is None:
                continue
            tol = p.get("tolerance") or 0
            if isinstance(a, date):
                holds = COMPARE_OPS[p["op"]](a, b)
            else:
                holds = COMPARE_OPS[p["op"]](a, b) or (p["op"] in ("eq", "le", "ge") and math.isclose(a, b, abs_tol=tol))
            if not holds:
                fa, fb = rule.fields
                add(rule, target or fb,
                    f'"{title(fa)}" ({show(fa)}) and "{title(fb)}" ({show(fb)}) do not satisfy the configured relationship ({p["op"]}).',
                    f'"{title(fa)}" is {show(fa)} and "{title(fb)}" is {show(fb)}, which do not satisfy the required relationship. Please confirm both values.',
                    list(rule.fields))

        elif rule.kind == "formula_equals":
            vars_ = p.get("variables") or {}
            nums = {n: _num_of(values.get(fid)) for n, fid in vars_.items()}
            tv = _num_of(values.get(rule.fields[0]))
            if tv is None or any(v is None for v in nums.values()):
                continue
            expected = eval_formula(str(p.get("expression", "")), nums)
            if expected is None:
                continue
            if not math.isclose(tv, expected, abs_tol=p.get("tolerance") or 0, rel_tol=0):
                tid = rule.fields[0]
                parts = ", ".join(f'"{title(fid)}" = {show(fid)}' for fid in vars_.values())
                add(rule, target or tid,
                    f'"{title(tid)}" is {tv:g}, but its defined calculation ({p["expression"]}) over {parts} gives {expected:g}.',
                    f'"{title(tid)}" is entered as {tv:g}, but the defined calculation over {parts} gives {expected:g}. Please confirm the value.',
                    list(vars_.values()) + [tid])

    for qid in list(out.covered):  # a field with its own finding is not also "covered"
        if qid in out.findings:
            del out.covered[qid]
    return out
