"""
Type-aware normalisation and comparison of a submitted value against a source
value. Selected by the question's configured type, unit and options — never by
field name — so a field added tomorrow works without code changes.

Outcomes: MATCH, MISMATCH, AMBIGUOUS (cannot be decided safely), NOT_COMPARABLE
(incompatible units / unsupported type). Every result carries a plain-language
`basis`, and the original strings are never altered (only the normalised copies
used for comparison are).
"""
import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional, Sequence

from ai_service.common.value_utils import parse_date, normalize_alnum

MATCH, MISMATCH, AMBIGUOUS, NOT_COMPARABLE = "MATCH", "MISMATCH", "AMBIGUOUS", "NOT_COMPARABLE"


@dataclass
class FieldMeta:
    kind: str                       # configured question type
    unit: Optional[str] = None      # configured unit, if any
    options: Sequence[str] = ()     # configured option labels


@dataclass
class Comparison:
    outcome: str
    basis: str
    submitted_norm: Optional[str] = None
    source_norm: Optional[str] = None
    source_unit: Optional[str] = None


# --------------------------------------------------------------------------- units
# unit -> (dimension, factor to that dimension's base unit). Only same-dimension
# units are ever converted; e.g. mmol/L is a different dimension from mg/dL
# because converting needs the analyte, which we will not guess.
_UNITS: dict[str, tuple[str, float]] = {}


def _reg(dim: str, table: dict[str, float]) -> None:
    for k, v in table.items():
        _UNITS[k] = (dim, v)


_reg("mass", {"kg": 1000, "g": 1, "mg": 1e-3, "ug": 1e-6, "mcg": 1e-6, "lb": 453.59237, "lbs": 453.59237, "oz": 28.349523})
_reg("length", {"m": 100, "cm": 1, "mm": 0.1, "in": 2.54, "ft": 30.48})
_reg("pressure", {"mmhg": 1, "kpa": 7.50062})
_reg("mass_conc", {"g/dl": 10, "g/l": 1, "mg/dl": 0.01, "mg/l": 0.001, "mg/ml": 1, "ng/ml": 1e-6, "ug/l": 1e-6, "ug/ml": 1e-3})
_reg("molar_conc", {"mmol/l": 1, "umol/l": 1e-3, "mol/l": 1000})
_reg("cell_count", {"/ul": 1, "/mm3": 1, "k/ul": 1000, "10^3/ul": 1000, "10^9/l": 1000, "10^6/ul": 1e6, "/l": 1e-6})
_reg("percent", {"%": 1})
_reg("time", {"min": 1, "h": 60, "hr": 60, "d": 1440, "day": 1440, "days": 1440})


def _unit_key(u: Optional[str]) -> str:
    u = (u or "").strip().lower().replace("µ", "u").replace("μ", "u").replace("°", "").replace("³", "3").replace(" ", "")
    return re.sub(r"^x(?=10)", "", u)


def _temp(u: str) -> Optional[str]:
    return {"c": "c", "degc": "c", "celsius": "c", "f": "f", "degf": "f", "fahrenheit": "f"}.get(u)


def _convert(value: float, src_unit: str, dst_unit: str) -> Optional[float]:
    a, b = _unit_key(src_unit), _unit_key(dst_unit)
    if a == b:
        return value
    ta, tb = _temp(a), _temp(b)
    if ta and tb:
        if ta == tb:
            return value
        return value * 9 / 5 + 32 if ta == "c" else (value - 32) * 5 / 9
    if a in _UNITS and b in _UNITS and _UNITS[a][0] == _UNITS[b][0]:
        return value * _UNITS[a][1] / _UNITS[b][1]
    return None


# --------------------------------------------------------------------------- numbers
# Thousands groups need exactly three digits ("1,000"); a comma followed by
# digits with no space is a decimal comma ("68,4"); "3, 4" is two numbers.
_NUM = re.compile(
    r"\s*([-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+,\d+(?!\d)|\d+(?:\.\d+)?|\.\d+))(.*)$", re.S
)


def _to_float(tok: str) -> float:
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", tok):
        tok = tok.replace(",", "")
    else:
        tok = tok.replace(",", ".")
    return float(tok)


def parse_quantity(text: Optional[str]) -> tuple[Optional[float], str, bool]:
    """-> (number, unit text, is_composite). A composite value (120/80, 10-12,
    '3, 4') holds several numbers; which one belongs to a field is a mapping
    question, so it is reported as composite rather than guessed."""
    m = _NUM.match(text or "")
    if not m:
        return None, "", False
    rest = m.group(2)
    composite = bool(re.match(r"\s*(?:mmhg|[a-z%/]*)?\s*[/;&,-]\s*[-+]?\d", rest, re.I)) and not re.match(
        r"\s*[/]\s*(?:u?l|dl|ml|mm3|l)\b", rest, re.I
    )
    unit = re.split(r"\d", rest.strip(), maxsplit=1)[0].strip(" .,:;()") if not composite else ""
    return _to_float(m.group(1)), unit[:14], composite


def _cmp_number(meta: FieldMeta, submitted: str, source: str) -> Comparison:
    sn, su, s_comp = parse_quantity(submitted)
    rn, ru, r_comp = parse_quantity(source)
    if sn is None:
        return Comparison(NOT_COMPARABLE, "Submitted value is not a number.")
    if rn is None:
        return Comparison(AMBIGUOUS, f'Source value "{source}" is not a readable number.')
    if r_comp:
        return Comparison(AMBIGUOUS, f'Source value "{source}" holds several numbers; which one belongs to this field needs review.', source_unit=ru or None)
    unit = su or meta.unit or ""
    if ru and unit and _unit_key(ru) != _unit_key(unit):
        conv = _convert(rn, ru, unit)
        if conv is None:
            return Comparison(NOT_COMPARABLE, f'Units "{ru}" (source) and "{unit}" (form) cannot be converted safely.', source_unit=ru)
        ok = math.isclose(conv, sn, rel_tol=0.005, abs_tol=1e-9)
        return Comparison(MATCH if ok else MISMATCH, f"Compared after converting {ru} to {unit}: {conv:g} vs {sn:g}.", f"{sn:g}", f"{conv:g}", ru)
    note = "" if ru or not unit else " Source gave no unit; compared as entered."
    ok = math.isclose(rn, sn, rel_tol=0, abs_tol=1e-9)
    return Comparison(MATCH if ok else MISMATCH, f"Compared numerically: {sn:g} vs {rn:g}.{note}", f"{sn:g}", f"{rn:g}", ru or None)


# --------------------------------------------------------------------------- dates
_SLASH = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\s*$")


def _date_readings(text: str) -> list[date]:
    d = parse_date(text)
    if d:
        return [d]
    m = _SLASH.match(text or "")
    if not m:
        return []
    a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    out = []
    for day, month in ((a, b), (b, a)):  # day-first, then month-first
        try:
            dt = date(y, month, day)
            if dt not in out:
                out.append(dt)
        except ValueError:
            pass
    return out


def _cmp_date(meta: FieldMeta, submitted: str, source: str) -> Comparison:
    sub, src = _date_readings(submitted), _date_readings(source)
    if not sub:
        return Comparison(NOT_COMPARABLE, "Submitted value is not a readable date.")
    if not src:
        return Comparison(AMBIGUOUS, f'Source value "{source}" is not a readable date.')
    if len(src) == 1 and len(sub) == 1:
        ok = src[0] == sub[0]
        return Comparison(MATCH if ok else MISMATCH, f"Compared as calendar dates: {sub[0]} vs {src[0]}.", str(sub[0]), str(src[0]))
    hits = [d for d in src if d in sub]
    if len(src) > 1 and hits:
        return Comparison(AMBIGUOUS, f'Source date "{source}" can be read two ways (day/month order); only one reading matches.', str(sub[0]))
    return Comparison(MISMATCH, f"No reading of the source date equals the submitted date ({sub[0]}).", str(sub[0]), str(src[0]))


# --------------------------------------------------------------------------- boolean / enum / text
_TRUE = {"yes", "y", "true", "checked", "x", "1", "present", "positive"}
_FALSE = {"no", "n", "false", "unchecked", "0", "absent", "negative"}


def _to_bool(t: str) -> Optional[bool]:
    t = re.sub(r"[^a-z0-9✓✔☑☐]+", "", (t or "").lower())
    if t in {"✓", "✔", "☑"}:
        return True
    if t == "☐":
        return False
    return True if t in _TRUE else False if t in _FALSE else None


def _cmp_bool(meta: FieldMeta, submitted: str, source: str) -> Comparison:
    a, b = _to_bool(submitted), _to_bool(source)
    if a is None:
        return Comparison(NOT_COMPARABLE, "Submitted value is not a Yes/No value.")
    if b is None:
        return Comparison(AMBIGUOUS, f'Source value "{source}" is not clearly Yes/No.')
    return Comparison(MATCH if a == b else MISMATCH, f"Compared as Yes/No: {a} vs {b}.", str(a), str(b))


def _words(t: str) -> set[str]:
    """Word set; numbers are canonical (2 == 2.0), so a version written "v2" and "v2.0" is the same token."""
    out = set()
    for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", (t or "").lower()):
        out.add((str(int(float(w))) if float(w) == int(float(w)) else w) if w[0].isdigit() else w)
    return out


def _option_index(options: Sequence[str]) -> list[dict]:
    idx = []
    for label in options:
        parts = re.split(r"\s+[–—-]\s+|:\s+", label, maxsplit=1)
        code = normalize_alnum(parts[0]) if len(parts) == 2 and len(parts[0].strip()) <= 3 else None
        idx.append({"label": label, "full": normalize_alnum(label), "code": code, "words": _words(label)})
    for o in idx:
        others = set().union(*[x["words"] for x in idx if x is not o]) if len(idx) > 1 else set()
        o["unique"] = o["words"] - others
    return idx


def _classify(text: str, index: list[dict]) -> list[dict]:
    n = normalize_alnum(text)
    exact = [o for o in index if n and (n == o["full"] or n == o["code"])]
    if exact:
        return exact
    w = _words(text)
    return [o for o in index if w and w <= o["words"] and w & o["unique"]]


def _cmp_enum(meta: FieldMeta, submitted: str, source: str) -> Comparison:
    index = _option_index(meta.options)
    if not index:
        return _cmp_text(meta, submitted, source)
    sub = _classify(submitted, index)
    if len(sub) != 1:
        return Comparison(NOT_COMPARABLE, "Submitted value does not identify exactly one configured option.")
    src = _classify(source, index)
    if len(src) != 1:
        return Comparison(AMBIGUOUS, f'Source value "{source}" does not identify exactly one of the configured options.')
    ok = src[0] is sub[0]
    return Comparison(MATCH if ok else MISMATCH, f'Compared as configured options: "{sub[0]["label"]}" vs "{src[0]["label"]}".', sub[0]["label"], src[0]["label"])


def _cmp_multi(meta: FieldMeta, submitted: str, source: str) -> Comparison:
    index = _option_index(meta.options)
    if not index:
        return _cmp_text(meta, submitted, source)
    pick = lambda s: [_classify(p, index) for p in re.split(r"[,;|\n]+", s) if p.strip()]
    sub, src = pick(submitted), pick(source)
    if any(len(x) != 1 for x in sub + src) or not src:
        return Comparison(AMBIGUOUS, "Could not resolve every source choice to a configured option.")
    a, b = {x[0]["label"] for x in sub}, {x[0]["label"] for x in src}
    return Comparison(MATCH if a == b else MISMATCH, f"Compared as option sets: {sorted(a)} vs {sorted(b)}.")


def _cmp_text(meta: FieldMeta, submitted: str, source: str) -> Comparison:
    a, b = normalize_alnum(submitted), normalize_alnum(source)
    if a and a == b:
        return Comparison(MATCH, "Text is identical after ignoring case, spacing and punctuation.", a, b)
    canon = lambda t: {float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)}   # v2 == v2.0
    na, nb = canon(submitted), canon(source)
    if na and nb and na != nb:
        return Comparison(MISMATCH, f"Numbers differ: {sorted(na)} vs {sorted(nb)}.", a, b)
    wa, wb = _words(submitted), _words(source)
    if not wa or not wb or not (wa & wb):
        return Comparison(MISMATCH, "No words in common.", a, b)
    jac = len(wa & wb) / len(wa | wb)
    if jac >= 0.85:
        return Comparison(MATCH, f"Text is {jac:.0%} the same.", a, b)
    return Comparison(AMBIGUOUS, f"Text only partly overlaps ({jac:.0%}); needs a person to judge.", a, b)


_TIME = re.compile(r"^\s*(\d{1,2})\s*[:.h]\s*(\d{2})(?:\s*[:.]\s*\d{2})?\s*([ap]\.?m\.?)?\s*$", re.I)


def _minutes(t: str) -> Optional[int]:
    m = _TIME.match(t or "")
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower().replace(".", "")
    if mi > 59 or h > 23 or (ap and not 1 <= h <= 12):
        return None
    if ap:
        h = h % 12 + (12 if ap == "pm" else 0)
    return h * 60 + mi


def _cmp_time(meta: FieldMeta, submitted: str, source: str) -> Comparison:
    a, b = _minutes(submitted), _minutes(source)
    if a is None:
        return Comparison(NOT_COMPARABLE, "Submitted value is not a readable time.")
    if b is None:
        return Comparison(AMBIGUOUS, f'Source value "{source}" is not a readable time.')
    return Comparison(MATCH if a == b else MISMATCH, f"Compared as times of day: {a // 60:02d}:{a % 60:02d} vs {b // 60:02d}:{b % 60:02d}.")


_BY_KIND = {
    "number": _cmp_number,
    "date": _cmp_date,
    "yes_no": _cmp_bool,
    "dropdown": _cmp_enum,
    "multiple_choice": _cmp_enum,
    "checkboxes": _cmp_multi,
    "short_text": _cmp_text,
    "long_text": _cmp_text,
    "email": _cmp_text,
    "time": _cmp_time,
}


def compare(meta: FieldMeta, submitted: str, source: str) -> Comparison:
    fn = _BY_KIND.get(meta.kind)
    if fn is None:
        return Comparison(NOT_COMPARABLE, f'Field type "{meta.kind}" cannot be compared against a document.')
    return fn(meta, submitted, source)
