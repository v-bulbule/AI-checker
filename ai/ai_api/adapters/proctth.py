"""ProCTTH form export  ->  the AI service's own form / answers.

The ProCTTH form designer exports a flat `fields[]` list (radio, number, date, matrixChoice, ...) with `rules`
(hide / show) and `editChecks`. The checker works on `sections[].questions[]`. This module converts one into the
other, deterministically and without the model, and reports every thing it could not convert in `warnings`.

What is converted
  radio                       Yes/No -> yes_no ; any other choices -> dropdown (option id = ProCTTH choice value)
  number / date / time / email / text / textarea / dropdown / checkbox / file   -> the matching question type
  number `min`/`max`/`unit`   -> validation range and unit
  matrixChoice                one number question per ROW (the score is the leading digit of the column label)
  `mandatory` / matrix `mandatoryElements`   -> required
  rule  hide  (if X equals V then hide F)    -> F is not required while X = V
  rule  show  (if X equals V then show F)    -> F is required only while X = V
  editChecks  "[d] <= today()"  (raise when false)  -> `date_not_after_submission` rule
Not converted (reported as warnings): formula editChecks other than "not after today", unknown field types,
rule actions other than hide/show.

Answers: ProCTTH stores choice VALUES (e.g. "done_"); they are turned back into the choice LABELS the checker reads.
The exact shape of saved values is not part of the export, so this reader is tolerant (string, {label, value}, {} = blank,
matrix as {row: column}); anything it cannot read is skipped with a warning, never guessed."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import Field

from ai_service.contracts import Answer, CamelModel, ConsistencyRule, EditCheckNote, FormDef, FormSection, Question, QuestionConditional, QuestionOption, QuestionValidation, AICheckerConfig

_TYPE_MAP = {
    "text": "short_text", "shorttext": "short_text", "string": "short_text", "textarea": "long_text", "longtext": "long_text",
    "paragraph": "long_text", "number": "number", "numeric": "number", "date": "date", "time": "time", "email": "email",
    "dropdown": "dropdown", "select": "dropdown", "checkbox": "checkboxes", "checkboxes": "checkboxes",
    "multiselect": "checkboxes", "file": "file_upload", "upload": "file_upload", "fileupload": "file_upload",
    # types used by the real ProCTTH templates (ENC-WH-2026-01 export): free text, date-time, person name
    "multiline": "long_text", "singleline": "short_text", "name": "short_text", "datetime": "short_text",
}
_LAYOUT_TYPES = {"section", "pagebreak", "label", "html", "divider", "header", "heading", "image", "description"}   # no data is entered here
_COMPUTED_TYPES = {"calculator", "formula"}      # the system computes the value; nothing to check or suggest
_OPS = {"equals": "eq", "equal": "eq", "eq": "eq", "notequals": "ne", "notequal": "ne", "ne": "ne", "greaterthan": "gt",
        "gt": "gt", "greaterthanorequal": "ge", "ge": "ge", "lessthan": "lt", "lt": "lt", "lessthanorequal": "le", "le": "le",
        "isempty": "empty", "empty": "empty", "isnotempty": "not_empty", "notempty": "not_empty", "in": "in", "notin": "not_in"}
_TODAY_LE = re.compile(r"^\s*\[(?P<v>[^\]]+)\]\s*(?P<op><=|<)\s*today\(\)\s*$", re.I)
_TODAY_GT = re.compile(r"^\s*\[(?P<v>[^\]]+)\]\s*(?P<op>>=|>)\s*today\(\)\s*$", re.I)


class ConvertOptions(CamelModel):
    enable_ai: bool = Field(default=True, description="Switch the AI Checker on for every converted question (required for the checker to run).")
    knowledge_base_ids: list[str] = Field(default_factory=list, description="Protocol document ids attached to every AI-enabled question.")
    treat_all_as_required: bool = Field(default=False, description="Make every field required unless a hide rule applies. The export marks few fields as mandatory.")
    form_id: Optional[str] = None
    title: Optional[str] = None


class FieldMapEntry(CamelModel):
    source_field_id: str
    source_type: str
    label: str
    question_ids: list[str]
    matrix_rows: dict[str, str] = Field(default_factory=dict, description="matrix only: row label -> question id")


class ConversionResult(CamelModel):
    form: FormDef
    answers: list[Answer] = Field(default_factory=list)
    field_map: list[FieldMapEntry] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def clean(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _num(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _blank(v: Any) -> bool:
    return v is None or v == "" or v == {} or v == [] or (isinstance(v, str) and not v.strip())


def _choices(field: dict) -> list[dict]:
    out = []
    for c in field.get("choices") or []:
        if isinstance(c, dict):
            out.append({"label": clean(c.get("label")), "value": str(c.get("value", c.get("label", "")))})
        else:
            out.append({"label": clean(c), "value": str(c)})
    return out


def _is_yes_no(choices: list[dict]) -> bool:
    return sorted(c["label"].lower() for c in choices) == ["no", "yes"]


class _Converter:
    def __init__(self, src: dict, options: ConvertOptions):
        self.src, self.opt = src, options
        self.warnings: list[str] = []
        self.questions: list[Question] = []
        self.map: list[FieldMapEntry] = []
        self.labels: dict[str, dict[str, str]] = {}      # source field id -> {choice value -> label}
        self.by_source: dict[str, list[str]] = {}        # source field id -> question ids
        self.hide: dict[str, list[dict]] = {}
        self.show: dict[str, list[dict]] = {}

    # ---- rules ---------------------------------------------------------------------------------------------
    def _collect_rules(self) -> None:
        rules = list(self.src.get("rules") or [])
        for f in self.src.get("fields") or []:
            rules += list(f.get("rules") or [])
        seen: set[str] = set()
        for r in rules:
            then, cond = r.get("thenAction") or {}, r.get("ifCondition") or {}
            key = repr((then, cond))
            if key in seen:
                continue                       # the export repeats every rule on the form and again on the field
            seen.add(key)
            action, target = str(then.get("action", "")).lower(), str(then.get("field", ""))
            if action == "hide":
                self.hide.setdefault(target, []).append(cond)
            elif action == "show":
                self.show.setdefault(target, []).append(cond)
            else:
                self.warnings.append(f"Rule '{r.get('ruleName', '')}' has action '{action}', which is not converted.")

    def _condition(self, cond: dict) -> Optional[dict]:
        field, op = str(cond.get("field", "")), _OPS.get(re.sub(r"[^a-z]", "", str(cond.get("operator", "")).lower()))
        if not field or op is None:
            self.warnings.append(f"Condition on field {field or '?'} uses operator '{cond.get('operator')}', which is not converted.")
            return None
        value = cond.get("value")
        mapping = self.labels.get(field)
        if mapping and isinstance(value, str):
            value = mapping.get(value, clean(value))
        return {"field": field, "op": op, "value": value}

    def _conditional(self, source_id: str, question_ids: list[str]) -> Optional[QuestionConditional]:
        nr = [c for c in (self._condition(x) for x in self.hide.get(source_id, [])) if c]
        rw = [c for c in (self._condition(x) for x in self.show.get(source_id, [])) if c]
        if not nr and not rw:
            return None
        return QuestionConditional(required_when=rw, not_required_when=nr)

    # ---- fields --------------------------------------------------------------------------------------------
    def _base(self, qid: str, title: str, qtype: str, field: dict, required: bool, **kw) -> Question:
        ai = AICheckerConfig(enabled=self.opt.enable_ai, knowledge_base_ids=list(self.opt.knowledge_base_ids) if self.opt.enable_ai else [])
        extra = " ".join(x for x in (clean(field.get("instructions")), clean(field.get("hoverText")),
                                     "Date and time." if str(field.get("type", "")).lower() == "datetime" else "") if x)
        return Question(id=qid, type=qtype, title=title, description=extra or None, required=required, ai_checker=ai, **kw)

    def convert(self) -> ConversionResult:
        fields = [f for f in (self.src.get("fields") or []) if isinstance(f, dict)]
        for f in fields:                                   # labels first: conditions may point at later fields
            if f.get("type") == "radio" or f.get("choices"):
                self.labels[str(f.get("id"))] = {c["value"]: c["label"] for c in _choices(f)}
        self._collect_rules()
        for f in fields:
            sid, stype, label = str(f.get("id")), str(f.get("type", "")), clean(f.get("label"))
            required = bool(f.get("mandatory")) or self.opt.treat_all_as_required
            if stype == "matrixChoice":
                self._matrix(f, sid, label)
                continue
            if stype.lower() in _LAYOUT_TYPES:
                continue                                   # a section header / page break is not a question
            if stype.lower() in _COMPUTED_TYPES:
                self.warnings.append(f"Field '{label}' is a computed ({stype}) field: it is calculated by the system, so it is not checked.")
                continue
            qtype, kw = self._question_type(f, stype)
            if qtype is None:
                self.warnings.append(f"Field '{label}' has type '{stype}', which is not supported; it was left out.")
                continue
            q = self._base(sid, label, qtype, f, required, **kw)
            q.conditional = self._conditional(sid, [sid])
            self.questions.append(q)
            self.by_source[sid] = [sid]
            self.map.append(FieldMapEntry(source_field_id=sid, source_type=stype, label=label, question_ids=[sid]))
        title = clean(self.opt.title or self.src.get("title") or self.src.get("name") or "Form")
        now = datetime.now(timezone.utc).isoformat()
        form = FormDef(id=self.opt.form_id or str(self.src.get("id") or "proctth-form"), title=title, status="published",
                       sections=[FormSection(id="main", title=title, questions=self.questions)],
                       consistency_rules=self._edit_checks(), created_by="proctth-import", created_at=now, updated_at=now,
                       protocol_document_ids=list(self.opt.knowledge_base_ids), edit_checks=self._edit_check_notes())
        return ConversionResult(form=form, field_map=self.map, warnings=self.warnings)

    def _question_type(self, f: dict, stype: str):
        if stype == "radio":
            ch = _choices(f)
            if _is_yes_no(ch):
                return "yes_no", {}
            return "dropdown", {"options": [QuestionOption(id=c["value"], label=c["label"]) for c in ch]}
        mapped = _TYPE_MAP.get(stype.lower())
        if mapped is None:
            return None, {}
        kw: dict = {}
        if mapped == "number":
            lo, hi, unit = _num(f.get("min")), _num(f.get("max")), clean(f.get("unit")) or None
            if lo is not None or hi is not None or unit:
                kw["validation"] = QuestionValidation(min=lo, max=hi, unit=unit)
        if mapped in ("dropdown", "checkboxes"):
            kw["options"] = [QuestionOption(id=c["value"], label=c["label"]) for c in _choices(f)]
        return mapped, kw

    def _matrix(self, f: dict, sid: str, label: str) -> None:
        rows = [clean(r) for r in (f.get("rows") or [])]
        mandatory = {clean(r) for r in (f.get("mandatoryElements") or [])}
        entry = FieldMapEntry(source_field_id=sid, source_type="matrixChoice", label=label, question_ids=[])
        cols = [clean(c) for c in (f.get("cols") or [])]
        scores = [re.match(r"^\s*(\d+)", c) for c in cols]
        if not rows or not all(scores):
            self.warnings.append(f"Matrix '{label}' has columns without a leading score; its rows were converted as text.")
        for i, row in enumerate(rows):
            qid = f"{sid}-r{i}"
            nums = [int(m.group(1)) for m in scores if m]
            kw = {"validation": QuestionValidation(min=float(min(nums)), max=float(max(nums)))} if nums and all(scores) else {}
            q = self._base(qid, f"{label} - {row}" if label else row, "number" if kw else "short_text", f,
                           row in mandatory or self.opt.treat_all_as_required, **kw)
            q.description = (q.description or "") + (f" Scale: {', '.join(cols)}" if cols else "")
            q.description = q.description.strip() or None
            q.conditional = self._conditional(sid, [qid])
            self.questions.append(q)
            entry.question_ids.append(qid)
            entry.matrix_rows[row] = qid
        self.by_source[sid] = entry.question_ids
        self.map.append(entry)

    def _edit_check_notes(self) -> list[EditCheckNote]:
        """EVERY edit check of the template, as context for the AI (the expression is read, never executed). The ones that can be turned
        into code (a date not after today) additionally become real consistency rules in _edit_checks()."""
        notes: list[EditCheckNote] = []
        for ec in self.src.get("editChecks") or []:
            if not isinstance(ec, dict) or not ec.get("enabled", True):
                continue
            fids = [str(v.get("fieldId")) for v in (ec.get("variables") or []) if isinstance(v, dict) and v.get("fieldId")] or [str(ec.get("fieldId") or "")]
            qids = [q for fid in fids for q in self.by_source.get(fid, [])]
            if qids:
                notes.append(EditCheckNote(id=str(ec.get("id") or ec.get("name") or len(notes)), name=str(ec.get("name") or ""),
                                           question_ids=list(dict.fromkeys(qids)), expression=str(ec.get("expression") or "")[:400],
                                           message=clean(ec.get("message")) or None))
        return notes

    def _edit_checks(self) -> list[ConsistencyRule]:
        rules: list[ConsistencyRule] = []
        for ec in self.src.get("editChecks") or []:
            if not ec.get("enabled", True):
                continue
            expr, raise_when = str(ec.get("expression", "")), str(ec.get("raiseWhen", "false")).lower()
            var = next((v for v in (ec.get("variables") or []) if v), None)
            name = str(ec.get("name") or ec.get("id") or "edit-check")
            fid = str((var or {}).get("fieldId") or ec.get("fieldId") or "")
            m_ok, m_bad = _TODAY_LE.match(expr), _TODAY_GT.match(expr)
            if fid in self.by_source and ((m_ok and raise_when == "false") or (m_bad and raise_when == "true")):
                rules.append(ConsistencyRule(id=name.lower().replace("_", "-"), kind="date_not_after_submission", fields=self.by_source[fid][:1],
                                             severity="HIGH", message=ec.get("message") or None, origin="migrated"))
            else:
                self.warnings.append(f"Edit check {name} ('{expr}') is kept as context for the AI; only 'date not after today' checks run as code.")
        return rules


def convert_form(src: dict, options: Optional[ConvertOptions] = None) -> ConversionResult:
    if not isinstance(src, dict) or not isinstance(src.get("fields"), list):
        raise ValueError("Not a ProCTTH form export: expected an object with a 'fields' list.")
    return _Converter(src, options or ConvertOptions()).convert()


# ------------------------------------------------------------------------------------------------ answers
def _scalar(v: Any) -> Any:
    """{label, value} / {value} -> its value; anything else unchanged."""
    if isinstance(v, dict):
        for k in ("value", "label"):
            if not _blank(v.get(k)):
                return v[k]
        return None
    return v


def convert_values(src: dict, form_values: dict, result: ConversionResult) -> tuple[list[Answer], list[str]]:
    """Saved ProCTTH values -> answers keyed by the converted question ids."""
    warnings: list[str] = []
    answers: list[Answer] = []
    fields = {str(f.get("id")): f for f in (src.get("fields") or []) if isinstance(f, dict)}
    entries = {e.source_field_id: e for e in result.field_map}
    for sid, raw in (form_values or {}).items():
        f, entry = fields.get(str(sid)), entries.get(str(sid))
        if f is None or entry is None:
            warnings.append(f"Value for unknown field {sid} was ignored.")
            continue
        if entry.source_type == "matrixChoice":
            if not isinstance(raw, dict):
                if not _blank(raw):
                    warnings.append(f"Matrix {sid}: expected an object of row -> column; value ignored.")
                continue
            norm = {clean(k): v for k, v in raw.items()}
            for row, qid in entry.matrix_rows.items():
                cell = norm.get(row)
                if _blank(cell):
                    continue
                cells = cell if isinstance(cell, list) else [cell]
                labels = [clean(_scalar(c)) for c in cells if not _blank(_scalar(c))]
                digits = [m.group(1) for m in (re.match(r"^\s*(\d+)", x) for x in labels) if m]
                answers.append(Answer(question_id=qid, value=digits[0] if len(labels) == 1 and digits else ", ".join(labels)))
            continue
        value = raw
        if isinstance(raw, list):
            value = [clean(_scalar(x)) for x in raw if not _blank(_scalar(x))]
        else:
            value = _scalar(raw)
        if _blank(value):
            continue
        mapping = {c["value"]: c["label"] for c in _choices(f)}
        if isinstance(value, list):
            answers.append(Answer(question_id=entry.question_ids[0], value=[mapping.get(str(x), clean(x)) for x in value]))
        else:
            answers.append(Answer(question_id=entry.question_ids[0], value=mapping.get(str(value), clean(value))))
    return answers, warnings


def convert(src: dict, form_values: Optional[dict] = None, options: Optional[ConvertOptions] = None) -> ConversionResult:
    result = convert_form(src, options)
    if form_values:
        answers, warns = convert_values(src, form_values, result)
        result.answers, result.warnings = answers, result.warnings + warns
    return result
