"""Tests for the December 2026 requirement list: ProCTTH template compatibility, field-level processing, suggester, embeddings, idle tracking."""
import json
from pathlib import Path

import pytest

from ai_api.activity import Activity, is_work
from ai_api.adapters import proctth
from ai_service.contracts import FormDef
from ai_service.llm import registry
from ai_service.sdv.pipeline import focus_text
from ai_service.suggester.suggester import form_hint

FX = Path(__file__).parent / "fixtures"


def _template(fields, **extra):
    return {"formValues": {}, "fields": fields, "rules": [], "editChecks": [], **extra}


def test_every_real_proctth_field_type_converts_and_layout_or_computed_fields_are_skipped_quietly():
    t = _template([
        {"id": 1, "type": "section", "label": "Vitals"},
        {"id": 2, "type": "multiline", "label": "Remarks", "mandatory": False},
        {"id": 3, "type": "singleline", "label": "Site name"},
        {"id": 4, "type": "datetime", "label": "Start", "instructions": "When it started"},
        {"id": 5, "type": "name", "label": "Assessor"},
        {"id": 6, "type": "calculator", "label": "BMI"},
        {"id": 7, "type": "pagebreak", "label": ""},
        {"id": 8, "type": "number", "label": "Pulse", "unit": "bpm", "min": 40, "max": 140},
    ])
    conv = proctth.convert(t, {}, proctth.ConvertOptions())
    types = {q.title: q.type for s in conv.form.sections for q in s.questions}
    assert types == {"Remarks": "long_text", "Site name": "short_text", "Start": "short_text", "Assessor": "short_text", "Pulse": "number"}
    assert not any("not supported" in w for w in conv.warnings)                  # nothing is dropped as "unsupported"
    assert any("BMI" in w and "computed" in w for w in conv.warnings) and not any("Vitals" in w or "pagebreak" in w for w in conv.warnings)
    start = next(q for s in conv.form.sections for q in s.questions if q.title == "Start")
    assert "Date and time" in start.description


def test_edit_checks_are_kept_as_context_even_when_they_cannot_run_as_code():
    t = _template([{"id": 10, "type": "number", "label": "Systolic", "variableName": "sbp"}],
                  editChecks=[{"id": "c1", "name": "SBP range", "enabled": True, "expression": "[sbp] >= 90 AND [sbp] <= 140",
                               "variables": [{"fieldId": 10}], "message": "Check the reading"}])
    conv = proctth.convert(t, {}, proctth.ConvertOptions())
    assert [(e.name, e.expression, e.question_ids) for e in conv.form.edit_checks] == [("SBP range", "[sbp] >= 90 AND [sbp] <= 140", ["10"])]


def test_the_template_fixture_converts_without_losing_fields():
    src = json.loads((FX / "proctth_visit2.json").read_text())
    conv = proctth.convert(src, {}, proctth.ConvertOptions())
    assert conv.form.sections[0].questions and not any("not supported" in w for w in conv.warnings)


def test_form_hint_is_built_from_the_fields_own_setup_only():
    t = _template([{"id": 1, "type": "number", "label": "Pulse", "unit": "bpm", "min": 40, "max": 140},
                   {"id": 2, "type": "radio", "label": "Done?", "choices": [{"label": "Yes"}, {"label": "No"}]},
                   {"id": 3, "type": "singleline", "label": "Comment"}])
    qs = {q.title: q for s in proctth.convert(t, {}, proctth.ConvertOptions()).form.sections for q in s.questions}
    form = proctth.convert(t, {}, proctth.ConvertOptions()).form
    assert "in bpm" in form_hint(form, qs["Pulse"]) and "40 to 140" in form_hint(form, qs["Pulse"])
    assert form_hint(form, qs["Done?"]).startswith("Select one: Yes, No")
    assert form_hint(form, qs["Comment"]) is None                 # nothing to say = no invented hint


def test_embeddings_are_llama_cpp_only():
    with pytest.raises(ValueError, match="llama.cpp"):
        registry._build_embedding_client("ollama", "nomic-embed-text")


def test_sdv_field_level_extraction_cuts_the_text_down_to_the_wanted_labels():
    text = "\n".join([f"unrelated line {i}" for i in range(40)] + ["Body weight: 78 kg", "Heart rate: 72"] + [f"other {i}" for i in range(40)])
    cut = focus_text(text, ["Body weight"])
    assert "Body weight: 78 kg" in cut and len(cut) < len(text) / 4
    assert focus_text(text, ["Nonexistent label"]) == text                       # never a silent miss: no match = full text


def test_only_real_ai_work_counts_as_activity():
    assert is_work("POST", "/v1/check/field") and is_work("POST", "/v1/suggest/proctth") and is_work("POST", "/v1/sdv/jobs")
    assert is_work("POST", "/v1/documents") and not is_work("GET", "/v1/documents") and not is_work("GET", "/health") and not is_work("GET", "/v1/activity")
    a = Activity()
    a.begin()
    assert a.snapshot()["busy"] and a.snapshot()["idleSeconds"] == 0
    a.end()
    assert not a.snapshot()["busy"]
