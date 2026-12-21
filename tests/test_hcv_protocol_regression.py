"""Regression for a real production case: HCV form + protocol CDEB025A2312 must raise queries for
Assay Version 5.0 (protocol p16 says v2.0) and a hidden tab in Sample ID; clean submissions stay clean."""
import json
from pathlib import Path

from ai_service.contracts import FormDef, Submission
from ai_service.validation.engine import validate_deterministic
from ai_service.validation.form_rules import validate_form_level
from ai_service.validation.protocol_text import ProtocolDoc
from ai_service.validation.rulebook import load_packs

FX = Path(__file__).parent / "fixtures" / "hcv"
DOC_ID = "doc1"
P16 = ("6.3.1 HCV RNA Viral Load The efficacy assessments will be the HCV RNA in serum (IU/ml) at each visit. "
       "The COBAS® TaqMan® HCV Test, v2.0 (Roche Diagnostics) will be used for assessment of HCV viral load.")


class _Provider:
    def get(self, document_id):
        return ProtocolDoc(DOC_ID, "p.pdf", {1: "Clinical Trial Protocol CDEB025A2312", 16: P16})


def _form():
    d = json.loads((FX / "form.json").read_text())
    form = FormDef.model_validate(d)
    for s in form.sections:
        for q in s.questions:
            q.ai_checker.knowledge_base_ids = [DOC_ID]
    return form


def _sub(name):
    return Submission.model_validate(json.loads((FX / f"sub_{name}.json").read_text()))


def _qid(form, title):
    return next(q.id for s in form.sections for q in s.questions if q.title == title)


def _findings(name):
    form, sub = _form(), _sub(name)
    sv = validate_deterministic(form, sub, _Provider(), load_packs(Path(__file__).parents[1] / "data" / "protocol_rules"))
    fl = validate_form_level(form, sub)
    by = {}
    for src in (sv.by_field, fl.by_field):
        for qid, fs in src.items():
            by.setdefault(qid, []).extend(f for f in fs if f.status in ("FAIL", "NEEDS_REVIEW"))
    return form, by


def test_wrong_assay_version_is_flagged():
    form, by = _findings("HCV-003")
    assert any(f.status == "FAIL" for f in by.get(_qid(form, "Assay Version"), []))


def test_tab_in_sample_id_is_flagged():
    form, by = _findings("HCV-003")
    assert by.get(_qid(form, "Sample ID"))


def test_clean_submissions_raise_nothing():
    for n in ("HCV-001", "HCV-002"):
        _, by = _findings(n)
        assert not any(by.values()), n
