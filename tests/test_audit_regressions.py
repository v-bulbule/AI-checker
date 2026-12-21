"""Probes from the production-readiness audit: each was a real gap before the fix."""
import pytest

from ai_service.common.comparators import FieldMeta, compare
from ai_service.contracts import Evidence
from ai_service.validation.consistency import llm_self_contradiction
from ai_service.validation.guardrails import guard_llm_output

CANDS = [Evidence(document="p.pdf", page=3, snippet="Unrelated text about storage of samples at minus eighty degrees"),
         Evidence(document="p.pdf", page=16, snippet="The COBAS TaqMan HCV Test, v2.0 (Roche Diagnostics) will be used for assessment of HCV viral load.")]


@pytest.mark.parametrize("reason", [
    "Assay version 5.0 does not match the protocol which specifies v2.0.",
    "The value 5.0 differs from the required 2.0.",
    "This is not consistent with the protocol requirement.",
    "The entered version is incorrect.", "Mismatch with the protocol assay version.",
    "The result is lower than the minimum of 25 IU/ml."])
def test_no_issue_with_violation_wording_is_contradiction(reason):
    assert llm_self_contradiction("NO_ISSUE", reason, None)


@pytest.mark.parametrize("reason", [
    "The assay version 2.0 matches the protocol.", "No mismatch found; the value is valid.",
    "The value does not differ from the protocol.", "There is no discrepancy."])
def test_clean_reason_is_not_contradiction(reason):
    assert llm_self_contradiction("NO_ISSUE", reason, None) is None


def _guard(reason, ev):
    return guard_llm_output(llm_status="POTENTIAL_ISSUE", reason=reason, query=None, model_evidence=ev, candidates=CANDS,
                            entered_texts=["5.0"], applicable_rule_text=[], entered_value="5.0")


def test_irrelevant_passage_is_not_evidence():
    g = _guard("Version looks odd for this sample.", [Evidence(document="p.pdf")])
    assert g.status == "UNABLE_TO_VERIFY" and not g.evidence


def test_relevant_passage_still_supports_a_real_finding():
    g = _guard("Assay version 5.0 differs from v2.0 specified for the COBAS assay.", [Evidence(document="p.pdf", page=16)])
    assert g.status == "NEEDS_REVIEW" and g.evidence[0].page == 16


@pytest.mark.parametrize("a,b,out", [("15:43", "3:43 PM", "MATCH"), ("09:30", "9.30", "MATCH"), ("15:43", "15:44", "MISMATCH")])
def test_time_compare(a, b, out):
    assert compare(FieldMeta("time", None, []), a, b).outcome == out


def test_version_number_format_is_not_a_mismatch():
    assert compare(FieldMeta("short_text", None, []), "COBAS v2", "COBAS v2.0").outcome == "MATCH"
