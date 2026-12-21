"""End-to-end AI-SDV decision tests (map, then compare) on synthetic forms and documents."""
import random
import unittest
from types import SimpleNamespace as NS
from ai_service.sdv.sdv_judge import judge
from ai_service.sdv.source_mapping import SourceField, token_doc_freq
from ai_service.common.value_utils import normalize_alnum


def Q(id, type_, title, unit=None, options=None, aliases=(), required=True, description=None):
    return NS(id=id, type=type_, title=title, description=description, aliases=list(aliases), required=required,
              validation=NS(unit=unit), options=[NS(label=o) for o in options] if options else None)


def prop(name, value, conf=0.9, qid="x"):
    return NS(question_id=qid, source_field_name=name, source_value_found=value, confidence=conf)


def run(q, submitted, proposal, source, form=None, reliability=95, confirmed=frozenset()):
    fields = [SourceField(n, v) for n, v in source]
    form = form or [q]
    df = token_doc_freq([x.title for x in form])
    corpus = normalize_alnum(" ".join(f"{n} {v}" for n, v in source))
    return judge(q, submitted, proposal, fields, df, confirmed, reliability, corpus)


class MapThenCompare(unittest.TestCase):
    def test_match_confidence_is_not_100(self):
        q = Q("a", "number", "Cuff pressure", unit="mmHg")
        r = run(q, "118", prop("Cuff pressure", "118 mmHg"), [("Cuff pressure", "118 mmHg")], reliability=97)
        self.assertEqual(r.verdict, "MATCH")
        self.assertLess(r.confidence, 1.0)

    def test_confirmed_mismatch_is_reported(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        r = run(q, "68", prop("Draw weight", "86 kg"), [("Draw weight", "86 kg")])
        self.assertEqual(r.verdict, "MISMATCH")
        self.assertEqual((r.source_field_name, r.source_original), ("Draw weight", "86 kg"))

    def test_equivalent_field_with_a_different_source_label_via_alias(self):
        q = Q("a", "number", "Draw weight", unit="kg", aliases=("body mass",))
        r = run(q, "68", prop("Body mass", "68 kg"), [("Body mass", "68 kg")])
        self.assertEqual((r.verdict, r.mapping_status), ("MATCH", "PLAUSIBLE"))

    def test_unrelated_label_never_gets_a_verdict_even_if_numbers_agree(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        r = run(q, "68", prop("Z-17 total", "68"), [("Z-17 total", "68")])
        self.assertEqual(r.verdict, "NEEDS_MAPPING_REVIEW")

    def test_human_confirmation_unblocks_it_and_is_recorded_as_confirmed(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        r = run(q, "68", prop("Z-17 total", "68"), [("Z-17 total", "68")], confirmed=frozenset({"z17total"}))
        self.assertEqual((r.verdict, r.mapping_status), ("MATCH", "CONFIRMED"))

    def test_similar_labels_with_different_meanings(self):
        visit, birth = Q("v", "date", "Visit date"), Q("b", "date", "Birth date")
        form = [visit, birth]
        src = [("Birth date", "1990-01-01"), ("Date of visit", "2026-09-30")]
        wrong = run(visit, "2026-09-30", prop("Birth date", "1990-01-01"), src, form)
        self.assertNotIn(wrong.verdict, ("MATCH", "MISMATCH"))
        right = run(visit, "2026-09-30", prop("Date of visit", "2026-09-30"), src, form)
        self.assertEqual(right.verdict, "MATCH")

    def test_source_order_and_form_order_do_not_matter(self):
        a, b, c = Q("a", "number", "Alpha level"), Q("b", "number", "Beta level"), Q("c", "number", "Gamma level")
        form = [a, b, c]
        src = [("Alpha level", "1"), ("Beta level", "2"), ("Gamma level", "3")]
        for seed in range(6):
            s2, f2 = src[:], form[:]
            random.Random(seed).shuffle(s2)
            random.Random(seed + 1).shuffle(f2)
            for q, name, val in zip((a, b, c), ("Alpha level", "Beta level", "Gamma level"), ("1", "2", "3")):
                r = run(q, val, prop(name, val), s2, f2)
                self.assertEqual(r.verdict, "MATCH", (seed, q.title))

    def test_value_found_at_the_wrong_position_is_not_a_match(self):
        # "second numeric source value belongs to second numeric form field" must not happen
        a, b = Q("a", "number", "Alpha level"), Q("b", "number", "Beta level")
        src = [("Alpha level", "10"), ("Beta level", "20")]
        r = run(b, "10", prop("Alpha level", "10"), src, [a, b])   # model confused the fields
        self.assertNotEqual(r.verdict, "MATCH")

    def test_composite_source_value_is_not_guessed(self):
        q = Q("a", "number", "Cuff pressure left", unit="mmHg")
        r = run(q, "120", prop("Cuff pressure left", "120/80"), [("Cuff pressure left", "120/80")])
        self.assertEqual(r.verdict, "AMBIGUOUS")

    def test_units(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        self.assertEqual(run(q, "68", prop("Draw weight", "150 lb"), [("Draw weight", "150 lb")]).verdict, "MATCH")
        r = run(q, "68", prop("Draw weight", "170 cm"), [("Draw weight", "170 cm")])
        self.assertEqual(r.verdict, "NOT_COMPARABLE")

    def test_checkbox_and_boolean_encodings(self):
        q = Q("a", "yes_no", "Flag one")
        self.assertEqual(run(q, "Yes", prop("Flag one", "☑"), [("Flag one", "☑")]).verdict, "MATCH")
        self.assertEqual(run(q, "No", prop("Flag one", "☑"), [("Flag one", "☑")]).verdict, "MISMATCH")
        self.assertEqual(run(q, "Yes", prop("Flag one", "see note"), [("Flag one", "see note")]).verdict, "AMBIGUOUS")

    def test_enumeration_against_unseen_options(self):
        q = Q("a", "dropdown", "Grade", options=("0 – None", "1 – Low", "2 – High"))
        self.assertEqual(run(q, "2 – High", prop("Grade", "high"), [("Grade", "high")]).verdict, "MATCH")
        self.assertEqual(run(q, "2 – High", prop("Grade", "1"), [("Grade", "1")]).verdict, "MISMATCH")

    def test_repeated_label_in_different_rows_is_not_guessed(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        src = [("Draw weight", "68"), ("Draw weight", "71")]
        self.assertEqual(run(q, "68", prop("Draw weight", None), src).verdict, "AMBIGUOUS")

    def test_low_scan_accuracy_turns_a_difference_into_unclear(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        r = run(q, "68", prop("Draw weight", "86 kg"), [("Draw weight", "86 kg")], reliability=45)
        self.assertEqual(r.verdict, "UNCLEAR")

    def test_weakly_supported_mapping_is_reported_but_never_auto_queried(self):
        # "Weight" explains only one of five words in the form label: weak support.
        q = Q("a", "number", "Participant morning draw weight kilograms", unit="kg")
        r = run(q, "68", prop("Weight", "86 kg", conf=0.95), [("Weight", "86 kg")], reliability=95)
        self.assertEqual(r.mapping_status, "PLAUSIBLE")
        self.assertEqual(r.mapping_confidence, 0.55)
        self.assertEqual(r.verdict, "MISMATCH")
        self.assertIn("unconfirmed", r.note)
        self.assertLess(r.confidence, 0.7)

    def test_extracted_value_missing_from_document_text_is_not_trusted(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        fields = [SourceField("Draw weight", "999")]
        r = judge(q, "68", prop("Draw weight", "999"), fields, token_doc_freq(["Draw weight"]), frozenset(), 95, normalize_alnum("Draw weight 68"))
        self.assertEqual(r.verdict, "AMBIGUOUS")

    def test_missing_on_either_side(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        self.assertEqual(run(q, "", prop("Draw weight", "68 kg"), [("Draw weight", "68 kg")]).verdict, "MISSING_IN_SUBMISSION")
        self.assertEqual(run(q, "68", prop(None, None), []).verdict, "NOT_FOUND_IN_SOURCE")
        self.assertIsNone(run(q, "", prop(None, None), []))

    def test_original_evidence_is_preserved_untouched(self):
        q = Q("a", "number", "Draw weight", unit="kg")
        r = run(q, "68", prop("Draw weight", " 68,0 KG "), [("Draw weight", " 68,0 KG ")])
        self.assertEqual(r.source_original, " 68,0 KG ")
        self.assertEqual(r.verdict, "MATCH")


if __name__ == "__main__":
    unittest.main()
