"""Mapping tests — synthetic forms/fields only; nothing depends on a particular study."""
import random
import unittest
from ai_service.sdv.source_mapping import (
    QuestionMeta, SourceField, resolve, token_doc_freq, label_score,
)

FORM = [
    QuestionMeta("q1", "Visit date"),
    QuestionMeta("q2", "Birth date"),
    QuestionMeta("q3", "Draw weight", aliases=("body mass",)),
    QuestionMeta("q4", "Seat height"),
    QuestionMeta("q5", "Index A"),
]
DF = token_doc_freq([q.title for q in FORM])
Q = {q.id: q for q in FORM}


def fields(*pairs):
    return [SourceField(n, v) for n, v in pairs]


class MappingTests(unittest.TestCase):
    def test_similar_labels_with_different_meaning_are_not_confused(self):
        src = fields(("Birth date", "1990-01-01"), ("Date of visit", "2026-09-30"))
        # model wrongly proposes the birth-date field for the visit date
        m = resolve(Q["q1"], "Birth date", "1990-01-01", 0.9, src, DF)
        self.assertIn(m.status, ("AMBIGUOUS", "NEEDS_MAPPING_REVIEW"))
        ok = resolve(Q["q1"], "Date of visit", "2026-09-30", 0.9, src, DF)
        self.assertEqual(ok.status, "PLAUSIBLE")
        self.assertEqual(ok.field.value, "2026-09-30")

    def test_generic_shared_word_alone_is_not_enough(self):
        self.assertLess(label_score(Q["q1"], "Birth date", DF), 0.5)

    def test_source_order_is_irrelevant(self):
        src = fields(("Date of visit", "2026-09-30"), ("Birth date", "1990-01-01"), ("Seat height", "170"))
        for seed in range(5):
            shuffled = src[:]
            random.Random(seed).shuffle(shuffled)
            m = resolve(Q["q1"], "Date of visit", "2026-09-30", 0.9, shuffled, DF)
            self.assertEqual(m.field.value, "2026-09-30")

    def test_alias_supports_a_differently_worded_source_label(self):
        src = fields(("Body mass", "68"))
        m = resolve(Q["q3"], "Body mass", "68", 0.9, src, DF)
        self.assertEqual(m.status, "PLAUSIBLE")

    def test_unrelated_label_needs_review_even_if_value_looks_right(self):
        src = fields(("Z-17 total", "68"))
        m = resolve(Q["q3"], "Z-17 total", "68", 0.99, src, DF)
        self.assertEqual(m.status, "NEEDS_MAPPING_REVIEW")  # numeric similarity never maps

    def test_unknown_field_name_proposed_by_model(self):
        m = resolve(Q["q3"], "Imaginary", "68", 0.9, fields(("Draw weight", "68")), DF)
        self.assertEqual(m.status, "NEEDS_MAPPING_REVIEW")
        self.assertIsNone(m.field)

    def test_value_without_a_labelled_field_is_ambiguous(self):
        m = resolve(Q["q3"], None, "68", 0.9, fields(("Draw weight", "68")), DF)
        self.assertEqual(m.status, "AMBIGUOUS")

    def test_nothing_proposed(self):
        self.assertEqual(resolve(Q["q3"], None, None, 0.9, [], DF).status, "NONE")

    def test_model_picks_worse_label_when_a_better_one_exists(self):
        src = fields(("Seat height", "170"), ("Draw weight", "68"))
        m = resolve(Q["q3"], "Seat height", "170", 0.95, src, DF)
        self.assertNotEqual(m.status, "PLAUSIBLE")

    def test_repeated_label_with_different_values_is_not_guessed(self):
        src = fields(("Draw weight", "68"), ("Draw weight", "71"))
        m = resolve(Q["q3"], "Draw weight", None, 0.9, src, DF)
        self.assertEqual(m.status, "AMBIGUOUS")
        # the proposed value disambiguates
        self.assertEqual(resolve(Q["q3"], "Draw weight", "71", 0.9, src, DF).field.value, "71")

    def test_confirmed_human_mapping_wins(self):
        src = fields(("Z-17 total", "68"), ("Draw weight", "99"))
        m = resolve(Q["q3"], "Draw weight", "99", 0.9, src, DF, confirmed_labels=frozenset({"z17total"}))
        self.assertEqual((m.status, m.field.value), ("CONFIRMED", "68"))

    def test_form_with_unseen_fields(self):
        form = [QuestionMeta("a", "Cuff pressure left"), QuestionMeta("b", "Cuff pressure right")]
        df = token_doc_freq([x.title for x in form])
        src = fields(("Right cuff pressure", "118"), ("Left cuff pressure", "122"))
        self.assertEqual(resolve(form[0], "Left cuff pressure", "122", 0.9, src, df).field.value, "122")
        self.assertEqual(resolve(form[1], "Right cuff pressure", "118", 0.9, src, df).field.value, "118")
        # swapped proposal for the right field must not pass as plausible
        bad = resolve(form[1], "Left cuff pressure", "122", 0.9, src, df)
        self.assertNotEqual(bad.status, "PLAUSIBLE")


if __name__ == "__main__":
    unittest.main()
