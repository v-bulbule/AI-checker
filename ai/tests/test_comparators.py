"""
Generic comparator tests. Every case uses synthetic fields whose names mean
nothing to the code: behaviour is selected by configured type/unit/options.
Run:  python3 -m unittest discover -s tests -v   (from backend-py/)
"""
import unittest
from ai_service.common.comparators import (
    FieldMeta, compare, MATCH, MISMATCH, AMBIGUOUS, NOT_COMPARABLE, parse_quantity,
)


def num(unit=None):
    return FieldMeta("number", unit=unit)


class NumberTests(unittest.TestCase):
    def test_equal_and_unequal(self):
        self.assertEqual(compare(num(), "68", "68").outcome, MATCH)
        self.assertEqual(compare(num(), "68", "86").outcome, MISMATCH)

    def test_decimal_formats(self):
        self.assertEqual(compare(num(), "68.4", "68,4").outcome, MATCH)
        self.assertEqual(compare(num(), "1000", "1,000").outcome, MATCH)

    def test_unit_conversion_same_dimension(self):
        self.assertEqual(compare(num("kg"), "68", "68000 g").outcome, MATCH)
        self.assertEqual(compare(num("kg"), "68", "150 lb").outcome, MATCH)      # 68.04 kg: within rounding tolerance
        self.assertEqual(compare(num("kg"), "68", "200 lb").outcome, MISMATCH)   # 90.7 kg
        self.assertEqual(compare(num("g/dL"), "13.5", "135 g/L").outcome, MATCH)
        self.assertEqual(compare(num("C"), "37", "98.6 F").outcome, MATCH)

    def test_incompatible_units_not_forced(self):
        r = compare(num("mg/dL"), "5.4", "5.4 mmol/L")
        self.assertEqual(r.outcome, NOT_COMPARABLE)  # needs the analyte, never guessed
        self.assertEqual(compare(num("kg"), "68", "170 cm").outcome, NOT_COMPARABLE)

    def test_missing_source_unit_is_noted_not_converted(self):
        r = compare(num("kg"), "68", "68")
        self.assertEqual(r.outcome, MATCH)
        self.assertIn("no unit", r.basis)

    def test_composite_source_is_not_guessed(self):
        for v in ("120/80", "10-12", "3, 4"):
            self.assertEqual(compare(num(), "120", v).outcome, AMBIGUOUS, v)

    def test_unit_with_slash_is_not_composite(self):
        n, unit, comp = parse_quantity("250 /uL")
        self.assertEqual((n, comp), (250.0, False))
        self.assertEqual(compare(num("10^9/L"), "0.25", "250 /uL").outcome, MATCH)

    def test_not_a_number(self):
        self.assertEqual(compare(num(), "abc", "5").outcome, NOT_COMPARABLE)
        self.assertEqual(compare(num(), "5", "pending").outcome, AMBIGUOUS)


class DateTests(unittest.TestCase):
    d = FieldMeta("date")

    def test_format_independent(self):
        self.assertEqual(compare(self.d, "2026-09-30", "30 Sep 2026").outcome, MATCH)
        self.assertEqual(compare(self.d, "2026-09-30", "09/30/2026").outcome, MATCH)  # 30 can only be a day
        self.assertEqual(compare(self.d, "2026-09-30", "30/09/2026").outcome, MATCH)

    def test_different_dates(self):
        self.assertEqual(compare(self.d, "2026-09-30", "2026-09-29").outcome, MISMATCH)

    def test_ambiguous_slash_date_is_not_forced(self):
        # 03/04/2026 is 3 April or 4 March; submitted 2026-04-03 matches only one reading
        self.assertEqual(compare(self.d, "2026-04-03", "03/04/2026").outcome, AMBIGUOUS)
        # neither reading equals the submitted date -> a real mismatch
        self.assertEqual(compare(self.d, "2026-05-09", "03/04/2026").outcome, MISMATCH)

    def test_unreadable(self):
        self.assertEqual(compare(self.d, "2026-09-30", "sometime").outcome, AMBIGUOUS)


class BooleanTests(unittest.TestCase):
    b = FieldMeta("yes_no")

    def test_encodings(self):
        for src in ("Yes", "true", "☑", "checked", "X"):
            self.assertEqual(compare(self.b, "Yes", src).outcome, MATCH, src)
        for src in ("No", "false", "☐", "unchecked"):
            self.assertEqual(compare(self.b, "No", src).outcome, MATCH, src)
        self.assertEqual(compare(self.b, "Yes", "No").outcome, MISMATCH)

    def test_unclear_source(self):
        self.assertEqual(compare(self.b, "Yes", "see note").outcome, AMBIGUOUS)


class EnumTests(unittest.TestCase):
    opts = ("0 – Normal", "1 – Mild disease", "2 – Moderate disease", "3 – Severe disease")
    m = FieldMeta("dropdown", options=opts)

    def test_code_label_and_partial_label(self):
        for src in ("1", "Mild disease", "mild", "1 - Mild disease"):
            self.assertEqual(compare(self.m, "1 – Mild disease", src).outcome, MATCH, src)

    def test_other_option_is_mismatch(self):
        self.assertEqual(compare(self.m, "1 – Mild disease", "Severe").outcome, MISMATCH)
        self.assertEqual(compare(self.m, "1 – Mild disease", "3").outcome, MISMATCH)

    def test_shared_word_does_not_identify_an_option(self):
        # "disease" appears in three options, so it identifies none of them
        self.assertEqual(compare(self.m, "1 – Mild disease", "disease").outcome, AMBIGUOUS)

    def test_value_outside_configured_options(self):
        self.assertEqual(compare(self.m, "1 – Mild disease", "Critical").outcome, AMBIGUOUS)

    def test_new_unseen_options(self):
        m = FieldMeta("multiple_choice", options=("Left arm", "Right arm", "Left leg"))
        self.assertEqual(compare(m, "Right arm", "right arm").outcome, MATCH)
        self.assertEqual(compare(m, "Right arm", "Left").outcome, AMBIGUOUS)  # 'left' is in two options


class MultiSelectTests(unittest.TestCase):
    m = FieldMeta("checkboxes", options=("Nausea", "Headache", "Fatigue"))

    def test_sets_ignore_order(self):
        self.assertEqual(compare(self.m, "Nausea, Fatigue", "fatigue; nausea").outcome, MATCH)
        self.assertEqual(compare(self.m, "Nausea", "Nausea, Headache").outcome, MISMATCH)


class TextTests(unittest.TestCase):
    t = FieldMeta("short_text")

    def test_formatting_only_difference(self):
        self.assertEqual(compare(self.t, "Abdominal  pain.", "abdominal pain").outcome, MATCH)

    def test_clinically_meaningful_difference_is_not_ignored(self):
        self.assertEqual(compare(self.t, "Dose 20 mg", "Dose 30 mg").outcome, MISMATCH)

    def test_partial_overlap_is_ambiguous(self):
        self.assertEqual(compare(self.t, "severe abdominal pain", "abdominal pain with nausea").outcome, AMBIGUOUS)


class UnsupportedTests(unittest.TestCase):
    def test_file_upload(self):
        self.assertEqual(compare(FieldMeta("file_upload"), "a.pdf", "a.pdf").outcome, NOT_COMPARABLE)


if __name__ == "__main__":
    unittest.main()
