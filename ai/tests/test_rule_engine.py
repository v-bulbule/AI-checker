"""Rule-engine tests on synthetic forms. Labels are deliberately meaningless."""
import unittest
from types import SimpleNamespace as NS
from ai_service.checker.rule_engine import evaluate, validate_rules, eval_formula


def Q(id, type_, title, options=None):
    return NS(id=id, type=type_, title=title, options=[NS(label=o) for o in options] if options else None)


def form(questions, rules):
    return NS(sections=[NS(questions=questions)], consistency_rules=rules)


def sub(answers, submitted_at="2026-09-28T10:00:00+00:00"):
    return NS(answers=[NS(question_id=k, value=v) for k, v in answers.items()], submitted_at=submitted_at, created_at=submitted_at)


def rule(id, kind, fields=(), params=None, **kw):
    return NS(id=id, kind=kind, fields=list(fields), params=params or {}, severity=kw.get("severity", "HIGH"),
              message=kw.get("message"), attribute_to=kw.get("attribute_to"), status=kw.get("status", "active"), evidence=kw.get("evidence"))


ALL = lambda qs: {q.id for q in qs}


class DateRuleTests(unittest.TestCase):
    qs = [Q("a", "date", "Zorp start"), Q("b", "date", "Zorp finish"), Q("c", "date", "Quux day")]

    def test_order_violation_attributed_to_configured_field(self):
        f = form(self.qs, [rule("r1", "date_order", ["a", "b"])])
        out = evaluate(f, sub({"a": "2026-09-10", "b": "2026-09-01"}), ALL(self.qs))
        self.assertEqual(list(out.findings), ["b"])
        self.assertEqual(out.findings["b"].involved, ["a", "b"])
        self.assertEqual(out.covered, {"a": "Zorp finish"})

    def test_order_ok_and_equal_dates_pass(self):
        f = form(self.qs, [rule("r1", "date_order", ["a", "b"])])
        self.assertFalse(evaluate(f, sub({"a": "2026-09-01", "b": "2026-09-01"}), ALL(self.qs)).findings)
        self.assertFalse(evaluate(f, sub({"a": "2026-09-01", "b": "2026-09-20"}), ALL(self.qs)).findings)

    def test_min_and_max_gap_are_parameters(self):
        f = form(self.qs, [rule("r1", "date_order", ["a", "b"], {"min_gap_days": 7, "max_gap_days": 30})])
        self.assertTrue(evaluate(f, sub({"a": "2026-09-01", "b": "2026-09-05"}), ALL(self.qs)).findings)
        self.assertFalse(evaluate(f, sub({"a": "2026-09-01", "b": "2026-09-15"}), ALL(self.qs)).findings)
        self.assertTrue(evaluate(f, sub({"a": "2026-08-01", "b": "2026-09-15"}), ALL(self.qs)).findings)

    def test_unreadable_or_ambiguous_dates_are_skipped_not_flagged(self):
        f = form(self.qs, [rule("r1", "date_order", ["a", "b"])])
        self.assertFalse(evaluate(f, sub({"a": "soon", "b": "2026-09-01"}), ALL(self.qs)).findings)
        self.assertFalse(evaluate(f, sub({"a": "03/04/2026", "b": "2026-01-01"}), ALL(self.qs)).findings)

    def test_future_date_rule_is_opt_in_per_field(self):
        f = form(self.qs, [rule("r2", "date_not_after_submission", ["c"])])
        out = evaluate(f, sub({"a": "2030-01-01", "c": "2026-10-09"}), ALL(self.qs))
        self.assertEqual(list(out.findings), ["c"])  # field "a" is also future but has no rule

    def test_rules_inactive_or_unknown_are_ignored(self):
        f = form(self.qs, [rule("r1", "date_order", ["a", "b"], status="proposed"), rule("r9", "mystery", ["a"])])
        self.assertFalse(evaluate(f, sub({"a": "2026-09-10", "b": "2026-09-01"}), ALL(self.qs)).findings)

    def test_field_without_ai_check_never_receives_a_finding(self):
        f = form(self.qs, [rule("r1", "date_order", ["a", "b"])])
        self.assertFalse(evaluate(f, sub({"a": "2026-09-10", "b": "2026-09-01"}), {"a"}).findings)


class ConditionalTests(unittest.TestCase):
    qs = [Q("x", "yes_no", "Flag one"), Q("y", "yes_no", "Flag two"), Q("z", "dropdown", "Grade", ["1 – Low", "2 – Mid", "3 – High"]),
          Q("n", "number", "Amount")]

    def cond(self, then):
        return rule("c1", "conditional", [], {"when": [{"field": "x", "op": "truthy"}], "then": then})

    def test_when_true_then_false_is_a_finding(self):
        f = form(self.qs, [self.cond({"field": "y", "op": "truthy"})])
        out = evaluate(f, sub({"x": "Yes", "y": "No"}), ALL(self.qs))
        self.assertEqual(list(out.findings), ["y"])
        self.assertEqual(out.covered, {"x": "Flag two"})

    def test_when_false_or_then_satisfied_is_not(self):
        f = form(self.qs, [self.cond({"field": "y", "op": "truthy"})])
        self.assertFalse(evaluate(f, sub({"x": "No", "y": "No"}), ALL(self.qs)).findings)
        self.assertFalse(evaluate(f, sub({"x": "Yes", "y": "Yes"}), ALL(self.qs)).findings)

    def test_unanswered_inputs_are_skipped(self):
        f = form(self.qs, [self.cond({"field": "y", "op": "truthy"})])
        self.assertFalse(evaluate(f, sub({"x": "Yes"}), ALL(self.qs)).findings)
        self.assertFalse(evaluate(f, sub({"y": "No"}), ALL(self.qs)).findings)

    def test_enumeration_by_code_or_label(self):
        for want in ("3", "3 – High", "High"):
            f = form(self.qs, [self.cond({"field": "z", "op": "eq", "value": want})])
            self.assertTrue(evaluate(f, sub({"x": "Yes", "z": "1 – Low"}), ALL(self.qs)).findings, want)
            self.assertFalse(evaluate(f, sub({"x": "Yes", "z": "3 – High"}), ALL(self.qs)).findings, want)

    def test_numeric_ops_and_any_mode(self):
        r = rule("c2", "conditional", [], {"when_mode": "any", "when": [{"field": "x", "op": "truthy"}, {"field": "n", "op": "gt", "value": 100}],
                                           "then": {"field": "y", "op": "truthy"}})
        f = form(self.qs, [r])
        self.assertTrue(evaluate(f, sub({"x": "No", "n": "250", "y": "No"}), ALL(self.qs)).findings)
        self.assertFalse(evaluate(f, sub({"x": "No", "n": "50", "y": "No"}), ALL(self.qs)).findings)

    def test_only_triggering_antecedents_are_involved_or_covered(self):
        qs = self.qs + [Q("w", "yes_no", "Flag three")]
        r = rule("c3", "conditional", [], {"when_mode": "any", "when": [{"field": "x", "op": "truthy"}, {"field": "w", "op": "truthy"}],
                                           "then": {"field": "y", "op": "truthy"}})
        out = evaluate(form(qs, [r]), sub({"x": "Yes", "w": "No", "y": "No"}), ALL(qs))
        self.assertEqual(out.findings["y"].involved, ["x", "y"])
        self.assertEqual(out.covered, {"x": "Flag two"})   # "w" did not trigger, so it is not covered

    def test_required_if_via_not_empty(self):
        f = form(self.qs, [self.cond({"field": "n", "op": "not_empty"})])
        self.assertTrue(evaluate(f, sub({"x": "Yes", "n": ""}), ALL(self.qs)).findings)


class NumericAndFormulaTests(unittest.TestCase):
    qs = [Q("a", "number", "Part one"), Q("b", "number", "Part two"), Q("t", "number", "Whole")]

    def test_formula_equals_is_executed_deterministically(self):
        r = rule("f1", "formula_equals", ["t"], {"expression": "p + q", "variables": {"p": "a", "q": "b"}})
        f = form(self.qs, [r])
        self.assertTrue(evaluate(f, sub({"a": "2", "b": "1", "t": "4"}), ALL(self.qs)).findings)
        self.assertFalse(evaluate(f, sub({"a": "2", "b": "1", "t": "3"}), ALL(self.qs)).findings)

    def test_formula_with_tolerance_and_weights(self):
        r = rule("f1", "formula_equals", ["t"], {"expression": "p*1.5 + q", "variables": {"p": "a", "q": "b"}, "tolerance": 0.1})
        f = form(self.qs, [r])
        self.assertFalse(evaluate(f, sub({"a": "2", "b": "1", "t": "4.05"}), ALL(self.qs)).findings)
        self.assertTrue(evaluate(f, sub({"a": "2", "b": "1", "t": "5"}), ALL(self.qs)).findings)

    def test_missing_formula_input_is_not_a_finding(self):
        r = rule("f1", "formula_equals", ["t"], {"expression": "p + q", "variables": {"p": "a", "q": "b"}})
        self.assertFalse(evaluate(form(self.qs, [r]), sub({"a": "2", "t": "9"}), ALL(self.qs)).findings)

    def test_numeric_compare(self):
        r = rule("n1", "numeric_compare", ["a", "b"], {"op": "le"})
        f = form(self.qs, [r])
        self.assertTrue(evaluate(f, sub({"a": "5", "b": "3"}), ALL(self.qs)).findings)
        self.assertFalse(evaluate(f, sub({"a": "3", "b": "3"}), ALL(self.qs)).findings)

    def test_formula_evaluator_refuses_anything_but_arithmetic(self):
        for bad in ("__import__('os').system('x')", "a.b", "a ** 2", "max(a, 1)", "[1]", "a if 1 else 2"):
            self.assertIsNone(eval_formula(bad, {"a": 1.0}), bad)
        self.assertEqual(eval_formula("(a + 1) * 2 / 4", {"a": 3.0}), 2.0)
        self.assertIsNone(eval_formula("a / 0", {"a": 1.0}))


class ValidationTests(unittest.TestCase):
    qs = [Q("a", "date", "A"), Q("b", "date", "B"), Q("n", "number", "N"), Q("t", "short_text", "T")]

    def test_valid_rules_pass(self):
        ok = [rule("r1", "date_order", ["a", "b"]),
              rule("r2", "formula_equals", ["n"], {"expression": "x + 1", "variables": {"x": "n"}})]
        self.assertEqual(validate_rules(self.qs, ok), [])

    def test_model_proposed_junk_is_rejected(self):
        bad = [
            rule("r1", "date_order", ["a", "ghost"]),                       # unknown field
            rule("r2", "date_order", ["a", "n"]),                           # wrong type
            rule("r3", "run_code", ["a"]),                                  # unknown kind
            rule("r4", "formula_equals", ["n"], {"expression": "__import__('os')", "variables": {}}),
            rule("r5", "formula_equals", ["n"], {"expression": "x + y", "variables": {"x": "n"}}),   # y unmapped
            rule("r6", "conditional", [], {"when": [{"field": "a", "op": "explode"}], "then": {"field": "b", "op": "eq"}}),
            rule("r1", "date_order", ["a", "b"]),                           # duplicate id
        ]
        errs = validate_rules(self.qs, bad)
        self.assertGreaterEqual(len(errs), 7)
        text = " | ".join(errs)
        for needle in ("unknown field id 'ghost'", "two date fields", "unknown kind", "plain arithmetic", "'y' is not mapped", "unknown op", "duplicate id"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
