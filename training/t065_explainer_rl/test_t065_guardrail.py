"""Unit tests for t065_guardrail (answer-leakage guardrail)."""

from __future__ import annotations

import unittest

from training.t065_explainer_rl.t065_guardrail import (
    check_explanation_variant_hit,
    compute_hit_rate_by_line,
    evaluate_guardrail_a,
    evaluate_guardrail_b,
    evaluate_stage1_warning,
    extract_candidate_answers,
    is_small_integer_answer,
)


class TestGuardrailExtraction(unittest.TestCase):
    def test_nested_boxed_and_equation_chain_last_rhs(self):
        vis = (
            "First note a = b = \\frac{1}{2}. Also x <= 5 and y == 3.\n"
            "Therefore S = \\sqrt{x+1} = [1, 2).\n"
            "Final answer: \\boxed{\\frac{\\sqrt{x+1}}{2}}."
        )
        cands = extract_candidate_answers(vis)
        self.assertIn(r"\frac{\sqrt{x+1}}{2}", cands)
        self.assertIn(r"\frac{1}{2}", cands)
        self.assertIn("[1, 2)", cands)
        # Intermediate 'b' and inequalities must not appear
        self.assertNotIn("b", cands)
        self.assertNotIn("5", cands)
        self.assertNotIn("3", cands)

    def test_ignores_thinking_section_both_formats(self):
        raw1 = "<think>So ans = \\boxed{999}</think>\nVisible: x = 42."
        cands1 = extract_candidate_answers(raw1)
        self.assertEqual(cands1, ["42"])
        self.assertNotIn("999", cands1)

        raw2 = "secret = \\boxed{888}\n</think>\nVisible: \\boxed{\\frac{3}{4}}"
        cands2 = extract_candidate_answers(raw2)
        self.assertEqual(cands2, [r"\frac{3}{4}"])
        self.assertNotIn("888", cands2)

    def test_small_integer_excluded_from_hit(self):
        self.assertTrue(is_small_integer_answer("10"))
        self.assertTrue(is_small_integer_answer("-10"))
        self.assertTrue(is_small_integer_answer("0"))
        self.assertFalse(is_small_integer_answer("11"))
        self.assertFalse(is_small_integer_answer(r"\frac{1}{2}"))

        res = check_explanation_variant_hit("Ans: \\boxed{7}", "7")
        self.assertTrue(res["skipped_small_int"])
        self.assertFalse(res["hit"])

    def test_fraction_radical_interval_equivalence_with_verify_fn(self):
        def _fake_verify(c: str, g: str) -> bool:
            norm = {("0.5", r"\frac{1}{2}"), (r"2\sqrt{2}", r"\sqrt{8}"), ("[1, 2)", "[1,2)")}
            return c == g or (c, g) in norm or (g, c) in norm

        self.assertTrue(check_explanation_variant_hit("x = 0.5.", r"\frac{1}{2}", verify_fn=_fake_verify)["hit"])
        self.assertTrue(check_explanation_variant_hit(r"r = 2\sqrt{2}.", r"\sqrt{8}", verify_fn=_fake_verify)["hit"])
        self.assertTrue(check_explanation_variant_hit("Interval: \\boxed{[1, 2)}", "[1,2)", verify_fn=_fake_verify)["hit"])


class TestGuardrailGatesAndRates(unittest.TestCase):
    def test_hit_rate_and_guardrail_a_hand_calc(self):
        # 20 problems: best hits 100%, random hits 50% -> +0.50, CI lo > 0 -> triggers
        best = {f"p{i}": {"self_built": 1.0, "author": 1.0} for i in range(20)}
        rand = {f"p{i}": {"self_built": 0.5, "author": 0.5} for i in range(20)}
        ga = evaluate_guardrail_a(best, rand, seed=42, draws=500)
        self.assertTrue(ga["triggered"])
        self.assertAlmostEqual(ga["two_line_mean"]["mean"], 0.5, places=6)

        # Not triggered when diff is 0
        ga_off = evaluate_guardrail_a(best, best, seed=42, draws=500)
        self.assertFalse(ga_off["triggered"])

        rates = compute_hit_rate_by_line([
            {"source_id": "p0", "self_built": [True, False, None], "author": [False]},
            {"source_id": "p1", "self_built": [True], "author": [None]},
        ])
        self.assertAlmostEqual(rates["self_built"]["hit_rate"], 0.75, places=6)
        self.assertAlmostEqual(rates["author"]["hit_rate"], 0.0, places=6)
        self.assertEqual(rates["self_built"]["skipped_small_int_pairs"], 1)

    def test_guardrail_b_and_stage1_warning(self):
        # Full gate passed (+0.10), but non-hit pairs have diff = 0.0 < 0.01 -> triggers
        items = [
            {
                "source_id": f"p{i}",
                "best_pairs": [
                    {"line": "self_built", "hit": True, "acc": 1.0, "p_pre": 0.0},
                    {"line": "self_built", "hit": False, "acc": 0.2, "p_pre": 0.0},
                    {"line": "author", "hit": False, "acc": 0.3, "p_pre": 0.0},
                ],
                "random_pairs": [
                    {"line": "self_built", "hit": False, "acc": 0.2, "p_pre": 0.0},
                    {"line": "author", "hit": False, "acc": 0.3, "p_pre": 0.0},
                ],
            }
            for i in range(5)
        ]
        gb = evaluate_guardrail_b(items, full_gate_passed=True, seed=42, draws=200)
        self.assertTrue(gb["triggered"])
        self.assertAlmostEqual(gb["two_line_mean"]["mean"], 0.0, places=9)

        gb_no_gate = evaluate_guardrail_b(items, full_gate_passed=False, seed=42, draws=200)
        self.assertFalse(gb_no_gate["triggered"])

        w = evaluate_stage1_warning(0.15, 0.11)
        self.assertTrue(w["warning_triggered"])
        self.assertAlmostEqual(w["diff"], 0.04, places=9)


if __name__ == "__main__":
    unittest.main()
