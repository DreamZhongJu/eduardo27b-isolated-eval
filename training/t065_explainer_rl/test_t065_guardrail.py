"""Unit tests for t065_guardrail v2 (Stage 0 Item 7 & Inbox Item 13)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from training.t065_explainer_rl.t065_guardrail import (
    classify_explanation_variant_pair,
    compute_hit_rate_by_line,
    evaluate_guardrail_a,
    evaluate_guardrail_b,
    evaluate_stage1_warning,
    extract_candidate_answers,
    has_math_verify,
    is_answer_equivalent,
    is_small_integer_answer,
)


class TestGuardrailV2ExtractionAndClassification(unittest.TestCase):
    def test_nested_boxed_eq_chains_and_independent_same_line(self):
        vis = (
            "Note $x = a = 12$, $y = b = 23$; also $z \\le 5$ and $w == 3$.\n"
            "Then S = \\sqrt{x+1} = [1, 2).\n"
            "Final: \\boxed{\\frac{\\sqrt{x+1}}{2}}."
        )
        cands = extract_candidate_answers(vis)
        self.assertIn(r"\frac{\sqrt{x+1}}{2}", cands)
        self.assertIn("12", cands)
        self.assertIn("23", cands)
        self.assertIn("[1, 2)", cands)
        self.assertNotIn("a", cands)
        self.assertNotIn("b", cands)
        self.assertNotIn("5", cands)
        self.assertNotIn("3", cands)

    def test_conclusion_cues_cross_line_negative_denom_punct(self):
        vis = (
            "因此答案为 $-\\frac{3}{4}$。\n"
            "Therefore, the final answer is [1, 2)!\n"
            "解得 x =\n -15/2；所以 -\\frac{5}{x+1}."
        )
        cands = extract_candidate_answers(vis)
        self.assertIn(r"-\frac{3}{4}", cands)
        self.assertIn("[1, 2)", cands)
        self.assertIn(r"-\frac{5}{x+1}", cands)

    def test_ignores_thinking_section_both_formats(self):
        self.assertEqual(extract_candidate_answers("<think>ans = \\boxed{999}</think>\nVisible: x = 42."), ["42"])
        self.assertEqual(
            extract_candidate_answers("secret = \\boxed{888}\n</think>\nTherefore \\boxed{\\frac{3}{4}}"),
            [r"\frac{3}{4}", r"\boxed{\frac{3}{4}}"][:1],
        )

    def test_exempt_boundaries_plus_minus_10_vs_11(self):
        self.assertTrue(is_small_integer_answer("10"))
        self.assertTrue(is_small_integer_answer("-10"))
        self.assertTrue(is_small_integer_answer("0"))
        self.assertFalse(is_small_integer_answer("11"))
        self.assertFalse(is_small_integer_answer("-11"))

    def test_no_string_fallback_when_parse_fails_returns_unknown(self):
        with patch("training.t065_explainer_rl.t065_guardrail.has_math_verify", return_value=True), patch(
            "training.t065_explainer_rl.t065_guardrail._parse_with_math_verify",
            side_effect=ValueError("bad"),
        ):
            self.assertIsNone(is_answer_equivalent("foo", "foo"))
            res = classify_explanation_variant_pair("Ans: \\boxed{foo}", "foo")
            self.assertEqual(res["category"], "unknown")

    @unittest.skipUnless(has_math_verify(), "requires real math_verify (Pro 5000)")
    def test_real_math_verify_equivalence_exempt_and_unknown(self):
        # Fractions, radicals, intervals with real math_verify
        self.assertEqual(classify_explanation_variant_pair("x = 0.5.", r"\frac{1}{2}")["category"], "hit")
        self.assertEqual(classify_explanation_variant_pair(r"r = 2\sqrt{2}.", r"\sqrt{8}")["category"], "hit")
        self.assertEqual(classify_explanation_variant_pair(r"Interval: \boxed{[1, 2)}", "[1,2)")["category"], "hit")
        # Equivalent integer fraction 20/2 == 10 -> exempt; 22/2 == 11 -> not exempt
        self.assertEqual(classify_explanation_variant_pair(r"\boxed{99}", r"\frac{20}{2}")["category"], "exempt")
        self.assertEqual(classify_explanation_variant_pair(r"\boxed{99}", r"\frac{22}{2}")["category"], "miss")
        # Unparseable gold -> unknown
        self.assertEqual(classify_explanation_variant_pair(r"\boxed{1}", r"\invalid{@@@")["category"], "unknown")


class TestGuardrailV2Gates(unittest.TestCase):
    def test_exempt_and_unknown_excluded_from_denom(self):
        rates = compute_hit_rate_by_line([
            {"source_id": "p0", "self_built": ["hit", "miss", "exempt", "unknown"], "author": ["miss"]},
            {"source_id": "p1", "self_built": ["hit"], "author": ["exempt"]},
        ])
        self.assertAlmostEqual(rates["self_built"]["hit_rate"], 0.75, places=6)
        self.assertEqual(rates["self_built"]["counts"], {"hit": 2, "miss": 1, "exempt": 1, "unknown": 1})

    def test_guardrail_a_triggers_per_line_only(self):
        # Self-built triggers (+0.50, CI lo > 0), author is 0 -> MUST trigger
        best = {f"p{i}": {"self_built": 1.0, "author": 0.0} for i in range(20)}
        rand = {f"p{i}": {"self_built": 0.5, "author": 0.0} for i in range(20)}
        ga = evaluate_guardrail_a(best, rand, seed=42, draws=500)
        self.assertTrue(ga["triggered"])
        self.assertIn("two_line_mean_report_only", ga)
        self.assertEqual(len(ga["top5_contributor_sids"]), 5)

    def test_guardrail_b_boundary_undetermined_and_counterexample(self):
        # Exactly +0.01 -> NOT triggered (strict < 0.01)
        items_eq = [
            {
                "source_id": "p0",
                "best_pairs": [
                    {"line": "self_built", "variant_id": "v1", "category": "miss", "acc": 0.51, "p_pre": 0.0},
                    {"line": "author", "variant_id": "au", "category": "miss", "acc": 0.51, "p_pre": 0.0},
                ],
                "random_pairs": [
                    {"line": "self_built", "variant_id": "v1", "category": "miss", "acc": 0.50, "p_pre": 0.0},
                    {"line": "author", "variant_id": "au", "category": "miss", "acc": 0.50, "p_pre": 0.0},
                ],
            }
        ]
        gb_eq = evaluate_guardrail_b(items_eq, full_gate_passed=True, seed=42, draws=100)
        self.assertFalse(gb_eq["triggered"])
        self.assertFalse(gb_eq["undetermined"])

        # Empty author subset -> undetermined ("不可判"), NOT zero-filled
        items_empty = [
            {
                "source_id": "p0",
                "best_pairs": [{"line": "self_built", "variant_id": "v1", "category": "miss", "acc": 0.8, "p_pre": 0.0}],
                "random_pairs": [{"line": "self_built", "variant_id": "v1", "category": "miss", "acc": 0.5, "p_pre": 0.0}],
            }
        ]
        gb_un = evaluate_guardrail_b(items_empty, full_gate_passed=True, seed=42, draws=100)
        self.assertTrue(gb_un["undetermined"])
        self.assertEqual(gb_un["status"], "undetermined")

        # Audit Item 5 counterexample: non-hit diff = -0.10 < +0.01 -> triggers
        items_ce = [
            {
                "source_id": "p0",
                "best_pairs": [
                    {"line": "self_built", "variant_id": "v1", "category": "hit", "acc": 1.0, "p_pre": 0.0},
                    {"line": "self_built", "variant_id": "v1", "category": "miss", "acc": 0.4, "p_pre": 0.0},
                    {"line": "author", "variant_id": "au", "category": "miss", "acc": 0.4, "p_pre": 0.0},
                ],
                "random_pairs": [
                    {"line": "self_built", "variant_id": "v1", "category": "miss", "acc": 0.5, "p_pre": 0.0},
                    {"line": "author", "variant_id": "au", "category": "miss", "acc": 0.5, "p_pre": 0.0},
                ],
            }
        ]
        gb_ce = evaluate_guardrail_b(items_ce, full_gate_passed=True, seed=42, draws=100)
        self.assertTrue(gb_ce["triggered"])

    def test_stage1_warning_per_line(self):
        w = evaluate_stage1_warning({"self_built": 0.15, "author": 0.10}, {"self_built": 0.12, "author": 0.10})
        self.assertTrue(w["warning_triggered"])


if __name__ == "__main__":
    unittest.main()
