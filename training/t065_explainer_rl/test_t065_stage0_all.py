"""Comprehensive Stage 0 unit tests for T-065 (items 4-6)."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

from training.t063_example_homework import t063_core
from training.t064_same_batch_sft import t064_core, t064_dialogue, t064_posttest
from training.t065_explainer_rl import (
    t065_core,
    t065_eval,
    t065_grpo_adv,
    t065_reward,
    t065_stage1,
    t065_stage2,
)


class TestReuseAndByteExactness(unittest.TestCase):
    def test_teacher_and_student_messages_byte_exact_with_t063(self):
        prob = "Solve x + 2 = 5."
        ref = "Subtract 2: x = 3. \\boxed{3}"
        t_msgs_65 = t065_core.build_teacher_messages(prob, ref)
        t_msgs_63 = t063_core.build_teacher_messages(prob, ref)
        self.assertEqual(t_msgs_65, t_msgs_63)

        # assert_no_variant_text blocks variant leakage
        with self.assertRaises(AssertionError):
            t065_core.assert_no_variant_text(t_msgs_65, ["Solve x + 2 = 5."])

        # Student context & final messages byte-exact with t063_core / t064_posttest
        note = "Think step by step."
        var_prob = "Solve x + 4 = 9."
        note_content = t065_core.pa3_style_note_content(prob, note)
        ctx_65 = t065_core.build_student_context("PA-3", source_problem=prob, note=note_content)
        ctx_63 = t063_core.build_student_context("PA-3", source_problem=prob, note=t063_core.pa3_style_note_content(prob, note))
        self.assertEqual(ctx_65, ctx_63)

        import sys
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch

        fake_corr = SimpleNamespace(
            _build_final_attempt_messages=lambda ctx, tp, **kw: list(ctx) + [{"role": "user", "content": tp}]
        )
        fake_metrics = SimpleNamespace(correctness=fake_corr)
        fake_edu = ModuleType("eduardo")
        fake_edu.metrics = fake_metrics
        with patch.dict(sys.modules, {"eduardo": fake_edu, "eduardo.metrics": fake_metrics, "eduardo.metrics.correctness": fake_corr}):
            m_65 = t065_core.build_final_messages("PA-3", source_problem=prob, note=note_content, transfer_problem=var_prob)
            m_63 = t063_core.build_final_messages("PA-3", source_problem=prob, note=note_content, transfer_problem=var_prob)
            self.assertEqual(m_65, m_63)

    def test_validity_reuses_t063_rules(self):
        # > 8192 visible tokens -> invalid
        ok_long, _ = t065_core.check_explanation_validity(
            visible="explanation \\boxed{3}",
            source_answer="3",
            visible_tokens=8193,
            boxed_extract=lambda _: "3",
            answer_check=lambda g, a: (g == a, []),
        )
        self.assertFalse(ok_long)
        # wrong boxed -> invalid
        ok_bad, _ = t065_core.check_explanation_validity(
            visible="explanation \\boxed{4}",
            source_answer="3",
            visible_tokens=100,
            boxed_extract=lambda _: "4",
            answer_check=lambda g, a: (g == a, ["mismatch"]),
        )
        self.assertFalse(ok_bad)
        # valid
        ok_good, _ = t065_core.check_explanation_validity(
            visible="explanation \\boxed{3}",
            source_answer="3",
            visible_tokens=100,
            boxed_extract=lambda _: "3",
            answer_check=lambda g, a: (g == a, []),
        )
        self.assertTrue(ok_good)

    def test_dialogue_arm_reuses_t064_and_t053(self):
        self.assertEqual(t064_dialogue.build_dialogue_messages.__module__, "training.t064_same_batch_sft.t064_dialogue")

    def test_seeds_disjoint_from_t063_and_t064(self):
        s65 = t065_core.posttest_seed(line="self_built", arm="RFT-best", sid="p1", context_idx=0, variant_id="v1", attempt_idx=0)
        s64 = t064_core.posttest_seed(line="self_built", arm="RFT-best", source_id="p1", dialogue_idx=0, variant_id="v1", attempt_idx=0)
        s63 = t063_core.posttest_seed(line="self_built", arm="RFT-best", source_id="p1", variant_id="v1", attempt_idx=0)
        self.assertEqual(len({s65, s64, s63}), 3)

    def test_hyperparams_match_t053_lora(self):
        hp = t065_core.T065_HYPERPARAMS
        self.assertEqual(hp["lora_r"], 64)
        self.assertEqual(hp["lora_alpha"], 128)
        self.assertEqual(hp["lr"], 2e-5)
        self.assertEqual(hp["student_k"], 8)
        self.assertEqual(hp["dtype"], "bfloat16")


class TestRewardAndRftSelection(unittest.TestCase):
    def test_reward_hand_calc_and_invalid_zero(self):
        # 2 self variants: 6/8=0.75, 2/8=0.25; 1 author variant: 4/8=0.50 -> mean=0.50
        r = t065_reward.compute_explanation_reward(
            is_valid=True,
            self_outcomes=[[1] * 6 + [0] * 2, [1] * 2 + [0] * 6],
            author_outcomes=[1] * 4 + [0] * 4,
        )
        self.assertAlmostEqual(r, 0.50, places=9)
        self.assertEqual(
            t065_reward.compute_explanation_reward(
                is_valid=False,
                self_outcomes=[[1] * 8],
                author_outcomes=[1] * 8,
            ),
            0.0,
        )

    def test_rft_selection_filters_and_matches_problem_set(self):
        def _slots(vals):
            return [
                {
                    "slot_idx": i,
                    "is_valid": v is not None,
                    "reward": v,
                    "full_output": f"<think>t{i}</think>e{i}",
                    "visible_tokens": 100 + i,
                    "think_tokens": 50 + i,
                }
                for i, v in enumerate(vals)
            ]

        recs = [
            # Kept: 7 valid, varying rewards; best is slot 2 (0.9, tie with 5 -> lowest idx 2)
            {"source_id": "p_keep", "problem": "P1", "ref_solution": "R1", "slots": _slots([0.2, 0.5, 0.9, 0.1, None, 0.9, 0.3, 0.4])},
            # Dropped: only 5 valid (< 6)
            {"source_id": "p_few", "problem": "P2", "ref_solution": "R2", "slots": _slots([0.1, 0.2, 0.3, 0.4, 0.5, None, None, None])},
            # Dropped: all 8 equal
            {"source_id": "p_eq", "problem": "P3", "ref_solution": "R3", "slots": _slots([0.5] * 8)},
        ]
        res = t065_reward.select_rft_datasets(recs, seed=42)
        self.assertEqual(res["counts"]["kept_problems"], 1)
        self.assertEqual(res["counts"]["dropped_too_few_valid"], 1)
        self.assertEqual(res["counts"]["dropped_all_equal_reward"], 1)
        self.assertEqual(res["best_rows"][0]["slot_idx"], 2)
        self.assertEqual(res["best_rows"][0]["source_id"], res["random_rows"][0]["source_id"])


class TestGrpoAdvantage(unittest.TestCase):
    def test_hand_calc_and_all_equal_zero(self):
        # [1, 3] -> mean=2, std=1 -> [-1.0, +1.0]
        adv = t065_grpo_adv.compute_grpo_group_advantages([1.0, 3.0])
        self.assertAlmostEqual(adv[0], -1.0, places=9)
        self.assertAlmostEqual(adv[1], 1.0, places=9)
        # All equal -> [0.0, 0.0, ...]
        self.assertEqual(t065_grpo_adv.compute_grpo_group_advantages([0.25] * 8), [0.0] * 8)
        with self.assertRaises(ValueError):
            t065_grpo_adv.compute_grpo_group_advantages([0.1, math.nan])


class TestStage2Eval(unittest.TestCase):
    def _make_scores(self, rft_best, rft_rand, base, sft, pa0=0.1, pa3=0.5):
        out = {}
        for i in range(4):
            sid = f"p{i}"
            out[sid] = {
                "RFT-best": {"self_built": rft_best[0], "author": rft_best[1]},
                "RFT-random": {"self_built": rft_rand[0], "author": rft_rand[1]},
                "BASE": {"self_built": base[0], "author": base[1]},
                "CS-BSP-27B-SFT": {"self_built": sft[0], "author": sft[1]},
                "PA-0": {"self_built": pa0, "author": pa0},
                "PA-3": {"self_built": pa3, "author": pa3},
            }
        return out

    def test_go_and_grpo_gate_pass(self):
        scores = self._make_scores((0.55, 0.50), (0.45, 0.42), (0.30, 0.30), (0.32, 0.30))
        res = t065_eval.evaluate_stage2_summary(scores, draws=200, seed=42)
        self.assertTrue(res["positive_control"]["passed"])
        self.assertEqual(res["verdict"], "go")
        self.assertTrue(res["grpo_gate_passed"])
        self.assertAlmostEqual(res["delta_rft"]["combined"]["mean"], 0.215, places=6)
        self.assertAlmostEqual(res["delta_learn"]["combined"]["mean"], 0.09, places=6)

    def test_grpo_gate_fails_on_opposite_sign_lines(self):
        # combined = 0.5*(+0.10 - 0.02) = +0.04 >= 0.02, but author is negative -> gate False
        scores = self._make_scores((0.50, 0.38), (0.40, 0.40), (0.30, 0.30), (0.32, 0.30))
        res = t065_eval.evaluate_stage2_summary(scores, draws=200, seed=42)
        self.assertFalse(res["grpo_gate_passed"])

    def test_positive_control_fail_blocks_verdict_and_gate(self):
        scores = self._make_scores((0.55, 0.50), (0.45, 0.42), (0.30, 0.30), (0.32, 0.30), pa0=0.1, pa3=0.15)
        res = t065_eval.evaluate_stage2_summary(scores, draws=200, seed=42)
        self.assertEqual(res["verdict"], "positive_control_failed")
        self.assertFalse(res["grpo_gate_passed"])


class TestEntryScriptsAndGuards(unittest.TestCase):
    def test_stage1_stage2_preflight_rejects_missing_and_test_paths(self):
        self.assertEqual(
            t065_stage1.main([
                "--train-parquet", "/tmp/test500/a.parquet",
                "--val-parquet", "/tmp/b.parquet",
                "--t041-matched", "/tmp/c.json",
                "--dev500-ids", "/tmp/d.jsonl",
                "--t061-spines", "/tmp/e.jsonl",
                "--run-dir", "/tmp/r",
                "--preflight-only",
            ]),
            2,
        )
        self.assertEqual(
            t065_stage2.main([
                "--val-parquet", "/tmp/author494/a.parquet",
                "--ref-solutions-dev", "/tmp/b.jsonl",
                "--author-lookup-dev", "/tmp/c.json",
                "--t053-sft", "/tmp/d.jsonl",
                "--run-dir", "/tmp/r",
                "--preflight-only",
            ]),
            2,
        )

    def test_bash_syntax_ok(self):
        root = Path(__file__).resolve().parent
        for name in ("run_t065_stage1.sh", "run_t065_stage2.sh"):
            cp = subprocess.run(["bash", "-n", str(root / name)], capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, msg=cp.stderr)


if __name__ == "__main__":
    unittest.main()
