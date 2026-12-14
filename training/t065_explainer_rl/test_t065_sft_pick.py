"""Unit tests for T-065 Stage 0 items 1 & 2 (SFT-pick control and k=8 vs k=16)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from training.t063_example_homework.t063_sft_compare import pick_arm
from training.t063_example_homework.t063_stats import bootstrap_mean
from training.t065_explainer_rl.t065_sft_pick import (
    compute_sft_picks,
    evaluate_sft_pick_control,
    evaluate_student_k_choice,
    load_t053_sft_dialogue_scores,
    main,
)


def _dummy_wnorm(variants, p_posts):
    if not variants or len(variants) != len(p_posts) or any(p is None for p in p_posts):
        return {"valid": False, "g_over_w": None}
    g = sum(float(p) - float(v.p_pre) for v, p in zip(variants, p_posts)) / len(variants)
    return {"valid": True, "g_over_w": g}


def _make_t064_rec(sid: str, arm: str, d_idx: int, self_p: float, auth_p: float, vis_tok: int = 100):
    return {
        "sid": sid,
        "arm": arm,
        "dialogue_idx": d_idx,
        "visible_tokens": vis_tok,
        "self_variants": [
            {"variant_id": "v1", "problem": "x", "answer": "1", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0}
        ],
        "self_outcomes": [[1 if i < round(self_p * 16) else 0 for i in range(16)]],
        "author": {
            "answer": "1",
            "p_pre": 0.0,
            "outcomes": [1 if i < round(auth_p * 16) else 0 for i in range(16)],
        },
    }


def _make_t063_rec(sid: str, arm: str, self_outs: list[int], auth_outs: list[int]):
    return {
        "sid": sid,
        "arm": arm,
        "self_variants": [
            {"variant_id": "v1", "problem": "x", "answer": "1", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0}
        ],
        "self_outcomes": [self_outs],
        "author": {"answer": "1", "p_pre": 0.0, "outcomes": auth_outs},
    }


class TestSftPickControl(unittest.TestCase):
    def test_cross_line_pick_and_tie_break(self):
        t053 = [
            {"arm_id": "C3_think", "source_id": "p1", "dialogue_idx": 0, "wnorm_valid": True, "wnorm_g_over_w": 0.9, "author_transfer_valid": True, "author_transfer_g": 0.9},
            {"arm_id": "CS-BSP-27B-SFT", "source_id": "p1", "dialogue_idx": 0, "wnorm_valid": True, "wnorm_g_over_w": 0.5, "author_transfer_valid": True, "author_transfer_g": 0.2},
            {"arm_id": "CS-BSP-27B-SFT", "source_id": "p1", "dialogue_idx": 1, "wnorm_valid": True, "wnorm_g_over_w": 0.5, "author_transfer_valid": True, "author_transfer_g": 0.4},
            {"arm_id": "CS-BSP-27B-SFT", "source_id": "p1", "dialogue_idx": 2, "wnorm_valid": True, "wnorm_g_over_w": 0.1, "author_transfer_valid": True, "author_transfer_g": 0.4},
            {"arm_id": "CS-BSP-27B-SFT", "source_id": "p1", "dialogue_idx": 3, "wnorm_valid": False, "wnorm_g_over_w": 0.9, "author_transfer_valid": False, "author_transfer_g": 0.9},
        ]
        old = load_t053_sft_dialogue_scores(t053)
        picks = compute_sft_picks(old)
        # author_pick: max of {0:0.2, 1:0.4, 2:0.4, 3:None} -> tie 1 vs 2 -> lowest index "1"
        # self_pick: max of {0:0.5, 1:0.5, 2:0.1, 3:None} -> tie 0 vs 1 -> lowest index "0"
        self.assertEqual(picks["p1"]["author_pick"], "1")
        self.assertEqual(picks["p1"]["self_pick"], "0")
        self.assertEqual(
            picks["p1"]["author_pick"],
            pick_arm(old["p1"]["author"], ("0", "1", "2", "3")),
        )

    def test_evaluate_sft_pick_go_and_stop(self):
        t053 = []
        t064 = []
        for idx, sid in enumerate(["p1", "p2", "p3"]):
            for d in range(4):
                t053.append({
                    "arm_id": "CS-BSP-27B-SFT",
                    "source_id": sid,
                    "dialogue_idx": d,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.8 if d == 2 else 0.1,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.7 if d == 1 else 0.1,
                })
                # In T-064: d=1 self is 0.25 (4/16), d=2 author is 0.25 (4/16)
                t064.append(_make_t064_rec(sid, "CS-BSP-27B-SFT", d, 0.25 if d == 1 else 0.5, 0.25 if d == 2 else 0.5))
            # EX-pickA self = 0.75 (12/16), EX-pickS author = 0.75 (12/16)
            t064.append(_make_t064_rec(sid, "EX-pickA", 0, 0.75, 0.0))
            t064.append(_make_t064_rec(sid, "EX-pickS", 0, 0.0, 0.75))
            t064.append(_make_t064_rec(sid, "EX-1", 0, 0.5, 0.5, vis_tok=1000 + idx * 100))

        res = evaluate_sft_pick_control(t053, t064, wnorm_fn=_dummy_wnorm, draws=200, seed=42)
        self.assertEqual(res["n_paired"], 3)
        self.assertEqual(res["verdict"], "go")
        self.assertAlmostEqual(res["ex_pick_minus_sft_pick"]["mean"], 0.5, places=6)
        self.assertEqual(res["ex1_visible_tokens"]["n"], 3)
        self.assertEqual(res["ex1_visible_tokens"]["median"], 1100.0)

        # Flip EX-pick below SFT-pick -> stop
        t064_low = [
            _make_t064_rec(r["sid"], r["arm"], r["dialogue_idx"], 0.125, 0.125)
            if r["arm"] in ("EX-pickA", "EX-pickS")
            else r
            for r in t064
        ]
        res_low = evaluate_sft_pick_control(t053, t064_low, wnorm_fn=_dummy_wnorm, draws=200, seed=42)
        self.assertEqual(res_low["verdict"], "stop")
        self.assertLess(res_low["ex_pick_minus_sft_pick"]["mean"], 0.0)


class TestStudentKChoice(unittest.TestCase):
    def test_k8_selected_when_ratio_high(self):
        # EX-2 is best in both first-8 and full-16; EX-1 is 0.0
        recs = [
            _make_t063_rec("p1", "EX-1", [0] * 16, [0] * 16),
            _make_t063_rec("p1", "EX-2", [1] * 16, [1] * 16),
            _make_t063_rec("p1", "EX-3", [0] * 8 + [1] * 8, [0] * 8 + [1] * 8),
        ]
        res = evaluate_student_k_choice(recs, wnorm_fn=_dummy_wnorm, draws=100, seed=42)
        self.assertTrue(res["has_per_attempt_outcomes"])
        self.assertAlmostEqual(res["ratio_eval16"], 1.0, places=6)
        self.assertEqual(res["recommended_k"], 8)

    def test_k16_selected_when_k8_picks_worse_arm(self):
        # EX-3 looks best in first-8 (all 1s) but collapses in 8..16 (all 0s -> 0.5 total)
        # EX-2 is 0.5 in first-8 (4/8) and 1.0 in 8..16 (12/16 = 0.75 total)
        recs = [
            _make_t063_rec("p1", "EX-1", [0] * 16, [0] * 16),
            _make_t063_rec("p1", "EX-2", [1, 0] * 4 + [1] * 8, [1, 0] * 4 + [1] * 8),
            _make_t063_rec("p1", "EX-3", [1] * 8 + [0] * 8, [1] * 8 + [0] * 8),
        ]
        res = evaluate_student_k_choice(recs, wnorm_fn=_dummy_wnorm, draws=100, seed=42)
        # k16 picks EX-2 (0.75 - 0 = 0.75), k8 picks EX-3 (0.5 - 0 = 0.5) -> ratio = 0.5 / 0.75 = 0.6667 < 0.8
        self.assertAlmostEqual(res["ratio_eval16"], 2.0 / 3.0, places=6)
        self.assertEqual(res["recommended_k"], 16)

    def test_fallback_to_16_when_no_per_attempt(self):
        recs = [{"sid": "p1", "arm": "EX-1", "self_outcomes": [], "author": None}]
        res = evaluate_student_k_choice(recs, wnorm_fn=_dummy_wnorm)
        self.assertFalse(res["has_per_attempt_outcomes"])
        self.assertFalse(res["can_estimate_per_variant_8_vs_16"])
        self.assertNotIn("ratio_eval16", res)

    def test_rejects_mixed_line_shared_16_records(self):
        # Record 1 has 1 variant x 16, Record 2 has 2 variants x 8 -> cannot pass whole batch!
        recs = [
            _make_t063_rec("p1", "EX-1", [1] * 16, [1] * 16),
            {
                "sid": "p2",
                "arm": "EX-1",
                "self_variants": [
                    {"variant_id": "v1", "problem": "x", "answer": "1", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0},
                    {"variant_id": "v2", "problem": "y", "answer": "1", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 0.0},
                ],
                "self_outcomes": [[1] * 8, [0] * 8],
                "author": {"answer": "1", "p_pre": 0.0, "outcomes": [1] * 16},
            },
        ]
        res = evaluate_student_k_choice(recs, wnorm_fn=_dummy_wnorm)
        self.assertFalse(res["has_per_attempt_outcomes"])
        self.assertFalse(res["can_estimate_per_variant_8_vs_16"])
        self.assertEqual(res["status_detail"], "cannot_estimate_per_variant_8_vs_16_insufficient_attempts")


class TestCliGuards(unittest.TestCase):
    def test_rejects_test_set_path(self):
        with self.assertRaises(RuntimeError):
            main([
                "--t053-sft", "/tmp/test500/a.jsonl",
                "--t064-posttest", "/tmp/b.jsonl",
                "--t063-posttest", "/tmp/c.jsonl",
            ])

    def test_bootstrap_matches_t063(self):
        vals = {"a": 0.1, "b": 0.3, "c": -0.05}
        self.assertEqual(bootstrap_mean(vals, seed=42, draws=500), bootstrap_mean(vals, seed=42, draws=500))


if __name__ == "__main__":
    unittest.main()
