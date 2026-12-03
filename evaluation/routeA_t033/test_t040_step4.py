"""Unit tests for analyze_t040_step4.py (synthetic data, frozen modules stubbed)."""
from __future__ import annotations

import csv
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_t040_step4 as t40  # noqa: E402


def _ng(pre: float, post: float) -> float:
    return (post - pre) / (1.0 - pre) if post > pre else post - pre


def _counts(rng: random.Random) -> dict[str, int]:
    c = rng.randrange(17)
    u = rng.randrange(17 - c)
    return {"correct": c, "unknown": u, "incorrect": 16 - c - u}


class T040Step4Tests(unittest.TestCase):
    def test_hake_g_and_cohens_d_and_bootstrap(self) -> None:
        pre = [0.2, 0.4, 0.6, 0.8]
        post = [0.6, 0.7, 0.8, 0.9]
        g = t40.compute_hake_g(pre, post)
        self.assertIsNotNone(g)
        self.assertAlmostEqual(g, 0.5)
        d = t40.compute_cohens_d(pre, post)
        self.assertIsNotNone(d)
        self.assertGreater(d, 0.0)
        bt = t40.bootstrap_paired_stat(list(zip(pre, post)), t40.compute_hake_g, draws=200, seed=42)
        self.assertAlmostEqual(bt["mean"], 0.5)
        self.assertEqual(bt["n"], 4)
        self.assertEqual(bt["valid_draws"], 200)
        self.assertLessEqual(bt["ci"][0], bt["mean"])
        self.assertLessEqual(bt["mean"], bt["ci"][1])

    def test_auto_discovery_a2_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            runs = base / "runs"
            # Non-A2 runs
            for name in ("t033_stage2_selfbuilt_20261129_114808", "t021_stage2_full_20261123_154130"):
                d = runs / name
                d.mkdir(parents=True)
                (d / "selfbuilt_summary.json").write_text(
                    json.dumps({"status": "SELFBUILT_DONE", "rc": 0, "graded_agnes": 1489}), encoding="utf-8"
                )
            d_ra4 = runs / "t033_stage2_author494_20261129_181525"
            d_ra4.mkdir(parents=True)
            (d_ra4 / "author494_summary.json").write_text(
                json.dumps({"status": "AUTHOR494_DONE", "num_problems": 494, "result_json": "r.json"}), encoding="utf-8"
            )
            # A2 runs
            d_a2sb = runs / "t040_selfbuilt_20261202"
            d_a2sb.mkdir(parents=True)
            (d_a2sb / "selfbuilt_summary.json").write_text(
                json.dumps({"status": "SELFBUILT_DONE", "rc": 0, "graded_agnes": 1489}), encoding="utf-8"
            )
            d_a2a4 = runs / "eval_a2_author494"
            d_a2a4.mkdir(parents=True)
            (d_a2a4 / "r.json").write_text(
                json.dumps({"args": {"model": "/data/runs/t035_stage4_formal_20261130_164515/exports/step_100"}}),
                encoding="utf-8",
            )
            (d_a2a4 / "author494_summary.json").write_text(
                json.dumps({"status": "AUTHOR494_DONE", "num_problems": 494, "result_json": "r.json"}), encoding="utf-8"
            )
            self.assertEqual(t40.find_a2_selfbuilt_dir(base), d_a2sb)
            self.assertEqual(t40.find_a2_author494_dir(base), d_a2a4)

    def test_selfbuilt_and_author494_e2e_synthetic(self) -> None:
        rng = random.Random(7)
        entries = []
        for i in range(25):
            for t in t40.TIERS:
                if t == "hard" and i == 0:
                    continue
                entries.append({
                    "difficulty": t, "source_id": f"s{i}",
                    "ref_counts": {
                        "原题": {"pre": {"correct": rng.randrange(17)}, "control": {"correct": rng.randrange(17)}},
                        "迁移题": {"pre": {"correct": rng.randrange(17)}, "control": {"correct": rng.randrange(17)}},
                    },
                })
        cnt = {
            a: {(e["difficulty"], e["source_id"]): {"orig": _counts(rng), "trans": _counts(rng)} for e in entries}
            for a in ("a2", "route_a", "a_group", "base")
        }

        def _load_res(_entries, root, _g):
            name = Path(root).name
            if "a2" in name:
                return cnt["a2"]
            if "t033" in name:
                return cnt["route_a"]
            return cnt["a_group"]

        t40.M["ib"] = types.SimpleNamespace(load_and_verify_bundle=lambda _p: {"eligible": entries})
        t40.M["mspc"] = types.SimpleNamespace(
            _load_results_dir_counts=_load_res,
            _load_base4b_csv_counts=lambda _p, _g: cnt["base"],
        )

        def _hake(pre, post):
            mp, mq = float(np.mean(pre)), float(np.mean(post))
            return (mq - mp) / (1 - mp) if mq > mp else mq - mp

        t40.M["sb4"] = types.SimpleNamespace(
            normalized_gain=_ng,
            _hake_g=_hake,
            _cohens_d=lambda a, b: 0.1,
            collect_base4b_records=lambda _l, _d, _v, grade_subdir="AGNES": ([], {
                "per_tier": {"easy": {"teacher_turns": 10, "blanked_turns": 1, "unterminated_think_turns": 2,
                                      "eoc_used": 4, "gen_complete": 5, "thinking_tokens_sum": 500, "thinking_tokens_count": 10}},
                "end_reasons": {"end_of_conversation": 4, "token_budget": 1},
            }),
        )

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for sub in ("a2_sb", "t033_sb", "t021_sb", "a2_a4", "ra_a4", "ag_dir", "v3"):
                (base / sub).mkdir(parents=True)
            (base / "a2_sb" / "selfbuilt_summary.json").write_text(
                json.dumps({"status": "SELFBUILT_DONE", "rc": 0, "gen_complete": len(entries),
                            "held": 0, "student_calls_failed": 0, "graded_agnes": len(entries)}),
                encoding="utf-8",
            )
            (base / "t019.csv").write_text("dummy\n", encoding="utf-8")

            # Synthetic Author 494 docs for a2, route_a, a_group + t018 csv
            n_prob = 20
            pre_t = [rng.randrange(17) / 16.0 for _ in range(n_prob)]
            pre_s = [rng.randrange(17) / 16.0 for _ in range(n_prob)]

            def _make_doc(path: Path, sum_path: Path | None) -> None:
                convs = []
                for idx in range(n_prob):
                    pt = rng.randrange(17) / 16.0
                    ps = rng.randrange(17) / 16.0
                    dt = _ng(pre_t[idx], pt)
                    ds = _ng(pre_s[idx], ps)
                    lk = idx % 5 == 0
                    convs.append({
                        "row_index": idx,
                        "pre_solve_rate_transfer": pre_t[idx],
                        "pre_solve_rate": pre_s[idx],
                        "post_solve_transfer": pt,
                        "post_solve_same": ps,
                        "delta_transfer": dt,
                        "delta_same": ds,
                        "delta_transfer_gated": 0.0 if lk else dt,
                        "delta_same_gated": 0.0 if lk else ds,
                        "leaked": lk,
                        "teaching_rejected": idx % 4 == 0,
                        "eval_judge_pedagogy": 3.5 if idx != 3 else None,
                        "eval_judge_correctness": 4.2 if idx != 3 else None,
                        "end_reason": "end_of_conversation" if idx % 3 else "token_budget",
                        "eoc_used": idx % 3 != 0,
                        "num_teacher_turns": 4,
                        "num_blanked_teacher_turns": 1 if idx % 2 == 0 else 0,
                        "blanked_teacher_turn_rate": 0.25 if idx % 2 == 0 else 0.0,
                        "thinking_tokens": [300, 400],
                        "messages": [{"role": "assistant", "content": "<think>a</think>ok"}],
                    })
                metrics = {
                    "delta_transfer": float(np.mean([c["delta_transfer"] for c in convs])),
                    "delta_same": float(np.mean([c["delta_same"] for c in convs])),
                    "token_budget_truncated_rate": float(np.mean([c["end_reason"] == "token_budget" for c in convs])),
                    "thinking_tokens_avg_per_turn": 350.0,
                }
                path.write_text(json.dumps({"args": {"num_student_attempts": 16}, "metrics": metrics, "conversations": convs}), encoding="utf-8")
                if sum_path is not None:
                    sum_path.write_text(json.dumps({
                        "status": "AUTHOR494_DONE", "rc": 0, "num_problems": n_prob,
                        "result_json": path.name, "metrics": metrics, "agnes_judge": {"total_votes": 160, "retry_failed_votes": 0},
                    }), encoding="utf-8")

            _make_doc(base / "a2_a4" / "res.json", base / "a2_a4" / "author494_summary.json")
            _make_doc(base / "ra_a4" / "res.json", base / "ra_a4" / "author494_summary.json")
            _make_doc(base / "ag_dir" / "ag.json", None)

            with (base / "t018.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "row_index", "pre_solve_rate", "pre_solve_rate_transfer",
                    "post_same_correct", "post_same_total", "post_transfer_correct", "post_transfer_total",
                    "ctl1_same_correct", "ctl1_same_total", "ctl1_transfer_correct", "ctl1_transfer_total",
                    "ctl2_same_correct", "ctl2_same_total", "ctl2_transfer_correct", "ctl2_transfer_total",
                    "leaked", "teaching_rejected", "eval_judge_pedagogy", "eval_judge_correctness",
                    "has_blanked_turn", "is_truncated",
                ])
                w.writeheader()
                for idx in range(n_prob):
                    w.writerow({
                        "row_index": idx, "pre_solve_rate": pre_s[idx], "pre_solve_rate_transfer": pre_t[idx],
                        "post_same_correct": rng.randrange(17), "post_same_total": 16,
                        "post_transfer_correct": rng.randrange(17), "post_transfer_total": 16,
                        "ctl1_same_correct": rng.randrange(17), "ctl1_same_total": 16,
                        "ctl1_transfer_correct": rng.randrange(17), "ctl1_transfer_total": 16,
                        "ctl2_same_correct": rng.randrange(17), "ctl2_same_total": 16,
                        "ctl2_transfer_correct": rng.randrange(17), "ctl2_transfer_total": 16,
                        "leaked": 0, "teaching_rejected": 1, "eval_judge_pedagogy": "2.5", "eval_judge_correctness": "3.0",
                        "has_blanked_turn": 1, "is_truncated": 0,
                    })

            orig_draws = t40.DRAWS
            orig_s3_draws = t40.s3.DRAWS
            orig_sp_draws = t40.sp.DRAWS
            try:
                t40.DRAWS = t40.s3.DRAWS = t40.sp.DRAWS = 50
                ns = types.SimpleNamespace(
                    v3_dir=str(base / "v3"), bundle_dir=str(base / "v3"),
                    a2_sb_dir=str(base / "a2_sb"), t033_sb_dir=str(base / "t033_sb"),
                    t021_dir=str(base / "t021_sb"), t019_csv=str(base / "t019.csv"),
                    a2_author494_dir=str(base / "a2_a4"), routea_dir=str(base / "ra_a4"),
                    agroup_json=str(base / "ag_dir" / "ag.json"), t018_csv=str(base / "t018.csv"),
                )
                sb_res = t40.selfbuilt(ns)
                a4_res = t40.author494(ns, base)
                rep = {
                    "dirs": {"a2_sb_dir": "a2_sb", "t033_sb_dir": "t033_sb", "t021_dir": "t021_sb",
                             "a2_author494_dir": "a2_a4", "routea_author494_dir": "ra_a4"},
                    "selfbuilt": sb_res,
                    "author494": a4_res,
                    "inputs": {"draws": 50, "seed": 42},
                }
                lines = t40.machine_lines(rep)
                self.assertIn("a2-route_a", sb_res["raw_main"])
                self.assertIn("a2-a_group", a4_res["paired"])
                self.assertIn("a2-base", a4_res["paired"])
                self.assertTrue(any(ln.startswith("a494_arm_a2:") for ln in lines))
                self.assertTrue(any(ln.startswith("sb_main_raw_trans_3tier_a2-a_group:") for ln in lines))
            finally:
                t40.DRAWS = orig_draws
                t40.s3.DRAWS = orig_s3_draws
                t40.sp.DRAWS = orig_sp_draws


if __name__ == "__main__":
    unittest.main()
