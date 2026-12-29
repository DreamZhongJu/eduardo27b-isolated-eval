"""Unit tests for Item 131 Step 1 (scorecard zero-point & multi-length calibration)."""
from __future__ import annotations

import asyncio
import json
import math
import tempfile
import unittest
from pathlib import Path

from training.item131_scorecard_zero.config import (
    ARM_C3_THINK,
    ARM_EDUARDO,
    ARM_EXAMPLE_ONLY,
    ARM_NO_NOTES,
    ARM_SFT,
    EXPECTED_TOTAL_ATTEMPTS_ALL,
    EXPECTED_TOTAL_ATTEMPTS_NO_EX,
    assert_no_forbidden_path,
    decide_example_only_budget,
)
from training.item131_scorecard_zero.pregpu_gate import run_negative_controls, run_pregpu_gate
from training.item131_scorecard_zero.prompts import (
    AUTHOR_SOLVE_PROMPT,
    build_arm_messages,
    build_example_only_messages,
    build_no_notes_messages,
)
from training.item131_scorecard_zero.stats import (
    compute_item131_summary,
    wnorm_normalized_gain,
    wnorm_weight,
)
from training.item131_scorecard_zero.step1_runner import _make_synthetic_fixture, main as runner_main
from training.item131_scorecard_zero.truncation import (
    WhitespaceSyntheticTokenizer,
    call_student_batched_n_with_meta,
    grade_response_all_rulers,
    truncate_response_to_rulers,
)


class _CountGrader:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def grade(self, problem: str, gt: str, response: str) -> dict[str, object]:
        self.calls.append(response)
        return {"correct": "\\boxed{1}" in response, "llm_called": True, "technical_failure": False}


class TestItem131Unit(unittest.TestCase):
    def test_attempt_totals_match_memo_71k(self) -> None:
        self.assertEqual(EXPECTED_TOTAL_ATTEMPTS_ALL, 71_168)
        self.assertEqual(EXPECTED_TOTAL_ATTEMPTS_NO_EX, 62_272)

    def test_redline_path_guards(self) -> None:
        for bad in (
            "/data/runs/t056_test500_cs_bsp_27b_v1/x.jsonl",
            "/data/author494/a.json",
            "/data/dev500/val.parquet",
            "/data/train.parquet",
            "/dev/shm/t081_work/ckpt",
            "/data/runs/t074_grpo27b_v1/x",
            "/data/runs/t090_closed_book_v1/x",
            "/data/runs/t080_student_family/x",
            "/data/runs/t074_other/x",
            "/data/runs/t081_other/x",
            "/data/runs/author-494/x",
            "/data/runs/selfbuilt_499/x",
            "/data/runs/selfbuilt-499/x",
        ):
            with self.assertRaises(PermissionError):
                assert_no_forbidden_path(bad)
        # Allowed Dev-100 paths
        assert_no_forbidden_path("/data/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl")
        assert_no_forbidden_path("/data/runs/t053_cs_bsp_27b_v1/stage1_eval/transcripts/dev100_27b_eval.jsonl")
        assert_no_forbidden_path("/data/runs/item131_scorecard_zero_v1/step1")

    def test_wnorm_gain_asymmetry_positive_zero_point(self) -> None:
        # Exact match to author eq. (4): positive gains divided by (1 - p_pre), negative gains NOT divided
        self.assertAlmostEqual(wnorm_normalized_gain(0.6, 0.5), 0.2, places=10)
        self.assertAlmostEqual(wnorm_normalized_gain(0.4, 0.5), -0.1, places=10)
        self.assertAlmostEqual(wnorm_normalized_gain(0.5, 1.0), -0.5, places=10)
        self.assertAlmostEqual(wnorm_normalized_gain(1.0, 1.0), 0.0, places=10)
        # Symmetric +/- 1/16 fluctuation around p=0.5 has strictly positive mean G_hat!
        avg = 0.5 * (wnorm_normalized_gain(9 / 16, 8 / 16) + wnorm_normalized_gain(7 / 16, 8 / 16))
        self.assertGreater(avg, 0.0)
        # Check Rasch weight monotonicity
        self.assertGreater(wnorm_weight(2), wnorm_weight(8))
        self.assertAlmostEqual(wnorm_weight(16), 1.0, places=10)

    def test_prompt_builders_and_zero_leaks(self) -> None:
        nn = build_no_notes_messages("HW Q?")
        self.assertEqual(len(nn), 1)
        self.assertEqual(nn[0]["role"], "user")
        self.assertEqual(nn[0]["content"], AUTHOR_SOLVE_PROMPT.format(problem="HW Q?"))

        ex = build_example_only_messages("EX Q?", "HW Q?")
        self.assertEqual([m["role"] for m in ex], ["system", "user"])
        self.assertIn("EX Q?", ex[0]["content"])
        self.assertIn("HW Q?", ex[1]["content"])

        dlg = [
            {"role": "system", "content": "secret sys"},
            {"role": "user", "content": "student turn 1"},
            {"role": "assistant", "content": "<think>secret</think><cs_bsp_memory>m</cs_bsp_memory>teacher reply"},
            {"role": "user", "content": "student turn 2"},
        ]
        built = build_arm_messages(
            arm=ARM_SFT,
            original_problem="EX Q?",
            transfer_problem="HW Q?",
            dialogue_messages=dlg,
            require_author_module=False,
        )
        joined = " ".join(m["content"] for m in built)
        self.assertNotIn("secret sys", joined)
        self.assertNotIn("teacher reply", joined)
        self.assertNotIn("<think>", joined)
        self.assertNotIn("<cs_bsp_memory>", joined)
        self.assertIn("(hidden)", joined)
        self.assertIn("student turn 1", joined)
        self.assertIn("student turn 2", joined)

    def test_truncation_deduplication_saves_grader_calls(self) -> None:
        tok = WhitespaceSyntheticTokenizer()
        short = " ".join(["a"] * 100) + " \\boxed{1}"
        mid = " ".join(["a"] * 850) + " \\boxed{1}"
        long = " ".join(["a"] * 1100) + " \\boxed{1}"

        self.assertFalse(truncate_response_to_rulers(short, tokenizer=tok)["gt_800"])
        self.assertTrue(truncate_response_to_rulers(mid, tokenizer=tok)["gt_800"])
        self.assertFalse(truncate_response_to_rulers(mid, tokenizer=tok)["gt_1024"])
        self.assertTrue(truncate_response_to_rulers(long, tokenizer=tok)["gt_1024"])

        g1 = _CountGrader()
        r1 = asyncio.run(grade_response_all_rulers(grader=g1, problem_text="p", ground_truth="1", response_text=short, tokenizer=tok))
        self.assertEqual(r1["unique_grades"], 1)
        self.assertEqual(len(g1.calls), 1)
        self.assertEqual(r1["correct_by_ruler"], {"800": 1, "1024": 1, "2048": 1})

        g2 = _CountGrader()
        r2 = asyncio.run(grade_response_all_rulers(grader=g2, problem_text="p", ground_truth="1", response_text=mid, tokenizer=tok))
        self.assertEqual(r2["unique_grades"], 2)
        self.assertEqual(r2["correct_by_ruler"], {"800": 0, "1024": 1, "2048": 1})

        g3 = _CountGrader()
        r3 = asyncio.run(grade_response_all_rulers(grader=g3, problem_text="p", ground_truth="1", response_text=long, tokenizer=tok))
        self.assertEqual(r3["unique_grades"], 3)
        self.assertEqual(r3["correct_by_ruler"], {"800": 0, "1024": 0, "2048": 1})

    def test_budget_decision_3h_cut_and_stop(self) -> None:
        # Fast smoke -> run all 5 arms
        b1 = decide_example_only_budget(smoke_attempts=1000, smoke_seconds=50.0, max_hours=3.0)
        self.assertEqual(b1["action"], "RUN_ALL_5_ARMS")
        self.assertTrue(b1["include_example_only"])
        # Borderline slow smoke -> cut example_only (71,168 takes >3h buffered, 62,272 <=3h buffered)
        b2 = decide_example_only_budget(smoke_attempts=1000, smoke_seconds=130.0, max_hours=3.0)
        self.assertEqual(b2["action"], "CUT_EXAMPLE_ONLY_OVER_3H")
        self.assertFalse(b2["include_example_only"])
        # Very slow smoke -> stop even without example_only
        b3 = decide_example_only_budget(smoke_attempts=1000, smoke_seconds=200.0, max_hours=3.0)
        self.assertEqual(b3["action"], "STOP_OVER_3H_EVEN_WITHOUT_EXAMPLE_ONLY")

    def test_per_attempt_failure_accounting(self) -> None:
        class _FlakyClient:
            class _Obj:
                def __init__(self, **kw):
                    self.__dict__.update(kw)

            def __init__(self):
                self.n_calls = 0
                self.chat = self._Obj(completions=self)

            async def create(self, **kwargs):
                self.n_calls += 1
                if self.n_calls <= 4:  # first chunk fails all retries (4 tries = 8 failed attempts)
                    raise RuntimeError("boom")
                c = int(kwargs["n"])
                return self._Obj(
                    choices=[self._Obj(message=self._Obj(content="\\boxed{1}"), finish_reason="stop") for _ in range(c)],
                    usage=self._Obj(completion_tokens=None),
                )

        async def _no_sleep(_):
            return None

        res = asyncio.run(
            call_student_batched_n_with_meta(
                _FlakyClient(),
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                total_k=16,
                chunk_n=8,
                sleep_fn=_no_sleep,
            )
        )
        self.assertEqual(res["total_attempts"], 16)
        self.assertEqual(res["failed_attempts"], 8)
        self.assertEqual(len(res["choices"]), 8)

    def test_negative_controls_and_pregpu_gate_block_bad_turn(self) -> None:
        neg = run_negative_controls()
        self.assertTrue(neg["nonfinal_double_close_caught"])
        self.assertTrue(neg["unclosed_tag_caught"])
        self.assertTrue(neg["direct_private_tag_caught"])
        self.assertTrue(neg["clean_turn_accepted"])

        probs, dlgs = _make_synthetic_fixture(n_problems=4, seed=7)
        # Inject nonfinal double </think> fault
        dlgs[ARM_SFT][("syn_000", 0)]["messages"][2]["content"] = "a</think>b</think>c"
        with tempfile.TemporaryDirectory() as td:
            res = run_pregpu_gate(
                problems=probs,
                dialogues_by_arm=dlgs,
                pretest_attach_info={"ok": True, "missing_count": 0},
                run_dir=Path(td),
                tokenizer=WhitespaceSyntheticTokenizer(),
                require_author_module=False,
                expect_full_dev100=False,
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "ITEM131_PREGPU_GATE_FAILED")
            self.assertGreater(res["fault_counts"]["multi_close_nonfinal"], 0)

    def test_zero_point_and_high_pretest_cross_half_stats(self) -> None:
        # Construct 6 synthetic problems where no_notes alternates 8/16 and 8/16 around 0.5
        # and SFT always beats Eduardo by +0.25 at 2048.
        probs, _ = _make_synthetic_fixture(n_problems=6, seed=1)
        recs = []
        for i, p in enumerate(probs):
            sid = p["source_id"]
            # no_notes: Half A (0:16) has 12/16 (0.75) on even problems, Half B has 10/16 (0.625)
            # Odd problems: Half A 6/16, Half B 10/16
            a_ok = 12 if (i % 2 == 0) else 6
            b_ok = 10
            seq_nn = ([1] * a_ok + [0] * (16 - a_ok)) + ([1] * b_ok + [0] * (16 - b_ok))
            sb_vr_nn = [
                {
                    "variant_id": v["variant_id"],
                    "correct_by_ruler": {r: list(seq_nn) for r in ("800", "1024", "2048")},
                    "no_boxed_by_ruler": {"800": 0, "1024": 0, "2048": 0},
                    "tok_lens": [50] * 32,
                }
                for v in p["selfbuilt_variants"]
            ]
            au_vr_nn = {
                "variant_id": "author_transfer",
                "correct_by_ruler": {r: list(seq_nn) for r in ("800", "1024", "2048")},
                "no_boxed_by_ruler": {"800": 0, "1024": 0, "2048": 0},
                "tok_lens": [50] * 32,
            }
            recs.append(
                {
                    "arm": ARM_NO_NOTES,
                    "source_id": sid,
                    "slot_id": "item_all",
                    "tech_failed": False,
                    "failures": 0,
                    "selfbuilt_variants_results": sb_vr_nn,
                    "author_variant_result": au_vr_nn,
                }
            )
            for arm, n_corr in ((ARM_SFT, 14), (ARM_EDUARDO, 10), (ARM_C3_THINK, 11), (ARM_EXAMPLE_ONLY, 9)):
                seq = [1] * n_corr + [0] * (16 - n_corr)
                sb_vr = [
                    {
                        "variant_id": v["variant_id"],
                        "correct_by_ruler": {r: list(seq) for r in ("800", "1024", "2048")},
                        "no_boxed_by_ruler": {"800": 0, "1024": 0, "2048": 0},
                        "tok_lens": [900 if arm == ARM_EDUARDO else 200] * 16,
                        "n_gt_800": 16 if arm == ARM_EDUARDO else 0,
                        "n_gt_1024": 0,
                        "n_hit_2048": 0,
                    }
                    for v in p["selfbuilt_variants"]
                ]
                au_vr = {
                    "variant_id": "author_transfer",
                    "correct_by_ruler": {r: list(seq) for r in ("800", "1024", "2048")},
                    "no_boxed_by_ruler": {"800": 0, "1024": 0, "2048": 0},
                    "tok_lens": [900 if arm == ARM_EDUARDO else 200] * 16,
                    "n_gt_800": 16 if arm == ARM_EDUARDO else 0,
                    "n_gt_1024": 0,
                    "n_hit_2048": 0,
                }
                recs.append(
                    {
                        "arm": arm,
                        "source_id": sid,
                        "slot_id": "d0",
                        "tech_failed": False,
                        "failures": 0,
                        "selfbuilt_variants_results": sb_vr,
                        "author_variant_result": au_vr,
                    }
                )
        summary = compute_item131_summary(records=recs, problems=probs, n_boot=500, seed=42)
        self.assertEqual(summary["gate_verdict"], "LEAD_NOT_FROM_TRUNCATION_BOTH_LINES")
        self.assertAlmostEqual(
            summary["contrasts_ordinary_acc"]["2048"]["selfbuilt"]["SFT_minus_Eduardo"]["diff"],
            0.25,
            places=8,
        )
        self.assertTrue(summary["contrasts_ordinary_acc"]["2048"]["selfbuilt"]["SFT_minus_C3_think"]["cross_batch"])
        self.assertGreater(summary["zero_point"]["2048"]["selfbuilt"]["symmetric_g_hat"]["mean"], 0.0)
        self.assertAlmostEqual(summary["length_stats"][ARM_EDUARDO]["frac_gt_800"], 1.0, places=8)
        hp = summary["high_pretest_cross_half"]["2048"]["high_pretest_ge_75"]
        self.assertGreater(hp["n_items"], 0)
        self.assertAlmostEqual(hp["no_notes_halfA_mean"], 0.75, places=8)
        self.assertAlmostEqual(hp["no_notes_halfB_mean"], 0.625, places=8)

    def test_runner_synthetic_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc = runner_main(
                [
                    "--mode",
                    "synthetic",
                    "--run-dir",
                    str(Path(td) / "syn"),
                    "--synthetic-problems",
                    "6",
                    "--n-boot",
                    "200",
                ]
            )
            self.assertEqual(rc, 0)
            out_json = Path(td) / "syn" / "item131_step1_summary.json"
            self.assertTrue(out_json.is_file())
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(doc["ruler_interpretation"], "post_hoc_length_cap_sensitivity")
            self.assertIn("zero_point", doc)
            self.assertIn("contrasts_ordinary_acc", doc)
            self.assertIn("length_stats", doc)
            self.assertIn("finish_reason_counts", doc["length_stats"][ARM_SFT])
            self.assertGreater(sum(doc["length_stats"][ARM_SFT]["finish_reason_counts"].values()), 0)
            self.assertIn("high_pretest_cross_half", doc)
            self.assertTrue((Path(td) / "syn" / "locked_registry.json").is_file())

    def test_smoke_resume_missing_summary_and_partial_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "syn"
            rc1 = runner_main(["--mode", "synthetic", "--run-dir", str(rdir), "--synthetic-problems", "6", "--n-boot", "100"])
            self.assertEqual(rc1, 0)
            s_path = rdir / "smoke" / "smoke_summary.json"
            s1 = json.loads(s_path.read_text(encoding="utf-8"))
            self.assertEqual(len(s1["arm_metrics"]), 5)
            orig_tot = int(round(sum(v["attempts"] for v in s1["arm_metrics"].values())))

            # Partial resume: delete one smoke arm file -> merged per-arm attempts must stay == orig_tot
            (rdir / "smoke" / "example_only.jsonl").unlink()
            rc2 = runner_main(["--mode", "synthetic", "--run-dir", str(rdir), "--synthetic-problems", "6", "--n-boot", "100", "--retry-failed-only"])
            self.assertEqual(rc2, 0)
            s2 = json.loads(s_path.read_text(encoding="utf-8"))
            self.assertEqual(len(s2["arm_metrics"]), 5)
            merged_tot = int(round(sum(v["attempts"] for v in s2["arm_metrics"].values())))
            self.assertEqual(merged_tot, orig_tot)

            # Missing smoke_summary.json with cached smoke files -> MUST hard stop rc=4 (no max(1,0) fabrication)
            s_path.unlink()
            rc3 = runner_main(["--mode", "synthetic", "--run-dir", str(rdir), "--synthetic-problems", "6", "--n-boot", "100", "--retry-failed-only"])
            self.assertEqual(rc3, 4)
            self.assertFalse(s_path.exists())


if __name__ == "__main__":
    unittest.main()
