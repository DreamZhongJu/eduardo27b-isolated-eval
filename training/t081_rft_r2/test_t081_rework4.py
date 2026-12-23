"""T-081 Stage 0 Rework 4 (Inbox #8): Unit tests for all 7 items."""
from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from training.cs_bsp_t052.eval_dev100_4b import attach_t051_pretest_strict, score_dialogue_t051_parity
from training.t081_rft_r2 import (
    audit_dev500_paper_transfer,
    eval_r2_dev500,
    prepare_problem_lists,
    train_r2_27b,
    weight_preflight,
)
from training.t081_rft_r2.test_t081_e2e_parity import _ByteTokenizer


class TestRework4All7Items(unittest.TestCase):
    def test_item1_and_item2_train_imports_resolve_and_plan_no_dups_and_smoke_isolation(self) -> None:
        """Items 1 & 2:
        1. Parse AST of train_r2_27b.py (including local imports inside run_r2_sft/run_r2_merge)
           and verify every local repo symbol (training.*) actually resolves on cu04.
        2. Verify plan_paired_three_epoch_steps uses real build_epoch_step_plan_with_length_key,
           matches per-epoch step counts across R2-sel & R2-rand, and uses every example at most once/epoch.
        3. Verify --smoke enforces isolated directory and run_r2_merge refuses smoke adapters.
        """
        src = inspect.getsource(train_r2_27b)
        tree = ast.parse(src)
        checked_symbols = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("training."):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    self.assertTrue(
                        hasattr(mod, alias.name),
                        f"Broken import in train_r2_27b.py: {node.module}.{alias.name}",
                    )
                    checked_symbols += 1
        self.assertGreaterEqual(checked_symbols, 14)

        # Verify 3,000 synthetic examples match T-077's exact non-duplicating step count
        sel_rows = [{"n_total_tokens": 1000 + (i % 50) * 80} for i in range(3000)]
        rand_rows = [{"n_total_tokens": 1100 + (i % 45) * 90} for i in range(3200)]
        plan = train_r2_27b.plan_paired_three_epoch_steps(
            sel_rows,
            rand_rows,
            length_key="n_total_tokens",
            epochs=3,
            world_size=8,
            global_batch_size=32,
            max_tokens_per_micro=9216,
            max_micro_bs=4,
            seed=42,
        )
        self.assertEqual(len(plan["per_epoch_step_caps"]), 3)
        self.assertEqual(
            [len(p) for p in plan["r2_sel_plans_truncated"]],
            [len(p) for p in plan["r2_rand_plans_truncated"]],
        )
        for ep in range(3):
            self.assertEqual(plan["r2_sel_epoch_usage"][ep]["n_dups"], 0)
            self.assertEqual(plan["r2_rand_epoch_usage"][ep]["n_dups"], 0)
            self.assertLessEqual(plan["r2_sel_epoch_usage"][ep]["unique_examples_used"], 3000)
            self.assertLessEqual(plan["r2_rand_epoch_usage"][ep]["unique_examples_used"], 3200)

        # Smoke isolation: refuses formal adapter path; merge refuses smoke adapter
        with self.assertRaises(ValueError):
            train_r2_27b.assert_smoke_output_isolated(
                Path("/tmp/stage2_train/r2_sel_best_adapter"),
                Path("/tmp/stage2_train/r2_sel_history.json"),
            )
        train_r2_27b.assert_smoke_output_isolated(
            Path("/tmp/stage2_smoke/r2_sel_smoke_adapter"),
            Path("/tmp/stage2_smoke/r2_sel_smoke_history.json"),
        )
        with self.assertRaises(ValueError):
            train_r2_27b.assert_not_smoke_adapter(Path("/tmp/stage2_smoke/r2_sel_smoke_adapter"))
        with tempfile.TemporaryDirectory() as td:
            marked = Path(td) / "formal_looking_adapter"
            marked.mkdir()
            (marked / "SMOKE_ONLY_DO_NOT_USE").write_text("smoke_only=true\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                train_r2_27b.assert_not_smoke_adapter(marked)

    def test_item3_both_problem_lists_feed_into_real_score_dialogue_t051_parity(self) -> None:
        """Item 3: Both Dev-100 (via attach_t051_pretest_strict) and Dev-500 (via T-023 enrichment
        + paper_transfer author track) MUST feed cleanly into REAL score_dialogue_t051_parity.
        Missing T-023 variant MUST raise KeyError.
        """
        # 1. Dev-100 via real attach_t051_pretest_strict
        raw_d100 = [
            {
                "source_id": "d100_1",
                "problem": "Solve 2x = 8.",
                "answer": "4",
                "selfbuilt_variants": [
                    {"variant_id": "v0", "problem": "Solve 3x = 12.", "answer": "4", "old_p_pre": 0.25, "old_n_correct": 4}
                ],
                "author_variant": {
                    "variant_id": "author_transfer",
                    "problem": "Solve 5x = 20.",
                    "answer": "4",
                    "old_p_pre": 0.5,
                    "old_n_correct": 8,
                },
            }
        ]
        pretest_map = {
            ("d100_1", "v0"): {"source_id": "d100_1", "variant_id": "v0", "n_correct": 4, "n_scored": 16},
            ("d100_1", "author_transfer"): {"source_id": "d100_1", "variant_id": "author_transfer", "n_correct": 8, "n_scored": 16},
        }
        d100_enriched, _ = attach_t051_pretest_strict(raw_d100, pretest_map)
        sb_res_100 = [
            {"variant_id": "v0", "post_rate": 0.75, "n_correct": 12, "n_scored": 16, "p_pre": d100_enriched[0]["selfbuilt_variants"][0]["p_pre"]}
        ]
        au_res_100 = {
            "variant_id": "author_transfer",
            "post_rate": 0.75,
            "n_correct": 12,
            "n_scored": 16,
            "p_pre": d100_enriched[0]["author_variant"]["p_pre"],
        }
        sc100 = score_dialogue_t051_parity(d100_enriched[0], {"variants": sb_res_100}, {"variants": [au_res_100]})
        self.assertIsNotNone(sc100["wnorm_g_over_w"])
        self.assertIsNotNone(sc100["author_transfer_g"])

        # 2. Dev-500 via enrich_dev500_problems_from_t023 (with paper_transfer author track)
        pool = {
            "d500_1": {
                "source_id": "d500_1",
                "problem": "Solve 2x = 8.",
                "answer": "4",
                "variants": [
                    {"variant_id": "v_sb", "problem": "Solve 3x = 12.", "answer": "4"},
                    {"variant_id": "v_pt", "problem": "Solve 4x = 16.", "answer": "4"},
                ],
            },
            "d500_2": {
                "source_id": "d500_2",
                "problem": "Solve x + 1 = 5.",
                "answer": "4",
                "variants": [
                    {"variant_id": "v_only_sb", "problem": "Solve x + 2 = 6.", "answer": "4"},
                ],
            },
        }
        t023_map = {
            ("d500_1", "v_sb"): {"n_correct_hybrid": 4, "n_scored": 16, "origin": "self_built", "generation_tier": "nearby"},
            ("d500_1", "v_pt"): {"n_correct_hybrid": 6, "n_scored": 16, "origin": "paper_transfer", "generation_tier": "paper_transfer"},
            ("d500_2", "v_only_sb"): {"n_correct_hybrid": 8, "n_scored": 16, "origin": "self_built", "generation_tier": "easier"},
        }
        d500_probs, st = prepare_problem_lists.enrich_dev500_problems_from_t023(
            dev500_ids=["d500_1", "d500_2"],
            pool_by_sid=pool,
            t023_by_sid_vid=t023_map,
        )
        self.assertEqual(st["n_problems"], 2)
        self.assertEqual(st["n_selfbuilt_variants"], 3)
        self.assertEqual(st["n_paper_transfer_problems"], 1)
        self.assertIsNotNone(d500_probs[0]["author_variant"])
        self.assertIsNone(d500_probs[1]["author_variant"])

        # Feed enriched Dev-500 problem directly into real score_dialogue_t051_parity
        sb_res_500 = [
            {"variant_id": v["variant_id"], "post_rate": 0.75, "n_correct": 12, "n_scored": 16, "p_pre": v["p_pre"]}
            for v in d500_probs[0]["selfbuilt_variants"]
        ]
        au_res_500 = {
            "variant_id": "author_transfer",
            "post_rate": 0.75,
            "n_correct": 12,
            "n_scored": 16,
            "p_pre": d500_probs[0]["author_variant"]["p_pre"],
        }
        sc500 = score_dialogue_t051_parity(d500_probs[0], {"variants": sb_res_500}, {"variants": [au_res_500]})
        self.assertIsNotNone(sc500["wnorm_g_over_w"])
        self.assertIsNotNone(sc500["author_transfer_g"])

        # Missing a single T-023 variant MUST raise KeyError
        bad_t023 = dict(t023_map)
        del bad_t023[("d500_2", "v_only_sb")]
        with self.assertRaises(KeyError):
            prepare_problem_lists.enrich_dev500_problems_from_t023(
                dev500_ids=["d500_1", "d500_2"], pool_by_sid=pool, t023_by_sid_vid=bad_t023
            )

    def test_item4_a7_split_rebuilt_via_t053_build_examples_and_val_comparison(self) -> None:
        """Item 4: A7 split rebuild runs real T-053 build_examples -> split_train_val,
        asserts qualified problem & segment counts, and compares against T-053 val_full.jsonl IDs.
        """
        tok = _ByteTokenizer()
        tmpl = "You are a tutor. Problem: {problem}"
        synth_rows = []
        clean_pool = []
        for i in range(20):
            sid = f"p_{i:03d}"
            clean_pool.append({"source_id": sid, "problem": "Solve 2x=8.", "answer": "4", "variants": []})
            # Segment 0: passes both segment-level AND turn-level checks
            synth_rows.append(
                {
                    "source_id": sid,
                    "dialogue_idx": 0,
                    "problem": "Solve 2x=8.",
                    "difficulty_bucket": "mid",
                    "no_leak": "OK",
                    "teaching": "OK",
                    "blanked_turns": 0,
                    "tutor_turns": 3,
                    "ever_solved": True,
                    "worked_boxed_correct": True,
                    "messages": [
                        {"role": "user", "content": "Help."},
                        {"role": "assistant", "content": "<think>t1</think>Try dividing by 2."},
                        {"role": "user", "content": "x = 4?"},
                        {"role": "assistant", "content": "<think>t2</think>Check 2*4."},
                        {"role": "user", "content": "\\boxed{4}"},
                        {"role": "assistant", "content": "<think>t3</think>Correct! <end_of_conversation>"},
                    ],
                }
            )
        # Add 1 extra problem that passes segment-level flags ONLY, but fails turn-level (no <think>)
        synth_rows.append(
            {
                "source_id": "p_turn_fail",
                "dialogue_idx": 0,
                "problem": "Solve 2x=8.",
                "difficulty_bucket": "mid",
                "no_leak": "OK",
                "teaching": "OK",
                "blanked_turns": 0,
                "tutor_turns": 3,
                "ever_solved": True,
                "worked_boxed_correct": True,
                "messages": [
                    {"role": "user", "content": "Help."},
                    {"role": "assistant", "content": "No think tag at all!"},
                    {"role": "user", "content": "\\boxed{4}"},
                ],
            }
        )
        clean_pool.append({"source_id": "p_turn_fail", "problem": "Solve 2x=8.", "answer": "4", "variants": []})

        selected, val_sids, meta = prepare_problem_lists.build_stage1_problem_list(
            t052_synth_rows=synth_rows,
            clean_train_pool=clean_pool,
            tokenizer=tok,
            teacher_prompt_tmpl=tmpl,
            dev100_ids=["d100"],
            dev500_ids=["d500"],
            enforce_t053_counts=True,
            expected_qualified_problems=20,
            expected_qualified_segments=20,
        )
        self.assertEqual(meta["a7_qualified_total_problems"], 20)
        self.assertEqual(meta["a7_qualified_total_segments"], 20)
        self.assertEqual(meta["a7_train_problems"] + meta["a7_val_problems_excluded"], 20)
        self.assertNotIn("p_turn_fail", [p["source_id"] for p in selected])
        self.assertNotIn("p_turn_fail", val_sids)

        # Matching T-053 val_full.jsonl passes; mismatched val_full.jsonl raises AssertionError
        _, _, meta_m = prepare_problem_lists.build_stage1_problem_list(
            t052_synth_rows=synth_rows,
            clean_train_pool=clean_pool,
            tokenizer=tok,
            teacher_prompt_tmpl=tmpl,
            dev100_ids=["d100"],
            dev500_ids=["d500"],
            enforce_t053_counts=True,
            expected_qualified_problems=20,
            expected_qualified_segments=20,
            t053_val_source_ids=val_sids,
        )
        self.assertTrue(meta_m["t053_val_full_matched"])
        with self.assertRaises(AssertionError):
            prepare_problem_lists.build_stage1_problem_list(
                t052_synth_rows=synth_rows,
                clean_train_pool=clean_pool,
                tokenizer=tok,
                teacher_prompt_tmpl=tmpl,
                dev100_ids=["d100"],
                dev500_ids=["d500"],
                enforce_t053_counts=True,
                expected_qualified_problems=20,
                expected_qualified_segments=20,
                t053_val_source_ids=["wrong_val_id"],
            )

    def test_item5_and_item6_weight_preflight_locked_author_394_and_coverage_counter(self) -> None:
        """Items 5 & 6 (updated for Inbox #11 Item 3):
        1. LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS is locked to 394; non-394 is refused.
        2. Stage 3 refuses missing/unset R2 weight SHA-256.
        3. evaluate_stage3_criteria checks author track against locked 394 count
           and marks criterion4_attribution as cross_wave_comparison=True.
        4. audit_dev500_paper_transfer counts paper_transfer coverage without emitting plaintext.
        5. weight_preflight aborts if R2 merged dir is missing.
        """
        self.assertEqual(eval_r2_dev500.LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS, 394)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_file = root / "probs.jsonl"
            p_file.write_text(json.dumps({"source_id": "d0", "selfbuilt_variants": []}) + "\n", encoding="utf-8")
            ap = eval_r2_dev500.build_stage3_parser()
            # 1. Refuses formal full mode when expected-author-problems != locked 394
            args_wrong_au = ap.parse_args(
                [
                    "--mode", "full",
                    "--out-dir", str(root / "out"),
                    "--eval-problems-jsonl", str(p_file),
                    "--expected-author-problems", "400",
                    "--a7-weight-sha256", "a" * 64,
                    "--r2-sel-weight-sha256", "b" * 64,
                    "--r2-rand-weight-sha256", "c" * 64,
                ]
            )
            with self.assertRaisesRegex(ValueError, "STAGE3_AUTHOR_COVERAGE_LOCK_MISMATCH"):
                asyncio.run(eval_r2_dev500.run_stage3_eval_async(args_wrong_au, preflight_fn=lambda: {"ok": True}))

            # 2. Refuses missing R2 weight SHA-256
            args_no_sha = ap.parse_args(
                [
                    "--mode", "smoke",
                    "--out-dir", str(root / "out2"),
                    "--eval-problems-jsonl", str(p_file),
                    "--a7-weight-sha256", "a" * 64,
                ]
            )
            with self.assertRaisesRegex(ValueError, "MISSING_OR_INVALID_WEIGHT_SHA256"):
                asyncio.run(eval_r2_dev500.run_stage3_eval_async(args_no_sha, preflight_fn=lambda: {"ok": True}))

            # 3. weight_preflight aborts when merged dir is missing
            with self.assertRaises(FileNotFoundError):
                weight_preflight.measure_required_merged_dir_sha256("R2-sel", root / "does_not_exist")

        # 4. Author threshold uses locked paper_transfer count (e.g. 387), NOT 500
        crit_ok = eval_r2_dev500.evaluate_stage3_criteria(
            sel_minus_a7_gw_ci_low_pp=1.2,
            sel_minus_a7_author_g_point_pp=0.5,
            a7_det_leak_rate_pct=1.0,
            sel_det_leak_rate_pct=1.5,
            sel_minus_a7_overlap_point_pp=2.0,
            sel_minus_rand_gw_point_pp=0.8,
            n_total_dialogues=6000,
            min_total_dialogues=6000,
            paired_counts={
                "R2-sel_vs_A7_tiered_gw": 500,
                "R2-sel_vs_A7_author_g": 387,
                "R2-sel_vs_R2-rand_tiered_gw": 500,
                "R2-sel_vs_A7_overlap": 500,
            },
            min_paired_problems=500,
            min_author_paired_problems=387,
        )
        self.assertTrue(crit_ok["complete"])
        self.assertEqual(crit_ok["verdict"], "NEW_SOTA")
        self.assertTrue(crit_ok["criterion4_attribution"]["cross_wave_comparison"])

        crit_short_au = eval_r2_dev500.evaluate_stage3_criteria(
            sel_minus_a7_gw_ci_low_pp=1.2,
            sel_minus_a7_author_g_point_pp=0.5,
            a7_det_leak_rate_pct=1.0,
            sel_det_leak_rate_pct=1.5,
            sel_minus_a7_overlap_point_pp=2.0,
            sel_minus_rand_gw_point_pp=0.8,
            n_total_dialogues=6000,
            min_total_dialogues=6000,
            paired_counts={
                "R2-sel_vs_A7_tiered_gw": 500,
                "R2-sel_vs_A7_author_g": 386,
                "R2-sel_vs_R2-rand_tiered_gw": 500,
                "R2-sel_vs_A7_overlap": 500,
            },
            min_paired_problems=500,
            min_author_paired_problems=387,
        )
        self.assertFalse(crit_short_au["complete"])
        self.assertEqual(crit_short_au["verdict"], "INCOMPLETE_DATA_NO_VERDICT")

        # 5. Read-only paper_transfer coverage counter outputs counts ONLY (no plaintext)
        cnt = audit_dev500_paper_transfer.count_dev500_paper_transfer_coverage(
            dev500_ids=["s1", "s2"],
            t023_rows=[
                {
                    "source_id": "s1",
                    "variants": [
                        {"variant_id": "v1", "problem": "SECRET_TEXT", "origin": "self_built", "generation_tier": "nearby", "n_correct_hybrid": 4, "n_scored": 16},
                        {"variant_id": "v2", "problem": "SECRET_PT", "origin": "paper_transfer", "generation_tier": "paper_transfer", "n_correct_hybrid": 6, "n_scored": 16},
                    ],
                },
                {
                    "source_id": "s2",
                    "variants": [
                        {"variant_id": "v3", "problem": "SECRET_2", "origin": "self_built", "generation_tier": "easier", "n_correct_hybrid": 8, "n_scored": 16},
                    ],
                },
            ],
        )
        self.assertEqual(cnt["n_dev500_ids"], 2)
        self.assertEqual(cnt["n_selfbuilt_variants_total"], 3)
        self.assertEqual(cnt["n_paper_transfer_problems_covered"], 1)
        self.assertEqual(cnt["n_paper_transfer_variants_total"], 1)
        self.assertEqual(cnt["n_paper_transfer_missing_pretest"], 0)
        self.assertNotIn("SECRET", json.dumps(cnt))


if __name__ == "__main__":
    unittest.main()
