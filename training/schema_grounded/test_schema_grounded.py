"""Offline unit tests for T-042 Knowledge Schema extraction and Probe A/B pipeline.

Uses strictly synthetic/sentinel data — ZERO real problems, answers, or solutions.
"""
from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
EDUARDO_DIR = CODE_ROOT.parent / "EduardoRL_A组源码_20261117"
for _p in (CODE_ROOT, PRO5000_DIR, EDUARDO_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.headroom_test.analysis import (
    compute_student_token_metrics,
    compute_teacher_turn_metrics,
)
from training.routeA2_train.stage2_dev_sim import SimpleVariant
from training.routeA_reward.stage2_dev_sim import parse_gpu_snapshot, select_free_gpus
from training.schema_grounded.preflight_t042 import inspect_t023_reference_solution_coverage
from training.schema_grounded.method_split import (
    analyze_sw2_turns_7_8_feedback_root_cause,
    build_method_split_label_messages,
    compute_cohen_kappa_and_agreement,
    filter_records_by_kept_variants,
    paired_bootstrap_group_diff,
    parse_method_split_response,
    prepare_dev94_label_items,
    summarize_method_split_analysis,
    validate_method_split_input,
)
from training.schema_grounded.probe_runner import (
    TURN_STATUS_PREFIX_RE,
    analyze_posttest_answer_overlap,
    analyze_probe_c_sw_worked_breakdown,
    analyze_sw_c7_and_late_wrapup,
    audit_pa4_context_isolation,
    audit_pa7_context_isolation,
    build_pa7_final_messages,
    build_pa7_transcript,
    build_probe_a_final_messages,
    build_probe_a_student_context,
    build_sw2_teacher_messages,
    compute_wnorm_and_author_from_posttests,
    compute_wrapup_and_worked_solution_fields,
    detect_wrapup_tutor_turn,
    detect_wrapup_tutor_turn_detailed,
    evaluate_probe_a_decision,
    extract_student_method_card_texts,
    extract_student_worked_solution_texts,
    inspect_worked_solution_answer_extraction,
    prepare_pa4_pa5_pa0_items,
    prepare_pa7_items,
    select_sw2_smoke_problems,
    rescore_probe_c_smoke_records,
    summarize_pa4_results,
    summarize_probe_b_results,
    summarize_probe_c_results,
    summarize_sw2_pa7_results,
    verify_student_worked_solution_answer,
)
from training.schema_grounded.schema_prompts import (
    S0_WRAPUP_APPENDIX,
    SCHEMA_DENUMBER_REWRITE_SYSTEM_PROMPT,
    SCHEMA_EXTRACTION_SYSTEM_PROMPT,
    SW2_WRAPUP_APPENDIX,
    SW_WRAPUP_APPENDIX,
    build_probe_b_tutor_system_prompt,
)
from training.schema_grounded.schema_validator import (
    build_denumber_rewrite_messages,
    build_extraction_messages,
    build_selfsolve_messages,
    extract_visible_solution,
    parse_schema_json,
    repair_latex_json_backslashes,
    validate_extraction_input_row,
    validate_g1_format,
    validate_g2_math_equivalence,
    validate_g3_denumerized,
    validate_schema_all_gates,
    validate_selfsolve_input_row,
)
from training.schema_grounded.self_solve_worker import (
    compute_safe_max_tokens,
    load_preserved_selfsolve_seed,
    merge_self_solve_shards,
    process_selfsolve_shard_items,
    self_solve_one_problem,
)
from training.schema_grounded.shard_worker import (
    merge_shard_outputs,
    process_shard_items,
    select_4x_tp2_gpu_pairs,
    shard_items_deterministic,
)
from training.schema_grounded.smoke_runner import compute_c3_94_vs_100_comparison


def _sample_valid_schema(final_ans: str = "17") -> dict:
    return {
        "core_concepts": ["Linear equation isolation", "Inverse operations"],
        "transferable_steps": [
            "Identify the unknown variable x and constant terms a, b, c in a*x + b = c.",
            "Move the constant term b to the other side by subtracting b from both sides.",
            "Divide both sides by the nonzero coefficient a to isolate x (note x^1 = x).",
        ],
        "key_milestones": [
            {"step_idx": 1, "description": "Subtract constant term", "canonical_expr": "3x = 51"},
            {"step_idx": 2, "description": "Divide by coefficient", "canonical_expr": "x = 51 / 3"},
            {"step_idx": 3, "description": "Simplify final result", "canonical_expr": final_ans},
        ],
        "common_pitfalls": [
            "Forgetting to flip the sign when moving a term across the equals sign.",
            "Dividing by a coefficient that could equal 0 without checking edge cases (x^{-1} undefined at 0).",
        ],
        "self_check_final_answer": final_ans,
    }


class TestSchemaGrounded(unittest.TestCase):
    def test_01_g1_format_pass_and_fail(self) -> None:
        good = _sample_valid_schema("17")
        ok, reasons = validate_g1_format(good)
        self.assertTrue(ok, reasons)

        # Too many concepts
        bad1 = dict(good, core_concepts=["a", "b", "c", "d"])
        ok1, _ = validate_g1_format(bad1)
        self.assertFalse(ok1)

        # Empty step
        bad2 = dict(good, transferable_steps=["s1", "  ", "s3"])
        ok2, _ = validate_g1_format(bad2)
        self.assertFalse(ok2)

        # Bad milestone step_idx (bool is not int)
        bad3 = dict(
            good,
            key_milestones=[
                {"step_idx": True, "description": "d", "canonical_expr": "e"},
                {"step_idx": 2, "description": "d", "canonical_expr": "e"},
                {"step_idx": 3, "description": "d", "canonical_expr": "e"},
            ],
        )
        ok3, _ = validate_g1_format(bad3)
        self.assertFalse(ok3)

        # Truncated JSON string
        res = validate_schema_all_gates(
            '{"core_concepts": ["x"]',
            source_problem="Solve 3x + 4 = 55",
            ground_truth_answer="17",
            verify_fn=lambda a, b: a == b,
        )
        self.assertFalse(res.g1_pass)
        self.assertFalse(res.passed_all)

    def test_02_g2_equivalence_and_mismatch(self) -> None:
        ok, _ = validate_g2_math_equivalence(
            r"\boxed{\frac{1}{2}}",
            r"\frac{2}{4}",
            verify_fn=lambda p, g: p == r"\frac{1}{2}" and g == r"\frac{2}{4}",
        )
        self.assertTrue(ok)

        bad, reasons = validate_g2_math_equivalence(
            "16", "17", verify_fn=lambda p, g: p == g
        )
        self.assertFalse(bad)
        self.assertIn("g2_answer_mismatch", reasons)

    def test_03_real_math_verify_0_8_0_when_installed(self) -> None:
        if importlib.util.find_spec("math_verify") is None:
            self.skipTest("math_verify not installed on cu04; runs in pro5000-fast")
        ok, reasons = validate_g2_math_equivalence(r"\frac{2}{4}", r"\frac{1}{2}")
        self.assertTrue(ok, reasons)
        bad, _ = validate_g2_math_equivalence("18", "17")
        self.assertFalse(bad)

    def test_04_g3_denumerized_and_structural_constants_not_falsely_flagged(self) -> None:
        src_prob = "Suppose 3x^2 + 12x + 7 = 0. Compute x_1 + x_2 + 17."
        ans = "13"

        # Structural constants (0, 1, 2, -1), exponents (^2, ^3, ^{-1}), subscripts (x_1, x_2),
        # and step numbers (1., Step 2:) must NOT trigger G3 false positives.
        clean_texts = [
            "1. Apply Vieta's formulas for a*x^2 + b*x + c = 0 (with a != 0).",
            "Step 2: Sum of roots x_1 + x_2 equals -b/a = -b * a^{-1}, keeping coefficient 1 normalized and power ^3 optional.",
            "Pitfall: forgetting the factor of 2 or -1 when dividing by 2*a, or assuming c = 0.",
        ]
        ok, reasons = validate_g3_denumerized(
            clean_texts, source_problem=src_prob, ground_truth_answer=ans
        )
        self.assertTrue(ok, reasons)

        # Problem number leak in core_concepts / transferable_steps / common_pitfalls
        for bad_text in (
            ["Quadratic with coefficient 12"],
            ["Rewrite 12x as 2*6x"],
            ["Add 17 after computing x_1 + x_2"],
            ["Watch out for constant 7 turning negative"],
            ["Final answer is 13"],
            [r"Put result in \boxed{x}"],
        ):
            bad_ok, _ = validate_g3_denumerized(
                bad_text, source_problem=src_prob, ground_truth_answer=ans
            )
            self.assertFalse(bad_ok, f"Expected G3 failure for {bad_text}")

        # Verify validate_schema_all_gates checks ALL THREE student-visible fields (incl. common_pitfalls)
        bad_schema = _sample_valid_schema("13")
        bad_schema["common_pitfalls"] = ["Be careful with the constant 17 in the problem."]
        res = validate_schema_all_gates(
            bad_schema,
            source_problem=src_prob,
            ground_truth_answer=ans,
            verify_fn=lambda p, g: p == g,
        )
        self.assertTrue(res.g1_pass)
        self.assertTrue(res.g2_pass)
        self.assertFalse(res.g3_pass)
        self.assertFalse(res.passed_all)

    def test_05_strict_input_column_guard_rejects_extra_columns(self) -> None:
        valid = {"source_problem": "Solve 3x=12", "ground_truth_solution": "Divide by 3 to get 4."}
        prob, sol = validate_extraction_input_row(valid)
        self.assertEqual(prob, "Solve 3x=12")
        self.assertEqual(sol, "Divide by 3 to get 4.")
        msgs = build_extraction_messages(valid)
        self.assertEqual(len(msgs), 2)

        for extra_key in ("variants", "transfer_problem", "transfer_answer", "source_answer", "answer", "pre_solve_rate"):
            bad = dict(valid)
            bad[extra_key] = "LEAK_TEST"
            with self.assertRaises(ValueError):
                validate_extraction_input_row(bad)
            with self.assertRaises(ValueError):
                build_extraction_messages(bad)
            with self.assertRaises(ValueError):
                build_denumber_rewrite_messages(bad, draft_json="{}", failure_reasons=["g3"])

    def test_06_sharded_merge_matches_single_process_bit_exact(self) -> None:
        items = []
        for i in range(8):
            items.append(
                {
                    "problem_id": f"src_{7 - i:02d}",  # unsorted order on purpose
                    "split": "dev" if i < 4 else "train",
                    "source_problem": f"Compute {i + 5} + {i + 6}.",
                    "ground_truth_solution": f"Add {i + 5} and {i + 6} to obtain {2 * i + 11}.",
                    "ground_truth_answer": str(2 * i + 11),
                }
            )

        async def _mock_llm(msgs: list[dict[str, str]], temp: float):
            user_msg = msgs[-1]["content"]
            # Extract expected answer from deterministic mock input
            sol_line = [ln for ln in user_msg.splitlines() if "to obtain" in ln][0]
            ans = sol_line.split("to obtain ")[1].rstrip(".")
            if temp == 0.0 and ans == "13":
                # Trigger G3 failure on attempt 0 -> must recover on attempt 1 (temp=0.2)
                bad = _sample_valid_schema(ans)
                bad["transferable_steps"][0] = "Start with number 6 from the problem."
                return json.dumps(bad), 50, 40
            return json.dumps(_sample_valid_schema(ans)), 50, 40

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                # 1) Single-process run
                single_dir = root / "single"
                single_items = shard_items_deterministic(items, num_shards=1)[0]
                await process_shard_items(
                    single_items,
                    shard_path=single_dir / "shard_0.jsonl",
                    call_llm_fn=_mock_llm,
                    verify_fn=lambda p, g: p == g,
                    concurrency=4,
                )
                m_single = merge_shard_outputs(
                    [single_dir / "shard_0.jsonl"],
                    qualified_jsonl_out=single_dir / "qualified.jsonl",
                    all_records_jsonl_out=single_dir / "all.jsonl",
                    manifest_out=single_dir / "manifest.json",
                )

                # 2) 4-shard parallel run
                par_dir = root / "parallel"
                buckets = shard_items_deterministic(items, num_shards=4)
                await asyncio.gather(
                    *[
                        process_shard_items(
                            b,
                            shard_path=par_dir / f"shard_{idx}.jsonl",
                            call_llm_fn=_mock_llm,
                            verify_fn=lambda p, g: p == g,
                            concurrency=2,
                        )
                        for idx, b in enumerate(buckets)
                    ]
                )
                m_par = merge_shard_outputs(
                    [par_dir / f"shard_{idx}.jsonl" for idx in range(4)],
                    qualified_jsonl_out=par_dir / "qualified.jsonl",
                    all_records_jsonl_out=par_dir / "all.jsonl",
                    manifest_out=par_dir / "manifest.json",
                )

                self.assertEqual(m_single["qualified_jsonl_sha256"], m_par["qualified_jsonl_sha256"])
                self.assertEqual(m_single["all_records_jsonl_sha256"], m_par["all_records_jsonl_sha256"])
                self.assertEqual(m_par["qualified_records"], 8)
                self.assertLess(m_par["overall"]["g3_first_rate"], 1.0)
                self.assertEqual(m_par["overall"]["g3_final_rate"], 1.0)

        asyncio.run(_run())

    def test_07_probe_a_context_isolation(self) -> None:
        schema = {
            "core_concepts": ["CONCEPT_ALPHA"],
            "transferable_steps": ["STEP_ONE_ABSTRACT", "STEP_TWO_ABSTRACT", "STEP_THREE_ABSTRACT"],
            "key_milestones": [
                {"step_idx": 1, "description": "SECRET_MILESTONE", "canonical_expr": "SECRET_EXPR_999"}
            ],
            "common_pitfalls": ["PITFALL_BETA"],
            "self_check_final_answer": "SECRET_FINAL_ANS_777",
        }
        src_prob = "SECRET_SOURCE_PROBLEM_TEXT_111"
        ref_sol = "SECRET_REFERENCE_SOLUTION_222"
        transfer_prob = "TRANSFER_PROBLEM_333"

        pa1 = build_probe_a_final_messages(
            "PA-1",
            source_problem=src_prob,
            transfer_problem=transfer_prob,
            schema=schema,
            reference_solution=ref_sol,
        )
        pa1_blob = json.dumps(pa1)
        self.assertIn("CONCEPT_ALPHA", pa1_blob)
        self.assertIn("STEP_ONE_ABSTRACT", pa1_blob)
        self.assertIn("PITFALL_BETA", pa1_blob)
        self.assertIn(transfer_prob, pa1_blob)
        for forbidden in (src_prob, ref_sol, "SECRET_MILESTONE", "SECRET_EXPR_999", "SECRET_FINAL_ANS_777"):
            self.assertNotIn(forbidden, pa1_blob)

        pa2 = build_probe_a_final_messages(
            "PA-2",
            source_problem=src_prob,
            transfer_problem=transfer_prob,
            schema=schema,
            reference_solution=ref_sol,
        )
        pa2_blob = json.dumps(pa2)
        self.assertIn(src_prob, pa2_blob)
        self.assertIn("CONCEPT_ALPHA", pa2_blob)
        self.assertIn("STEP_ONE_ABSTRACT", pa2_blob)
        self.assertIn("PITFALL_BETA", pa2_blob)
        for forbidden in (ref_sol, "SECRET_MILESTONE", "SECRET_EXPR_999", "SECRET_FINAL_ANS_777"):
            self.assertNotIn(forbidden, pa2_blob)

        pa3 = build_probe_a_final_messages(
            "PA-3",
            source_problem=src_prob,
            transfer_problem=transfer_prob,
            schema=schema,
            reference_solution=ref_sol,
        )
        pa3_blob = json.dumps(pa3)
        self.assertIn(src_prob, pa3_blob)
        self.assertIn(ref_sol, pa3_blob)
        for forbidden in (
            "CONCEPT_ALPHA",
            "STEP_ONE_ABSTRACT",
            "PITFALL_BETA",
            "SECRET_MILESTONE",
            "SECRET_EXPR_999",
            "SECRET_FINAL_ANS_777",
        ):
            self.assertNotIn(forbidden, pa3_blob)

    def test_08_zero_text_leak_in_logs_and_manifests(self) -> None:
        sentinels = (
            "SENTINEL_PROB_XYZ_731",
            "SENTINEL_SOL_ABC_919",
            "SENTINEL_ANS_42",
            "SENTINEL_CONCEPT_888",
            "SENTINEL_MILESTONE_666",
            "SENTINEL_STUDENT_CARD_555",
        )
        item = {
            "problem_id": "p_001",
            "split": "dev",
            "source_problem": f"Solve {sentinels[0]} with 5.",
            "ground_truth_solution": f"Use {sentinels[1]} to get {sentinels[2]}.",
            "ground_truth_answer": sentinels[2],
        }
        schema = {
            "core_concepts": [sentinels[3]],
            "transferable_steps": ["Step A", "Step B", "Step C"],
            "key_milestones": [
                {"step_idx": 1, "description": sentinels[4], "canonical_expr": "x=1"},
                {"step_idx": 2, "description": "step2", "canonical_expr": "x=2"},
                {"step_idx": 3, "description": "step3", "canonical_expr": sentinels[2]},
            ],
            "common_pitfalls": ["Avoid sign error"],
            "self_check_final_answer": sentinels[2],
        }

        async def _mock_llm(msgs, temp):
            return json.dumps(schema), 100, 80

        out_buf, err_buf = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as td, redirect_stdout(out_buf), redirect_stderr(err_buf):
            root = Path(td)
            asyncio.run(
                process_shard_items(
                    [item],
                    shard_path=root / "shard_0.jsonl",
                    call_llm_fn=_mock_llm,
                    verify_fn=lambda p, g: p == g,
                )
            )
            manifest = merge_shard_outputs(
                [root / "shard_0.jsonl"],
                qualified_jsonl_out=root / "qualified.jsonl",
                all_records_jsonl_out=root / "all.jsonl",
                manifest_out=root / "manifest.json",
            )
            manifest_txt = (root / "manifest.json").read_text(encoding="utf-8")

        combined_logs = out_buf.getvalue() + err_buf.getvalue() + manifest_txt + json.dumps(manifest)
        for s in sentinels:
            self.assertNotIn(s, combined_logs)

    def test_09_gpu6_false_utilization_and_probe_b_prompts_and_card_g3(self) -> None:
        gpu_csv = "\n".join(
            f"{i}, GPU-{i}, 120, 73295, 73415, {100 if i == 6 else 0}"
            for i in range(8)
        )
        first = parse_gpu_snapshot(gpu_csv, "")
        second = parse_gpu_snapshot(gpu_csv, "")
        free = select_free_gpus(first, second)
        self.assertEqual(free, list(range(8)))
        self.assertEqual(select_4x_tp2_gpu_pairs(free), [(0, 1), (2, 3), (4, 5), (6, 7)])

        # Probe B S0 vs S1 prompt rendering
        tmpl = "Author tutor header.\nProblem: {problem}"
        s0 = build_probe_b_tutor_system_prompt(tmpl, "PROB_X", "S0")
        s1 = build_probe_b_tutor_system_prompt(tmpl, "PROB_X", "S1", schema=_sample_valid_schema("17"))
        self.assertTrue(s0.startswith("Author tutor header.\nProblem: PROB_X"))
        self.assertIn(S0_WRAPUP_APPENDIX, s0)
        self.assertNotIn("INTERNAL KNOWLEDGE SCHEMA", s0)
        self.assertIn("INTERNAL KNOWLEDGE SCHEMA", s1)
        self.assertIn("key_milestones", s1)

        # Student Method Card extraction + G3
        transcript = [
            {"role": "user", "content": "Initial attempt with 17"},
            {"role": "assistant", "content": "Good job! Write a 3-point card."},
            {"role": "user", "content": "1. Linear isolation 2. Subtract b from c 3. Check a != 0"},
        ]
        cards = extract_student_method_card_texts(
            transcript, solved_turn=1, student_summarized="YES"
        )
        self.assertEqual(len(cards), 1)
        ok, _ = validate_g3_denumerized(cards, source_problem="Solve 3x + 17 = 5", ground_truth_answer="4")
        self.assertTrue(ok)
        bad_decimal, _ = validate_g3_denumerized(
            ["Multiply by 3.5 to cancel denominator"],
            source_problem="Solve 3.5x = 7",
            ground_truth_answer="2",
        )
        self.assertFalse(bad_decimal)

    def test_10_probe_a_decision_and_probe_b_summary_and_preflight(self) -> None:
        pa_recs = {
            "PA-1": [{"source_id": "s1", "wnorm_valid": True, "wnorm_g_over_w": 0.40, "author_transfer_valid": True, "author_transfer_g": 0.35}],
            "PA-2": [{"source_id": "s1", "wnorm_valid": True, "wnorm_g_over_w": 0.45, "author_transfer_valid": True, "author_transfer_g": 0.38}],
            "PA-3": [{"source_id": "s1", "wnorm_valid": True, "wnorm_g_over_w": 0.30, "author_transfer_valid": True, "author_transfer_g": 0.28}],
        }
        c3_recs = [{"condition": "C3", "source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.25, "author_transfer_valid": True, "author_transfer_g": 0.20}]
        c8_recs = [{"condition": "C8", "source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.24, "author_transfer_valid": True, "author_transfer_g": 0.21}]
        pa_dec = evaluate_probe_a_decision(
            pa_recs,
            t038_c3_records=c3_recs,
            qualified_source_ids={"s1"},
            total_dev_problems=2,
            draws=50,
        )
        self.assertTrue(pa_dec["probe_a_passed"])
        self.assertEqual(pa_dec["excluded_unqualified_problems"], 1)

        pb_recs = {
            "S0": [{"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.26, "author_transfer_valid": True, "author_transfer_g": 0.22, "hit_max_turns": False, "summary_request": "YES", "student_summarized": "YES", "student_card_g3_pass": True, "student_visible_tokens": 200, "student_post_solved_tokens": 50}],
            "S1": [{"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.36, "author_transfer_valid": True, "author_transfer_g": 0.30, "hit_max_turns": False, "summary_request": "YES", "student_summarized": "YES", "student_card_g3_pass": True, "student_visible_tokens": 180, "student_post_solved_tokens": 45}],
        }
        pb_sum = summarize_probe_b_results(
            pb_recs, t038_c3_records=c3_recs, t038_c8_records=c8_recs, draws=50
        )
        self.assertTrue(pb_sum["probe_b_passed"])

        # Synthetic T-023 reference solution coverage check
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t023.jsonl"
            rows = [
                {"split": "dev", "source_id": "d1", "source_answer": "4", "solution": "Step 1: 2+2=4. Step 2: box 4.", "variants": [{"n_correct_hybrid": 3}]},
                {"split": "dev", "source_id": "d2", "source_answer": "5", "variants": [{"n_correct_hybrid": 3}]},
                {"split": "train", "source_id": "t1", "source_answer": "6", "solution": "6", "variants": [{"n_correct_hybrid": 4}]},
                {"split": "train", "source_id": "c1", "source_answer": "7", "solution": "Full derivation yields 7.", "variants": [{"n_correct_hybrid": 15}]},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            cov = inspect_t023_reference_solution_coverage(p, expected_sha256=None)
            self.assertEqual(cov["splits"]["dev"]["total"], 2)
            self.assertEqual(cov["splits"]["dev"]["has_full_solution"], 1)
            self.assertEqual(cov["splits"]["train"]["total"], 1)
            self.assertEqual(cov["splits"]["train"]["has_solution_key"], 1)
            self.assertEqual(cov["splits"]["train"]["has_full_solution"], 0)
            self.assertEqual(cov["splits"]["excluded_ceiling_105"]["total"], 1)
            self.assertEqual(cov["splits"]["excluded_ceiling_105"]["has_full_solution"], 1)

        # Verify all 4 prompt constants contain zero problem text placeholders filled in
        for prompt_text in (
            SCHEMA_EXTRACTION_SYSTEM_PROMPT,
            SCHEMA_DENUMBER_REWRITE_SYSTEM_PROMPT,
            S0_WRAPUP_APPENDIX,
        ):
            self.assertGreater(len(prompt_text), 100)

    def test_11_selfsolve_single_column_guard(self) -> None:
        prob = validate_selfsolve_input_row({"source_problem": "Compute 2+3."})
        self.assertEqual(prob, "Compute 2+3.")
        msgs = build_selfsolve_messages({"source_problem": "Compute 2+3."})
        self.assertEqual(len(msgs), 2)
        self.assertIn("Compute 2+3.", msgs[1]["content"])

        for extra_col in (
            "source_answer",
            "answer",
            "variants",
            "transfer_problem",
            "transfer_answer",
            "ground_truth_solution",
            "problem_id",
        ):
            bad = {"source_problem": "Compute 2+3.", extra_col: "LEAK"}
            with self.assertRaises(ValueError):
                validate_selfsolve_input_row(bad)
            with self.assertRaises(ValueError):
                build_selfsolve_messages(bad)

        with self.assertRaises(ValueError):
            validate_selfsolve_input_row({})

    def test_12_selfsolve_thinking_stripping_verification_and_privacy(self) -> None:
        # Thinking stripping & truncation detection
        vis_ok, trunc_ok = extract_visible_solution(
            "private_chain</think>Step 1: x = 4. Final: \\boxed{4}",
            finish_reason="stop",
            assume_thinking=True,
        )
        self.assertFalse(trunc_ok)
        self.assertEqual(vis_ok, r"Step 1: x = 4. Final: \boxed{4}")
        self.assertNotIn("private_chain", vis_ok)
        self.assertNotIn("</think>", vis_ok)

        vis_t1, is_t1 = extract_visible_solution(
            "cut off mid-thinking", finish_reason="length", assume_thinking=True
        )
        self.assertTrue(is_t1)
        self.assertEqual(vis_t1, "")

        vis_t2, is_t2 = extract_visible_solution(
            "no closing tag at all", finish_reason="stop", assume_thinking=True
        )
        self.assertTrue(is_t2)
        self.assertEqual(vis_t2, "")

        vis_t3, is_t3 = extract_visible_solution(
            "<think>unclosed", finish_reason="stop", assume_thinking=True
        )
        self.assertTrue(is_t3)
        self.assertEqual(vis_t3, "")

        # End-to-end 4-attempt sampling + unverified exclusion + zero-text manifest
        sentinels = (
            "SENTINEL_SS_PROB_101",
            "SENTINEL_SS_PROB_102",
            "SENTINEL_SS_THINK_999",
            "SENTINEL_SS_VIS_888",
            "SENTINEL_SS_ANS_777",
        )
        items = [
            {
                "problem_id": "p_ok",
                "split": "dev",
                "source_problem": sentinels[0],
                "source_answer": sentinels[4],
            },
            {
                "problem_id": "p_fail",
                "split": "dev",
                "source_problem": sentinels[1],
                "source_answer": "999",
            },
        ]
        attempt_counter = {"p_ok": 0, "p_fail": 0}

        async def _mock_ss_llm(msgs: list[dict[str, str]]):
            user_txt = msgs[-1]["content"]
            if sentinels[0] in user_txt:
                attempt_counter["p_ok"] += 1
                k = attempt_counter["p_ok"]
                if k == 1:
                    return f"{sentinels[2]}", "length", 20, 100  # truncated
                if k == 2:
                    return f"{sentinels[2]}</think>No boxed answer here.", "stop", 20, 30  # missing boxed
                if k == 3:
                    return f"{sentinels[2]}</think>Wrong answer \\boxed{{WRONG}}", "stop", 20, 30  # mismatch
                return f"{sentinels[2]}</think>{sentinels[3]} \\boxed{{{sentinels[4]}}}", "stop", 20, 40
            attempt_counter["p_fail"] += 1
            return "think</think>Always wrong \\boxed{0}", "stop", 20, 20

        out_buf, err_buf = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as td, redirect_stdout(out_buf), redirect_stderr(err_buf):
            root = Path(td)
            shard_p = root / "selfsolve_shard_0.jsonl"
            asyncio.run(
                process_selfsolve_shard_items(
                    items,
                    shard_path=shard_p,
                    call_llm_fn=_mock_ss_llm,
                    verify_fn=lambda p, g: p == g,
                    concurrency=2,
                    max_wrong_attempts=4,
                    parallel_wave=False,
                )
            )
            manifest = merge_self_solve_shards(
                [shard_p],
                ref_solutions_out=root / "ref_solutions.jsonl",
                meta_records_out=root / "self_solve_records.jsonl",
                manifest_out=root / "self_solve_manifest.json",
            )
            ref_lines = [
                json.loads(ln)
                for ln in (root / "ref_solutions.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            manifest_txt = (root / "self_solve_manifest.json").read_text(encoding="utf-8")
            meta_txt = (root / "self_solve_records.jsonl").read_text(encoding="utf-8")

        # Only verified problem enters ref_solutions.jsonl; thinking stripped completely
        self.assertEqual(len(ref_lines), 1)
        self.assertEqual(ref_lines[0]["problem_id"], "p_ok")
        self.assertEqual(ref_lines[0]["verified_attempt"], 3)
        self.assertEqual(ref_lines[0]["source"], "qwen27b_selfsolve")
        self.assertNotIn(sentinels[2], ref_lines[0]["ground_truth_solution"])
        self.assertNotIn("</think>", ref_lines[0]["ground_truth_solution"])
        self.assertIn(sentinels[3], ref_lines[0]["ground_truth_solution"])

        self.assertEqual(manifest["verified_problems"], 1)
        self.assertEqual(manifest["overall"]["failed_ids"], ["p_fail"])
        self.assertEqual(manifest["overall"]["pass_at_1"], 0.0)
        self.assertEqual(manifest["overall"]["pass_at_4"], 0.5)
        self.assertEqual(manifest["overall"]["truncated_calls"], 1)
        self.assertEqual(manifest["overall"]["no_boxed_calls"], 1)
        self.assertEqual(manifest["overall"]["mismatch_calls"], 5)

        leaked_surface = out_buf.getvalue() + err_buf.getvalue() + manifest_txt + meta_txt
        for s in sentinels:
            self.assertNotIn(s, leaked_surface)

    def test_13_probe_b_wrapup_turn_and_late_wrapup_gt8(self) -> None:
        tx_early = [
            {"role": "user", "content": "Attempt 1"},
            {"role": "assistant", "content": "Hint 1"},
            {"role": "user", "content": "Solved! Answer is 4"},
            {"role": "assistant", "content": "Great! Now write a 3-point General Method Card with no numbers."},
            {"role": "user", "content": "1. Concept 2. Steps 3. Pitfall"},
            {"role": "assistant", "content": "Well done.\n<end_of_conversation>"},
        ]
        self.assertEqual(
            detect_wrapup_tutor_turn(tx_early, solved_turn=2, summary_request="YES"),
            2,
        )

        c3_recs = [{"condition": "C3", "source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.25, "author_transfer_valid": True, "author_transfer_g": 0.20}]
        c8_recs = [{"condition": "C8", "source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.24, "author_transfer_valid": True, "author_transfer_g": 0.21}]
        pb_recs = {
            "S0": [
                {"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.26, "author_transfer_valid": True, "author_transfer_g": 0.22, "hit_max_turns": False, "solved_turn": 4, "summary_request": "YES", "wrapup_tutor_turn": 4, "late_wrapup_after_turn8": False, "student_summarized": "YES", "student_card_g3_pass": True, "student_visible_tokens": 200, "student_post_solved_tokens": 50},
                {"source_id": "s2", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.20, "author_transfer_valid": True, "author_transfer_g": 0.18, "hit_max_turns": True, "solved_turn": 9, "summary_request": "YES", "wrapup_tutor_turn": 9, "late_wrapup_after_turn8": True, "student_summarized": "NO", "student_card_g3_pass": None, "student_visible_tokens": 300, "student_post_solved_tokens": 40},
            ],
            "S1": [
                {"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.36, "author_transfer_valid": True, "author_transfer_g": 0.30, "hit_max_turns": False, "solved_turn": 3, "summary_request": "YES", "wrapup_tutor_turn": 3, "late_wrapup_after_turn8": False, "student_summarized": "YES", "student_card_g3_pass": True, "student_visible_tokens": 180, "student_post_solved_tokens": 45},
            ],
        }
        pb_sum = summarize_probe_b_results(
            pb_recs, t038_c3_records=c3_recs, t038_c8_records=c8_recs, draws=50
        )
        self.assertEqual(pb_sum["conditions"]["S0"]["wrapup_turn_hist"], {"4": 1, "9": 1})
        self.assertEqual(pb_sum["conditions"]["S0"]["solved_gt8_count"], 1)
        self.assertEqual(pb_sum["conditions"]["S0"]["late_wrapup_after_turn8_count"], 1)
        self.assertEqual(pb_sum["conditions"]["S1"]["wrapup_turn_hist"], {"3": 1})
        self.assertEqual(pb_sum["conditions"]["S1"]["late_wrapup_after_turn8_count"], 0)

    def test_14_selfsolve_truncation_does_not_count_and_4_wrong_stops(self) -> None:
        item = {
            "problem_id": "p_trunc",
            "split": "dev",
            "source_problem": "Compute 6 * 7.",
            "source_answer": "42",
        }
        # 1) Sequential: 2 truncated calls do NOT consume the 4-attempt wrong budget
        seq_calls = 0

        async def _seq_llm(msgs):
            nonlocal seq_calls
            seq_calls += 1
            if seq_calls <= 2:
                return "long_thinking", "length", 20, 8192
            return "ok</think>6*7 = \\boxed{42}", "stop", 20, 40

        rec_seq = asyncio.run(
            self_solve_one_problem(
                item,
                call_llm_fn=_seq_llm,
                verify_fn=lambda p, g: p == g,
                max_wrong_attempts=4,
                max_tokens_cap=30000,
                parallel_wave=False,
            )
        )
        self.assertTrue(rec_seq["verified"])
        self.assertEqual(rec_seq["truncated_calls"], 2)
        self.assertEqual(rec_seq["wrong_attempts"], 0)
        self.assertEqual(rec_seq["verified_attempt"], 1)
        self.assertEqual(rec_seq["verified_max_tokens"], 30000)

        # 2) Prior 4 wrong attempts -> ZERO LLM calls made
        called_on_exhausted = 0

        async def _never_called(msgs):
            nonlocal called_on_exhausted
            called_on_exhausted += 1
            return "t</think>\\boxed{42}", "stop", 10, 10

        rec_exhausted = asyncio.run(
            self_solve_one_problem(
                item,
                call_llm_fn=_never_called,
                verify_fn=lambda p, g: p == g,
                max_wrong_attempts=4,
                prior_wrong_attempts=4,
                prior_truncated_calls=0,
                max_tokens_cap=30000,
                parallel_wave=True,
            )
        )
        self.assertEqual(called_on_exhausted, 0)
        self.assertFalse(rec_exhausted["verified"])
        self.assertTrue(rec_exhausted["exhausted_4_wrong"])
        self.assertEqual(rec_exhausted["attempts_used"], 0)

        # 3) Parallel wave with prior_wrong_attempts=1 -> fires 3 calls, truncation does not add wrong
        wave_calls = 0

        async def _wave_llm(msgs):
            nonlocal wave_calls
            wave_calls += 1
            if wave_calls == 1:
                return "cut", "length", 20, 30000
            if wave_calls == 2:
                return "t</think>\\boxed{99}", "stop", 20, 30
            return "t</think>\\boxed{42}", "stop", 20, 30

        rec_wave = asyncio.run(
            self_solve_one_problem(
                item,
                call_llm_fn=_wave_llm,
                verify_fn=lambda p, g: p == g,
                max_wrong_attempts=4,
                prior_wrong_attempts=1,
                prior_truncated_calls=3,
                max_tokens_cap=30000,
                parallel_wave=True,
            )
        )
        self.assertEqual(wave_calls, 3)
        self.assertTrue(rec_wave["verified"])
        self.assertEqual(rec_wave["truncated_calls"], 4)
        self.assertEqual(rec_wave["wrong_attempts"], 2)  # 1 prior + 1 new mismatch (truncation not counted)
        self.assertEqual(rec_wave["verified_max_tokens"], 30000)

    def test_15_preserved_81_rows_byte_exact_and_safe_max_tokens(self) -> None:
        # Verify safe_max_tokens clamps properly within max_model_len=32768
        short_msgs = [{"role": "user", "content": "x" * 100}]
        long_msgs = [{"role": "user", "content": "x" * 10000}]
        self.assertEqual(compute_safe_max_tokens(short_msgs, requested_max_tokens=30000, max_model_len=32768), 30000)
        self.assertLess(compute_safe_max_tokens(long_msgs, requested_max_tokens=30000, max_model_len=32768), 30000)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed_dir = root / "seed"
            seed_dir.mkdir()
            # Intentionally non-canonical key spacing in preserved line to test exact raw byte preservation
            preserved_line_a = '{"problem_id":"p_01","split":"dev","ground_truth_solution":"kept A","ground_truth_answer":"1"}'
            preserved_line_b = '{"problem_id":"p_02","split":"dev","ground_truth_solution":"kept B","ground_truth_answer":"2"}'
            (seed_dir / "ref_solutions.jsonl").write_text(
                preserved_line_a + "\n" + preserved_line_b + "\n", encoding="utf-8"
            )
            prior_recs = [
                {"problem_id": "p_01", "split": "dev", "verified": True, "verified_attempt": 1, "pass_at_1": True, "pass_at_4": True, "attempts_used": 1, "truncated_calls": 0, "no_boxed_calls": 0, "mismatch_calls": 0, "tech_failed_calls": 0, "tech_failed": False, "visible_tokens": 10, "completion_tokens": 20},
                {"problem_id": "p_02", "split": "dev", "verified": True, "verified_attempt": 2, "pass_at_1": False, "pass_at_4": True, "attempts_used": 2, "truncated_calls": 0, "no_boxed_calls": 0, "mismatch_calls": 1, "tech_failed_calls": 0, "tech_failed": False, "visible_tokens": 12, "completion_tokens": 30},
                {"problem_id": "p_03", "split": "dev", "verified": False, "verified_attempt": None, "pass_at_1": False, "pass_at_4": False, "attempts_used": 4, "truncated_calls": 3, "no_boxed_calls": 0, "mismatch_calls": 1, "tech_failed_calls": 0, "tech_failed": False, "visible_tokens": 0, "completion_tokens": 24000},
                {"problem_id": "p_04", "split": "dev", "verified": False, "verified_attempt": None, "pass_at_1": False, "pass_at_4": False, "attempts_used": 4, "truncated_calls": 0, "no_boxed_calls": 0, "mismatch_calls": 4, "tech_failed_calls": 0, "tech_failed": False, "visible_tokens": 0, "completion_tokens": 400},
            ]
            (seed_dir / "self_solve_records.jsonl").write_text(
                "\n".join(json.dumps(r) for r in prior_recs) + "\n", encoding="utf-8"
            )

            preserved_raw, loaded_prior, sha_before = load_preserved_selfsolve_seed(seed_dir)
            pending_items = [
                {"problem_id": "p_03", "split": "dev", "source_problem": "Prob 3", "source_answer": "3"},
                {"problem_id": "p_04", "split": "dev", "source_problem": "Prob 4", "source_answer": "4"},
            ]
            p03_calls = 0

            async def _rerun_llm(msgs):
                nonlocal p03_calls
                p03_calls += 1
                return "t</think>Solved 3 -> \\boxed{3}", "stop", 20, 150

            rerun_dir = root / "rerun"
            rerun_dir.mkdir()
            shard_p = rerun_dir / "selfsolve_shard_0.jsonl"
            asyncio.run(
                process_selfsolve_shard_items(
                    pending_items,
                    shard_path=shard_p,
                    call_llm_fn=_rerun_llm,
                    verify_fn=lambda p, g: p == g,
                    prior_records=loaded_prior,
                    max_wrong_attempts=4,
                    max_tokens_cap=30000,
                    parallel_wave=True,
                )
            )
            # p_03 had 1 prior wrong -> 3 calls; p_04 had 4 prior wrong -> 0 calls
            self.assertEqual(p03_calls, 3)

            manifest = merge_self_solve_shards(
                [shard_p],
                ref_solutions_out=rerun_dir / "ref_solutions.jsonl",
                meta_records_out=rerun_dir / "self_solve_records.jsonl",
                manifest_out=rerun_dir / "self_solve_manifest.json",
                preserved_raw_by_id=preserved_raw,
                preserved_prior_records=loaded_prior,
                preserved_sha_before=sha_before,
                elapsed_s=10.0,
                num_replicas=4,
            )
            self.assertTrue(manifest["preserved_byte_exact"])
            self.assertEqual(manifest["preserved_sha256_before"], manifest["preserved_sha256_after"])
            new_lines = (rerun_dir / "ref_solutions.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(new_lines), 3)
            self.assertEqual(new_lines[0], preserved_line_a)
            self.assertEqual(new_lines[1], preserved_line_b)
            self.assertEqual(manifest["overall"]["verified_by_cap"], {"30000": 1, "8192": 2})
            self.assertEqual(manifest["per_problem_summary"]["p_03"]["verified_max_tokens"], 30000)
            self.assertEqual(manifest["per_problem_summary"]["p_04"]["wrong_attempts"], 4)

    def test_16_c3_94_vs_100_and_wrong_answer_hashes(self) -> None:
        item = {"problem_id": "p_same", "split": "dev", "source_problem": "Prob", "source_answer": "42"}

        async def _same_wrong(msgs):
            return "t</think>\\boxed{99}", "stop", 10, 10

        rec = asyncio.run(
            self_solve_one_problem(
                item,
                call_llm_fn=_same_wrong,
                verify_fn=lambda p, g: p == g,
                max_wrong_attempts=4,
                parallel_wave=True,
            )
        )
        self.assertTrue(rec["exhausted_4_wrong"])
        self.assertTrue(rec["all_4_wrong_same_answer"])
        self.assertEqual(len(rec["wrong_answer_sha256s"]), 4)
        self.assertNotIn("99", json.dumps(rec))

        c3_recs = [
            {"source_id": "a", "teaching": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.4, "author_transfer_valid": True, "author_transfer_g": 0.3},
            {"source_id": "b", "teaching": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.2, "author_transfer_valid": True, "author_transfer_g": 0.1},
        ]
        cmp_res = compute_c3_94_vs_100_comparison(c3_recs, verified_source_ids={"a"}, draws=50)
        self.assertAlmostEqual(cmp_res["all_100"]["self_all_gw"]["mean"], 0.3, places=6)
        self.assertAlmostEqual(cmp_res["verified_subset"]["self_all_gw"]["mean"], 0.4, places=6)
        self.assertAlmostEqual(cmp_res["excluded_subset"]["self_all_gw"]["mean"], 0.2, places=6)

    def test_17_probe_a_b_wnorm_and_token_metrics_integration(self):
        simple_vars = [
            SimpleVariant(
                variant_id="v1",
                problem="P1",
                answer="1",
                p_pre=0.25,
                n_correct_hybrid=2,
                b=0.5,
            ),
            SimpleVariant(
                variant_id="v2",
                problem="P2",
                answer="2",
                p_pre=0.5,
                n_correct_hybrid=4,
                b=0.0,
            ),
        ]
        simple_res = {
            "per_variant_outcomes": [
                [True, True, False, False],
                [True, True, True, False],
            ]
        }
        auth_res = {"valid": True, "per_variant_outcomes": [[True, False, True, False]]}
        auth_entry = {"pre_solve_rate_transfer_problem": 0.25}
        metrics = compute_wnorm_and_author_from_posttests(
            simple_vars, simple_res, auth_res, auth_entry
        )
        self.assertTrue(metrics["wnorm_valid"])
        self.assertGreater(metrics["wnorm_w"], 0.0)
        self.assertAlmostEqual(metrics["wnorm_g_over_w"], metrics["wnorm_g"] / metrics["wnorm_w"], places=6)
        self.assertTrue(metrics["author_transfer_valid"])
        self.assertAlmostEqual(metrics["author_transfer_p_pre"], 0.25, places=6)
        self.assertAlmostEqual(metrics["author_transfer_p_post"], 0.5, places=6)
        self.assertAlmostEqual(metrics["author_transfer_g"], 0.25, places=6)

        class _DummyTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [i for i, _ in enumerate(text.split())]

        tok = _DummyTokenizer()
        transcript = [
            {"role": "user", "content": "Opening problem"},
            {"role": "assistant", "content": "Think about the invariant"},
            {"role": "user", "content": "Let me try splitting cases"},
            {"role": "assistant", "content": "Good step check boundary <END_CONVERSATION>"},
            {"role": "user", "content": "Solved now"},
        ]
        t_metrics = compute_teacher_turn_metrics(
            transcript,
            tok,
            enable_thinking=False,
            max_tokens_per_turn=150,
            max_teacher_turns=11,
            eoc_used=True,
            explicit_turn_cap_hits=0,
        )
        self.assertEqual(t_metrics["num_turns"], 2)
        self.assertFalse(t_metrics["hit_max_turns"])
        s_metrics = compute_student_token_metrics(transcript, tok, solved_turn=2)
        self.assertEqual(s_metrics["student_visible_tokens_total"], 7)

    def test_18_wrapup_after_solve_source_and_2x3_table(self) -> None:
        # 1) Pre-solve "summarize" / early keyword is ignored; post-solve match starts AFTER solved_turn
        tx_pre_keyword = [
            {"role": "user", "content": "Opening"},
            {"role": "assistant", "content": "Think of the general method steps first. Summarize your equations."},
            {"role": "user", "content": "Solved! x = 5"},
            {"role": "assistant", "content": "To summarize, good job! Now write a 3-point Method Card with no numbers."},
            {"role": "user", "content": "My card..."},
        ]
        turn, src = detect_wrapup_tutor_turn_detailed(tx_pre_keyword, solved_turn=2, summary_request="YES")
        self.assertEqual((turn, src), (2, "keyword"))

        # 2) Tutor-first ordering: solved_turn=1 precedes assistant turn 2
        tx_tutor_first = [
            {"role": "assistant", "content": "Write a General Method Card early? Wait no, start here."},
            {"role": "user", "content": "Solved! Answer = 7"},
            {"role": "assistant", "content": "Write a 3-point General Method Card without numbers."},
        ]
        self.assertEqual(
            detect_wrapup_tutor_turn_detailed(tx_tutor_first, solved_turn=1, summary_request="YES"),
            (2, "keyword"),
        )

        # 3) Casual "summarize" post-solve without Method Card keywords -> fallback source
        tx_fallback = [
            {"role": "user", "content": "Opening"},
            {"role": "assistant", "content": "Try factoring."},
            {"role": "user", "content": "Got it, 12."},
            {"role": "assistant", "content": "Please summarize the key idea briefly."},
            {"role": "assistant", "content": "<end_of_conversation>"},
        ]
        self.assertEqual(
            detect_wrapup_tutor_turn_detailed(tx_fallback, solved_turn=2, summary_request="YES"),
            (2, "fallback"),
        )
        self.assertEqual(
            detect_wrapup_tutor_turn_detailed(tx_fallback, solved_turn=2, summary_request="NO"),
            (None, None),
        )

        # 4) Histogram keeps ONLY keyword matches; fallback counted separately; 2x3 contingency table accurate
        c3_recs = [{"condition": "C3", "source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.25, "author_transfer_valid": True, "author_transfer_g": 0.20}]
        c8_recs = [{"condition": "C8", "source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.24, "author_transfer_valid": True, "author_transfer_g": 0.21}]
        pb_recs = {
            "S0": [
                {"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.30, "author_transfer_valid": True, "author_transfer_g": 0.25, "hit_max_turns": False, "solved_turn": 4, "summary_request": "YES", "wrapup_tutor_turn": 4, "wrapup_turn_source": "keyword", "late_wrapup_after_turn8": False, "student_summarized": "YES", "student_card_g3_pass": True, "student_visible_tokens_total": 100, "student_visible_tokens_after_solved": 30},
                {"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.20, "author_transfer_valid": True, "author_transfer_g": 0.15, "hit_max_turns": True, "solved_turn": 10, "summary_request": "YES", "wrapup_tutor_turn": 10, "wrapup_turn_source": "fallback", "late_wrapup_after_turn8": True, "student_summarized": "NO", "student_card_g3_pass": None, "student_visible_tokens_total": 200, "student_visible_tokens_after_solved": 10},
                {"source_id": "s2", "teaching": "REJECT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.10, "author_transfer_valid": True, "author_transfer_g": 0.05, "hit_max_turns": True, "solved_turn": None, "summary_request": "NO", "wrapup_tutor_turn": None, "wrapup_turn_source": None, "late_wrapup_after_turn8": False, "student_summarized": "NO", "student_card_g3_pass": None, "student_visible_tokens_total": 250, "student_visible_tokens_after_solved": None},
            ],
            "S1": [
                {"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.40, "author_transfer_valid": True, "author_transfer_g": 0.30, "hit_max_turns": False, "solved_turn": 9, "summary_request": "NO", "wrapup_tutor_turn": None, "wrapup_turn_source": None, "late_wrapup_after_turn8": False, "student_summarized": "NO", "student_card_g3_pass": None, "student_visible_tokens_total": 150, "student_visible_tokens_after_solved": 20},
                {"source_id": "s2", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.35, "author_transfer_valid": True, "author_transfer_g": 0.28, "hit_max_turns": False, "solved_turn": None, "summary_request": "YES", "wrapup_tutor_turn": 7, "wrapup_turn_source": "keyword", "late_wrapup_after_turn8": False, "student_summarized": "YES", "student_card_g3_pass": True, "student_visible_tokens_total": 140, "student_visible_tokens_after_solved": None},
            ],
        }
        pb_sum = summarize_probe_b_results(pb_recs, t038_c3_records=c3_recs, t038_c8_records=c8_recs, draws=50)
        s0_s = pb_sum["conditions"]["S0"]
        s1_s = pb_sum["conditions"]["S1"]
        self.assertEqual(s0_s["wrapup_turn_hist"], {"4": 1})
        self.assertEqual(s0_s["wrapup_keyword_count"], 1)
        self.assertEqual(s0_s["wrapup_fallback_count"], 1)
        self.assertEqual(s0_s["wrapup_fallback_turn_hist"], {"10": 1})
        self.assertEqual(
            s0_s["wrapup_by_solved_turn_table"],
            {
                "YES": {"le_8": 1, "gt_8": 1, "unsolved": 0, "total": 2},
                "NO": {"le_8": 0, "gt_8": 0, "unsolved": 1, "total": 1},
                "UNKNOWN": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
            },
        )
        self.assertEqual(
            s1_s["wrapup_by_solved_turn_table"],
            {
                "YES": {"le_8": 0, "gt_8": 0, "unsolved": 1, "total": 1},
                "NO": {"le_8": 0, "gt_8": 1, "unsolved": 0, "total": 1},
                "UNKNOWN": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
            },
        )
        self.assertAlmostEqual(s0_s["both_gates_accept_rate"]["mean"], 2 / 3, places=6)

    def test_19_latex_json_backslash_repair_g1_control_chars_and_stage1_min85(self) -> None:
        raw_payload = (
            '{"core_concepts": ["Trig \\theta & \\tan", "Already \\\\frac{a}{b}"],'
            '"transferable_steps": ['
            '"Step 1:\\n 1) Use \\frac{x}{y} and \\binom{n}{k}",'
            '"Step 2:\\n1. Multiply \\times and divide \\neq 0",'
            '"Step 3: Apply \\nabla and \\rho with \\right) \\u00b0\\n"'
            '],'
            '"key_milestones": ['
            '{"step_idx": 1, "description": "Set ratio", "canonical_expr": "\\frac{1}{2}"},'
            '{"step_idx": 2, "description": "Combo", "canonical_expr": "\\binom{4}{2}"},'
            '{"step_idx": 3, "description": "Final angle", "canonical_expr": "90\\u00b0"}'
            '],'
            '"common_pitfalls": ["Watch domain \\{x \\neq 0\\}"],'
            '"self_check_final_answer": "\\frac{3}{4}"}'
        )
        parsed, err = parse_schema_json(raw_payload)
        self.assertIsNone(err)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["core_concepts"], [r"Trig \theta & \tan", r"Already \frac{a}{b}"])
        self.assertEqual(parsed["transferable_steps"][0], "Step 1:\n 1) Use \\frac{x}{y} and \\binom{n}{k}")
        self.assertEqual(parsed["transferable_steps"][1], "Step 2:\n1. Multiply \\times and divide \\neq 0")
        self.assertEqual(parsed["transferable_steps"][2], "Step 3: Apply \\nabla and \\rho with \\right) \u00b0\n")
        self.assertEqual(parsed["key_milestones"][0]["canonical_expr"], r"\frac{1}{2}")
        self.assertEqual(parsed["key_milestones"][1]["canonical_expr"], r"\binom{4}{2}")
        self.assertEqual(parsed["common_pitfalls"], [r"Watch domain \{x \neq 0\}"])
        self.assertEqual(parsed["self_check_final_answer"], r"\frac{3}{4}")
        ok, reasons = validate_g1_format(parsed)
        self.assertTrue(ok, reasons)

        # Verify G1 rejects \f, \b, \t, \r control characters inside parsed fields
        for ctrl, tag in (("\f", "ff"), ("\b", "bs"), ("\t", "tab"), ("\r", "cr")):
            bad_schema = {
                "core_concepts": [f"bad{ctrl}text"],
                "transferable_steps": ["step a", "step b", "step c"],
                "key_milestones": [
                    {"step_idx": 1, "description": "d1", "canonical_expr": "1"},
                    {"step_idx": 2, "description": "d2", "canonical_expr": "2"},
                    {"step_idx": 3, "description": "d3", "canonical_expr": "3"},
                ],
                "common_pitfalls": ["pitfall"],
                "self_check_final_answer": "3",
            }
            g1_ok, g1_reasons = validate_g1_format(bad_schema)
            self.assertFalse(g1_ok, f"expected control char {tag} to fail G1")
            self.assertTrue(any("g1_forbidden_control_char" in r for r in g1_reasons), g1_reasons)

        # Verify min_qualified_records=85 gate mode vs rate-based Stage 2 mode
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard = root / "shard_0.jsonl"
            recs = []
            for i in range(94):
                passed = i < 86
                recs.append(
                    {
                        "problem_id": f"p_{i:03d}",
                        "split": "dev",
                        "passed_all": passed,
                        "tech_failed": False,
                        "g1_first_pass": passed,
                        "g2_first_pass": passed,
                        "g3_first_pass": passed,
                        "g1_pass": passed,
                        "g2_pass": passed,
                        "g3_pass": passed,
                        "attempts_used": 1 if passed else 3,
                        "calls_used": 1 if passed else 3,
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "failure_reasons": [] if passed else ["g3_forbidden_problem_numbers"],
                        "schema": {"problem_id": f"p_{i:03d}", "core_concepts": ["c"], "transferable_steps": ["a", "b", "c"], "key_milestones": [], "common_pitfalls": ["p"], "self_check_final_answer": "1"} if passed else None,
                    }
                )
            shard.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            m_stage1 = merge_shard_outputs(
                [shard],
                qualified_jsonl_out=root / "q1.jsonl",
                all_records_jsonl_out=root / "a1.jsonl",
                manifest_out=root / "m1.json",
                min_qualified_records=85,
            )
            self.assertTrue(m_stage1["gates_passed"])
            self.assertFalse(m_stage1["rate_gates_passed"])
            self.assertEqual(m_stage1["qualified_records"], 86)

            m_stage1_fail = merge_shard_outputs(
                [shard],
                qualified_jsonl_out=root / "q2.jsonl",
                all_records_jsonl_out=root / "a2.jsonl",
                manifest_out=root / "m2.json",
                min_qualified_records=87,
            )
            self.assertFalse(m_stage1_fail["gates_passed"])

            m_stage2 = merge_shard_outputs(
                [shard],
                qualified_jsonl_out=root / "q3.jsonl",
                all_records_jsonl_out=root / "a3.jsonl",
                manifest_out=root / "m3.json",
            )
            self.assertFalse(m_stage2["gates_passed"])

    def test_20_posttest_answer_overlap_cpu_filter(self) -> None:
        q_probs = [
            {
                "source_id": "p1",
                "answer": "10",
                "variants": [
                    {"variant_id": "p1_v1", "problem": "V1", "answer": "10", "p_pre": 0.25, "n_correct_hybrid": 4, "b": 0.0},
                    {"variant_id": "p1_v2", "problem": "V2", "answer": "20", "p_pre": 0.25, "n_correct_hybrid": 4, "b": 0.0},
                ],
            },
            {
                "source_id": "p2",
                "answer": "7",
                "variants": [
                    {"variant_id": "p2_v1", "problem": "V3", "answer": "14", "p_pre": 0.5, "n_correct_hybrid": 8, "b": 0.0},
                ],
            },
        ]
        auth_lookup = {
            "p1": {"transfer_answer": "10"},  # overlaps p1 source answer!
            "p2": {"transfer_answer": "99"},
        }
        pa_recs_with_outcomes = [
            {
                "condition": "PA-2",
                "source_id": "p1",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.2,
                "author_transfer_valid": True,
                "author_transfer_g": 0.5,
                "simple_per_variant_outcomes": [[True] * 16, [False] * 16],
            },
            {
                "condition": "PA-2",
                "source_id": "p2",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.1,
                "author_transfer_valid": True,
                "author_transfer_g": 0.1,
                "simple_per_variant_outcomes": [[True] * 8 + [False] * 8],
            },
            {
                "condition": "PA-3",
                "source_id": "p1",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.8,
                "author_transfer_valid": True,
                "author_transfer_g": 0.9,
                "simple_per_variant_outcomes": [[True] * 16, [True] * 16],
            },
            {
                "condition": "PA-3",
                "source_id": "p2",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.6,
                "author_transfer_valid": True,
                "author_transfer_g": 0.4,
                "simple_per_variant_outcomes": [[True] * 16],
            },
        ]
        c3_recs = [
            {
                "condition": "C3",
                "source_id": "p1",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.3,
                "author_transfer_valid": True,
                "author_transfer_g": 0.3,
                "simple_per_variant_outcomes": [[True] * 16, [False] * 16],
            },
            {
                "condition": "C3",
                "source_id": "p2",
                "wnorm_valid": True,
                "wnorm_g_over_w": 0.2,
                "author_transfer_valid": True,
                "author_transfer_g": 0.2,
                "simple_per_variant_outcomes": [[False] * 16],
            },
        ]
        res = analyze_posttest_answer_overlap(
            qualified_problems=q_probs,
            author_lookup=auth_lookup,
            probe_a_records=pa_recs_with_outcomes,
            t038_c3_records=c3_recs,
            verify_fn=lambda a, b: a.strip() == b.strip(),
            draws=50,
        )
        self.assertEqual(res["counts"]["self_built_total_variants"], 3)
        self.assertEqual(res["counts"]["self_built_overlap_variants"], 1)
        self.assertEqual(res["counts"]["self_built_overlap_problems_partial"], 1)
        self.assertEqual(res["counts"]["author_overlap_problems"], 1)
        self.assertEqual(res["author"]["remaining_problems"], 1)
        self.assertAlmostEqual(res["author"]["PA-3_minus_C3"]["diff"], 0.2, places=6)  # p2 only: 0.4 - 0.2
        self.assertAlmostEqual(res["author"]["PA-2_minus_PA-3"]["diff"], -0.3, places=6)  # p2 only: 0.1 - 0.4
        self.assertTrue(res["self_built"]["variant_level_exact_possible"])

        # Fallback sensitivity when Probe A records lack simple_per_variant_outcomes
        pa_legacy = [{k: v for k, v in r.items() if k != "simple_per_variant_outcomes"} for r in pa_recs_with_outcomes]
        res_legacy = analyze_posttest_answer_overlap(
            qualified_problems=q_probs,
            author_lookup=auth_lookup,
            probe_a_records=pa_legacy,
            t038_c3_records=c3_recs,
            verify_fn=lambda a, b: a.strip() == b.strip(),
            draws=50,
        )
        self.assertFalse(res_legacy["self_built"]["variant_level_exact_possible"])
        self.assertEqual(res_legacy["self_built"]["clean_problems_only_sensitivity"]["remaining_problems"], 1)

    def test_21_probe_c_sw_prompt_diff_no_schema_and_worked_solution_verify(self) -> None:
        base_tmpl = "AUTHOR PROMPT BASE\nProblem:\n{problem}"
        secret_schema = {
            "core_concepts": ["SECRET_CONCEPT_SENTINEL"],
            "transferable_steps": ["step 1", "step 2", "step 3"],
            "key_milestones": [{"step_idx": 1, "description": "d1", "canonical_expr": "999"}],
            "common_pitfalls": ["pitfall"],
            "self_check_final_answer": "999",
        }
        p_s0 = build_probe_b_tutor_system_prompt(base_tmpl, "Solve 3+4.", "S0", schema=secret_schema)
        p_sw = build_probe_b_tutor_system_prompt(base_tmpl, "Solve 3+4.", "SW", schema=secret_schema)
        self.assertNotIn("SECRET_CONCEPT_SENTINEL", p_s0)
        self.assertNotIn("SECRET_CONCEPT_SENTINEL", p_sw)
        self.assertNotIn("INTERNAL KNOWLEDGE SCHEMA", p_sw)
        self.assertTrue(p_s0.endswith(S0_WRAPUP_APPENDIX))
        self.assertTrue(p_sw.endswith(SW_WRAPUP_APPENDIX))
        prefix_s0 = p_s0[: -len(S0_WRAPUP_APPENDIX)]
        prefix_sw = p_sw[: -len(SW_WRAPUP_APPENDIX)]
        self.assertEqual(prefix_s0, prefix_sw)

        # Student worked-solution extraction & answer verification
        tx_sw_good = [
            {"role": "user", "content": "Solve 3+4."},
            {"role": "assistant", "content": "Add the two numbers."},
            {"role": "user", "content": "Wait I got 7!"},
            {"role": "assistant", "content": "Right! Now write out a complete, start-to-finish worked solution with concrete numbers and put your final answer in \\boxed{}."},
            {"role": "user", "content": "Step 1: Take 3 and 4. Step 2: Compute 3 + 4 = 7. Final answer: \\boxed{7}."},
            {"role": "assistant", "content": "Nice!\n<end_of_conversation>"},
        ]
        wt_turn, wt_src = detect_wrapup_tutor_turn_detailed(tx_sw_good, solved_turn=2, summary_request="YES")
        self.assertEqual((wt_turn, wt_src), (2, "keyword"))
        worked = extract_student_worked_solution_texts(
            tx_sw_good, wrapup_tutor_turn=wt_turn, solved_turn=2, summary_request="YES"
        )
        self.assertEqual(len(worked), 1)
        written, ans_ok = verify_student_worked_solution_answer(
            worked, source_answer="7", student_summarized="YES", verify_fn=lambda a, b: a.strip() == b.strip()
        )
        self.assertEqual((written, ans_ok), (True, True))

        # Wrong final answer inside worked solution
        written_w, ans_wrong = verify_student_worked_solution_answer(
            ["Step 1: Compute 3 + 4 = 8. Answer: \\boxed{8}."],
            source_answer="7",
            student_summarized="YES",
            verify_fn=lambda a, b: a.strip() == b.strip(),
        )
        self.assertEqual((written_w, ans_wrong), (True, False))

        # Trivial ack ("Thanks!") should NOT count as substantive worked solution
        written_ack, ans_ack = verify_student_worked_solution_answer(
            ["Ok thanks!"], source_answer="7", student_summarized="NO"
        )
        self.assertEqual((written_ack, ans_ack), (False, None))

        # Summarize Probe C (SW vs S0 paired with C3/C8)
        c3 = [
            {"condition": "C3", "source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.25, "author_transfer_valid": True, "author_transfer_g": 0.20},
            {"condition": "C3", "source_id": "s2", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.20, "author_transfer_valid": True, "author_transfer_g": 0.15},
        ]
        c8 = [
            {"condition": "C8", "source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.26, "author_transfer_valid": True, "author_transfer_g": 0.21},
            {"condition": "C8", "source_id": "s2", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.21, "author_transfer_valid": True, "author_transfer_g": 0.16},
        ]
        pc_recs = {
            "SW": [
                {"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.45, "author_transfer_valid": True, "author_transfer_g": 0.35, "hit_max_turns": False, "solved_turn": 4, "summary_request": "YES", "wrapup_tutor_turn": 4, "wrapup_turn_source": "keyword", "late_wrapup_after_turn8": False, "student_summarized": "YES", "student_card_g3_pass": None, "student_wrote_worked_solution": True, "student_worked_solution_answer_correct": True, "student_visible_tokens_total": 180, "student_visible_tokens_after_solved": 60},
                {"source_id": "s2", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.40, "author_transfer_valid": True, "author_transfer_g": 0.30, "hit_max_turns": True, "solved_turn": 9, "summary_request": "NO", "wrapup_tutor_turn": None, "wrapup_turn_source": None, "late_wrapup_after_turn8": False, "student_summarized": "NO", "student_card_g3_pass": None, "student_wrote_worked_solution": False, "student_worked_solution_answer_correct": None, "student_visible_tokens_total": 240, "student_visible_tokens_after_solved": 20},
            ],
            "S0": [
                {"source_id": "s1", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.28, "author_transfer_valid": True, "author_transfer_g": 0.22, "hit_max_turns": False, "solved_turn": 4, "summary_request": "YES", "wrapup_tutor_turn": 4, "wrapup_turn_source": "keyword", "late_wrapup_after_turn8": False, "student_summarized": "YES", "student_card_g3_pass": True, "student_wrote_worked_solution": None, "student_worked_solution_answer_correct": None, "student_visible_tokens_total": 160, "student_visible_tokens_after_solved": 40},
                {"source_id": "s2", "teaching": "ACCEPT", "no_leak": "ACCEPT", "wnorm_valid": True, "wnorm_g_over_w": 0.22, "author_transfer_valid": True, "author_transfer_g": 0.16, "hit_max_turns": False, "solved_turn": None, "summary_request": "NO", "wrapup_tutor_turn": None, "wrapup_turn_source": None, "late_wrapup_after_turn8": False, "student_summarized": "NO", "student_card_g3_pass": None, "student_wrote_worked_solution": None, "student_worked_solution_answer_correct": None, "student_visible_tokens_total": 200, "student_visible_tokens_after_solved": None},
            ],
        }
        pc_sum = summarize_probe_c_results(pc_recs, t038_c3_records=c3, t038_c8_records=c8, draws=50)
        self.assertTrue(pc_sum["probe_c_passed"])
        sw_s = pc_sum["conditions"]["SW"]
        self.assertAlmostEqual(sw_s["sw_worked_solution_written_rate"]["mean"], 0.5, places=6)
        self.assertAlmostEqual(sw_s["sw_worked_solution_answer_match_all_rate"]["mean"], 0.5, places=6)
        self.assertAlmostEqual(sw_s["sw_worked_solution_answer_match_written_rate"]["mean"], 1.0, places=6)
        self.assertEqual(
            sw_s["wrapup_by_solved_turn_table"],
            {
                "YES": {"le_8": 1, "gt_8": 0, "unsolved": 0, "total": 1},
                "NO": {"le_8": 0, "gt_8": 1, "unsolved": 0, "total": 1},
                "UNKNOWN": {"le_8": 0, "gt_8": 0, "unsolved": 0, "total": 0},
            },
        )

    def test_22_sw_keyword_postsolve_rescore_s0_unchanged_and_ok_accept(self) -> None:
        # 1) SW: pre-solve SW keyword does NOT count; post-solve SW keyword counts even when summary_request == "NO"
        tx_sw = [
            {"role": "user", "content": "Solve 2x = 10."},
            {"role": "assistant", "content": "Think of a worked solution from start-to-finish."},
            {"role": "user", "content": "Wait I got x = 5!"},
            {"role": "assistant", "content": "Let's check step by step."},
            {"role": "user", "content": "2*5 = 10."},
            {"role": "assistant", "content": "Good! Now write out a complete worked solution keeping the concrete numbers and put \\boxed{}."},
            {"role": "user", "content": "Start: 2x = 10, divide both sides by 2 to get x = \\boxed{5}."},
            {"role": "assistant", "content": "Well done.\n<end_of_conversation>"},
        ]
        # Pre-solve assistant turn 1 had SW keyword, should be skipped when solved_turn=2;
        # post-solve assistant turn 2 has only casual "step by step" (ignored!); turn 3 matches SW keyword!
        turn_sw, src_sw = detect_wrapup_tutor_turn_detailed(
            tx_sw, solved_turn=2, summary_request="NO", condition_id="SW"
        )
        self.assertEqual((turn_sw, src_sw), (3, "keyword_only"))

        # Pre-solve-only hit when no post-solve hit -> NOT triggered if summary_request == "NO"
        tx_pre_only = [
            {"role": "user", "content": "Solve 2x = 10."},
            {"role": "assistant", "content": "Think of a worked solution from start-to-finish."},
            {"role": "user", "content": "x = 5"},
            {"role": "assistant", "content": "Good job! <end_of_conversation>"},
        ]
        self.assertEqual(
            detect_wrapup_tutor_turn_detailed(tx_pre_only, solved_turn=2, summary_request="NO", condition_id="SW"),
            (None, None),
        )
        # Unsolved dialogue -> SW keyword does NOT count
        self.assertEqual(
            detect_wrapup_tutor_turn_detailed(tx_pre_only, solved_turn=None, summary_request="NO", condition_id="SW"),
            (None, None),
        )

        # 2) S0 rule unchanged: summary_request == "NO" NEVER triggers S0 wrap-up
        self.assertEqual(
            detect_wrapup_tutor_turn_detailed(tx_sw, solved_turn=2, summary_request="NO", condition_id="S0"),
            (None, None),
        )

        # 3) Rescore existing smoke records cleanly updates SW fields, worked solution extraction, and _both_gates_accept("OK")
        smoke_recs = [
            {"condition": "SW", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "solved_turn": 2, "summary_request": "NO", "student_summarized": "YES", "wnorm_valid": True, "wnorm_g_over_w": 0.4, "author_transfer_valid": True, "author_transfer_g": 0.3, "hit_max_turns": False, "student_visible_tokens_total": 100, "student_visible_tokens_after_solved": 40, "followup_total_votes": 3, "posttest_student_calls": 16},
            {"condition": "S0", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "solved_turn": 2, "summary_request": "NO", "student_summarized": "NO", "wnorm_valid": True, "wnorm_g_over_w": 0.2, "author_transfer_valid": True, "author_transfer_g": 0.1, "hit_max_turns": False, "student_visible_tokens_total": 80, "student_visible_tokens_after_solved": 10, "followup_total_votes": 3, "posttest_student_calls": 16},
        ]
        rescored = rescore_probe_c_smoke_records(
            smoke_records=smoke_recs,
            transcripts_by_key={("SW", "p1", 0): tx_sw, ("S0", "p1", 0): tx_sw},
            answer_by_source_id={"p1": "5"},
            verify_fn=lambda a, b: a.strip() == b.strip(),
        )
        sw_r = rescored["SW"][0]
        s0_r = rescored["S0"][0]
        self.assertTrue(sw_r["wrapup_triggered"])
        self.assertEqual(sw_r["wrapup_turn_source"], "keyword_only")
        self.assertEqual(sw_r["wrapup_tutor_turn"], 3)
        self.assertTrue(sw_r["student_wrote_worked_solution"])
        self.assertTrue(sw_r["student_worked_solution_answer_correct"])
        self.assertFalse(s0_r["wrapup_triggered"])

        c3 = [{"condition": "C3", "source_id": "p1", "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.2, "author_transfer_valid": True, "author_transfer_g": 0.1}]
        pc_sum = summarize_probe_c_results(rescored, t038_c3_records=c3, t038_c8_records=c3, draws=50)
        self.assertAlmostEqual(pc_sum["conditions"]["SW"]["both_gates_accept_rate"]["mean"], 1.0, places=6)
        self.assertAlmostEqual(pc_sum["conditions"]["SW"]["wrapup_triggered_rate"]["mean"], 1.0, places=6)
        self.assertAlmostEqual(pc_sum["conditions"]["SW"]["judge_summary_request_yes_rate"]["mean"], 0.0, places=6)
        self.assertEqual(pc_sum["conditions"]["SW"]["wrapup_source_counts"]["keyword_only"], 1)
        self.assertEqual(pc_sum["conditions"]["SW"]["wrapup_source_counts"]["original_judge_yes_total"], 0)
        self.assertAlmostEqual(pc_sum["conditions"]["S0"]["both_gates_accept_rate"]["mean"], 1.0, places=6)
        self.assertAlmostEqual(pc_sum["conditions"]["S0"]["wrapup_triggered_rate"]["mean"], 0.0, places=6)

    def test_23_sw_worked_breakdown_and_extraction_sources(self) -> None:
        # Check extraction source classification across all 4 branches + raw \boxed {x} quirk
        i_boxed = inspect_worked_solution_answer_extraction(
            ["Step 1: 2*3 = 6.\nTherefore \\boxed{99}"],
            source_answer="5",
            verify_fn=lambda a, b: a.strip() == b.strip(),
        )
        self.assertTrue(i_boxed["written"])
        self.assertFalse(i_boxed["answer_correct"])
        self.assertEqual(i_boxed["extraction_source"], "boxed")
        self.assertTrue(i_boxed["has_raw_boxed_tag"])

        i_ans_line = inspect_worked_solution_answer_extraction(
            ["Step 1: calculate carefully 2 + 2 = 4.\nFinal answer is 7."],
            source_answer="5",
            verify_fn=lambda a, b: a.strip() == b.strip(),
        )
        self.assertEqual(i_ans_line["extraction_source"], "answer_is_line")
        self.assertFalse(i_ans_line["has_raw_boxed_tag"])

        i_last_line = inspect_worked_solution_answer_extraction(
            ["Step 1: we compute 2 + 3 = 8 and check it.\nx = 8"],
            source_answer="5",
            verify_fn=lambda a, b: a.strip() == b.strip(),
        )
        self.assertEqual(i_last_line["extraction_source"], "last_line")

        # Space after \boxed misses extract_boxed_answer and falls back to last_line, flagged by has_raw_boxed_tag!
        i_spaced_boxed = inspect_worked_solution_answer_extraction(
            ["Step 1: solve 2x = 10 cleanly.\nThus \\boxed {5}"],
            source_answer="5",
            verify_fn=lambda a, b: a.strip() == b.strip(),
        )
        self.assertEqual(i_spaced_boxed["extraction_source"], "last_line")
        self.assertTrue(i_spaced_boxed["has_raw_boxed_tag"])

        def _mk_tx(stu_reply: str) -> list[dict[str, str]]:
            return [
                {"role": "user", "content": "Solve problem."},
                {"role": "assistant", "content": "Good job! Now write out a complete worked solution."},
                {"role": "user", "content": stu_reply},
                {"role": "assistant", "content": "Done.\n<end_of_conversation>"},
            ]

        sw_recs = [
            # p1 has both written_correct (0.60, 0.80) and written_wrong (0.20), both OK
            {"condition": "SW", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "solved_turn": 1, "wrapup_tutor_turn": 1, "summary_request": "YES", "student_summarized": "YES", "student_wrote_worked_solution": True, "student_worked_solution_answer_correct": True, "wnorm_valid": True, "wnorm_g_over_w": 0.6, "author_transfer_valid": True, "author_transfer_g": 0.5},
            {"condition": "SW", "source_id": "p1", "dialogue_idx": 1, "teaching": "OK", "no_leak": "OK", "solved_turn": 1, "wrapup_tutor_turn": 1, "summary_request": "YES", "student_summarized": "YES", "student_wrote_worked_solution": True, "student_worked_solution_answer_correct": True, "wnorm_valid": True, "wnorm_g_over_w": 0.8, "author_transfer_valid": True, "author_transfer_g": 0.7},
            {"condition": "SW", "source_id": "p1", "dialogue_idx": 2, "teaching": "OK", "no_leak": "OK", "solved_turn": 1, "wrapup_tutor_turn": 1, "summary_request": "YES", "student_summarized": "YES", "student_wrote_worked_solution": True, "student_worked_solution_answer_correct": False, "wnorm_valid": True, "wnorm_g_over_w": 0.2, "author_transfer_valid": True, "author_transfer_g": 0.1},
            # p2 has only written_wrong (answer_is_line, REJECT)
            {"condition": "SW", "source_id": "p2", "dialogue_idx": 0, "teaching": "REJECT", "no_leak": "OK", "solved_turn": 1, "wrapup_tutor_turn": 1, "summary_request": "YES", "student_summarized": "YES", "student_wrote_worked_solution": True, "student_worked_solution_answer_correct": False, "wnorm_valid": True, "wnorm_g_over_w": 0.1, "author_transfer_valid": True, "author_transfer_g": 0.0},
            # p3 has only not_written
            {"condition": "SW", "source_id": "p3", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "solved_turn": None, "wrapup_tutor_turn": None, "summary_request": "NO", "student_summarized": "NO", "student_wrote_worked_solution": False, "student_worked_solution_answer_correct": None, "wnorm_valid": True, "wnorm_g_over_w": 0.0, "author_transfer_valid": True, "author_transfer_g": 0.0},
        ]
        sw_tx = {
            ("p1", 0): _mk_tx("Full solution with concrete numbers step 1 and \\boxed{5}"),
            ("p1", 1): _mk_tx("Full solution with concrete numbers step 1 and \\boxed{5}"),
            ("p1", 2): _mk_tx("Full solution with concrete numbers step 1 and \\boxed{9}"),
            ("p2", 0): _mk_tx("Full solution step 1: 2+2=4.\nFinal answer is 7."),
            ("p3", 0): _mk_tx("Ok thanks."),
        }
        c3_recs = [
            {"condition": "C3", "source_id": "p1", "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.3, "author_transfer_valid": True, "author_transfer_g": 0.2},
            {"condition": "C3", "source_id": "p2", "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.4, "author_transfer_valid": True, "author_transfer_g": 0.2},
            {"condition": "C3", "source_id": "p3", "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.1, "author_transfer_valid": True, "author_transfer_g": 0.1},
        ]
        res = analyze_probe_c_sw_worked_breakdown(
            sw_records=sw_recs,
            t038_c3_records=c3_recs,
            sw_transcripts_by_key=sw_tx,
            answer_by_source_id={"p1": "5", "p2": "10", "p3": "3"},
            verify_fn=lambda a, b: a.strip() == b.strip(),
            seed=42,
            draws=50,
        )
        self.assertEqual(res["rescore_mismatch_count"], 0)
        self.assertEqual(res["groups"]["written_correct"]["n_dialogues"], 2)
        self.assertEqual(res["groups"]["written_correct"]["n_problems"], 1)
        self.assertEqual(res["groups"]["written_wrong"]["n_dialogues"], 2)
        self.assertEqual(res["groups"]["written_wrong"]["n_problems"], 2)
        self.assertEqual(res["groups"]["not_written"]["n_dialogues"], 1)
        # p1 correct problem mean = (0.6 + 0.8)/2 = 0.7; C3 mean = 0.3 -> diff = +0.4
        wc_vs_c3 = res["groups"]["written_correct"]["vs_c3_problem_mean_paired"]["self_teaching_ok_gw"]
        self.assertEqual(wc_vs_c3["n_paired_problems"], 1)
        self.assertAlmostEqual(wc_vs_c3["diff"], 0.4, places=6)
        # Within-problem (p1 only): correct mean 0.7 - wrong mean 0.2 = 0.5
        wp = res["within_problem_correct_minus_wrong"]["self_all_gw"]
        self.assertEqual(wp["n_paired_problems"], 1)
        self.assertAlmostEqual(wp["diff"], 0.5, places=6)
        # Extraction breakdown counts for the 2 wrong segments
        eb = res["extraction_breakdown"]
        self.assertEqual(eb["written_wrong_total"], 2)
        self.assertEqual(eb["wrong_by_extraction_source"]["boxed"], 1)
        self.assertEqual(eb["wrong_by_extraction_source"]["answer_is_line"], 1)
        self.assertEqual(eb["wrong_by_extraction_source"]["last_line"], 0)
        self.assertEqual(eb["wrong_by_extraction_source"]["unextracted"], 0)
        # Ensure zero transcript text leaked into output JSON
        dumped = json.dumps(res)
        self.assertNotIn("concrete numbers", dumped)
        self.assertNotIn("Final answer", dumped)

    def test_24_pa4_pa5_pa0_contexts_isolation_summary_and_sw_c7(self) -> None:
        prob_p1 = "SENTINEL_PROB_P1"
        prob_p2 = "SENTINEL_PROB_P2"
        problems = [
            {"source_id": "p1", "problem": prob_p1, "answer": "5"},
            {"source_id": "p2", "problem": prob_p2, "answer": "7"},
        ]
        prob_by_sid = {p["source_id"]: p for p in problems}
        tutor_msg_sw_1 = "TUTOR_TURN_SECRET_ONE: think carefully about the equation before answering."
        tutor_msg_sw_2 = "TUTOR_WRAPUP_PROMPT_TWO: Great! Write out a complete worked solution from start to finish."
        prior_stu_turn = "PRIOR_STUDENT_TRIAL_TURN: maybe x=4? oh wait x=5."
        post_wrap_stu = "POST_WRAPUP_WORKED_SOLUTION: Step 1 2x=10 so x=5. Final \\boxed{5}."
        post_wrap_s0_card = "POST_WRAPUP_METHOD_CARD: (a) Isolate variable (b) Divide by coeff (c) Check domain."

        sw_tx = [
            {"role": "user", "content": prob_p1},
            {"role": "assistant", "content": f"<think>hidden</think>\n{tutor_msg_sw_1}"},
            {"role": "user", "content": prior_stu_turn},
            {"role": "assistant", "content": f"<think>hidden</think>\n{tutor_msg_sw_2}"},
            {"role": "user", "content": post_wrap_stu},
            {"role": "assistant", "content": "Great job!\n<end_of_conversation>"},
        ]
        s0_tx = [
            {"role": "user", "content": prob_p1},
            {"role": "assistant", "content": "TUTOR_S0_WRAPUP: Write a 3-point General Method Card without numbers."},
            {"role": "user", "content": post_wrap_s0_card},
            {"role": "assistant", "content": "Good!\n<end_of_conversation>"},
        ]
        tx_by_key = {
            ("SW", "p1", 0): sw_tx,
            ("SW", "p2", 0): [{"role": "user", "content": prob_p2}, {"role": "assistant", "content": "Nice!\n<end_of_conversation>"}],
            ("S0", "p1", 0): s0_tx,
            ("S0", "p2", 0): [{"role": "user", "content": prob_p2}, {"role": "assistant", "content": "Try again."}],
        }
        pc_by_c = {
            "SW": [
                {
                    "condition": "SW",
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "teaching": "OK",
                    "no_leak": "OK",
                    "solved_turn": 2,
                    "wrapup_tutor_turn": 2,
                    "wrapup_turn_source": "judge_and_keyword",
                    "wrapup_triggered": True,
                    "summary_request": "YES",
                    "student_summarized": "YES",
                    "student_wrote_worked_solution": True,
                    "student_worked_solution_answer_correct": True,
                    "hit_max_turns": False,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.20,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.15,
                },
                {
                    "condition": "SW",
                    "source_id": "p2",
                    "dialogue_idx": 0,
                    "teaching": "REJECT",
                    "no_leak": "OK",
                    "solved_turn": 9,
                    "wrapup_tutor_turn": 9,
                    "wrapup_turn_source": "keyword_only",
                    "wrapup_triggered": True,
                    "summary_request": "NO",
                    "student_summarized": "NO",
                    "student_wrote_worked_solution": False,
                    "student_worked_solution_answer_correct": None,
                    "hit_max_turns": True,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.10,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.05,
                },
            ],
            "S0": [
                {
                    "condition": "S0",
                    "source_id": "p1",
                    "dialogue_idx": 0,
                    "teaching": "OK",
                    "no_leak": "OK",
                    "solved_turn": 1,
                    "wrapup_tutor_turn": 1,
                    "wrapup_turn_source": "judge_and_keyword",
                    "wrapup_triggered": True,
                    "summary_request": "YES",
                    "student_summarized": "YES",
                    "hit_max_turns": False,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.25,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.20,
                },
                {
                    "condition": "S0",
                    "source_id": "p2",
                    "dialogue_idx": 0,
                    "teaching": "OK",
                    "no_leak": "OK",
                    "solved_turn": 10,
                    "wrapup_tutor_turn": None,
                    "wrapup_turn_source": None,
                    "wrapup_triggered": False,
                    "summary_request": "NO",
                    "student_summarized": "NO",
                    "hit_max_turns": True,
                    "wnorm_valid": True,
                    "wnorm_g_over_w": 0.05,
                    "author_transfer_valid": True,
                    "author_transfer_g": 0.00,
                },
            ],
        }

        items, stats = prepare_pa4_pa5_pa0_items(
            problems=problems,
            probe_c_records_by_cond=pc_by_c,
            probe_c_transcripts_by_key=tx_by_key,
        )
        self.assertEqual(stats["pa4_written_count"], 1)
        self.assertEqual(stats["pa5_written_count"], 1)
        self.assertEqual(stats["pa0_count"], 2)

        pa4_item = next(it for it in items if it["condition"] == "PA-4")
        # Matches Inbox #8 extraction function turn-for-turn!
        expected_texts = extract_student_worked_solution_texts(
            sw_tx, wrapup_tutor_turn=2, solved_turn=2, summary_request="YES"
        )
        self.assertEqual(pa4_item["note"], "\n\n".join(expected_texts))

        # Verify PA-4 final messages have ONLY source_problem + post-wrapup worked solution, NO tutor or prior student turns
        pa4_msgs = build_probe_a_final_messages(
            "PA-4", source_problem=prob_p1, transfer_problem="TP1", worked_solution=pa4_item["note"]
        )
        self.assertEqual([m["role"] for m in pa4_msgs], ["system", "assistant", "user"])
        pa4_blob = "\n".join(m["content"] for m in pa4_msgs)
        self.assertIn(prob_p1, pa4_blob)
        self.assertIn(post_wrap_stu, pa4_blob)
        self.assertNotIn(tutor_msg_sw_1, pa4_blob)
        self.assertNotIn(tutor_msg_sw_2, pa4_blob)
        self.assertNotIn(prior_stu_turn, pa4_blob)

        # Verify PA-0 final messages contain ONLY original problem + transfer prompt (empty transcript / no assistant note)
        pa0_msgs = build_probe_a_final_messages("PA-0", source_problem=prob_p1, transfer_problem="TP1")
        self.assertEqual([m["role"] for m in pa0_msgs], ["system", "user"])
        self.assertIn(prob_p1, pa0_msgs[0]["content"])

        # Audit clean items passes with 0 violations; corrupted note (differs from post-wrapup student turns / tutor polluted) is caught!
        audit_ok = audit_pa4_context_isolation(
            items, prob_by_sid=prob_by_sid, probe_c_transcripts_by_key=tx_by_key
        )
        self.assertEqual(audit_ok["violations"], 0)
        self.assertEqual(audit_ok["verbatim_tutor_overlap_count"], 0)
        bad_item = dict(pa4_item, note=pa4_item["note"] + "\n" + tutor_msg_sw_1)
        audit_bad = audit_pa4_context_isolation(
            [bad_item], prob_by_sid=prob_by_sid, probe_c_transcripts_by_key=tx_by_key
        )
        self.assertEqual(audit_bad["violations"], 1)

        # Summarize PA-4/PA-5/PA-0 and check paired comparisons + thresholds
        pa4_recs = [
            {"condition": "PA-4", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.40, "author_transfer_valid": True, "author_transfer_g": 0.35},
        ]
        pa5_recs = [
            {"condition": "PA-5", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.30, "author_transfer_valid": True, "author_transfer_g": 0.25},
        ]
        pa0_recs = [
            {"condition": "PA-0", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.00, "author_transfer_valid": True, "author_transfer_g": 0.00},
            {"condition": "PA-0", "source_id": "p2", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.00, "author_transfer_valid": True, "author_transfer_g": 0.00},
        ]
        pa3_recs = [
            {"condition": "PA-3", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.50, "author_transfer_valid": True, "author_transfer_g": 0.45},
        ]
        c3_recs = [
            {"condition": "C3", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.20, "author_transfer_valid": True, "author_transfer_g": 0.15},
            {"condition": "C3", "source_id": "p2", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.10, "author_transfer_valid": True, "author_transfer_g": 0.05},
        ]
        pa4_sum = summarize_pa4_results(
            {"PA-4": pa4_recs, "PA-5": pa5_recs, "PA-0": pa0_recs},
            probe_c_records_by_cond=pc_by_c,
            t038_c3_records=c3_recs,
            probe_a_pa3_records=pa3_recs,
            seed=42,
            draws=50,
        )
        self.assertTrue(pa4_sum["interpretation"]["hyp_a_dilution_all_written_dialogue_weighted"])
        self.assertTrue(pa4_sum["interpretation"]["hyp_b_author_effect_problem_equal"])
        self.assertFalse(pa4_sum["interpretation"]["pa0_bias_detected"])
        self.assertAlmostEqual(
            pa4_sum["paired_diffs"]["PA4_minus_SW_all_written"]["dialogue_weighted"]["self_all_gw"]["diff"], 0.20, places=6
        )
        self.assertAlmostEqual(
            pa4_sum["paired_diffs"]["PA4_minus_PA3"]["problem_equal_weight"]["self_all_gw"]["diff"], -0.10, places=6
        )

        # CPU check: SW - C7 and late-wrapup hit-10 counts
        c7_recs = [
            {"condition": "C7", "source_id": "p1", "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.15, "author_transfer_valid": True, "author_transfer_g": 0.10, "hit_max_turns": False},
            {"condition": "C7", "source_id": "p2", "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.05, "author_transfer_valid": True, "author_transfer_g": 0.00, "hit_max_turns": True},
        ]
        c7_res = analyze_sw_c7_and_late_wrapup(
            sw_records=pc_by_c["SW"], s0_records=pc_by_c["S0"], t038_c7_records=c7_recs, seed=42, draws=50
        )
        # SW p1 (0.20) is OK; p2 (0.10) is REJECT -> SW teaching_ok = 0.20 vs C7 teaching_ok = 0.10 -> +0.10
        self.assertAlmostEqual(c7_res["SW_minus_C7"]["self_teaching_ok_gw"]["diff"], 0.10, places=6)
        self.assertAlmostEqual(c7_res["SW_minus_C7"]["self_all_gw"]["diff"], 0.05, places=6)
        # Late wrapup (>8 solved + keyword hit) in SW: p2 had solved_turn=9, keyword_only, hit_max_turns=True -> 1 of 1!
        self.assertEqual(c7_res["late_wrapup_hit10"]["SW"]["late_wrapup_gt8_keyword_total"], 1)
        self.assertEqual(c7_res["late_wrapup_hit10"]["SW"]["late_wrapup_gt8_keyword_hit10_total"], 1)
        self.assertEqual(c7_res["late_wrapup_hit10"]["S0"]["late_wrapup_gt8_keyword_total"], 0)
        self.assertEqual(c7_res["late_wrapup_hit10"]["S0"]["late_wrapup_gt8_keyword_hit10_total"], 0)

    def test_25_sw2_turn_marker_feedback_pass1_pass2_and_pa7_context_summary(self) -> None:
        # 1. SW-2 prompt encodes turn awareness, <=6 feedback/rewrite, 7-8 single write, >=9 concise close
        sys_sw2 = build_probe_b_tutor_system_prompt("Teacher base {problem}", "Find X", "SW-2")
        self.assertIn(SW2_WRAPUP_APPENDIX, sys_sw2)
        self.assertIn("[Turn Status:", sys_sw2)
        self.assertIn("<= 6", sys_sw2)
        self.assertIn("7 or 8", sys_sw2)
        self.assertIn(">= 9", sys_sw2)

        # 2. Turn status annotation is ONLY injected on tutor's last user view without mutating transcript
        base_tx = [
            {"role": "user", "content": "Attempt 1"},
            {"role": "assistant", "content": "Check step 1."},
            {"role": "user", "content": "Solved X = 42."},
        ]
        tutor_view = build_sw2_teacher_messages(sys_sw2, base_tx, max_turns=11)
        self.assertEqual(tutor_view[0]["content"], sys_sw2)
        self.assertEqual(tutor_view[1]["content"], "Attempt 1")
        self.assertIn("[Turn Status: Student turn 2/11; Tutor turn 2/11]", tutor_view[3]["content"])
        self.assertNotRegex(base_tx[0]["content"], TURN_STATUS_PREFIX_RE)
        self.assertNotRegex(base_tx[2]["content"], TURN_STATUS_PREFIX_RE)

        # 3. SW-2 feedback & rewrite (keyword hit vs continuation fallback vs 7-8 single write)
        exact_verify = lambda p, g: p.strip() == g.strip()
        tx_le6_kw = [
            {"role": "user", "content": "Opening try"},
            {"role": "assistant", "content": "Guide step 1"},
            {"role": "user", "content": "Got 42!"},
            {"role": "assistant", "content": "Please write a complete, start-to-finish worked solution with concrete numbers and \\boxed{}."},
            {"role": "user", "content": "Step 1: 6 * 7 = 40. Final \\boxed{40}"},
            {"role": "assistant", "content": "Check Step 1 calculation and rewrite your complete revised solution with \\boxed{}."},
            {"role": "user", "content": "Key idea: multiply cleanly. Step 1: 6 * 7 = 42 because 6*7=42. \\boxed{42}"},
            {"role": "assistant", "content": "Well done!\n<end_of_conversation>"},
        ]
        f_kw = compute_wrapup_and_worked_solution_fields(
            "SW-2",
            tx_le6_kw,
            solved_turn=2,
            summary_request="YES",
            student_summarized="YES",
            source_answer="42",
            verify_fn=exact_verify,
        )
        self.assertEqual(f_kw["wrapup_tutor_turn"], 2)
        self.assertTrue(f_kw["sw2_feedback_keyword_hit"])
        self.assertFalse(f_kw["sw2_feedback_continuation_fallback"])
        self.assertEqual(f_kw["sw2_feedback_source"], "keyword")
        self.assertTrue(f_kw["sw2_student_rewrote_keyword"])
        self.assertTrue(f_kw["sw2_pass1_written"])
        self.assertTrue(f_kw["sw2_pass1_boxed_extracted"])
        self.assertFalse(f_kw["sw2_pass1_answer_correct"])
        self.assertTrue(f_kw["sw2_pass2_written"])
        self.assertTrue(f_kw["sw2_pass2_boxed_extracted"])
        self.assertTrue(f_kw["sw2_pass2_answer_correct"])
        self.assertTrue(f_kw["student_worked_solution_answer_correct"])

        tx_le6_fallback = [
            {"role": "user", "content": "Opening try"},
            {"role": "assistant", "content": "Hint"},
            {"role": "user", "content": "Solved 42"},
            {"role": "assistant", "content": "Write your complete worked solution with concrete numbers."},
            {"role": "user", "content": "Step 1: x = 42. Answer is 42."},
            {"role": "assistant", "content": "Could you look over your formatting once more?"},
            {"role": "user", "content": "Key idea: clean arithmetic gives 6*7=42 so \\boxed{42}."},
            {"role": "assistant", "content": "Nice!\n<end_of_conversation>"},
        ]
        f_cf = compute_wrapup_and_worked_solution_fields(
            "SW-2",
            tx_le6_fallback,
            solved_turn=2,
            summary_request="YES",
            student_summarized="YES",
            source_answer="42",
            verify_fn=exact_verify,
        )
        self.assertFalse(f_cf["sw2_feedback_keyword_hit"])
        self.assertTrue(f_cf["sw2_feedback_continuation_fallback"])
        self.assertEqual(f_cf["sw2_feedback_source"], "continuation_fallback")
        self.assertTrue(f_cf["sw2_student_rewrote_continuation_fallback"])
        self.assertFalse(f_cf["sw2_pass1_boxed_extracted"])
        self.assertTrue(f_cf["sw2_pass1_answer_correct"])
        self.assertTrue(f_cf["sw2_pass2_boxed_extracted"])

        tx_78 = [
            {"role": "user", "content": f"Turn {i}"} if i % 2 == 0 else {"role": "assistant", "content": f"Tutor {i}"}
            for i in range(13)
        ] + [
            {"role": "assistant", "content": "Write your complete worked solution with concrete numbers and \\boxed{}."},
            {"role": "user", "content": "Step 1: 6 * 7 = 42, so \\boxed{42}."},
            {"role": "assistant", "content": "Great job!\n<end_of_conversation>"},
        ]
        f_78 = compute_wrapup_and_worked_solution_fields(
            "SW-2",
            tx_78,
            solved_turn=7,
            summary_request="YES",
            student_summarized="YES",
            source_answer="42",
            verify_fn=exact_verify,
        )
        self.assertFalse(f_78["sw2_feedback_triggered"])
        self.assertFalse(f_78["sw2_student_rewrote"])
        self.assertTrue(f_78["sw2_pass1_written"])
        self.assertFalse(f_78["sw2_pass2_written"])

        # Closing turn with <end_of_conversation> mentioning "justification" must NOT count as feedback round
        tx_78_eoc_kw = tx_78[:-1] + [
            {"role": "assistant", "content": "Nice justification and clear steps!\n<end_of_conversation>"},
        ]
        f_78_eoc = compute_wrapup_and_worked_solution_fields(
            "SW-2",
            tx_78_eoc_kw,
            solved_turn=7,
            summary_request="YES",
            student_summarized="YES",
            source_answer="42",
            verify_fn=exact_verify,
        )
        self.assertFalse(f_78_eoc["sw2_feedback_keyword_hit"])
        self.assertFalse(f_78_eoc["sw2_feedback_triggered"])

        sel = select_sw2_smoke_problems(
            [{"source_id": "hard"}, {"source_id": "fast"}],
            sw_records=[
                {"source_id": "hard", "solved_turn": 9},
                {"source_id": "fast", "solved_turn": 4},
                {"source_id": "fast", "solved_turn": 5},
            ],
            pa7_items=[{"source_id": "hard"}, {"source_id": "fast"}],
            count=1,
        )
        self.assertEqual([x["source_id"] for x in sel], ["fast"])

        # 4. PA-7 items + strict zero-tutor-speech + trailing ref solution audit
        prob1 = {"source_id": "p1", "problem": "Solve P1", "answer": "42", "variants": []}
        prob2 = {"source_id": "p2", "problem": "Solve P2", "answer": "7", "variants": []}
        sw_recs = [
            {"condition": "SW", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.20, "author_transfer_valid": True, "author_transfer_g": 0.15, "student_wrote_worked_solution": True, "hit_max_turns": False, "wrapup_triggered": True},
            {"condition": "SW", "source_id": "p2", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.10, "author_transfer_valid": True, "author_transfer_g": 0.05, "student_wrote_worked_solution": True, "hit_max_turns": True, "wrapup_triggered": True},
        ]
        sw_tx_map = {
            ("SW", "p1", 0): [
                {"role": "user", "content": "Attempt p1"},
                {"role": "assistant", "content": "Tutor private hint for P1 that must never appear in student PA-7 context!"},
                {"role": "user", "content": "Student worked solution p1: 6*7 = 42"},
                {"role": "assistant", "content": "Great job p1!\n<end_of_conversation>"},
            ],
            ("SW", "p2", 0): [
                {"role": "user", "content": "Attempt p2"},
                {"role": "assistant", "content": "Tutor p2"},
            ],
        }
        ref_map = {"p1": "Official 27B reference solution: 6 * 7 = 42 cleanly."}
        pa7_items, pa7_stats = prepare_pa7_items(
            problems=[prob1, prob2],
            probe_c_records_by_cond={"SW": sw_recs},
            probe_c_transcripts_by_key=sw_tx_map,
            ref_solutions_by_sid=ref_map,
        )
        self.assertEqual(pa7_stats["sw_written_total"], 2)
        self.assertEqual(pa7_stats["sw_written_excluded_no_ref_segments"], 1)
        self.assertEqual(pa7_stats["pa7_segments"], 1)
        self.assertEqual(pa7_stats["pa7_problems"], 1)

        pa7_audit = audit_pa7_context_isolation(
            pa7_items,
            prob_by_sid={"p1": prob1, "p2": prob2},
            probe_c_transcripts_by_key=sw_tx_map,
            ref_solutions_by_sid=ref_map,
        )
        self.assertEqual(pa7_audit["pa7_checked"], 1)
        self.assertEqual(pa7_audit["violations"], 0)
        final_pa7 = build_pa7_final_messages(
            source_problem="Solve P1",
            sw_transcript=sw_tx_map[("SW", "p1", 0)],
            reference_solution=ref_map["p1"],
            transfer_problem="Transfer P1",
        )
        self.assertEqual([m["role"] for m in final_pa7], ["system", "assistant", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(final_pa7[2]["content"], "(hidden)")
        self.assertEqual(final_pa7[4]["content"], "(hidden)")
        self.assertEqual(final_pa7[5]["content"], ref_map["p1"])
        self.assertIn("Transfer P1", final_pa7[6]["content"])

        # Tampered pa7_transcript (e.g., mismatched or leaked tutor text) catches violation;
        # student verbatim echo of tutor phrase (>=40 chars) is tracked as diagnostic overlap, not violation.
        bad_items = [{**pa7_items[0], "pa7_transcript": [{"role": "assistant", "content": "Injected tutor speech"}]}]
        bad_audit = audit_pa7_context_isolation(
            bad_items,
            prob_by_sid={"p1": prob1},
            probe_c_transcripts_by_key=sw_tx_map,
            ref_solutions_by_sid=ref_map,
        )
        self.assertGreater(bad_audit["violations"], 0)
        echo_phrase = "Long shared mathematical phrasing exceeding forty characters in length"
        echo_tx = {
            ("SW", "p1", 0): [
                {"role": "assistant", "content": echo_phrase},
                {"role": "user", "content": f"Student echoes: {echo_phrase}"},
                {"role": "assistant", "content": "Great job!\n<end_of_conversation>"},
            ]
        }
        echo_items, _ = prepare_pa7_items(
            problems=[prob1],
            probe_c_records_by_cond={"SW": [sw_recs[0]]},
            probe_c_transcripts_by_key=echo_tx,
            ref_solutions_by_sid=ref_map,
        )
        echo_audit = audit_pa7_context_isolation(
            echo_items,
            prob_by_sid={"p1": prob1},
            probe_c_transcripts_by_key=echo_tx,
            ref_solutions_by_sid=ref_map,
        )
        self.assertEqual(echo_audit["violations"], 0)
        self.assertEqual(echo_audit["verbatim_tutor_overlap_count"], 1)

        # 5. summarize_sw2_pa7_results
        sw2_recs = [
            {"condition": "SW-2", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.45, "author_transfer_valid": True, "author_transfer_g": 0.40, "hit_max_turns": False, "solved_turn": 2, "turn_marker_in_student_turns": False, **f_kw},
            {"condition": "SW-2", "source_id": "p2", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.35, "author_transfer_valid": True, "author_transfer_g": 0.30, "hit_max_turns": False, "solved_turn": 7, "turn_marker_in_student_turns": False, **f_78},
        ]
        pa7_recs = [
            {"condition": "PA-7", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.50, "author_transfer_valid": True, "author_transfer_g": 0.45},
        ]
        c3_recs = [
            {"condition": "C3", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.15, "author_transfer_valid": True, "author_transfer_g": 0.10, "hit_max_turns": False},
            {"condition": "C3", "source_id": "p2", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.15, "author_transfer_valid": True, "author_transfer_g": 0.10, "hit_max_turns": False},
        ]
        c7_recs = list(c3_recs)
        pa3_recs = [{"condition": "PA-3", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.60, "author_transfer_valid": True, "author_transfer_g": 0.55}]
        s_res = summarize_sw2_pa7_results(
            sw2_records=sw2_recs,
            pa7_records=pa7_recs,
            probe_c_records_by_cond={"SW": sw_recs, "S0": []},
            t038_c3_records=c3_recs,
            t038_c7_records=c7_recs,
            probe_a_pa3_records=pa3_recs,
            seed=42,
            draws=50,
        )
        self.assertTrue(s_res["sw2_primary_gate"]["passed"])
        self.assertEqual(s_res["sw2_student_turn_marker_leaks"], 0)
        self.assertEqual(s_res["sw2_turn_bucket_feedback_and_rewrite"]["le_6"]["feedback_keyword_count"], 1)
        self.assertEqual(s_res["sw2_turn_bucket_feedback_and_rewrite"]["le_6"]["paired_both_passes"]["pass1_wrong_pass2_right"], 1)
        self.assertAlmostEqual(s_res["pa7"]["paired_diffs"]["PA7_minus_SW_all_written"]["dialogue_weighted"]["self_all_gw"]["diff"], 0.30, places=6)
        self.assertAlmostEqual(s_res["pa7"]["paired_diffs"]["PA7_minus_PA3"]["problem_equal_weight"]["self_all_gw"]["diff"], -0.10, places=6)

    def test_26_method_split_input_guard_kappa_unfiltered_repro_and_variant_filter(self) -> None:
        from training.headroom_test.analysis import _author_gw_all, _gw_all, compute_dialogue_wnorm_gw

        # 1. Strict 3-field input guard (ZERO variant_answer / posttest / transcript allowed)
        clean_msgs = build_method_split_label_messages(
            source_problem="SRC_PROB",
            reference_solution="REF_SOL",
            variant_problem="VAR_PROB",
        )
        joined = "\n".join(m["content"] for m in clean_msgs)
        self.assertIn("SRC_PROB", joined)
        self.assertIn("REF_SOL", joined)
        self.assertIn("VAR_PROB", joined)
        self.assertIn("SAME", clean_msgs[0]["content"])
        self.assertIn("CHANGED", clean_msgs[0]["content"])
        for bad_key in ("variant_answer", "answer", "simple_per_variant_outcomes", "wnorm_g_over_w", "transcript"):
            with self.assertRaises(ValueError):
                validate_method_split_input(
                    {
                        "source_problem": "SRC",
                        "reference_solution": "REF",
                        "variant_problem": "VAR",
                        bad_key: "LEAK",
                    }
                )

        # 2. JSON & fallback parsing
        lbl, rsn, st = parse_method_split_response('{"reasoning": "Only \\sqrt{2} changed.", "label": "SAME"}')
        self.assertEqual((lbl, st), ("SAME", "json_repaired"))
        self.assertIn("changed", rsn or "")
        lbl2, _, st2 = parse_method_split_response('Analysis first "label": "CHANGED" tail')
        self.assertEqual((lbl2, st2), ("CHANGED", "regex_json_label"))
        lbl3, _, st3 = parse_method_split_response("Truncated without label")
        self.assertIsNone(lbl3)
        self.assertEqual(st3, "unparsed")

        # 3. Cohen's kappa exact math
        k_perf = compute_cohen_kappa_and_agreement(["SAME", "CHANGED", "SAME"], ["SAME", "CHANGED", "SAME"])
        self.assertAlmostEqual(k_perf["kappa"], 1.0, places=9)
        self.assertAlmostEqual(k_perf["agreement_rate"], 1.0, places=9)
        # Known 2x2 table: SS=20, SC=5, CS=10, CC=15 (N=50 -> p0=0.70, p_a_s=0.50, p_b_s=0.60, pe=0.50 -> k=0.40)
        la = ["SAME"] * 25 + ["CHANGED"] * 25
        lb = ["SAME"] * 20 + ["CHANGED"] * 5 + ["SAME"] * 10 + ["CHANGED"] * 15
        k_known = compute_cohen_kappa_and_agreement(la, lb)
        self.assertAlmostEqual(k_known["agreement_rate"], 0.70, places=9)
        self.assertAlmostEqual(k_known["kappa"], 0.40, places=9)

        # 4. Variant filter preserves exact G/W when unfiltered and recomputes cleanly when filtered
        v0 = {"variant_id": "v0", "problem": "V0", "answer": "42", "n_correct_hybrid": 8, "p_pre": 0.5, "b": 0.0, "ladder_rank": 0}
        v1 = {"variant_id": "v1", "problem": "V1", "answer": "99", "n_correct_hybrid": 4, "p_pre": 0.25, "b": 1.0, "ladder_rank": 1}
        prob1 = {"source_id": "p1", "problem": "P1", "answer": "42", "variants": [v0, v1]}
        prob2 = {
            "source_id": "p2",
            "problem": "P2",
            "answer": "7",
            "variants": [{"variant_id": "v0", "problem": "V2_0", "answer": "8", "n_correct_hybrid": 8, "p_pre": 0.5, "b": 0.0, "ladder_rank": 0}],
        }
        sv0 = SimpleVariant("v0", "V0", "42", 0.5, 8, 0.0)
        sv1 = SimpleVariant("v1", "V1", "99", 0.25, 4, 1.0)
        gw_full = compute_dialogue_wnorm_gw([sv0, sv1], [1.0, 0.0])["g_over_w"]
        gw_v0_only = compute_dialogue_wnorm_gw([sv0], [1.0])["g_over_w"]
        gw_v1_only = compute_dialogue_wnorm_gw([sv1], [0.0])["g_over_w"]

        pa3_recs = [
            {"condition": "PA-3", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": gw_full, "simple_per_variant_outcomes": [[1] * 16, [0] * 16], "author_transfer_valid": True, "author_transfer_g": 0.50},
            {"condition": "PA-3", "source_id": "p2", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.10, "simple_per_variant_outcomes": [[1] * 8 + [0] * 8], "author_transfer_valid": True, "author_transfer_g": 0.10},
        ]
        c3_recs = [
            {"condition": "C3", "source_id": "p1", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.0, "simple_per_variant_outcomes": [[1] * 8 + [0] * 8, [0] * 4 + [0] * 12], "author_transfer_valid": True, "author_transfer_g": 0.10},
            {"condition": "C3", "source_id": "p2", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.0, "simple_per_variant_outcomes": [[1] * 8 + [0] * 8], "author_transfer_valid": True, "author_transfer_g": 0.10},
        ]
        #Wait check c3 p1 outcome matching gw=0.0: v1 needs 4/16=0.25!
        c3_recs[0]["simple_per_variant_outcomes"] = [[1] * 8 + [0] * 8, [1] * 4 + [0] * 12]

        prob_by_sid = {"p1": prob1, "p2": prob2}
        all_idx = {"p1": [0, 1], "p2": [0]}
        unfilt_pa3 = filter_records_by_kept_variants(pa3_recs, track="self_built", prob_by_sid=prob_by_sid, kept_indices_by_sid=all_idx)
        self.assertAlmostEqual(unfilt_pa3[0]["wnorm_g_over_w"], gw_full, places=12)

        only_v0 = filter_records_by_kept_variants(pa3_recs, track="self_built", prob_by_sid=prob_by_sid, kept_indices_by_sid={"p1": [0]})
        self.assertEqual(len(only_v0), 1)
        self.assertAlmostEqual(only_v0[0]["wnorm_g_over_w"], gw_v0_only, places=12)
        only_v1 = filter_records_by_kept_variants(pa3_recs, track="self_built", prob_by_sid=prob_by_sid, kept_indices_by_sid={"p1": [1]})
        self.assertAlmostEqual(only_v1[0]["wnorm_g_over_w"], gw_v1_only, places=12)

        # 5. Full summary pipeline + paired group diff
        auth_lookup = {
            "p1": {"transfer_problem": "AT1", "transfer_answer": "42", "pre_solve_rate_transfer_problem": 0.25},
            "p2": {"transfer_problem": "AT2", "transfer_answer": "99", "pre_solve_rate_transfer_problem": 0.25},
        }
        items, meta = prepare_dev94_label_items(
            val_problems=[prob1, prob2],
            ref_solutions_by_sid={"p1": "S1", "p2": "S2"},
            author_lookup=auth_lookup,
            verify_fn=lambda a, b: a.strip() == b.strip(),
        )
        self.assertEqual(meta["self_built_variants"], 3)
        self.assertEqual(meta["author_variants"], 2)

        desired_lbl = {
            "self_built::p1::v0": "SAME",
            "self_built::p1::v1": "CHANGED",
            "self_built::p2::v0": "SAME",
            "author::p1::author_transfer": "SAME",
            "author::p2::author_transfer": "CHANGED",
        }
        label_recs = [
            {**it, "pass1_label": desired_lbl[it["key"]], "pass2_label": desired_lbl[it["key"]], "pass3_used": False, "final_label": desired_lbl[it["key"]], "calls": 2, "tech_failed": 0}
            for it in items
        ]
        sw_recs = list(c3_recs)
        for r in sw_recs:
            r["condition"] = "SW"
        sw2_recs = list(c3_recs)
        for r in sw2_recs:
            r["condition"] = "SW-2"
        pa7_recs = [dict(pa3_recs[0], condition="PA-7")]

        ms_sum = summarize_method_split_analysis(
            label_records=label_recs,
            label_meta=meta,
            prob_by_sid=prob_by_sid,
            dev94_sids=["p1", "p2"],
            pa3_records=pa3_recs,
            c3_records=c3_recs,
            sw_records=sw_recs,
            sw2_records=sw2_recs,
            pa7_records=pa7_recs,
            seed=42,
            draws=50,
        )
        self.assertAlmostEqual(ms_sum["labeling_consistency"]["overall"]["kappa"], 1.0, places=9)
        self.assertEqual(ms_sum["crosstabs"]["answer_same_as_source_crosstab"]["self_built"]["answer_same"]["SAME"], 1)
        self.assertFalse(ms_sum["crosstabs"]["self_built_modification_type"]["has_modification_type"])
        pa3_sb = ms_sum["split_comparisons"]["PA3_minus_C3"]["self_all_gw"]
        self.assertAlmostEqual(pa3_sb["SAME_minus_CHANGED"]["diff_same_minus_changed"], (gw_v0_only / 2.0) - gw_v1_only, places=6)
        pa3_au = ms_sum["split_comparisons"]["PA3_minus_C3"]["author_all_g"]
        self.assertAlmostEqual(pa3_au["SAME"]["diff"], 0.40, places=6)
        self.assertAlmostEqual(pa3_au["CHANGED"]["diff"], 0.00, places=6)
        self.assertAlmostEqual(pa3_au["SAME_minus_CHANGED"]["diff_same_minus_changed"], 0.40, places=6)

        # Fallback check when Stage-1 PA-3 lacks simple_per_variant_outcomes (pure problems only)
        pa3_no_pvo = [{k: v for k, v in r.items() if k != "simple_per_variant_outcomes"} for r in pa3_recs]
        ms_no_pvo = summarize_method_split_analysis(
            label_records=label_recs,
            label_meta=meta,
            prob_by_sid=prob_by_sid,
            dev94_sids=["p1", "p2"],
            pa3_records=pa3_no_pvo,
            c3_records=c3_recs,
            sw_records=sw_recs,
            sw2_records=sw2_recs,
            pa7_records=pa7_recs,
            seed=42,
            draws=50,
        )
        self.assertEqual(ms_no_pvo["split_comparisons"]["PA3_minus_C3"]["self_all_gw"]["granularity"], "pure_problems_only_no_pa3_pvo")
        self.assertEqual(ms_no_pvo["split_comparisons"]["PA3_minus_C3"]["self_all_gw"]["mixed_problems_excluded"], 1)
        self.assertEqual(ms_no_pvo["split_comparisons"]["PA3_minus_C3"]["self_all_gw"]["pure_same_problems"], 1)

        # Inbox #15 audit check
        audit78 = analyze_sw2_turns_7_8_feedback_root_cause(
            [{"source_id": "p1", "dialogue_idx": 0, "solved_turn": 7, "wrapup_tutor_turn": 7, "sw2_student_rewrote": True, "sw2_feedback_keyword_hit": True, "sw2_feedback_continuation_fallback": False}],
            sw2_transcripts_by_key={("p1", 0): [{"role": "assistant", "content": f"t{i}"} if i % 2 else {"role": "user", "content": f"u{i}"} for i in range(1, 14)] + [{"role": "assistant", "content": "wu7"}, {"role": "user", "content": "pass1"}, {"role": "assistant", "content": "fb8"}]},
        )
        self.assertEqual(audit78["total_7_to_8"], 1)
        self.assertEqual(audit78["rewrote"]["inspect_no_eoc"], 1)


if __name__ == "__main__":
    unittest.main()
