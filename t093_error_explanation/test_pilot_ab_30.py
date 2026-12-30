"""Unit & cross-repo tests for items 37-38 pilot_ab_30 and v5 auditor bug-fix regressions."""
from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path

from t093_error_explanation.cli import _synthetic_rule_verify
from t093_error_explanation.grading import HybridMathGrader
from t093_error_explanation.pilot_ab_30 import (
    load_j001_skill_chain_v2,
    pick_second_homework_prefer_other_chain,
    run_pilot_ab_30,
)
from t093_error_explanation.tier_supplement import (
    load_j001_skill_v2,
    run_three_round_tier_supplement,
    summarize_step5_tier_readiness,
)
from tables_report.build_tables import build_table7_8


class _MapStudent:
    def __init__(self, corr_by_substring: dict[str, int]) -> None:
        self.corr_by_substring = corr_by_substring
        self.calls = 0

    async def chat_n(self, *, messages, n=8, **kwargs):
        txt = str(messages[-1].get("content") or "")
        c = 4
        for k, v in self.corr_by_substring.items():
            if k in txt:
                c = v
                break
        self.calls += int(n)
        return [{"content": f"\\boxed{{{'99' if i < c else '1'}}}", "finish_reason": "stop"} for i in range(int(n))]


class TestPilotAB30AndRegressions(unittest.TestCase):
    def test_auditor_regressions_1_2_3(self) -> None:
        # Regression #1: baseline_tiering output schema must flow directly into summarize_step5_tier_readiness
        from t093_error_explanation.baseline_tiering import run_baseline_8_tiering
        res_bt = asyncio.run(run_baseline_8_tiering(
            step3_summary={"mode": "full", "rc": 0, "comparison_complete": True, "proceed_to_step4": True, "problems_ref_failed_4x": 0, "cross_delta_pp": 2.0},
            train_manifest_rows=[{
                "source_id": "s1", "source_problem": "ex",
                "homeworks": [
                    {"homework_id": "h1", "problem": "p_easy", "answer": "99", "grade_label": "C"},
                    {"homework_id": "h2", "problem": "p_med1", "answer": "99", "grade_label": "C"},
                    {"homework_id": "h3", "problem": "p_med2", "answer": "99", "grade_label": "C"},
                    {"homework_id": "h4", "problem": "p_hard", "answer": "99", "grade_label": "D"},
                ],
            }],
            ref_solutions_by_sid={"s1": {"verified": True, "ref_solution_visible": "Step 1: 42."}},
            locked_hw_eval_by_sid={},
            student_backend=_MapStudent({"p_easy": 7, "p_med1": 4, "p_med2": 5, "p_hard": 1}),
            grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
        ))
        rdy = summarize_step5_tier_readiness(res_bt["per_problem"], allowed_grade_labels="C,D")
        self.assertEqual(rdy["step5_executable_count"], 1)
        self.assertEqual(rdy["incomplete_missing_tiers"], {})

        # Regression #2: build_table7_8 strictly rejects non-bool addressed_error & empty/non-str reason
        pstats = [{"source_id": "s1", "cross_delta_pp": 5.0}]
        t7, t8 = build_table7_8(
            pstats,
            qwen4_table7_rows=[
                {"source_id": "s1", "error_category": "CALC_ERROR", "addressed_error": "false"},
                {"source_id": "s1", "error_category": "CALC_ERROR", "addressed_error": None},
            ],
            qwen4_table8_rows=[{"source_id": "s1", "reason": "   "}],
        )
        self.assertEqual(t7["unclassified"], 2)
        self.assertEqual(t7["status"], "PARTIAL_CLASSIFIED")
        self.assertEqual(t8["classified"], 0)
        self.assertEqual(t8["unclassified"], 1)

        # Regression #3: tier_supplement defaults require_math_verify=True and rejects missing split
        import inspect
        sig = inspect.signature(run_three_round_tier_supplement)
        self.assertTrue(sig.parameters["require_math_verify"].default)
        with self.assertRaises(ValueError):
            asyncio.run(run_three_round_tier_supplement(
                primary_training_rows=[{"source_id": "p1", "source_problem": "ex", "homeworks": []}],
                ref_solutions_by_sid={}, existing_tiered_by_sid={},
                dev_source_ids=(), dev_homework_ids=(), dev_homework_texts=(),
                draft_and_solve_fn=lambda j, pr, t: ("", "", ""),
                verify_fn=lambda s, g: True, frozen_judge_fn=lambda jp: {"grade_label": "C"},
                student_backend=_MapStudent({}), grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                skill_v2_module=type("_Stub", (), {"SKILL_NAME": "math-transfer-key-step-v1"})(),
            ))

    def test_prefer_other_chain_picker(self) -> None:
        h0 = {"homework_id": "a", "chain_id": "c1"}
        same = {"homework_id": "b", "chain_id": "c1"}
        other = {"homework_id": "c", "chain_id": "c2"}
        self.assertEqual(pick_second_homework_prefer_other_chain(h0, [same, other])["homework_id"], "c")
        self.assertEqual(pick_second_homework_prefer_other_chain(h0, [same])["homework_id"], "b")
        self.assertIsNone(pick_second_homework_prefer_other_chain(h0, [h0]))

    def test_pilot_ab_30_cross_repo_with_j001(self) -> None:
        try:
            s_v1 = load_j001_skill_v2()
            s_v2 = load_j001_skill_chain_v2()
        except ImportError:
            self.skipTest("sibling t092_homework_screen not present in standalone bundle")

        # Deferred when GPUs busy
        d = asyncio.run(run_pilot_ab_30(
            training_rows=[], ref_solutions_by_sid={}, dev_source_ids=(), dev_homework_texts=(),
            draft_v1_fn=lambda sl, pr: ("", "", ""), draft_v2_chain_fn=lambda sl, pr: [],
            verify_fn=lambda s, g: True, frozen_judge_fn=lambda jp: {"grade_label": "C"},
            student_backend=_MapStudent({}), grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
            skill_v1_module=s_v1, skill_chain_v2_module=s_v2,
            busy_gpus_full=True, available_idle_gpus=0,
        ))
        self.assertTrue(d["deferred"])
        self.assertEqual(d["status"], "DEFERRED_WAIT_FOR_IDLE_GPUS")

        # Full 30-problem pilot where v2 wins (12/30 vs 10/30) and strictly blinds judge/solver/student
        tr_rows = [{"source_id": f"t{i:02d}", "split": "train", "source_problem": f"Example problem number {i} solves a unique linear system.", "homeworks": []} for i in range(30)]
        refs = {r["source_id"]: {"verified": True, "ref_solution_visible": "Step 1: Isolate variable. Step 2: Solve cleanly."} for r in tr_rows}
        winners_v2 = {f"t{i:02d}" for i in range(12)}
        winners_v1 = {f"t{i:02d}" for i in range(10)}

        score_map: dict[str, int] = {}

        def _draft_v1(sl, pr):
            sid, tgt, idx = sl["source_id"], sl["target_difficulty"], sl["slot_idx"]
            if sid in winners_v1 and idx == 0:
                prob = f"Unique alpha task for {sid} target {tgt} reversing rate."
                score_map[prob] = {"easy": 7, "medium": 4, "hard": 1}[tgt]
                return f"v1_{sid}_{tgt}_{idx}", json.dumps({
                    "status": "ok", "core_concept": "linear", "example_key_steps": ["1"],
                    "changed_step": "rev", "where_copying_fails": "step 1 breaks",
                    "problem": prob, "solution": "sol", "answer": "99", "reason": "r",
                }), "Step 1: work. \\boxed{99}"
            return f"v1_nc_{sid}_{tgt}_{idx}", json.dumps({"status": "not_constructible", "reason": "skip"}), ""

        seen_lengths = {}
        def _draft_v2_chain(sl, pr):
            sid, route = sl["source_id"], sl["route"]
            seen_lengths[(sid, route)] = ("LENGTH for this chain: long" in pr, "LENGTH for this chain: short" in pr)
            if sid in winners_v2 and route == "new_task":
                out = []
                for dep, n8 in ((1, 7), (2, 4), (3, 1)):
                    prob = f"Far beta chain task for {sid} depth {dep} involving distinct tanks."
                    score_map[prob] = n8
                    out.append({
                        "homework_id": f"v2_{sid}_{route}_d{dep}", "depth": dep,
                        "problem": prob, "answer": "99", "where_copying_fails": "first step fails",
                        "independent_solver_solution": "Step 1: solve cleanly. \\boxed{99}",
                    })
                return out
            return []

        def _judge(payload):
            self.assertEqual(set(payload.keys()), {"example", "example_solution", "homework", "homework_solution"})
            return {"grade_label": "C"}

        res = asyncio.run(run_pilot_ab_30(
            training_rows=tr_rows, ref_solutions_by_sid=refs,
            dev_source_ids=("dev0",), dev_homework_texts=("Dev forbidden problem text.",),
            draft_v1_fn=_draft_v1, draft_v2_chain_fn=_draft_v2_chain,
            verify_fn=lambda s, g: f"\\boxed{{{g}}}" in s,
            frozen_judge_fn=_judge, student_backend=_MapStudent(score_map),
            grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
            skill_v1_module=s_v1, skill_chain_v2_module=s_v2,
            example_scores_by_sid={"t00": {"local_correct_16": 15, "local_complete": True}, "t01": {"local_correct_16": 2, "local_complete": True}},
            sample_k=30, seed=42, require_math_verify=False,
        ))
        self.assertEqual(res["status"], "PILOT_AB_30_DONE")
        self.assertEqual(res["sanitized_summary_for_j001"]["winner"], s_v2.SKILL_CHAIN_V2_NAME)
        self.assertEqual(res["retest_blocked"], 0)
        # Both versions' qualified items preserved in reusable_qualified_inventory (10*3 + 12*3 = 66)
        self.assertEqual(len(res["reusable_qualified_inventory"]), 66)
        # Sanitized summary for J-001 must NOT contain any per-problem ID or chain_id
        sum_txt = json.dumps(res["sanitized_summary_for_j001"])
        self.assertNotIn("t00", sum_txt)
        self.assertNotIn("chain_id", sum_txt)
        self.assertEqual(len(res["sanitized_summary_for_j001"]["by_example_bucket"]["rows"]), 3)
        self.assertEqual(seen_lengths[("t00", "new_task")], (True, False))
        self.assertEqual(seen_lengths[("t00", "reverse_or_represent")], (True, False))
        self.assertEqual(seen_lengths[("t01", "new_task")], (False, True))
        self.assertEqual(seen_lengths[("t01", "reverse_or_represent")], (False, True))


    def test_item39_example_16_bucket_boundaries_and_fallback(self) -> None:
        from t093_error_explanation.pilot_ab_30 import (
            apply_chain_length_prompt,
            resolve_example_difficulty_bucket,
        )
        self.assertEqual(resolve_example_difficulty_bucket(local_correct_16=0, local_complete=True)["chain_lengths"], ("short", "short"))
        self.assertEqual(resolve_example_difficulty_bucket(local_correct_16=4, local_complete=True)["bucket"], "0-4")
        self.assertEqual(resolve_example_difficulty_bucket(local_correct_16=4, local_complete=True)["v1_priority_order"], ("easy", "medium", "hard"))
        self.assertEqual(resolve_example_difficulty_bucket(local_correct_16=5, local_complete=True)["chain_lengths"], ("short", "long"))
        self.assertEqual(resolve_example_difficulty_bucket(local_correct_16=11, local_complete=True)["bucket"], "5-11")
        self.assertEqual(resolve_example_difficulty_bucket(local_correct_16=12, local_complete=True)["chain_lengths"], ("long", "long"))
        self.assertEqual(resolve_example_difficulty_bucket(local_correct_16=16, local_complete=True)["bucket"], "12-16")
        self.assertEqual(resolve_example_difficulty_bucket(local_correct_16=16, local_complete=True)["v1_priority_order"], ("medium", "hard", "easy"))
        # Fallback order: local > paper > fallback_missing / fallback_conflict -> medium (5-11)
        r_loc = resolve_example_difficulty_bucket(local_correct_16=2, local_complete=True, paper_correct_16=15)
        self.assertEqual((r_loc["source"], r_loc["bucket"]), ("local_16", "0-4"))
        r_pap = resolve_example_difficulty_bucket(local_correct_16=None, local_complete=False, paper_correct_16=15)
        self.assertEqual((r_pap["source"], r_pap["bucket"]), ("paper_16", "12-16"))
        r_mis = resolve_example_difficulty_bucket()
        self.assertEqual((r_mis["source"], r_mis["bucket"], r_mis["used_fallback"]), ("fallback_missing", "5-11", True))
        r_con = resolve_example_difficulty_bucket(local_correct_16=2, local_complete=True, paper_correct_16=15, conflicting=True)
        self.assertEqual((r_con["source"], r_con["bucket"], r_con["used_fallback"]), ("fallback_conflict", "5-11", True))
        r_inc = resolve_example_difficulty_bucket(local_correct_16=2, local_complete=False, paper_correct_16=None)
        self.assertEqual((r_inc["source"], r_inc["bucket"], r_inc["used_fallback"]), ("fallback_incomplete_local", "5-11", True))
        # Prompt injection of {length}
        self.assertIn("LENGTH for this chain: long", apply_chain_length_prompt("Intro\nROUTE for this chain: new_task", "long"))

    def test_item40_incomplete_no_subset_delta_and_origin_split(self) -> None:
        from t093_error_explanation.selection import cross_homework_evaluate
        from t093_error_explanation.pipeline import run_step2_3_pipeline
        from t093_error_explanation.clients import simple_whitespace_token_counter
        from t093_error_explanation.cli import _SyntheticTeacherBackend, _SyntheticStudentBackend
        from tables_report.build_tables import build_all_tables
        import tempfile

        res_inc = cross_homework_evaluate(
            [{
                "source_id": "p1",
                "slot_valid": {i: True for i in range(8)},
                "hw1_scores": {"standard_solution": 0.5, **{i: 0.75 for i in range(8)}},
                "hw2_scores": {"standard_solution": 0.5, **{i: 0.75 for i in range(8)}},
                "hw1_details": {}, "hw2_details": {},
            }],
            expected_slots=8, expected_attempts=8, bootstrap_samples=50,
            example_incomplete_count=1,
        )
        self.assertFalse(res_inc["comparison_complete"])
        self.assertIsNone(res_inc["cross_delta_pp"])
        self.assertIsNone(res_inc["dir_1to2_pp"])
        self.assertIsNone(res_inc["dir_2to1_pp"])
        self.assertIsNone(res_inc["paired_bootstrap_ci_pp"]["ci_low_pp"])

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            rd = td / "run_mix"
            from t093_error_explanation.manifest import load_manifest
            mf = td / "mf.jsonl"
            mf.write_text(json.dumps({
                "source_id": "p1", "split": "train", "source_problem": "ex", "source_answer": "42",
                "ref_solution": "Step 1: 42. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [
                    {"homework_id": "old_1", "problem": "h1", "answer": "99", "grade_label": "C", "source_type": "self_built", "origin": "self_built"},
                    {"homework_id": "new_1", "problem": "h2", "answer": "99", "grade_label": "D", "source_type": "self_built", "origin": "supplement_self_generated"},
                ],
            }) + "\n", encoding="utf-8")
            rows = load_manifest(mf, expected_split="train")
            asyncio.run(run_step2_3_pipeline(
                manifest_rows=rows, run_dir=rd,
                teacher_backend=_SyntheticTeacherBackend(), student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter, mode="full", bootstrap_samples=50,
            ))
            b, md = build_all_tables(rd, bootstrap_samples=50)
            orig_map = {r["origin_group"]: r for r in b["table2"]["by_hw_origin"]}
            self.assertEqual(orig_map["老题"]["n"], 1)
            self.assertEqual(orig_map["新题"]["n"], 1)
            self.assertIn("老题", md)
            self.assertIn("新题", md)
            sp = rd / "summary.json"
            s = json.loads(sp.read_text(encoding="utf-8"))
            s["cross_delta_pp"] = 999.0
            sp.write_text(json.dumps(s), encoding="utf-8")
            b_bad, _ = build_all_tables(rd, bootstrap_samples=50)
            self.assertFalse(b_bad["table2"]["comparison_complete"])
            self.assertIn("summary_cross_delta_mismatch", b_bad["table2"]["reconciliation_errors"])

if __name__ == "__main__":
    unittest.main()
