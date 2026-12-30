"""Dedicated synthetic tests for J-002 items 29 (baseline-8 tiering) and 30 (v4 audit items)."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping, Sequence

from step2_3_launch.preflight_handoff_check import validate_handoff
from step4_lora.step4_pipeline import evaluate_dev_unpicked
from step5_grpo.grpo_reward import j002_adaptive_grpo_reward
from step5_grpo.online_driver import make_verl_online_reward_fn
from tables_report.build_tables import build_table10_gate
from t093_error_explanation.baseline_tiering import bucket_from_baseline_correct, run_baseline_8_tiering
from t093_error_explanation.cli import _SyntheticStudentBackend, _synthetic_rule_verify
from t093_error_explanation.clients import simple_whitespace_token_counter
from t093_error_explanation.grading import HybridMathGrader
from t093_error_explanation.manifest import load_manifest
from t093_error_explanation.pipeline import run_step2_3_pipeline


class _ShortTeacher:
    async def chat_n(self, *, messages: Sequence[Mapping[str, str]], n: int = 1, enable_thinking: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        if enable_thinking:
            return [{"content": "Step 1. \\boxed{42}", "finish_reason": "stop"}]
        # Only return 7 of 8 slots -> slot 7 MUST be technical_failure (None/incomplete), NOT 0.0!
        return [{"content": f"<diagnosis>D{i}</diagnosis><explanation>E{i}</explanation>", "finish_reason": "stop"} for i in range(max(0, int(n) - 1))]


class _BucketStudent:
    def __init__(self, ans_by_hw: dict[str, int]) -> None:
        self._map = ans_by_hw
        self.calls: list[str] = []
    async def chat_n(self, *, messages: Sequence[Mapping[str, str]], n: int = 1, **kwargs: Any) -> list[dict[str, Any]]:
        txt = str(messages[-1].get("content") or "")
        for tag, k_ok in self._map.items():
            if tag in txt:
                self.calls.append(tag)
                return [{"content": "\\boxed{99}" if i < k_ok else "\\boxed{1}", "finish_reason": "stop"} for i in range(n)]
        return [{"content": "\\boxed{1}", "finish_reason": "stop"} for _ in range(n)]


class TestItems29And30(unittest.TestCase):
    def test_item29_baseline_8_tiering_reuse_and_buckets(self) -> None:
        self.assertEqual(bucket_from_baseline_correct(8, complete=True), "easy")
        self.assertEqual(bucket_from_baseline_correct(6, complete=True), "easy")
        self.assertEqual(bucket_from_baseline_correct(5, complete=True), "medium")
        self.assertEqual(bucket_from_baseline_correct(3, complete=True), "medium")
        self.assertEqual(bucket_from_baseline_correct(2, complete=True), "hard")
        self.assertEqual(bucket_from_baseline_correct(0, complete=True), "hard")
        self.assertEqual(bucket_from_baseline_correct(5, complete=False), "incomplete")

        # Refuses non-positive summary
        with self.assertRaises(RuntimeError):
            asyncio.run(run_baseline_8_tiering(
                step3_summary={"mode": "full", "rc": 0, "problems_ref_failed_4x": 0, "comparison_complete": True, "proceed_to_step4": True, "cross_delta_pp": 0.0},
                train_manifest_rows=[], ref_solutions_by_sid={}, locked_hw_eval_by_sid={}, student_backend=None, grader=None,
            ))

        bs = _BucketStudent({"TAG_H3": 4, "TAG_H4": 1})
        res = asyncio.run(run_baseline_8_tiering(
            step3_summary={"mode": "full", "rc": 0, "problems_ref_failed_4x": 0, "comparison_complete": True, "proceed_to_step4": True, "cross_delta_pp": 3.0},
            train_manifest_rows=[{
                "source_id": "t1", "source_problem": "ex",
                "homeworks": [
                    {"homework_id": "h1", "problem": "TAG_H1", "answer": "99", "grade_label": "C"},
                    {"homework_id": "h2", "problem": "TAG_H2", "answer": "99", "grade_label": "D"},
                    {"homework_id": "h3", "problem": "TAG_H3", "answer": "99", "grade_label": "C"},
                    {"homework_id": "h4", "problem": "TAG_H4", "answer": "99", "grade_label": "D"},
                ],
            }],
            ref_solutions_by_sid={"t1": {"verified": True, "ref_solution_visible": "Step 1."}},
            locked_hw_eval_by_sid={"t1": {
                "homework_meta": {"hw1": {"homework_id": "h1"}, "hw2": {"homework_id": "h2"}},
                "detail": {
                    "hw1": {"standard_solution": {"correct_count": 7, "score_is_complete": True}},
                    "hw2": {"standard_solution": {"correct_count": 3, "score_is_complete": True}},
                },
            }},
            student_backend=bs,
            grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
        ))
        self.assertEqual(res["reused_homeworks"], 2)
        self.assertEqual(res["supplemented_homeworks"], 2)
        self.assertEqual(bs.calls, ["TAG_H3", "TAG_H4"])  # h1 & h2 NEVER re-called!
        self.assertEqual(res["all_3_tiers_complete_problems"], 1)
        self.assertEqual(res["step5_executable_problems"], 1)  # 1 easy, 2 distinct medium, 1 hard!

    def test_item30_teacher_short_return_is_incomplete_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            m = td / "tr.jsonl"
            m.write_text(json.dumps({
                "source_id": "t1", "split": "train", "source_problem": "ex", "source_answer": "42",
                "ref_solution": "Step 1. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [
                    {"homework_id": "h1", "problem": "hw1", "answer": "99", "grade_label": "C", "source_type": "self_built"},
                    {"homework_id": "h2", "problem": "hw2", "answer": "99", "grade_label": "D", "source_type": "self_built"},
                ],
            }) + "\n", encoding="utf-8")
            rows = load_manifest(m, expected_split="train")
            res = asyncio.run(run_step2_3_pipeline(
                manifest_rows=rows, run_dir=td / "out",
                teacher_backend=_ShortTeacher(), student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter, mode="full", bootstrap_samples=100,
            ))
            self.assertFalse(res["summary"]["comparison_complete"])
            self.assertFalse(res["summary"]["proceed_to_step4"])
            hw_rec = json.loads((td / "out/homework_eval.jsonl").read_text().splitlines()[0])
            self.assertTrue(hw_rec["detail"]["hw1"]["7"]["skipped_tech_fail"])
            self.assertIsNone(hw_rec["detail"]["hw1"]["7"]["score"])

    def test_item30_late_release_blocks_t10_and_missing_slot_idx_and_step5_tf(self) -> None:
        # Late release (on_time_release=False) blocks Table 10!
        g = build_table10_gate(
            {"mode": "full", "rc": 0, "problems_ref_failed_4x": 0, "proceed_to_step4": True},
            {"comparison_complete": True, "rebuilt_cross_delta_pp": 5.0, "rows": []},
            final_run_verdict={"launcher_rc": 0, "gpu_release_ok": True, "on_time_release": False, "residual_pid": 0},
        )
        self.assertFalse(g["enabled"])
        self.assertEqual(g["reason"], "STOPPED_FINAL_RUN_VERDICT_INVALID")
        # Step 4 missing slot_idx MUST NOT be filled by list position!
        ev = evaluate_dev_unpicked(
            dev_records=[{
                "source_id": "d1", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100,
                "homework_problem": "h", "example_all_correct": False,
                "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0,
                "slots": [{"raw_content": "<diagnosis>D</diagnosis><explanation>E</explanation>", "correct": 6, "graded_ok": 8, "incomplete": 0} for _ in range(4)],
            }],
            expected_dev_ids=["d1"], train_source_ids=["p0"], count_tokens_fn=simple_whitespace_token_counter,
        )
        self.assertFalse(ev["comparison_complete"])
        # Step 5 teacher tech_fail aborts group cleanly
        cb = make_verl_online_reward_fn(student_backend=_SyntheticStudentBackend(), grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify), count_tokens_fn=simple_whitespace_token_counter)
        hws = [
            {"homework_id": "e", "problem": "pe", "answer": "99", "grade_label": "C", "difficulty": "easy"},
            {"homework_id": "m1", "problem": "pm1", "answer": "99", "grade_label": "C", "difficulty": "medium"},
            {"homework_id": "m2", "problem": "pm2", "answer": "99", "grade_label": "D", "difficulty": "medium"},
            {"homework_id": "h", "problem": "ph", "answer": "99", "grade_label": "D", "difficulty": "hard"},
        ]
        t_outs = [{"content": "<diagnosis>D</diagnosis><explanation>E</explanation>"}] * 7 + [{"content": "", "technical_failure": True}]
        r = cb(example_problem="ex", ref_solution_visible="sol", ref_visible_tokens=100, homeworks=hws, teacher_outputs=t_outs)
        self.assertFalse(r["complete"])
        self.assertEqual(r["reason"], "TEACHER_TECH_FAIL_IN_GROUP")
        # Scalar reward callback returns float via online_driver_fn
        t_ok = [{"content": "<diagnosis>D</diagnosis><explanation>E</explanation>"}] * 8
        sc = j002_adaptive_grpo_reward(
            "j002", "<diagnosis>D</diagnosis><explanation>E</explanation>",
            extra_info={"ref_visible_tokens": 100, "example_problem": "ex", "ref_solution_visible": "sol", "homeworks": hws, "teacher_outputs": t_ok, "slot_idx": 0},
            online_driver_fn=cb,
        )
        self.assertIsInstance(sc, float)


    def test_item32_33_upstream_85_70_and_table4_cd_split(self) -> None:
        from t093_error_explanation.constants import resolve_upstream_grade_policy
        from t093_error_explanation.manifest import load_manifest
        from step4_lora.j001_join import join_j001_to_j002
        from step5_grpo.grpo_reward import has_all_grpo_tiers
        from step2_3_launch.preflight_handoff_check import validate_handoff
        from tables_report.build_tables import build_all_tables
        from t093_error_explanation.pipeline import run_step2_3_pipeline
        from t093_error_explanation.grading import HybridMathGrader
        from t093_error_explanation.clients import simple_whitespace_token_counter
        from t093_error_explanation.cli import _SyntheticStudentBackend, _SyntheticTeacherBackend, _synthetic_rule_verify

        # Item 33 85/70 bar
        with self.assertRaises(RuntimeError):
            resolve_upstream_grade_policy({"status": "OK", "rc": 0, "original_paper_correct": 84, "mismatch_correct": 80})
        self.assertEqual(resolve_upstream_grade_policy({"status": "OK", "rc": 0, "original_paper_correct": 86, "mismatch_correct": 73}), frozenset({"C", "D"}))
        self.assertEqual(resolve_upstream_grade_policy({"status": "OK", "rc": 0, "original_paper_correct": 86, "mismatch_correct": 69}), frozenset({"C"}))
        with self.assertRaises(ValueError):
            resolve_upstream_grade_policy({"status": "OK", "rc": 0, "original_paper_correct": 86, "mismatch_correct": 69}, explicit_allowed="CD")
        with self.assertRaises(RuntimeError):
            resolve_upstream_grade_policy({"status": "STOP_MISMATCH_HIGH", "rc": 2})

        j_rows, j_stats = join_j001_to_j002(
            j001_manifest_rows=[{"source_id": "p1", "split": "train", "qualified": [{"variant_id": "v1", "label": "C", "difficulty": "easy"}, {"variant_id": "v2", "label": "C", "difficulty": "medium"}, {"variant_id": "v3", "label": "D", "difficulty": "hard"}]}],
            pool_by_source_id={"p1": {"source_problem": "1+1", "source_answer": "2", "variants": [{"variant_id": "v1", "problem": "2+2", "answer": "4", "source_type": "self_built"}, {"variant_id": "v2", "problem": "3+3", "answer": "6", "source_type": "self_built"}, {"variant_id": "v3", "problem": "4+4", "answer": "8", "source_type": "self_built"}]}},
            ref_solutions_by_source_id={}, expected_split="train", other_split_source_ids=(), allowed_grade_labels={"C"},
        )
        self.assertEqual([h["grade_label"] for h in j_rows[0]["homeworks"]], ["C", "C"])
        self.assertEqual(j_stats["dropped_disallowed_grade"], 1)

        hws_cd = [{"grade_label": "C", "difficulty": "easy"}, {"grade_label": "C", "difficulty": "medium"}, {"grade_label": "C", "difficulty": "medium"}, {"grade_label": "D", "difficulty": "hard"}]
        self.assertTrue(has_all_grpo_tiers(hws_cd, allowed_grade_labels={"C", "D"}))
        self.assertFalse(has_all_grpo_tiers(hws_cd, allowed_grade_labels={"C"}))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tr_c, tr_d, tr_cd, dv_c, sc_c = td / "tr_c.jsonl", td / "tr_d.jsonl", td / "tr_cd.jsonl", td / "dv_c.jsonl", td / "sc_c.json"
            hc1 = {"homework_id": "hc1", "problem": "hw1", "answer": "99", "grade_label": "C", "source_type": "self_built", "difficulty": "easy"}
            hc2 = {"homework_id": "hc2", "problem": "hw2", "answer": "99", "grade_label": "C", "source_type": "self_built", "difficulty": "unmeasured"}
            hd1 = {"homework_id": "hd1", "problem": "hw3", "answer": "99", "grade_label": "D", "source_type": "self_built", "difficulty": "hard"}
            tr_c.write_text(json.dumps({"source_id": "t1", "split": "train", "source_problem": "1+1", "source_answer": "42", "ref_solution": "Step 1: 42. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused", "homeworks": [hc1, hc2]}) + "\n", encoding="utf-8")
            tr_d.write_text(json.dumps({"source_id": "t1", "split": "train", "source_problem": "1+1", "source_answer": "42", "ref_solution": "Step 1: 42. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused", "homeworks": [hc1, hd1]}) + "\n", encoding="utf-8")
            tr_cd.write_text(json.dumps({"source_id": "t1", "split": "train", "source_problem": "1+1", "source_answer": "42", "ref_solution": "Step 1: 42. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused", "homeworks": [hc1, hd1]}) + "\n", encoding="utf-8")
            dv_c.write_text(json.dumps({"source_id": "d1", "split": "dev", "source_problem": "5+5", "source_answer": "10", "ref_solution_verified": False, "homeworks": [hc1]}) + "\n", encoding="utf-8")
            sc_c.write_text(json.dumps({"status": "OK", "rc": 0, "original_paper_correct": 86, "mismatch_correct": 69}), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_manifest(tr_d, expected_split="train", allowed_grade_labels={"C"})
            with self.assertRaises(ValueError):
                validate_handoff(train_manifest=tr_d, dev_manifest=dv_c, run_dir=Path("/dev/shm/zhujie_a_group/_nx33d"), mode="smoke", smoke_timing_json=None, model_paths=(td / "m1", td / "m2", td / "m3"), example_attempts=16, teacher_slots=8, hw_attempts=8, screen_summary_json=sc_c)
            self.assertEqual(validate_handoff(train_manifest=tr_c, dev_manifest=dv_c, run_dir=Path("/dev/shm/zhujie_a_group/_nx33c"), mode="smoke", smoke_timing_json=None, model_paths=(td / "m1", td / "m2", td / "m3"), example_attempts=16, teacher_slots=8, hw_attempts=8, screen_summary_json=sc_c)["allowed_grade_labels"], ["C"])

            run_c = td / "run_c"
            asyncio.run(run_step2_3_pipeline(manifest_rows=load_manifest(tr_c, expected_split="train", allowed_grade_labels={"C"}), run_dir=run_c, teacher_backend=_SyntheticTeacherBackend(), student_backend=_SyntheticStudentBackend(), grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify), count_tokens_fn=simple_whitespace_token_counter, mode="full", bootstrap_samples=50))
            b_c, md_c = build_all_tables(run_c, bootstrap_samples=50, allowed_grade_labels={"C"})
            gs_c = {r["grade_code"]: r for r in b_c["table4"]["grade_summary"]}
            self.assertEqual(gs_c["C"]["n"], 1)
            self.assertEqual(gs_c["D"]["note"], "本轮未纳入（仅收 C）")
            self.assertIsNone(gs_c["D"]["base_acc"])
            self.assertIsNone(gs_c["D"]["delta_pp"])
            self.assertIn("本轮未纳入（仅收 C）", md_c)
            self.assertTrue(any(r["difficulty"] == "未标难度" for r in b_c["table4"]["rows"]))

            run_cd = td / "run_cd"
            asyncio.run(run_step2_3_pipeline(manifest_rows=load_manifest(tr_cd, expected_split="train", allowed_grade_labels={"C", "D"}), run_dir=run_cd, teacher_backend=_SyntheticTeacherBackend(), student_backend=_SyntheticStudentBackend(), grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify), count_tokens_fn=simple_whitespace_token_counter, mode="full", bootstrap_samples=50))
            b_cd, md_cd = build_all_tables(run_cd, bootstrap_samples=50, allowed_grade_labels={"C", "D"})
            gs_cd = {r["grade_code"]: r for r in b_cd["table4"]["grade_summary"]}
            self.assertEqual(gs_cd["C"]["n"], 1)
            self.assertEqual(gs_cd["D"]["n"], 1)
            self.assertEqual(gs_cd["C"]["note"], "题少，只看方向")
            self.assertEqual(gs_cd["D"]["note"], "题少，只看方向")
            self.assertIn("步骤变（C）", md_cd)
            self.assertIn("换方法（D）", md_cd)

    def test_items35_36_j001_skill_v2_bridge_3rounds_and_no_50_floor(self) -> None:
        from t093_error_explanation.tier_supplement import (
            load_j001_skill_v2,
            run_three_round_tier_supplement,
        )
        from t093_error_explanation.grading import HybridMathGrader
        from t093_error_explanation.cli import _synthetic_rule_verify

        try:
            skill_v2 = load_j001_skill_v2()
        except ImportError:
            self.skipTest("sibling t092_homework_screen not present in standalone bundle")

        # Resource gate defers when GPUs busy
        d_res = asyncio.run(run_three_round_tier_supplement(
            primary_training_rows=[], ref_solutions_by_sid={}, existing_tiered_by_sid={},
            dev_source_ids=(), dev_homework_ids=(), dev_homework_texts=(),
            draft_and_solve_fn=lambda j, pr, t: ("", "", ""),
            verify_fn=lambda s, g: True, frozen_judge_fn=lambda jp: {"grade_label": "C"},
            student_backend=_BucketStudent({}),
            grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
            skill_v2_module=skill_v2, busy_gpus_full=True, available_idle_gpus=0,
        ))
        self.assertTrue(d_res["deferred"])
        self.assertEqual(d_res["status"], "DEFERRED_WAIT_FOR_IDLE_GPUS")

        # Full cross-repo integration with real J-001 t092_skill_v2 (NO upstream edits!)
        probs = {
            "pe1": "Find the initial temperature x in a cooling tank after reversing the linear rate.",
            "pm1": "A train changes speed halfway; solve for the distance using the reverse ratio.",
            "pm2": "Two pipes drain a cistern with a sign threshold; compute the net fill time.",
            "ph1": "Partition a sequence by parity conditions and evaluate the unique sum.",
            "swap1": "A chemist mixes three distinct solutions and reverses the final ratio condition to find the initial volume x.",
        }
        seen_order = []
        rounds_seen = set()

        def _draft_and_solve(job, draft_prompt, tgt):
            self.assertIn(f"TARGET DIFFICULTY: {tgt}", draft_prompt)
            sid, rnd, cidx = job["source_id"], job["round_idx"], job["candidate_idx"]
            seen_order.append((sid, rnd, tgt))
            rounds_seen.add(rnd)
            if sid != "p_full":
                return f"nc_{rnd}_{cidx}", json.dumps({"status": "not_constructible", "reason": "none"}), ""
            if rnd == 1 and tgt == "easy" and cidx == 0:
                return "hw_locked", json.dumps({"status": "ok", "core_concept": "lin", "example_key_steps": ["1"], "changed_step": "rev", "where_copying_fails": "cannot copy", "problem": "Locked main exam question text.", "solution": "sol", "answer": "99", "reason": "r"}), "Step 1: solve carefully. \boxed{99}"
            if rnd == 1 and tgt == "easy" and cidx == 1:
                return "hw_dev", json.dumps({"status": "ok", "core_concept": "lin", "example_key_steps": ["1"], "changed_step": "rev", "where_copying_fails": "cannot copy", "problem": "Dev overlap homework problem text.", "solution": "sol", "answer": "99", "reason": "r"}), "Step 1: solve carefully. \boxed{99}"
            if rnd == 1 and tgt == "medium" and cidx == 0:
                return "s_swap", json.dumps({"status": "ok", "core_concept": "lin", "example_key_steps": ["1"], "changed_step": "swap", "where_copying_fails": "fails", "problem": probs["swap1"], "solution": "sol", "answer": "99", "reason": "r"}), "Step 1: solve carefully. \boxed{99}"
            if rnd == 1 and tgt == "medium" and cidx == 1:
                return "h_m1", json.dumps({"status": "ok", "core_concept": "lin", "example_key_steps": ["1"], "changed_step": "rev", "where_copying_fails": "fails", "problem": probs["pm1"], "solution": "sol", "answer": "99", "reason": "r"}), "Step 1: solve carefully. \boxed{99}"
            if rnd == 1 and tgt == "hard" and cidx == 0:
                return "h_h1", json.dumps({"status": "ok", "core_concept": "lin", "example_key_steps": ["1"], "changed_step": "case", "where_copying_fails": "fails", "problem": probs["ph1"], "solution": "sol", "answer": "99", "reason": "r"}), "Step 1: solve carefully. \boxed{99}"
            if rnd == 2 and tgt == "easy" and cidx == 0:
                return "h_e1", json.dumps({"status": "ok", "core_concept": "lin", "example_key_steps": ["1"], "changed_step": "rev", "where_copying_fails": "fails", "problem": probs["pe1"], "solution": "sol", "answer": "99", "reason": "r"}), "Step 1: solve carefully. \boxed{99}"
            if rnd == 2 and tgt == "medium" and cidx == 0:
                return "h_m2", json.dumps({"status": "ok", "core_concept": "lin", "example_key_steps": ["1"], "changed_step": "sign", "where_copying_fails": "fails", "problem": probs["pm2"], "solution": "sol", "answer": "99", "reason": "r"}), "Step 1: solve carefully. \boxed{99}"
            return f"nc_{rnd}_{cidx}", json.dumps({"status": "not_constructible", "reason": "none"}), ""

        def _judge(payload):
            # Strict 4-field blinding enforced by J-001 t092_skill_v2!
            self.assertEqual(set(payload.keys()), {"example", "example_solution", "homework", "homework_solution"})
            if payload["homework"] == probs["swap1"]:
                return {"grade_label": "A"}
            return {"grade_label": "C"}

        res = asyncio.run(run_three_round_tier_supplement(
            primary_training_rows=[{"source_id": "p_full", "split": "train", "source_problem": "Find x if 2x + 3 = 7.", "homeworks": [{"homework_id": "hw_locked", "problem": "Locked main exam question text."}]}],
            other_pool_rows=[{"source_id": "p_other", "split": "train", "source_problem": "Compute 3y - 1 = 8.", "homeworks": []}],
            ref_solutions_by_sid={
                "p_full": {"verified": True, "ref_solution_visible": "Subtract 3, divide by 2, get x = 2."},
                "p_other": {"verified": True, "ref_solution_visible": "Add 1, divide by 3, get y = 3."},
            },
            existing_tiered_by_sid={},
            dev_source_ids=("dev1",), dev_homework_ids=("hw_dev",),
            dev_homework_texts=("Dev overlap homework problem text.",),
            draft_and_solve_fn=_draft_and_solve,
            verify_fn=lambda s, g: f"\boxed{{{g}}}" in s,
            frozen_judge_fn=_judge,
            student_backend=_BucketStudent({probs["pe1"]: 7, probs["pm1"]: 4, probs["pm2"]: 5, probs["ph1"]: 1}),
            grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
            skill_v2_module=skill_v2, allowed_grade_labels={"C"},
        ))
        self.assertEqual(res["skill_name"], "math-transfer-key-step-v1")
        self.assertEqual(res["group_order"], ["primary_train", "other_pool"])
        self.assertLessEqual(max(rounds_seen), 3)
        self.assertTrue(res["primary_readiness"]["can_launch_grpo"])  # NO 50-problem floor!
        self.assertEqual(res["primary_readiness"]["step5_executable_count"], 1)
        self.assertEqual(res["all_readiness"]["incomplete_count"], 1)
        self.assertIn("p_other", res["all_readiness"]["incomplete_missing_tiers"])
        tm = res["table1_skill_v2_metrics"]
        self.assertEqual(tm["ab_reject_num"], 1)
        self.assertEqual(tm["target_measured_match_num"], 4)
        self.assertEqual(tm["target_measured_match_den"], 4)
        self.assertEqual(tm["target_measured_match_rate"], 1.0)
        first_other = next(i for i, x in enumerate(seen_order) if x[0] == "p_other")
        self.assertTrue(all(x[0] == "p_full" for x in seen_order[:first_other]))


if __name__ == "__main__":
    unittest.main()
