"""Comprehensive synthetic tests for J-002 Step 4 (items 16, 18, and 19)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from step4_lora.j001_join import join_j001_to_j002
from step4_lora.step4_pipeline import (
    EST_STEP4_SHM_PEAK_GIB,
    assert_step3_passed,
    assert_student_frozen_contract,
    build_step4_sft_datasets,
    build_t053_lora_cmd,
    check_step4_storage_guard,
    evaluate_dev_unpicked,
    verify_target_only_loss_mask,
)
from t093_error_explanation.clients import simple_whitespace_token_counter
from t093_error_explanation.isolation import IsolationViolationError

REPO_ROOT = Path(__file__).resolve().parent.parent


def _valid_slot(i: int, corr: int = 6, ok: int = 8, inc: int = 0) -> dict:
    return {"raw_content": f"<diagnosis>D{i}</diagnosis><explanation>E{i}</explanation>", "correct": corr, "graded_ok": ok, "incomplete": inc}


class TestStep4Items16_18_19(unittest.TestCase):
    def _ok_step3(self, cnt: int | None = 4) -> dict:
        d = {"status": "STEP2_3_DONE_PROCEED_STEP4", "comparison_complete": True, "proceed_to_step4": True, "cross_delta_pp": 5.0, "stop_reason": None}
        if cnt is not None:
            d["sft_selected_count"] = cnt
        return d

    def _sft_rows(self) -> list[dict]:
        return [
            {"source_id": f"p{i}", "slot_idx": 0, "teacher_messages": [{"role": "user", "content": f"prompt {i}"}], "sft_target": f"<diagnosis>Diag {i}.</diagnosis>\n<explanation>Expl {i}.</explanation>"}
            for i in range(4)
        ]

    def test_gate_blocks_smoke_and_count_mismatch(self) -> None:
        rows = self._sft_rows()
        with self.assertRaises(RuntimeError):
            assert_step3_passed({"status": "SMOKE_DONE", "comparison_complete": True, "proceed_to_step4": True, "cross_delta_pp": 5.0, "stop_reason": None}, rows)
        with self.assertRaises(RuntimeError):
            assert_step3_passed(self._ok_step3(cnt=3), rows)
        assert_step3_passed(self._ok_step3(cnt=4), rows)

    def test_sft_dataset_loss_mask_and_student_frozen(self) -> None:
        tr, va, _ = build_step4_sft_datasets(sft_selected_rows=self._sft_rows(), step3_summary=self._ok_step3(), val_ratio=0.25, seed=42)
        self.assertFalse({r["source_id"] for r in tr} & {r["source_id"] for r in va})
        verify_target_only_loss_mask([1, 2, 3], [1, 2, 3, 4, 5], [-100, -100, -100, 4, 5])
        with self.assertRaises(AssertionError):
            verify_target_only_loss_mask([1, 2, 3], [1, 2, 3, 4, 5], [1, -100, -100, 4, 5])
        assert_student_frozen_contract("Qwen3.6-27B", "Meta-Llama-3.1-8B-Instruct", ["model.layers.0.q_proj.lora_A.weight"])
        with self.assertRaises(IsolationViolationError):
            assert_student_frozen_contract("Qwen3.6-27B", "Meta-Llama-3.1-8B-Instruct", ["llama.layers.0.lora_A"])

    def test_j001_join_strict_provenance(self) -> None:
        j001 = [{"split": "train", "source_id": "s1", "qualified": [{"variant_id": "v1", "label": "C"}, {"variant_id": "v2", "label": "D"}, {"variant_id": "v_unv", "label": "C"}, {"variant_id": "v_pt", "label": "C"}]}]
        pool = {"s1": {"source_problem": "e1", "source_answer": "1", "variants": [
            {"variant_id": "v1", "problem": "h1", "answer": "2", "source_type": "self_built"},
            {"variant_id": "v2", "problem": "h2", "answer": "3", "source_type": "self_generated", "origin": "self_generated", "origin_verified": True},
            {"variant_id": "v_unv", "problem": "h3", "answer": "4", "source_type": "self_generated"},
            {"variant_id": "v_pt", "problem": "h4", "answer": "5", "source_type": "paper_transfer"},
        ]}}
        rows, st = join_j001_to_j002(j001_manifest_rows=j001, pool_by_source_id=pool, ref_solutions_by_source_id={}, expected_split="train", other_split_source_ids=["d1"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(st["mapped_self_generated_verified"], 1)
        self.assertEqual(st["rejected_unverified_self_generated"], 1)
        self.assertEqual(st["rejected_non_self_built"], 1)

    def test_item18_missing_dup_extra_and_3slot_1invalid(self) -> None:
        recs = [
            # d_3slot: ONLY 3 slots present, 1 invalid -> MUST count 1 invalid fallback (1/4) AND missing=1!
            {
                "source_id": "d_3slot", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100,
                "homework_problem": "h", "example_all_correct": False,
                "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0,
                "slots": [dict(_valid_slot(0), slot_idx=0), {"slot_idx": 1, "raw_content": "bad no tags", "correct": 0, "graded_ok": 8, "incomplete": 0}, dict(_valid_slot(2), slot_idx=2)],
            },
            # d_dup appears TWICE
            {"source_id": "d_dup", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100, "homework_problem": "h", "example_all_correct": True, "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0, "slots": []},
            {"source_id": "d_dup", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100, "homework_problem": "h", "example_all_correct": True, "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0, "slots": []},
            # d_extra is NOT in expected_dev_ids
            {"source_id": "d_extra", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100, "homework_problem": "h", "example_all_correct": True, "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0, "slots": []},
        ]
        ev = evaluate_dev_unpicked(
            dev_records=recs,
            expected_dev_ids=["d_3slot", "d_dup", "d_missing"],
            train_source_ids=["p0"],
            count_tokens_fn=simple_whitespace_token_counter,
        )
        self.assertFalse(ev["comparison_complete"])
        self.assertEqual(ev["expected_problems"], 3)
        self.assertEqual(ev["missing_problems"], 1)
        self.assertEqual(ev["duplicate_problems"], 1)
        self.assertEqual(ev["extra_problems"], 1)
        self.assertEqual(ev["fallback_invalid_slots"], 1)
        p3 = next(p for p in ev["per_problem"] if p["source_id"] == "d_3slot")
        self.assertEqual(p3["invalid_slot_fallbacks"], 1)
        self.assertEqual(p3["missing_slots"], 1)
        self.assertAlmostEqual(p3["invalid_slot_rate_over_expected"], 0.25)
        self.assertIsNone(ev["dev_mean_acc"])
        self.assertIsNone(ev["delta_vs_standard_pp"])
        self.assertIsNone(ev["actual_calls"])
        self.assertIsNone(ev["actual_failures"])

    def test_item18_cli_excl_no_trunc_and_unknown_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            plan_p = td / "plan.json"
            exp_p = td / "exp_dev.jsonl"
            dev_p = td / "dev_eval.jsonl"
            out_p = td / "dev_out.json"
            plan_p.write_text(json.dumps({"train_source_ids": ["p0"]}), encoding="utf-8")
            exp_p.write_text(json.dumps({"source_id": "d1", "split": "dev"}) + "\n", encoding="utf-8")
            dev_p.write_text(json.dumps({
                "source_id": "d1", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100,
                "homework_problem": "h", "example_all_correct": True,
                "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0, "slots": [],
            }) + "\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            r1 = subprocess.run([sys.executable, "-B", "-m", "step4_lora.step4_cli", "eval-dev", "--step4-plan-json", str(plan_p), "--expected-dev-manifest", str(exp_p), "--dev-eval-jsonl", str(dev_p), "--out-json", str(out_p), "--synthetic-tokenizer"], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            self.assertIn("calls: unknown", r1.stdout)
            self.assertIn("failures: unknown", r1.stdout)
            # Re-writing existing --out-json MUST FAIL (O_EXCL, no truncation!)
            orig = out_p.read_text(encoding="utf-8")
            r2 = subprocess.run([sys.executable, "-B", "-m", "step4_lora.step4_cli", "eval-dev", "--step4-plan-json", str(plan_p), "--expected-dev-manifest", str(exp_p), "--dev-eval-jsonl", str(dev_p), "--out-json", str(out_p), "--synthetic-tokenizer"], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            self.assertNotEqual(r2.returncode, 0)
            self.assertEqual(out_p.read_text(encoding="utf-8"), orig)

            # With explicit actual_calls/actual_failures, CLI prints real counts
            dev_real = td / "dev_real.jsonl"
            out_real = td / "dev_real_out.json"
            dev_real.write_text(json.dumps({
                "source_id": "d1", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100,
                "homework_problem": "h", "example_all_correct": True,
                "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0, "slots": [],
                "actual_calls": 8, "actual_failures": 0,
            }) + "\n", encoding="utf-8")
            r3 = subprocess.run([sys.executable, "-B", "-m", "step4_lora.step4_cli", "eval-dev", "--step4-plan-json", str(plan_p), "--expected-dev-manifest", str(exp_p), "--dev-eval-jsonl", str(dev_real), "--out-json", str(out_real), "--synthetic-tokenizer"], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            self.assertEqual(r3.returncode, 0, msg=r3.stderr)
            self.assertIn("calls: 8", r3.stdout)
            self.assertIn("failures: 0", r3.stdout)

    def test_storage_guard_and_nonempty_quota_dir(self) -> None:
        self.assertEqual(EST_STEP4_SHM_PEAK_GIB, 65.0)
        with tempfile.TemporaryDirectory() as td_s:
            qdir = Path(td_s) / "nonempty"
            qdir.mkdir()
            (qdir / "existing.txt").write_text("keep")
            with self.assertRaises(FileExistsError):
                check_step4_storage_guard(shm_work_dir=Path("/dev/shm/zhujie_a_group/t053_work/j002_s4_ne"), quota_summary_dir=qdir, shm_free_gib=100.0, quota_free_gib=85.0)
        with self.assertRaises(IsolationViolationError):
            build_t053_lora_cmd(python_exe="py", sft_train_script="s.py", base_model="m", train_jsonl="t.jsonl", val_jsonl="v.jsonl", shm_best_adapter_dir="/dev/shm/zhujie_a_group/outside_t053/best", history_json="h.json")


    def test_item20_run_dev_end_to_end_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            plan_p = td / "plan.json"
            dv_p = td / "dev_manifest.jsonl"
            raw_p = td / "dev_eval_raw.jsonl"
            out_p = td / "dev_res.json"
            plan_p.write_text(json.dumps({"train_source_ids": ["t0"]}), encoding="utf-8")
            dv_p.write_text(json.dumps({
                "source_id": "d_live", "split": "dev", "source_problem": "ex d", "source_answer": "42",
                "ref_solution": "Step 1. \\boxed{42}", "ref_solution_verified": True, "ref_solution_source": "t065_reused",
                "homeworks": [{"homework_id": "dh1", "problem": "hw d", "answer": "99", "grade_label": "C", "source_type": "self_built", "difficulty": "medium"}],
            }) + "\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            r = subprocess.run([
                sys.executable, "-B", "-m", "step4_lora.step4_cli", "run-dev",
                "--step4-plan-json", str(plan_p), "--dev-manifest", str(dv_p),
                "--out-eval-jsonl", str(raw_p), "--out-json", str(out_p), "--synthetic-backend",
            ], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            self.assertIn("status: STEP4_DEV_EVAL_DONE", r.stdout)
            self.assertIn("calls: unknown", r.stdout)
            res = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertTrue(res["comparison_complete"])
            self.assertIsNotNone(res["w_t_l"])
            self.assertIsNotNone(res["mean_explanation_tokens"])
            self.assertIsNone(res["actual_calls"])
            self.assertGreater(res["requested_samples_total"], 0)

    def test_items21_22_23_gates_strict_bool_and_dup_slot(self) -> None:
        rows = self._sft_rows()
        # Missing explicit sft_selected_count MUST fail!
        with self.assertRaises(RuntimeError):
            assert_step3_passed(self._ok_step3(cnt=None), rows)
        # ref_failed_4x > 0 MUST fail!
        bad_ref = dict(self._ok_step3(), problems_ref_failed_4x=1)
        with self.assertRaises(RuntimeError):
            assert_step3_passed(bad_ref, rows)
        # outcome_check rc=5 MUST fail even if summary claims pass!
        with self.assertRaises(RuntimeError):
            assert_step3_passed(self._ok_step3(), rows, outcome_check={"rc": 5, "problems_ref_failed_4x": 1, "effect_valid": False, "formal_admission_ok": False})
        # String "false" for example_all_correct MUST raise ValueError!
        with self.assertRaises(ValueError):
            evaluate_dev_unpicked(
                dev_records=[{"source_id": "d1", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100, "homework_problem": "h", "example_all_correct": "false", "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0, "slots": []}],
                expected_dev_ids=["d1"], train_source_ids=["p0"], count_tokens_fn=simple_whitespace_token_counter,
            )
        # Duplicate slot_idx [0, 0, 1, 2] MUST NOT count as 4 complete slots!
        dup_ev = evaluate_dev_unpicked(
            dev_records=[{
                "source_id": "d1", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100,
                "homework_problem": "h", "example_all_correct": False,
                "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0,
                "slots": [dict(_valid_slot(0), slot_idx=0), dict(_valid_slot(1), slot_idx=0), dict(_valid_slot(2), slot_idx=1), dict(_valid_slot(3), slot_idx=2)],
            }],
            expected_dev_ids=["d1"], train_source_ids=["p0"], count_tokens_fn=simple_whitespace_token_counter,
        )
        self.assertFalse(dup_ev["comparison_complete"])
        self.assertEqual(dup_ev["missing_slots"], 1)
        self.assertIsNone(dup_ev["dev_mean_acc"])

    def test_item26_all_4_tech_fail_and_partial_vs_real_invalid_and_fixed_ref(self) -> None:
        # 4/4 technical_failure MUST be incomplete (NOT complete delta=0!)
        ev_all_tf = evaluate_dev_unpicked(
            dev_records=[{
                "source_id": "d_tf", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100,
                "homework_problem": "h", "example_all_correct": False,
                "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0,
                "slots": [{"slot_idx": i, "raw_content": "", "technical_failure": True, "correct": 0, "graded_ok": 0, "incomplete": 0} for i in range(4)],
            }],
            expected_dev_ids=["d_tf"], train_source_ids=["p0"], count_tokens_fn=simple_whitespace_token_counter,
        )
        self.assertFalse(ev_all_tf["comparison_complete"])
        self.assertEqual(ev_all_tf["fallback_invalid_slots"], 0)
        self.assertEqual(ev_all_tf["incomplete_slots"], 4)
        self.assertIsNone(ev_all_tf["dev_mean_acc"])
        self.assertIsNone(ev_all_tf["delta_vs_standard_pp"])
        # Partial: 2 technical_failure + 2 real invalid -> separated cleanly!
        ev_part = evaluate_dev_unpicked(
            dev_records=[{
                "source_id": "d_pt", "source_problem": "e", "ref_solution_visible": "s", "ref_visible_tokens": 100,
                "homework_problem": "h", "example_all_correct": False,
                "baseline_correct": 4, "baseline_graded_ok": 8, "baseline_incomplete": 0,
                "slots": [
                    {"slot_idx": 0, "raw_content": "", "technical_failure": True, "correct": 0, "graded_ok": 0, "incomplete": 0},
                    {"slot_idx": 1, "raw_content": "", "technical_failure": True, "correct": 0, "graded_ok": 0, "incomplete": 0},
                    {"slot_idx": 2, "raw_content": "missing tags", "technical_failure": False, "correct": 0, "graded_ok": 0, "incomplete": 0},
                    {"slot_idx": 3, "raw_content": "missing tags", "technical_failure": False, "correct": 0, "graded_ok": 0, "incomplete": 0},
                ],
            }],
            expected_dev_ids=["d_pt"], train_source_ids=["p0"], count_tokens_fn=simple_whitespace_token_counter,
        )
        self.assertFalse(ev_part["comparison_complete"])
        self.assertEqual(ev_part["fallback_invalid_slots"], 2)
        self.assertEqual(ev_part["incomplete_slots"], 2)
        # dev_runner MUST refuse missing fixed ref_solution when allow_ref_generation=False
        import asyncio
        from step4_lora.dev_runner import generate_dev_eval_records
        with self.assertRaises(ValueError):
            asyncio.run(generate_dev_eval_records(
                dev_manifest_rows=[{"source_id": "d_noref", "source_problem": "e", "source_answer": "42", "ref_solution_verified": False, "homeworks": [{"problem": "h", "answer": "99"}]}],
                teacher_backend=None, student_backend=None, grader=None, count_tokens_fn=simple_whitespace_token_counter,
            ))

if __name__ == "__main__":
    unittest.main()
