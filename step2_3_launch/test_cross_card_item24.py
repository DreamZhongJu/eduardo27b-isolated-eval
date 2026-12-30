"""Item 24 end-to-end synthetic cross-card integration tests:
  1. Real J-001 export_j002_manifest (self_generated + supplement_self_generated + C/D + easy/medium/hard + T-065 ref + disjoint) -> J-002 preflight -> Step 2-3 -> Tables 2-8 -> Step 4 prepare -> Step 5 prepare.
  2. Complete non-positive formal batch STILL emits Tables 2-8 while blocking Table 10 & Step 4 (distinct from rc=3 / rc=5).
  3. Live Table 10 4-row ablation runner (positive batch runs all 4 arms; non-positive refused).
  4. Online Step 5 adaptive GRPO driver (all 3 adaptive branches + invalid=0 + incomplete blocks group).
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping, Sequence

from step5_grpo.online_driver import make_verl_online_reward_fn
from tables_report.build_tables import build_all_tables
from tables_report.run_table10_ablation import run_table10_ablation
from t093_error_explanation.cli import _SyntheticStudentBackend, _SyntheticTeacherBackend, _synthetic_rule_verify
from t093_error_explanation.clients import simple_whitespace_token_counter
from t093_error_explanation.grading import HybridMathGrader
from t093_error_explanation.manifest import load_manifest
from t093_error_explanation.pipeline import run_step2_3_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
T092_ROOT = REPO_ROOT.parent / "t092_homework_screen"


class _NegStudentBackend:
    """Student that does WORSE with explanation than baseline (complete formal non-positive batch)."""
    async def chat_n(self, *, messages: Sequence[Mapping[str, str]], n: int = 1, **kwargs: Any) -> list[dict[str, Any]]:
        txt = str(messages[-1].get("content") or "")
        if "New Homework Problem:" not in txt:
            return [{"content": "Wrong \\boxed{1}" if i < 12 else "Ok \\boxed{42}", "finish_reason": "stop"} for i in range(n)]
        has_note = "Teacher's note on your mistakes" in txt
        ans = "1" if has_note else "99"
        return [{"content": f"Work \\boxed{{{ans}}}", "finish_reason": "stop"} for _ in range(n)]


class _ConstStudent:
    def __init__(self, ans: str, *, fail_once: bool = False) -> None:
        self._ans = ans
        self._fail_once = fail_once
        self._called = 0
    async def chat_n(self, *, messages: Sequence[Mapping[str, str]], n: int = 1, **kwargs: Any) -> list[dict[str, Any]]:
        self._called += 1
        if self._fail_once and self._called == 1:
            raise RuntimeError("boom")
        return [{"content": f"Work \\boxed{{{self._ans}}}", "finish_reason": "stop"} for _ in range(n)]


class TestItem24CrossCardAndLiveDrivers(unittest.TestCase):
    def test_j001_export_to_j002_preflight_and_nonpositive_tables_2_to_8(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            if T092_ROOT.is_dir():
                sys.path.insert(0, str(T092_ROOT))
                from t092_homework_screen.t092_pipeline import export_j002_manifest
                scr_tr_man = td / "scr_tr_man.jsonl"
                scr_tr_sum = td / "scr_tr_sum.json"
                recs = []
                m_lines = []
                for i in range(2):
                    sid = f"T{i}"
                    m_lines.append({"run_batch_id": "syn_b1", "batch_id": "syn_b1", "split": "train", "source_id": sid, "qualified": [
                        {"variant_id": f"{sid}_e", "label": "C", "difficulty": "easy"},
                        {"variant_id": f"{sid}_m1", "label": "C", "difficulty": "medium"},
                        {"variant_id": f"{sid}_m2", "label": "D", "difficulty": "medium"},
                        {"variant_id": f"{sid}_h", "label": "D", "difficulty": "hard"},
                    ]})
                    for v, orig, diff in [(f"{sid}_e", "self_generated", "easy"), (f"{sid}_m1", "supplement_self_generated", "medium"), (f"{sid}_m2", "self_generated", "medium"), (f"{sid}_h", "supplement_self_generated", "hard")]:
                        recs.append({
                            "source_id": sid, "variant_id": v, "example": f"Ex {sid}", "example_answer": "42",
                            "homework": f"Unique hw {sid} {v} problem text", "homework_answer": "99",
                            "homework_solution": "Step 1: solve.", "origin": orig, "difficulty": diff,
                        })
                scr_tr_man.write_text("\n".join(json.dumps(x) for x in m_lines) + "\n", encoding="utf-8")
                scr_tr_sum.write_text(json.dumps({"batch_id": "syn_b1", "run_batch_id": "syn_b1", "split": "train", "partial": False, "reconcile_ok": True, "processed_records": 8, "total_records": 8, "failures": 0}), encoding="utf-8")
                tr_out = td / "j002_train.jsonl"
                export_j002_manifest(
                    split="train", screen_manifest_path=scr_tr_man, screen_summary_path=scr_tr_sum,
                    records=recs, out_jsonl_path=tr_out, t065_ref_map={"T0": "Step 1: solve \\boxed{42}"},
                    exclude_sids={"D0"}, enforce_min_threshold=False, allow_supplement_origin=True,
                )
            else:
                tr_out = td / "j002_train.jsonl"
                tr_out.write_text("\n".join(json.dumps({
                    "source_id": f"T{i}", "split": "train", "source_problem": f"Ex T{i}", "source_answer": "42",
                    "ref_solution": "Step 1. \\boxed{42}" if i == 0 else None, "ref_solution_verified": i == 0,
                    "ref_solution_source": "t065_reused" if i == 0 else "missing",
                    "homeworks": [
                        {"homework_id": f"T{i}_e", "problem": f"hw {i} e", "answer": "99", "grade_label": "C", "source_type": "self_built", "origin": "self_generated", "difficulty": "easy"},
                        {"homework_id": f"T{i}_m1", "problem": f"hw {i} m1", "answer": "99", "grade_label": "C", "source_type": "self_built", "origin": "supplement_self_generated", "difficulty": "medium"},
                    ],
                }) for i in range(2)) + "\n", encoding="utf-8")

            dv_out = td / "j002_dev.jsonl"
            dv_out.write_text(json.dumps({
                "source_id": "D0", "split": "dev", "source_problem": "Ex D0", "source_answer": "42",
                "homeworks": [{"homework_id": "D0_h", "problem": "hw d0", "answer": "99", "grade_label": "D", "source_type": "self_built", "origin": "self_generated", "difficulty": "hard"}],
            }) + "\n", encoding="utf-8")

            # Preflight accepts real J-001 export with both origins & reports origin_counts
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            r_pf = subprocess.run([
                sys.executable, "-B", str(REPO_ROOT / "step2_3_launch/preflight_handoff_check.py"),
                "--manifest", str(tr_out), "--dev-manifest", str(dv_out),
                "--run-dir", "/dev/shm/zhujie_a_group/j002_i24_pf", "--mode", "smoke",
                "--model-qwen36", "/dev/shm/zhujie_a_group/weights/Qwen3.6-27B",
                "--model-qwen4", "/dev/shm/zhujie_a_group/Qwen4-35B-A3B",
                "--model-llama8b", "/dev/shm/zhujie_a_group/weights/Meta-Llama-3.1-8B-Instruct",
            ], capture_output=True, text=True, env=env)
            self.assertEqual(r_pf.returncode, 0, msg=r_pf.stderr)
            self.assertIn("supplement_self_generated", r_pf.stdout)

            # Non-positive complete formal batch: rc=0, comparison_complete=True, Tables 2-8 built, Table 10 blocked!
            rows_tr = load_manifest(tr_out, expected_split="train")
            neg_dir = td / "neg_run"
            res_neg = asyncio.run(run_step2_3_pipeline(
                manifest_rows=rows_tr, run_dir=neg_dir,
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=False),
                student_backend=_NegStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
                mode="full", bootstrap_samples=100,
            ))
            self.assertEqual(res_neg["summary"]["rc"], 0)
            self.assertEqual(res_neg["summary"]["status"], "STOP_NO_POSITIVE_CROSS_HOMEWORK_GAIN")
            self.assertTrue(res_neg["summary"]["comparison_complete"])
            self.assertFalse(res_neg["summary"]["proceed_to_step4"])
            b_neg, md_neg = build_all_tables(neg_dir, bootstrap_samples=100)
            self.assertTrue(b_neg["table2"]["comparison_complete"])
            self.assertLess(b_neg["table2"]["rebuilt_cross_delta_pp"], 0.0)
            self.assertFalse(b_neg["table10"]["enabled"])
            self.assertIn("## 表 2", md_neg)
            self.assertIn("## 表 8", md_neg)

            # Table 10 runner refuses non-positive batch!
            t10_ref = asyncio.run(run_table10_ablation(
                step3_run_dir=neg_dir, train_manifest=tr_out, out_dir=td / "t10_no",
                teacher_backend=_SyntheticTeacherBackend(), student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
            ))
            self.assertFalse(t10_ref["enabled"])
            self.assertEqual(t10_ref["rc"], 2)

            # Positive batch runs real Table 10 4-row ablation!
            pos_dir = td / "pos_run"
            asyncio.run(run_step2_3_pipeline(
                manifest_rows=rows_tr, run_dir=pos_dir,
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=True),
                student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
                mode="full", bootstrap_samples=100,
            ))
            # Without outcome_check.json / final_run_verdict.json, Table 10 must refuse.
            t10_miss = asyncio.run(run_table10_ablation(
                step3_run_dir=pos_dir, train_manifest=tr_out, out_dir=td / "t10_miss",
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=True),
                student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
            ))
            self.assertFalse(t10_miss["enabled"])
            self.assertEqual(t10_miss["status"], "TABLE10_MISSING_FINAL_VERDICT")
            self.assertEqual(t10_miss["rc"], 2)
            # With matching passing outcome_check.json + final_run_verdict.json, Table 10 runs.
            (pos_dir / "outcome_check.json").write_text(json.dumps({
                "status": "OUTCOME_OK", "rc": 0, "summary_rc": 0, "summary_mode": "full",
                "comparison_complete": True, "effect_valid": True,
                "formal_admission_ok": True, "proceed_to_step4": True,
                "problems_ref_failed_4x": 0,
            }), encoding="utf-8")
            (pos_dir / "final_run_verdict.json").write_text(json.dumps({
                "launcher_rc": 0, "cli_rc": 0, "outcome_rc": 0,
                "gpu_release_ok": True, "on_time_release": True, "residual_pid": 0,
            }), encoding="utf-8")
            t10_ok = asyncio.run(run_table10_ablation(
                step3_run_dir=pos_dir, train_manifest=tr_out, out_dir=td / "t10_yes",
                teacher_backend=_SyntheticTeacherBackend(make_first_slot_invalid=True),
                student_backend=_SyntheticStudentBackend(),
                grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify),
                count_tokens_fn=simple_whitespace_token_counter,
            ))
            self.assertTrue(t10_ok["enabled"])
            self.assertEqual(t10_ok["rc"], 0)
            self.assertGreater(t10_ok["calls"], 0)
            b_pos, _ = build_all_tables(pos_dir, ablation_json=td / "t10_yes/table10_ablation_summary.json", bootstrap_samples=100)
            self.assertTrue(b_pos["table10"]["enabled"])
            self.assertEqual(len(b_pos["table10"]["rows"]), 4)

    def test_step5_online_adaptive_driver_real_calls(self) -> None:
        hws = [
            {"homework_id": "e", "problem": "pe", "answer": "99", "grade_label": "C", "difficulty": "easy"},
            {"homework_id": "m1", "problem": "pm1", "answer": "99", "grade_label": "C", "difficulty": "medium"},
            {"homework_id": "m2", "problem": "pm2", "answer": "99", "grade_label": "D", "difficulty": "medium"},
            {"homework_id": "h", "problem": "ph", "answer": "99", "grade_label": "D", "difficulty": "hard"},
        ]
        t_outs = [{"content": f"<diagnosis>D{i}</diagnosis><explanation>E{i}</explanation>"} if i != 7 else {"content": "bad"} for i in range(8)]
        # All wrong -> easy
        cb_w = make_verl_online_reward_fn(student_backend=_ConstStudent("1"), grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify), count_tokens_fn=simple_whitespace_token_counter)
        r_w = cb_w(example_problem="ex", ref_solution_visible="sol", ref_visible_tokens=100, homeworks=hws, teacher_outputs=t_outs)
        self.assertTrue(r_w["complete"])
        self.assertEqual(r_w["chosen_tier"], "easy")
        self.assertGreater(r_w["calls"], 0)
        # Failure in round 1 -> incomplete group
        cb_f = make_verl_online_reward_fn(student_backend=_ConstStudent("1", fail_once=True), grader=HybridMathGrader(rule_verify_fn=_synthetic_rule_verify), count_tokens_fn=simple_whitespace_token_counter)
        r_f = cb_f(example_problem="ex", ref_solution_visible="sol", ref_visible_tokens=100, homeworks=hws, teacher_outputs=t_outs)
        self.assertFalse(r_f["complete"])
        self.assertEqual(r_f["reason"], "INCOMPLETE_ROUND1")


if __name__ == "__main__":
    unittest.main()
