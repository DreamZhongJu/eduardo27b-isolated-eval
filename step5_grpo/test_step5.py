"""Unit tests for J-002 Step 5 offline single-turn veRL GRPO package."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from step5_grpo.grpo_reward import (
    compute_grpo_group_rewards_and_advantages,
    has_all_grpo_tiers,
    select_second_homework_tier,
)
from step5_grpo.verl_config import assert_step5_prereqs, build_verl_single_turn_overrides

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStep5GRPO(unittest.TestCase):
    def test_adaptive_tier_selection_all_three_branches(self) -> None:
        self.assertEqual(select_second_homework_tier([8] * 8), "hard")
        self.assertEqual(select_second_homework_tier([0] * 8), "easy")
        self.assertEqual(select_second_homework_tier([8, 0, 4, 4, 4, 4, 4, 4]), "medium")
        with self.assertRaises(ValueError):
            select_second_homework_tier([8, 8, None, 8, 8, 8, 8, 8])

    def test_mean_only_advantage_no_std_division(self) -> None:
        r = compute_grpo_group_rewards_and_advantages(
            slot_valid=[True, True, True, True, True, True, True, False],
            hw1_scores=[1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0],
            hw2_scores=[1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0],
        )
        self.assertTrue(r["complete"])
        self.assertFalse(r["norm_by_std"])
        self.assertAlmostEqual(r["rewards"][7], 0.0)
        self.assertAlmostEqual(sum(r["advantages"]), 0.0, places=9)
        self.assertAlmostEqual(r["advantages"][0], 1.0 - r["mean_reward"], places=9)
        inc = compute_grpo_group_rewards_and_advantages(
            slot_valid=[True] * 8,
            hw1_scores=[0.5] * 8,
            hw2_scores=[0.5, None, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        )
        self.assertFalse(inc["complete"])

    def test_tier_filter_and_zero_eduardo(self) -> None:
        full_hw = [
            {"grade_label": "C", "difficulty": "easy"},
            {"grade_label": "C", "difficulty": "medium"},
            {"grade_label": "D", "difficulty": "medium"},
            {"grade_label": "D", "difficulty": "hard"},
        ]
        miss_hw = full_hw[:3]
        self.assertTrue(has_all_grpo_tiers(full_hw))
        self.assertFalse(has_all_grpo_tiers(miss_hw))
        for p in (REPO_ROOT / "step5_grpo").glob("*.py"):
            if p.name == "test_step5.py":
                continue
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("import eduardo", txt)
            self.assertNotIn("from eduardo", txt)

    def test_gate_and_cli_prepare_and_overrides(self) -> None:
        ok_s3 = {"comparison_complete": True, "proceed_to_step4": True, "cross_delta_pp": 2.5}
        ok_s4 = {"comparison_complete": True}
        with self.assertRaises(RuntimeError):
            assert_step5_prereqs(step3_summary={"comparison_complete": True, "proceed_to_step4": True, "cross_delta_pp": 0.0}, step4_dev_summary=ok_s4, step4_adapter_dir="/dev/shm/zhujie_a_group/a")
        with self.assertRaises(RuntimeError):
            assert_step5_prereqs(step3_summary=ok_s3, step4_dev_summary={"comparison_complete": False}, step4_adapter_dir="/dev/shm/zhujie_a_group/a")
        ov = build_verl_single_turn_overrides(
            base_model="/dev/shm/zhujie_a_group/weights/Qwen3.6-27B",
            init_adapter_dir="/dev/shm/zhujie_a_group/t053_work/s4/best_adapter",
            train_data_path="/dev/shm/zhujie_a_group/s5/train.jsonl",
            val_data_path="/dev/shm/zhujie_a_group/s5/dev.jsonl",
            shm_ckpt_dir="/dev/shm/zhujie_a_group/s5/ckpt",
            reward_fn_path="/tmp/r.py",
            student_url="http://127.0.0.1:19121/v1",
            judge_url="http://127.0.0.1:19110/v1",
        )
        self.assertIn("algorithm.norm_adv_by_std_in_grpo=false", ov)
        self.assertIn("actor_rollout_ref.rollout.multi_turn.enable=false", ov)
        self.assertIn("algorithm.adv_estimator=grpo", ov)
        self.assertIn("actor_rollout_ref.model.path=/dev/shm/zhujie_a_group/t053_work/s4/best_adapter", ov)
        self.assertFalse(any("reward_kwargs.init_adapter_dir" in x for x in ov))

        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            (td / "s3.json").write_text(json.dumps(ok_s3), encoding="utf-8")
            (td / "s4.json").write_text(json.dumps(ok_s4), encoding="utf-8")
            tr = td / "tr.jsonl"
            dv = td / "dv.jsonl"
            tr.write_text("\n".join([
                json.dumps({"source_id": "t_ok", "split": "train", "source_problem": "e", "source_answer": "1", "homeworks": [
                    {"homework_id": "h1", "problem": "p1", "answer": "2", "grade_label": "C", "source_type": "self_built", "difficulty": "easy"},
                    {"homework_id": "h2", "problem": "p2", "answer": "3", "grade_label": "C", "source_type": "self_built", "difficulty": "medium"},
                    {"homework_id": "h3", "problem": "p3", "answer": "4", "grade_label": "D", "source_type": "self_built", "difficulty": "medium"},
                    {"homework_id": "h4", "problem": "p4", "answer": "5", "grade_label": "D", "source_type": "self_built", "difficulty": "hard"},
                ]}),
                json.dumps({"source_id": "t_miss", "split": "train", "source_problem": "e2", "source_answer": "1", "homeworks": [
                    {"homework_id": "m1", "problem": "mp1", "answer": "2", "grade_label": "C", "source_type": "self_built", "difficulty": "easy"},
                    {"homework_id": "m2", "problem": "mp2", "answer": "3", "grade_label": "D", "source_type": "self_built", "difficulty": "medium"},
                ]}),
            ]) + "\n", encoding="utf-8")
            dv.write_text(json.dumps({"source_id": "d1", "split": "dev", "source_problem": "de", "source_answer": "1", "homeworks": [
                {"homework_id": "dh1", "problem": "dp1", "answer": "2", "grade_label": "C", "source_type": "self_built", "difficulty": "medium"},
            ]}) + "\n", encoding="utf-8")
            out = td / "s5_out"
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            r = subprocess.run([
                sys.executable, "-B", "-m", "step5_grpo.step5_cli", "prepare",
                "--step3-summary", str(td / "s3.json"), "--step4-dev-summary", str(td / "s4.json"),
                "--train-manifest", str(tr), "--dev-manifest", str(dv), "--out-dir", str(out),
                "--base-model", "/dev/shm/zhujie_a_group/weights/Qwen3.6-27B",
                "--init-adapter-dir", "/dev/shm/zhujie_a_group/t053_work/s4/best_adapter",
                "--shm-ckpt-dir", "/dev/shm/zhujie_a_group/s5/ckpt",
                "--reward-fn-path", "/tmp/r.py",
                "--student-url", "http://127.0.0.1:19121/v1", "--judge-url", "http://127.0.0.1:19110/v1",
            ], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT))
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            self.assertIn("eligible_problems: 1", r.stdout)
            self.assertIn("excluded_missing_tier: 1", r.stdout)


    def test_outcome_check_and_reward_entrypoint(self) -> None:
        from step5_grpo.grpo_reward import j002_adaptive_grpo_reward
        ok_s3 = {"comparison_complete": True, "proceed_to_step4": True, "cross_delta_pp": 2.5, "rc": 0, "mode": "full", "problems_ref_failed_4x": 0}
        ok_s4 = {"comparison_complete": True}
        with self.assertRaises(RuntimeError):
            assert_step5_prereqs(step3_summary=ok_s3, step4_dev_summary=ok_s4, step4_adapter_dir="/dev/shm/zhujie_a_group/a", outcome_check={"rc": 5, "problems_ref_failed_4x": 1, "effect_valid": False, "formal_admission_ok": False})
        r_inv = j002_adaptive_grpo_reward("j002", "missing tags", extra_info={"ref_visible_tokens": 100})
        self.assertEqual(r_inv, 0.0)
        r_ok = j002_adaptive_grpo_reward("j002", "<diagnosis>D</diagnosis><explanation>E</explanation>", extra_info={"ref_visible_tokens": 100, "hw1_score": 0.5, "hw2_score": 1.0})
        self.assertAlmostEqual(r_ok, 0.75)

if __name__ == "__main__":
    unittest.main()
