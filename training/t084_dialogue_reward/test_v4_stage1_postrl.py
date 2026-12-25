"""CPU tests for T-084 post-RL Eduardo-27B teacher switching, unmixed call counting, and paired comparison."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from .test_v4_stage1 import (
    FAST_RETRY,
    _MockVllmServer,
    _TokenPreservingMockTokenizer,
    _write_synthetic_pool,
)
from .v4_config import (
    DEFAULT_POSTRL_TEACHER_MODEL_ID,
    DEFAULT_POSTRL_TEACHER_WEIGHT_DIR,
    T084V4Config,
    validate_v4_config,
)
from .v4_stage1_launcher import run_stage1_pipeline
from .v4_stage1_paired_compare import compare_pre_vs_post_runs
from .v4_stage1_pool_and_clients import load_author_single_pool, slice_pool_groups


class TestT084Stage1PostRL(unittest.TestCase):
    def test_01_teacher_arm_validation_locks(self) -> None:
        # Default native arm still locks Qwen3.8-27B and rejects Eduardo-27B
        validate_v4_config(T084V4Config())
        with self.assertRaises(ValueError):
            validate_v4_config(
                T084V4Config(
                    teacher_model_id=DEFAULT_POSTRL_TEACHER_MODEL_ID,
                    teacher_model_dir=DEFAULT_POSTRL_TEACHER_WEIGHT_DIR,
                )
            )

        # Post-RL arm accepts Eduardo-27B and rejects native Qwen3.8-27B / 4B / Qwen4
        cfg_post = T084V4Config(
            teacher_arm="eduardo_27b_postrl",
            teacher_model_id=DEFAULT_POSTRL_TEACHER_MODEL_ID,
            teacher_model_dir=DEFAULT_POSTRL_TEACHER_WEIGHT_DIR,
        )
        validate_v4_config(cfg_post)

        with self.assertRaises(ValueError):
            validate_v4_config(T084V4Config(teacher_arm="eduardo_27b_postrl"))
        with self.assertRaises(ValueError):
            validate_v4_config(T084V4Config(teacher_arm="unknown_arm"))

    def test_02_launcher_postrl_arm_slice_sha_lock_and_unmixed_call_counts(self) -> None:
        tok = _TokenPreservingMockTokenizer()
        with tempfile.TemporaryDirectory() as td, _MockVllmServer(tok) as srv:
            base = Path(td)
            p_ids, p_t023 = _write_synthetic_pool(base, total_sources=8, author_single=6, triples=1)
            ordered, _ = load_author_single_pool(base, pool_ids_path=p_ids, t023_path=p_t023, expected_author_single=6)
            _, slice_m = slice_pool_groups(ordered, count=4, offset=0)
            expected_sha = slice_m["slice_manifest_sha256"]

            cfg_post = T084V4Config(
                teacher_arm="eduardo_27b_postrl",
                teacher_model_id="Eduardo-27b-3bbf17e",
                teacher_model_dir=str(base / "weights/Eduardo-27b-3bbf17e"),
            )
            endpoints = {
                "teacher_api_bases": [srv.api_base],
                "teacher_served_model": cfg_post.teacher_model_id,
                "judge_api_bases": [srv.api_base],
                "student_api_bases": [srv.api_base],
            }

            # Wrong expected_slice_sha256 must hard-stop BEFORE issuing any request
            with self.assertRaises(ValueError):
                run_stage1_pipeline(
                    base_dir=base,
                    run_id="bad_sha",
                    cfg=cfg_post,
                    num_groups=4,
                    offset=0,
                    gate_groups=2,
                    batch_size=4,
                    expected_slice_sha256="0" * 64,
                    pool_ids_path=p_ids,
                    t023_path=p_t023,
                    expected_author_single=6,
                    external_endpoints=endpoints,
                    tokenizer=tok,
                    require_real_verl=False,
                    retry_override=FAST_RETRY,
                    min_data_free_gib=0.0,
                    min_shm_free_gib=0.0,
                )
            self.assertEqual(len(srv.teacher_requests), 0)

            # Matching expected_slice_sha256 runs cleanly with Eduardo-27b served model & unmixed call counts
            res_post = run_stage1_pipeline(
                base_dir=base,
                run_id="post_run",
                cfg=cfg_post,
                num_groups=4,
                offset=0,
                gate_groups=2,
                batch_size=4,
                expected_slice_sha256=expected_sha,
                pool_ids_path=p_ids,
                t023_path=p_t023,
                expected_author_single=6,
                external_endpoints=endpoints,
                tokenizer=tok,
                require_real_verl=False,
                retry_override=FAST_RETRY,
                min_data_free_gib=0.0,
                min_shm_free_gib=0.0,
            )
            self.assertEqual(res_post["status"], "STAGE1_DONE")
            self.assertEqual(res_post["teacher_arm"], "eduardo_27b_postrl")
            self.assertEqual(res_post["teacher_model_id"], "Eduardo-27b-3bbf17e")
            self.assertTrue(all(r["model"] == "Eduardo-27b-3bbf17e" for r in srv.teacher_requests))

            # Verify Inbox #20 unmixed call breakdown: student_classroom_turns > 64 lessons (multi-turn per lesson!)
            cb = res_post["call_breakdown"]
            self.assertGreater(cb["teacher_turns"], 64)
            self.assertGreater(cb["student_classroom_turns"], 64)
            self.assertEqual(cb["judge_votes"], 64 * 6)
            self.assertEqual(cb["posttest_trials"], 64 * 16)
            self.assertEqual(res_post["failure_breakdown"]["judge_vote_failures"], 0)
            self.assertEqual(res_post["failure_breakdown"]["posttest_trial_failures"], 0)
            self.assertEqual(res_post["failure_breakdown"]["classroom_tech_failures"], 0)
            self.assertEqual(res_post["length_truncation_summary"]["total_lessons"], 64)
            self.assertEqual(res_post["length_truncation_summary"]["prefix_bad_lessons"], 0)

            # Also run native pre-RL arm on the exact same 4 groups and test paired comparison end-to-end
            res_pre = run_stage1_pipeline(
                base_dir=base,
                run_id="pre_run",
                cfg=T084V4Config(),
                num_groups=4,
                offset=0,
                gate_groups=2,
                batch_size=4,
                expected_slice_sha256=expected_sha,
                pool_ids_path=p_ids,
                t023_path=p_t023,
                expected_author_single=6,
                external_endpoints={
                    "teacher_api_bases": [srv.api_base],
                    "teacher_served_model": "Qwen/Qwen3.8-27B",
                    "judge_api_bases": [srv.api_base],
                    "student_api_bases": [srv.api_base],
                },
                tokenizer=tok,
                require_real_verl=False,
                retry_override=FAST_RETRY,
                min_data_free_gib=0.0,
                min_shm_free_gib=0.0,
            )
            self.assertEqual(res_pre["status"], "STAGE1_DONE")

            cmp = compare_pre_vs_post_runs(
                base / "runs/t084_dialogue_reward/pre_run",
                base / "runs/t084_dialogue_reward/post_run",
                n_bootstrap=500,
                seed=20261225,
                verify_reconstruct=True,
            )
            self.assertEqual(cmp["slice_manifest_sha256"], expected_sha)
            self.assertEqual(cmp["n_paired_problems"], 4)
            self.assertTrue(cmp["reconstruct"]["pre_ok"])
            self.assertTrue(cmp["reconstruct"]["post_ok"])
            self.assertEqual(len(cmp["comparison_table"]), 13)
            self.assertEqual(
                cmp["paired_32_summary"]["sigma_decreased_n"]
                + cmp["paired_32_summary"]["sigma_increased_n"]
                + cmp["paired_32_summary"]["sigma_unchanged_n"],
                4,
            )
            self.assertIn("final_reward_sigma", cmp["convergence_decomposition"])
            self.assertIn("posttest_accuracy_sigma_passed_lessons", cmp["convergence_decomposition"])
            self.assertIn("gate_rejection_rate", cmp["convergence_decomposition"])
            # Zero raw dataset text leaked in paired comparison JSON
            cmp_txt = json.dumps(cmp, ensure_ascii=False)
            self.assertNotIn("Transfer A for", cmp_txt)
            self.assertNotIn("Secret teacher reasoning", cmp_txt)


if __name__ == "__main__":
    unittest.main()
