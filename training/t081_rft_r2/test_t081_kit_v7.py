"""T-081 kit v7 (Inbox #11): Unit tests for /dev/shm-only storage, SHM gates, 11G quota pass,
locked 394 author count, non-compressible token_budget finish_reason check, and descriptive self_generated G/W.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from training.t081_rft_r2 import (
    eval_r2_dev500,
    prepare_problem_lists,
    pro5000_cpu_preflight,
    runtime_guards,
)
from training.t081_rft_r2.test_t081_e2e_parity import _ByteTokenizer


class TestKitV7Inbox11(unittest.TestCase):
    def test_write_dir_outside_shm_aborts(self) -> None:
        """Required unit test 1 (Inbox #11): any write/cache dir outside /dev/shm MUST raise ValueError."""
        with self.assertRaisesRegex(ValueError, "WRITE_DIR_NOT_UNDER_SHM"):
            runtime_guards.assert_all_write_dirs_under_shm(
                ["/dev/shm/zhujie_a_group/t081_work/run_v1", "/data/users/zhujie/runs/t081"]
            )
        with self.assertRaisesRegex(ValueError, "WRITE_DIR_NOT_UNDER_SHM"):
            runtime_guards.assert_all_write_dirs_under_shm(["/home/zhujie/.cache/vllm"])

        ok_dirs = runtime_guards.assert_all_write_dirs_under_shm(
            [
                "/dev/shm/zhujie_a_group/t081_work",
                "/dev/shm/zhujie_a_group/t081_work/run_v1",
                "/dev/shm/zhujie_a_group/t081_work/cache/vllm",
            ]
        )
        self.assertEqual(len(ok_dirs), 3)

    def test_insufficient_shm_aborts_and_a7_remerge_adds_51g(self) -> None:
        """Required unit test 2 (Inbox #11): insufficient /dev/shm blocks; missing A7 adds +51G."""
        with tempfile.TemporaryDirectory() as td:
            present = Path(td) / "a7_present"
            present.mkdir()
            (present / "model-00001-of-00002.safetensors").write_bytes(b"x")
            absent = Path(td) / "a7_absent"

            self.assertEqual(runtime_guards.compute_required_shm_gib(1, a7_merged_dir=present), 20.0)
            self.assertEqual(runtime_guards.compute_required_shm_gib(1, a7_merged_dir=absent), 71.0)
            self.assertEqual(runtime_guards.compute_required_shm_gib(2, a7_merged_dir=present), 120.0)
            self.assertEqual(runtime_guards.compute_required_shm_gib(2, a7_merged_dir=absent), 171.0)
            self.assertEqual(runtime_guards.compute_required_shm_gib(3, a7_merged_dir=present), 20.0)
            self.assertEqual(runtime_guards.compute_required_shm_gib(3, a7_merged_dir=absent), 71.0)

        q_ok = "Disk quotas for user zhujie:\n/dev/nvme1n1  250G  300G  500G\n"
        # Stage 1/3: 19 GiB < 20 GiB -> FAIL
        du_19g = lambda p: SimpleNamespace(free=int((19 if "shm" in str(p) else 400) * (1024 ** 3)))
        res1 = runtime_guards.check_storage_and_quota(
            min_shm_free_gib=20.0, disk_usage_fn=du_19g, runner=lambda _c: (0, q_ok, "")
        )
        self.assertFalse(res1["ok"])
        self.assertTrue(any("shm_free_below_min" in e for e in res1["errors"]))

        # Stage 2: 110 GiB < 120 GiB -> FAIL
        du_110g = lambda p: SimpleNamespace(free=int((110 if "shm" in str(p) else 400) * (1024 ** 3)))
        res2 = runtime_guards.check_storage_and_quota(
            min_shm_free_gib=120.0, disk_usage_fn=du_110g, runner=lambda _c: (0, q_ok, "")
        )
        self.assertFalse(res2["ok"])
        self.assertTrue(any("shm_free_below_min" in e for e in res2["errors"]))

    def test_11g_personal_quota_does_not_block(self) -> None:
        """Required unit test 3 (Inbox #11): personal quota at 11 GiB prints info ONLY and does NOT block."""
        q_11g = "Disk quotas for user zhujie:\n/dev/nvme1n1  289G  300G  500G\n"
        du_ok = lambda p: SimpleNamespace(free=int((170 if "shm" in str(p) else 50) * (1024 ** 3)))
        res = runtime_guards.check_storage_and_quota(
            min_shm_free_gib=120.0,
            disk_usage_fn=du_ok,
            runner=lambda _c: (0, q_11g, ""),
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["errors"], [])
        self.assertAlmostEqual(res["quota_free_gib"], 11.0, places=2)
        self.assertFalse(res["data_and_quota_blocking"])
        self.assertTrue(any("quota_below_15g_print_only" in n for n in res["info_notes"]))

    def test_item3_author_locked_394_and_item4_token_budget_finish_reason(self) -> None:
        # Item 3: 394 locked in both eval_r2_dev500 and prepare_problem_lists
        self.assertEqual(eval_r2_dev500.LOCKED_DEV500_AUTHOR_PAPER_TRANSFER_PROBLEMS, 394)
        self.assertEqual(prepare_problem_lists.LOCKED_DEV500_AUTHOR_PROBLEMS, 394)

        # Item 4: 4 scenarios all match expected finish_reason (including token_budget)
        rec = pro5000_cpu_preflight.run_4_scenario_request_parity_with_tokenizer(_ByteTokenizer())
        self.assertTrue(rec["all_channels_byte_identical"])
        self.assertEqual(rec["scenarios"]["token_budget"]["finish_reason"], "token_budget")
        self.assertEqual(rec["scenarios"]["token_budget"]["expected_finish"], "token_budget")
        self.assertTrue(rec["scenarios"]["token_budget"]["channels_match"]["finish_reason_matches_expected"])

    def test_item5_descriptive_self_generated_only_gw_reported_without_affecting_criteria(self) -> None:
        """Inbox #11 Item 5: Stage 3 summary reports descriptive 3-arm G/W & paired CIs strictly on
        ``origin == 'self_generated'`` variants without feeding into Criterion 2/4.
        """
        prob_by_id = {
            f"p{i:03d}": {
                "source_id": f"p{i:03d}",
                "selfbuilt_variants": [
                    {
                        "variant_id": "v_sg",
                        "problem": "Solve 2x=8.",
                        "answer": "4",
                        "p_pre": 0.25,
                        "n_correct_hybrid": 4,
                        "b": 1.0,
                        "origin": "self_generated",
                    },
                    {
                        "variant_id": "v_pt",
                        "problem": "Solve 3x=12.",
                        "answer": "4",
                        "p_pre": 0.25,
                        "n_correct_hybrid": 4,
                        "b": 1.0,
                        "origin": "paper_transfer",
                    },
                ],
            }
            for i in range(4)
        }
        records = []
        for i in range(4):
            sid = f"p{i:03d}"
            for arm, sg_bits, pt_bits in (
                ("A7", [1] * 4 + [0] * 4, [1] * 8),
                ("R2-sel", [1] * 7 + [0] * 1, [0] * 8),
                ("R2-rand", [1] * 5 + [0] * 3, [1] * 8),
            ):
                records.append(
                    {
                        "arm_id": arm,
                        "source_id": sid,
                        "dialogue_idx": 0,
                        "problem": "Solve 2x=8.",
                        "messages": [],
                        "scores": {"wnorm_g_over_w": 0.2, "author_transfer_g": 0.1},
                        "posttest_chunks": {
                            "v_sg": {"chunk_a": sg_bits, "chunk_b": sg_bits},
                            "v_pt": {"chunk_a": pt_bits, "chunk_b": pt_bits},
                        },
                        "deterministic_leak": {"leaked": False, "broad_unflagged_mention": False},
                        "no_leak": "OK",
                        "blanked_turns": 0,
                        "finish_reason": "end_of_conversation",
                    }
                )
        summary = eval_r2_dev500.summarize_stage3_records(
            records, mode="smoke", prob_by_id=prob_by_id, n_bootstrap=200, seed=42
        )
        sg = summary["descriptive_self_generated_only_gw"]
        self.assertTrue(sg["descriptive_only"])
        self.assertEqual(sg["origin_filter"], "self_generated")
        # R2-sel has 14/16 on v_sg vs A7's 8/16 (ignoring v_pt where R2-sel had 0/16) -> strictly positive contrast!
        self.assertEqual(sg["arms"]["R2-sel"]["n_problems"], 4)
        self.assertGreater(sg["arms"]["R2-sel"]["gw_mean_pct"], sg["arms"]["A7"]["gw_mean_pct"])
        self.assertGreater(sg["contrasts"]["R2-sel_minus_A7"]["point_pp"], 0.0)
        self.assertIsNotNone(sg["contrasts"]["R2-sel_minus_A7"]["ci_low_pp"])
        self.assertIsNotNone(sg["contrasts"]["R2-sel_minus_R2-rand"]["point_pp"])


if __name__ == "__main__":
    unittest.main()
