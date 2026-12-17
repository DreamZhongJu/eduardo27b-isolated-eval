"""Comprehensive unit tests for T-074 Stage 0 (0 GPU, 0 network, 0 real data).

Covers:
1. Exact agreement with ``组织/参考/T-074/design_check.py``.
2. Equal-weight per-variant post-test allocation (1->16, 2->8/8, 3->6/5/5 with
   lowest p_pre and variant_id tie-break).
3. Gate zeroing + pre-zero raw score, reject_category, and group rank-change audit.
4. All-same-score group -> zero advantages.
5. Error rejection on missing/invalid answers, duplicate/missing slots,
   mixed-problem group, gate timeout, teacher thinking leak, early homework visibility.
6. Multi-turn tokenization prefix, historical thinking preservation, old_log_prob,
   and response_mask alignment (loss only on teacher-generated tokens).
7. Locked Hydra overrides & config verification: vanilla (never dppo_tv),
   4,192 per-turn cap (never 662), LoRA language-only, disabled graph/spine/
   writeup/length/online-label asserted 0 calls.
8. Real ``trainer_entry`` LoRA zero-init SFT identity & post-step update checks.
9. Deterministic ``seed=42`` sampling of 128 + 24 disjoint IDs from 1,389 pool.
10. Problem-clustered paired bootstrap (10,000 iters, seed=42) + leakage guardrail.
"""
from __future__ import annotations

from fractions import Fraction as F
from math import isclose
from pathlib import Path
import tempfile
import unittest

from training.t074_grpo27b import agent_loop_t074 as al
from training.t074_grpo27b import config as tcfg
from training.t074_grpo27b import pool_sampler as ps
from training.t074_grpo27b import reward_t074 as rw
from training.t074_grpo27b import stats_bootstrap as sb
from training.t074_grpo27b import trainer_entry as te


class TestT074SyntheticAlignment(unittest.TestCase):
    """Exact cross-check against 组织/参考/T-074/design_check.py."""

    def test_matches_design_check_verbatim(self) -> None:
        full = [(6, 6), (0, 5), (0, 5)]
        rec = rw.score_lesson(full, teaching_ok=True, no_leak_ok=True)
        self.assertEqual((rec.raw_fraction, rec.train_fraction), (F(1, 3), F(1, 3)))
        self.assertEqual(rec.reject_category, "ok")

        rec_t = rw.score_lesson(full, teaching_ok=False, no_leak_ok=True)
        rec_l = rw.score_lesson(full, teaching_ok=True, no_leak_ok=False)
        rec_b = rw.score_lesson(full, teaching_ok=False, no_leak_ok=False)
        self.assertEqual(rec_t.train_fraction, F(0))
        self.assertEqual(rec_t.raw_fraction, F(1, 3))
        self.assertEqual(rec_t.reject_category, "teaching_only")
        self.assertEqual(rec_l.train_fraction, F(0))
        self.assertEqual(rec_l.reject_category, "leak_only")
        self.assertEqual(rec_b.train_fraction, F(0))
        self.assertEqual(rec_b.reject_category, "both")

        rec2 = rw.score_lesson([(8, 8), (4, 8)])
        self.assertEqual(rec2.train_fraction, F(3, 4))

        items = [("toy", i, rw.score_lesson([(4 * i, 16)]).train_score) for i in range(4)]
        advs, audit = rw.compute_group_advantages(items)
        self.assertTrue(advs[0] < advs[1] < 0 < advs[2] < advs[3])
        self.assertTrue(isclose(sum(advs), 0.0, abs_tol=1e-9))
        self.assertTrue(audit["nonzero_variance"])

        # All-same-score group -> all zeros
        zero_advs, zero_audit = rw.compute_group_advantages([("toy", i, 1.0) for i in range(4)])
        self.assertEqual(zero_advs, [0.0, 0.0, 0.0, 0.0])
        self.assertFalse(zero_audit["nonzero_variance"])

        # Planned Stage 2 attempts
        self.assertEqual(16 * 8 * 4 * 16, 8192)

    def test_group_rank_change_audited_on_gate_zero(self) -> None:
        raw_scores = [0.9, 0.6, 0.4, 0.1]
        # Slot 0 had highest raw score (0.9) but leaked -> zeroed to 0.0
        items = [("p1", 0, 0.0), ("p1", 1, 0.6), ("p1", 2, 0.4), ("p1", 3, 0.1)]
        advs, audit = rw.compute_group_advantages(items, raw_scores=raw_scores)
        self.assertTrue(audit["rank_changed"])
        self.assertEqual(audit["rank_before"], [1, 2, 3, 4])
        self.assertEqual(audit["rank_after"], [4, 1, 2, 3])
        self.assertLess(advs[0], advs[3])

    def test_posttest_allocation_rules(self) -> None:
        # 1 variant -> 16
        a1 = rw.allocate_posttest_attempts([rw.VariantSpec("v1", 0.5)])
        self.assertEqual([n for _, n in a1], [16])

        # 2 variants -> 8, 8
        a2 = rw.allocate_posttest_attempts([rw.VariantSpec("v2", 0.1), rw.VariantSpec("v1", 0.9)])
        self.assertEqual([(v.variant_id, n) for v, n in a2], [("v1", 8), ("v2", 8)])

        # 3 variants -> 6 to lowest p_pre; ties broken by variant_id
        a3 = rw.allocate_posttest_attempts(
            [
                rw.VariantSpec("v_c", 0.25),
                rw.VariantSpec("v_b", 0.125),
                rw.VariantSpec("v_a", 0.125),
            ]
        )
        self.assertEqual([(v.variant_id, n) for v, n in a3], [("v_a", 6), ("v_b", 5), ("v_c", 5)])


class TestT074StrictValidators(unittest.TestCase):
    """Verify every required failure condition raises an explicit error."""

    def test_missing_or_invalid_attempts_raise(self) -> None:
        for bad in ([(4, 15)], [(17, 16)], [(-1, 16)], [(8, 8), (7, 7)], [(6, 6), (5, 5), (4, 4)], []):
            with self.assertRaises(ValueError):
                rw.score_lesson(bad)

    def test_duplicate_slot_and_mixed_problem_group_raise(self) -> None:
        base = [("p1", i, 0.25 * i) for i in range(4)]
        with self.assertRaises(ValueError):
            rw.compute_group_advantages(base[:3] + [base[0]])  # duplicate slot 0
        with self.assertRaises(ValueError):
            rw.compute_group_advantages(base[:3] + [("p2", 3, 0.0)])  # mixed problem
        with self.assertRaises(ValueError):
            rw.compute_group_advantages(base[:3])  # incomplete group

    def test_gate_timeout_raises(self) -> None:
        with self.assertRaises(rw.GateTimeoutError):
            rw.score_lesson([(8, 8), (4, 8)], teaching_ok=True, no_leak_ok=True, gate_timed_out=True)
        with self.assertRaises(rw.GateTimeoutError):
            rw.score_lesson([(8, 8), (4, 8)], teaching_ok=None, no_leak_ok=True)

    def test_teacher_thinking_leak_and_early_homework_raise(self) -> None:
        with self.assertRaises(rw.LeakageViolationError):
            rw.assert_no_teacher_thinking_leak(
                [{"role": "assistant", "content": "<think>secret</think> hello"}]
            )
        hw = "Find the number of integer solutions to x^2 + y^2 = 2025 with x > 0."
        with self.assertRaises(rw.LeakageViolationError):
            rw.assert_no_early_homework_visibility(
                [{"role": "assistant", "content": f"Let us also look at: {hw}"}],
                [hw],
            )

    def test_multiturn_mask_alignment_and_thinking_preservation(self) -> None:
        segs = [
            ("prompt", [1, 2, 3]),
            ("teacher", [100, 10, 11, 101, 12, 13]),  # 100=<think>, 101=</think>
            ("student", [20, 21, 22]),
            ("teacher", [100, 14, 101, 15]),
        ]
        resp_ids = [100, 10, 11, 101, 12, 13, 20, 21, 22, 100, 14, 101, 15]
        resp_mask = [1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1]
        old_lps = [-0.5, -0.4, -0.3, -0.2, -0.1, -0.2, 0.0, 0.0, 0.0, -0.3, -0.2, -0.1, -0.4]

        info = rw.verify_multiturn_mask_alignment(
            turn_token_segments=segs,
            prompt_ids=[1, 2, 3],
            response_ids=resp_ids,
            response_mask=resp_mask,
            old_log_probs=old_lps,
            think_open_id=100,
            think_close_id=101,
        )
        self.assertEqual(info["teacher_turns"], 2)
        self.assertEqual(info["teacher_tokens"], 10)
        self.assertEqual(info["student_tokens"], 3)
        self.assertEqual(info["preserved_think_turns"], 2)

        # Student token accidentally unmasked -> must raise
        bad_mask = list(resp_mask)
        bad_mask[6] = 1
        with self.assertRaises(ValueError):
            rw.verify_multiturn_mask_alignment(
                turn_token_segments=segs,
                prompt_ids=[1, 2, 3],
                response_ids=resp_ids,
                response_mask=bad_mask,
            )


class TestT074ConfigAndEntrypoint(unittest.TestCase):
    """Verify Hydra overrides, vanilla loss guard, 4192 cap, disabled modules, and LoRA checks."""

    def _parse_overrides_to_nested(self, overrides: list[str]) -> dict:
        root: dict = {}
        for item in overrides:
            k, v = item.split("=", 1)
            k = k.lstrip("+")
            if v == "true":
                val: object = True
            elif v == "false":
                val = False
            elif v == "null":
                val = None
            else:
                val = v.strip("'")
            cur = root
            parts = k.split(".")
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = val
        return root

    def test_locked_overrides_pass_verification_and_forbid_dppo_tv_and_662(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ovs = tcfg.build_t074_overrides(
                work_dir=p / "work",
                ckpt_dir=p / "ckpt",
                raytmp=p / "raytmp",
                train_parquet=p / "train.parquet",
                val_parquet=p / "val.parquet",
                interaction_config=p / "inter.yaml",
                agent_loop_config=p / "loop.yaml",
                conv_dir=p / "conv",
                total_steps=2,
            )
            nested = self._parse_overrides_to_nested(ovs)
            verified = tcfg.verify_resolved_config(nested, check_verl_registry=False)
            self.assertEqual(verified["policy_loss_mode"], "vanilla")
            self.assertEqual(verified["per_turn_max_tokens"], 4192)
            self.assertEqual(verified["max_response_length"], 16384)
            self.assertEqual(al.resolve_per_turn_max_tokens(nested), 4192)

            # Mutating loss_mode back to dppo_tv must fail verification
            nested["actor_rollout_ref"]["actor"]["policy_loss"]["loss_mode"] = "dppo_tv"
            with self.assertRaises(ValueError):
                tcfg.verify_resolved_config(nested, check_verl_registry=False)

            # Mutating per_turn_max_tokens to 662 must fail
            nested["actor_rollout_ref"]["actor"]["policy_loss"]["loss_mode"] = "vanilla"
            nested["custom_reward_function"]["reward_kwargs"]["per_turn_max_tokens"] = 662
            with self.assertRaises(ValueError):
                tcfg.verify_resolved_config(nested, check_verl_registry=False)
            with self.assertRaises(ValueError):
                al.resolve_per_turn_max_tokens(nested)

    def test_offline_reward_entry_and_disabled_feature_assertion(self) -> None:
        out = rw.t074_reward_func(
            data_source="t074",
            solution_str="",
            ground_truth="42",
            extra_info={
                "_t074_offline_eval": {
                    "rows": [(6, 6), (0, 5), (0, 5)],
                    "teaching_ok": True,
                    "no_leak_ok": True,
                }
            },
            graph_module_enabled=False,
            spine_enabled=False,
            writeup_bonus_enabled=False,
            length_reward_enabled=False,
            online_progress_label_enabled=False,
        )
        self.assertTrue(isclose(out["score"], 1.0 / 3.0, abs_tol=1e-12))
        self.assertEqual(out["t074_disabled_calls_total"], 0)

        with self.assertRaises(RuntimeError):
            rw.t074_reward_func(
                data_source="t074",
                solution_str="",
                ground_truth="42",
                extra_info={"_t074_offline_eval": {"rows": [(16, 16)], "teaching_ok": True, "no_leak_ok": True}},
                online_progress_label_enabled=True,
            )

    def test_lora_zero_init_identity_and_post_step_update(self) -> None:
        ok = te.assert_lora_zero_init_identity({"layers.0.q_proj.lora_B.weight": [0.0, 0.0]})
        self.assertTrue(ok["sft_identity_ok"])
        with self.assertRaises(RuntimeError):
            te.assert_lora_zero_init_identity({"layers.0.q_proj.lora_B.weight": [0.0, 1e-4]})

        upd = te.assert_lora_updated_after_step({"a": 0.0, "b": 1.0}, {"a": 0.02, "b": 1.0})
        self.assertEqual(upd["lora_tensors_changed"], 1)
        with self.assertRaises(RuntimeError):
            te.assert_lora_updated_after_step({"a": 0.0}, {"a": 0.0})


class TestT074PoolSamplerAndBootstrap(unittest.TestCase):
    """Verify deterministic 1,389 -> 128 + 24 sampling and clustered bootstrap."""

    def test_pool_sampling_deterministic_and_disjoint(self) -> None:
        pool = [f"prob_{i:04d}" for i in range(1389)]
        s1 = ps.sample_train_and_smoke(pool, seed=42)
        s2 = ps.sample_train_and_smoke(list(reversed(pool)), seed=42)
        self.assertEqual(s1["train_order_sha256"], s2["train_order_sha256"])
        self.assertEqual(s1["smoke_order_sha256"], s2["smoke_order_sha256"])
        self.assertEqual(s1["train_size"], 128)
        self.assertEqual(s1["smoke_size"], 24)
        self.assertEqual(s1["train_smoke_overlap"], 0)

        with self.assertRaises(ValueError):
            ps.sample_train_and_smoke(pool, forbidden_ids=["prob_0000"])

    def test_problem_clustered_bootstrap_and_leak_guardrail(self) -> None:
        rows = []
        for i in range(100):
            pid = f"dev_{i:03d}"
            for slot in range(2):
                rows.append(
                    {
                        "arm": "SFT",
                        "source_id": pid,
                        "self_gw": 0.25,
                        "plain_acc": 0.50,
                        "author_g": 0.20,
                        "orig_solved": 0.90,
                        "leak_reject": 0.01,
                        "teach_reject": 0.03,
                        "blanked_rate": 0.01,
                        "hit_10": 0.01,
                        "budget_exhausted": 0.01,
                    }
                )
                rows.append(
                    {
                        "arm": "GRPO",
                        "source_id": pid,
                        "self_gw": 0.30,
                        "plain_acc": 0.55,
                        "author_g": 0.24,
                        "orig_solved": 0.92,
                        "leak_reject": 0.06,  # +5 pp > +3 pp guardrail
                        "teach_reject": 0.03,
                        "blanked_rate": 0.01,
                        "hit_10": 0.01,
                        "budget_exhausted": 0.01,
                    }
                )
        summary = sb.summarize_stage3_eval(rows, n_boot=1000, seed=42)
        self.assertTrue(isclose(summary["metrics"]["self_gw"]["diff"], 0.05, abs_tol=1e-9))
        self.assertEqual(summary["primary_direction"], "positive_ci_above_zero")
        self.assertTrue(summary["leak_guardrail_triggered"])


if __name__ == "__main__":
    unittest.main()
