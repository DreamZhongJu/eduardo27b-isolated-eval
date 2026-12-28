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
from training.t074_grpo27b import preflight_cpu as pc
from training.t074_grpo27b import reward_audit as ra
from training.t074_grpo27b import reward_t074 as rw
from training.t074_grpo27b import smoke_report as sr
from training.t074_grpo27b import stage1_smoke as s1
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
            elif v.startswith("[") and v.endswith("]"):
                val = [x.strip() for x in v[1:-1].split(",") if x.strip()]  # Hydra yields a list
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


def _synthetic_frozen_set(root):
    """Provide the original receipt fields as records, never calculated stand-ins."""
    import json
    import random
    pool = [f"synthetic_{i:04d}" for i in range(1389)]
    (root / "pool_ids.jsonl").write_text("".join(json.dumps({"source_id": v}) + "\n" for v in reversed(pool)))
    selected = random.Random(42).sample(pool, 152)
    ps.write_manifest_summary_0600(root / "manifests", {
        "train_ids": selected[:128], "smoke_ids": selected[128:], "pool_size": 1389, "seed": 42,
        "train_size": 128, "smoke_size": 24, "train_smoke_overlap": 0, "forbidden_overlap": 0,
        "smoke_order_sha256": pc.EXPECTED_SMOKE_ORDER_SHA256,
        "train_order_sha256": pc.EXPECTED_TRAIN_ORDER_SHA256,
    })
    # Sparse placeholders exercise stat against the actual T-053 recorded sizes.
    for name in ("sft", "student", "qwen4", "adapter", "base"):
        (root / name).mkdir()
    for directory, sizes in (("sft", pc.SHARD_BYTES), ("adapter", pc.ADAPTER_BYTES)):
        for name, size in sizes.items():
            with (root / directory / name).open("wb") as f:
                f.truncate(size)
    (root / "sft/chat_template.jinja").write_text("preserve_thinking")
    return selected[128:]


class TestFrozenManifest(unittest.TestCase):
    def test_frozen_set_rejects_conflicts_without_digest_calls(self):
        import json
        from unittest import mock
        with tempfile.TemporaryDirectory() as td, \
                mock.patch("hashlib.sha256", side_effect=AssertionError), \
                mock.patch("hashlib.md5", side_effect=AssertionError):
            root = Path(td)
            _synthetic_frozen_set(root)
            folder = root / "manifests"
            pool = root / "pool_ids.jsonl"

            def check():
                return pc.frozen_manifest(folder, pool)

            info, ids = check()
            self.assertEqual(len(ids), 24)
            self.assertEqual(info["prior_report"], "not_recorded")
            self.assertEqual(info["manifest_files"], 3)
            summary_path = folder / "manifest_summary.json"
            original = json.loads(summary_path.read_text())
            for key, value in (("seed", 43), ("pool_size", 1388), ("smoke_size", 23),
                               ("manifest_files", 4), ("manifest_bytes", {"smoke_24_ids.jsonl": 1}),
                               ("smoke_order_sha256", pc.EXPECTED_TRAIN_ORDER_SHA256),
                               ("train_order_sha256", pc.EXPECTED_SMOKE_ORDER_SHA256),
                               ("smoke_ids", ids[::-1]), ("smoke_order_sha256", None)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    summary_path.write_text(json.dumps({**original, key: value}))
                    check()
            summary_path.write_text(json.dumps(original))
            for path in (folder / "smoke_24_ids.jsonl", folder / "train_128_ids.jsonl", pool):
                rows = path.read_text().splitlines()
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    check()
                for bad in ([], rows[:-1], rows + rows[:1], [rows[1]] + rows[1:], ["{}"] + rows[1:]):
                    path.write_text("\n".join(bad))
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        check()
                if path != pool:
                    for bad in (rows[::-1], ['{"source_id":"replacement"}'] + rows[1:]):
                        path.write_text("\n".join(bad))
                        with self.assertRaises(ValueError):
                            check()
                path.write_text("\n".join(rows))
            extra = folder / "smoke_25_ids.jsonl"
            extra.write_text("{}")
            with self.assertRaises(ValueError):
                check()
            extra.unlink()
            (root / "preflight").mkdir()
            prior = root / "preflight/preflight_cpu_report.json"
            prior.write_text(json.dumps({"pool": original}))
            self.assertEqual(check()[0]["prior_report"], "present")
            prior.write_text(json.dumps({"pool": {**original, "smoke_size": 25}}))
            with self.assertRaisesRegex(ValueError, "prior report conflict"):
                check()
            shard = next(iter(pc.SHARD_BYTES))
            for negative in ({"pool": {"pool_ids_exists": False}},
                             {"sft": {"shards_ok": False}},
                             {"sft": {"merged_exists": False}},
                             {"sft": {"shard_checks": {shard: {"exists": False}}}}):
                prior.write_text(json.dumps(negative))
                with self.assertRaisesRegex(ValueError, "prior report conflict"):
                    check()
            for partial in ({}, {"pool": {}}, {"sft": {"shard_checks": {shard: {}}}}):
                prior.write_text(json.dumps(partial))
                self.assertEqual(check()[0]["prior_report"], "present")
            (root / "sft/model-extra.safetensors").touch()
            self.assertFalse(pc.check_shards(root / "sft")[1])
            (root / "sft/model-extra.safetensors").unlink()
            (root / "sft" / next(iter(pc.SHARD_BYTES))).write_text("short")
            self.assertFalse(pc.check_shards(root / "sft")[1])



class TestT074PoolSamplerAndBootstrap(unittest.TestCase):
    """Verify deterministic 1,389 -> 128 + 24 sampling and clustered bootstrap."""

    def test_pool_sampling_deterministic_and_disjoint(self) -> None:
        pool = [f"prob_{i:04d}" for i in range(1389)]
        s1 = ps.sample_train_and_smoke(pool, seed=42)
        s2 = ps.sample_train_and_smoke(list(reversed(pool)), seed=42)
        self.assertEqual(s1["train_ids"], s2["train_ids"])
        self.assertEqual(s1["smoke_ids"], s2["smoke_ids"])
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


class TestT074KitV3Fixes(unittest.TestCase):
    """Verify the 3 dual-review kit-v3 fixes: trainer hooks, GPU-pinned launcher, smoke report."""

    def test_bound_trainer_enforces_step0_and_step_update_audits(self) -> None:
        import json

        class FakeWG:
            def __init__(self) -> None:
                self.b_val = 0.0

            def _t074_lora_snapshot(self):
                return (
                    {"layers.0.q_proj.lora_B.weight": self.b_val},
                    {"layers.0.q_proj.lora_B.weight": self.b_val * self.b_val},
                )

        class FakeOutput:
            def __init__(self, metrics: dict) -> None:
                self.meta_info = {"metrics": metrics}

        class FakeTrainer:
            def __init__(self) -> None:
                self.actor_rollout_wg = FakeWG()

            def init_workers(self) -> None:
                return None

            def _update_actor(self, batch):
                self.actor_rollout_wg.b_val += 0.05
                return FakeOutput(
                    {
                        "training/rollout_probs_diff_mean": 0.002,
                        "training/rollout_probs_diff_max": 0.015,
                        "actor/kl_loss": 0.0004,
                        "actor/pg_clipfrac": 0.01,
                        "timing_s/step": 420.0,
                        "timing_s/gen": 300.0,
                        "timing_s/update_actor": 90.0,
                    }
                )

        with tempfile.TemporaryDirectory() as td:
            audit_path = Path(td) / "t074_step_audit.jsonl"
            wrapped_cls = te.bound_t074_trainer(FakeTrainer, audit_jsonl=audit_path)
            tr = wrapped_cls()
            tr.init_workers()
            tr._update_actor(object())

            rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["event"], "step0_lora_init")
            self.assertTrue(rows[0]["sft_identity_ok"])
            self.assertEqual(rows[1]["event"], "step_update_audit")
            self.assertEqual(rows[1]["step"], 1)
            self.assertGreater(rows[1]["max_l2_delta"], 0.0)
            self.assertTrue(isclose(rows[1]["rollout_probs_diff_mean"], 0.002, abs_tol=1e-9))
            self.assertTrue(isclose(rows[1]["rollout_probs_diff_max"], 0.015, abs_tol=1e-9))
            self.assertTrue(isclose(rows[1]["actor_kl_loss"], 0.0004, abs_tol=1e-9))

    def test_service_plan_pins_gpus_and_script_does_not_unset_cuda_visible_devices(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            plan = s1.build_service_plan(
                py_exe=Path("/env/python"),
                qwen4_py=Path("/env/qwen4/python"),
                work_dir=work_dir,
                ports=[18961, 18962, 18971, 18972, 18981],
            )
            self.assertEqual(plan["trainer_cuda_visible_devices"], "0,1,2,3")
            by_name = {s["name"]: s for s in plan["services"]}
            self.assertEqual(by_name["student_0"]["cuda_visible_devices"], "6")
            self.assertEqual(by_name["student_1"]["cuda_visible_devices"], "7")
            self.assertEqual(by_name["qwen4_judge"]["cuda_visible_devices"], "4,5")
            self.assertEqual(by_name["serving_proxy"]["cuda_visible_devices"], "")
            self.assertEqual(plan["student_api_base"], "http://127.0.0.1:18961/v1")
            self.assertEqual(plan["judge_api_base"], "http://127.0.0.1:18962/v1")
            proxy_cmd = by_name["serving_proxy"]["cmd"]
            self.assertIn("--work", proxy_cmd)
            self.assertIn("--student-port", proxy_cmd)
            self.assertIn("--student-backends", proxy_cmd)
            self.assertIn("--judge-port", proxy_cmd)
            self.assertIn("--judge-backends", proxy_cmd)
            sb_idx = proxy_cmd.index("--student-backends")
            self.assertEqual(proxy_cmd[sb_idx + 1:sb_idx + 3], ["http://127.0.0.1:18971", "http://127.0.0.1:18972"])
            jb_idx = proxy_cmd.index("--judge-backends")
            self.assertEqual(proxy_cmd[jb_idx + 1], "http://127.0.0.1:18981")

            sh_path = Path(__file__).resolve().parent / "run_stage1_smoke.sh"
            sh_text = sh_path.read_text(encoding="utf-8")
            self.assertNotIn("unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES", sh_text)

    def test_smoke_report_timing_reject_stop_and_lr_rule(self) -> None:
        audit_rows = [
            {"event": "step0_lora_init", "step": 0, "sft_identity_ok": True},
            {
                "event": "step_update_audit",
                "step": 1,
                "lora_tensors_changed": 64,
                "max_l2_delta": 0.01,
                "rollout_probs_diff_mean": 0.001,
                "rollout_probs_diff_max": 0.01,
                "actor_kl_loss": 0.00002,
                "actor_pg_clipfrac": 0.0,
                "timing_step_s": 600.0,
                "timing_gen_s": 450.0,
                "timing_update_actor_s": 120.0,
                "timing_reward_s": 30.0,
            },
            {
                "event": "step_update_audit",
                "step": 3,
                "lora_tensors_changed": 64,
                "max_l2_delta": 0.01,
                "rollout_probs_diff_mean": 0.001,
                "rollout_probs_diff_max": 0.01,
                "actor_kl_loss": 0.00005,  # < 1e-4
                "actor_pg_clipfrac": 0.0,  # ~ 0
                "timing_step_s": 660.0,
                "timing_gen_s": 500.0,
                "timing_update_actor_s": 130.0,
                "timing_reward_s": 30.0,
            },
        ]
        # 4/10 rejected = 40% > 30% -> stop flag must trigger
        lesson_rows = (
            [{"reject_category": "ok", "raw_score": 0.5, "lesson_wall_s": 120.0} for _ in range(6)]
            + [{"reject_category": "teaching_only", "raw_score": 0.25, "lesson_wall_s": 420.0} for _ in range(2)]
            + [{"reject_category": "leak_only", "raw_score": 0.875, "lesson_wall_s": 610.0} for _ in range(2)]
        )
        rep = sr.summarize_smoke_run(step_audit_rows=audit_rows, lesson_rows=lesson_rows)
        self.assertTrue(rep["step0_lora_identity_ok"])
        self.assertEqual(rep["timing"]["lesson_wall_s"]["max"], 610.0)
        self.assertIsNotNone(rep["timing"]["train_to_gen_ratio"])
        self.assertIsNotNone(rep["timing"]["est_stage2_hours"])
        self.assertIsNotNone(rep["timing"]["est_stage3_hours"])
        self.assertTrue(rep["gating"]["reject_rate_stop_triggered"])
        self.assertTrue(isclose(rep["gating"]["overall_reject_rate"], 0.4, abs_tol=1e-9))
        self.assertEqual(rep["stage2_lr_recommendation"], "2e-5")


class TestT074KitV4ProxyAndGpuGuard(unittest.TestCase):
    """Verify kit-v4 fixes: real serving_proxy e2e forwarding, strict 8-GPU idle guard, clean run_dir."""

    def test_strict_gpu_idle_guard_rejects_all_unsafe_cases(self) -> None:
        # 1. nvidia-smi query raises error
        def _fail(_cmd):
            raise OSError("nvidia-smi failed")

        ok, reason, _ = s1.check_gpus_idle(query_fn=_fail)
        self.assertFalse(ok)
        self.assertIn("gpu_mem_query_failed", reason)

        # 2. Only 7 GPUs reported (missing GPU 7)
        def _seven_gpus(cmd):
            if "memory.used" in " ".join(cmd):
                return "\n".join(f"{i}, 0" for i in range(7))
            return ""

        ok, reason, _ = s1.check_gpus_idle(query_fn=_seven_gpus)
        self.assertFalse(ok)
        self.assertIn("incomplete_gpu_set", reason)

        # 3. Single GPU at exact 500 MiB (>= 500 must fail)
        def _mem_500(cmd):
            if "memory.used" in " ".join(cmd):
                return "\n".join(f"{i}, {500 if i == 6 else 0}" for i in range(8))
            return ""

        ok, reason, _ = s1.check_gpus_idle(query_fn=_mem_500)
        self.assertFalse(ok)
        self.assertIn("gpu_memory_busy", reason)

        # 4. Memory all 0 MiB, but compute process exists
        def _has_proc(cmd):
            if "memory.used" in " ".join(cmd):
                return "\n".join(f"{i}, 0" for i in range(8))
            return "GPU-uuid-0, 12345, 100"

        ok, reason, _ = s1.check_gpus_idle(query_fn=_has_proc)
        self.assertFalse(ok)
        self.assertIn("gpu_compute_process_present", reason)

        # 5. All 8 GPUs < 500 MiB (including 499) and 0 compute processes -> pass
        def _all_idle(cmd):
            if "memory.used" in " ".join(cmd):
                return "\n".join(f"{i}, {499 if i == 6 else 0}" for i in range(8))
            return ""

        ok, reason, details = s1.check_gpus_idle(query_fn=_all_idle)
        self.assertTrue(ok)
        self.assertEqual(reason, "ALL_8_GPUS_IDLE")
        self.assertEqual(len(details["mem_by_gpu"]), 8)

    def test_smoke_dir_refuses_reuse_and_verifies_24_manifest(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest_dir = root / "manifests"
            _synthetic_frozen_set(root)
            sft_dir = root / "sft"
            stu_dir = root / "student"
            q4_dir = root / "qwen4"

            clean_run = root / "smoke_clean"
            out = s1.preflight_smoke_inputs(
                run_dir=clean_run,
                manifest_dir=manifest_dir,
                pool_ids_path=root / "pool_ids.jsonl",
                sft_dir=sft_dir,
                student_dir=stu_dir,
                qwen4_dir=q4_dir,
                check_disk=False,
            )
            self.assertEqual(out["smoke_ids_count"], 24)
            self.assertEqual(out["smoke_order_sha256"], pc.EXPECTED_SMOKE_ORDER_SHA256)

            # Non-empty smoke dir must be refused
            clean_run.mkdir(parents=True)
            (clean_run / "t074_step_audit.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                s1.preflight_smoke_inputs(
                    run_dir=clean_run,
                    manifest_dir=manifest_dir,
                    pool_ids_path=root / "pool_ids.jsonl",
                    sft_dir=sft_dir,
                    student_dir=stu_dir,
                    qwen4_dir=q4_dir,
                    check_disk=False,
                )

    def test_real_serving_proxy_health_forwarding_and_cleanup(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import json
        import subprocess
        import sys
        import threading
        import urllib.request

        try:
            import aiohttp  # noqa: F401
        except ImportError:
            self.skipTest("aiohttp not installed in local test interpreter")

        proxy_script = Path(__file__).resolve().parents[1] / "a_group_pro5000" / "serving_proxy.py"
        self.assertTrue(proxy_script.is_file(), f"Missing real serving_proxy.py at {proxy_script}")

        hits: dict[str, int] = {"s0": 0, "s1": 0, "j0": 0}
        lock = threading.Lock()

        def _make_server(tag: str, port: int) -> tuple[HTTPServer, threading.Thread]:
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_GET(self):
                    if self.path == "/health":
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(b"ok")
                    else:
                        self.send_response(404)
                        self.end_headers()

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    _ = self.rfile.read(length) if length else b""
                    with lock:
                        hits[tag] += 1
                    body = json.dumps(
                        {
                            "backend": tag,
                            "choices": [{"message": {"content": tag}}],
                            "usage": {"completion_tokens": 5},
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            srv = HTTPServer(("127.0.0.1", port), Handler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            return srv, th

        ports = s1.pick_free_ports([0, 0, 0, 0, 0])
        s_lb, j_lb, s0, s1_p, j0 = ports
        servers = [_make_server("s0", s0), _make_server("s1", s1_p), _make_server("j0", j0)]
        try:
            with tempfile.TemporaryDirectory() as td:
                work_dir = Path(td)
                proc = None
                try:
                    plan = s1.build_service_plan(
                        py_exe=Path(sys.executable),
                        qwen4_py=Path(sys.executable),
                        work_dir=work_dir,
                        ports=ports,
                        proxy_script=proxy_script,
                    )
                    proxy_svc = [s for s in plan["services"] if s["name"] == "serving_proxy"][0]
                    proc = subprocess.Popen(
                        proxy_svc["cmd"],
                        cwd=work_dir,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    # 1. Health checks on both proxy frontends
                    for url in proxy_svc["health_urls"]:
                        s1._wait_health(url, timeout_s=15.0, procs=[("serving_proxy", proc)])

                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

                    def _post_chat(api_base: str) -> dict:
                        req = urllib.request.Request(
                            f"{api_base}/chat/completions",
                            data=json.dumps({"model": "fake", "n": 1, "max_tokens": 16}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with opener.open(req, timeout=5.0) as resp:
                            self.assertEqual(resp.status, 200)
                            return json.loads(resp.read().decode("utf-8"))

                    # 2. Forward 4 requests to 2 student backends (round-robin -> 2 + 2)
                    stu_backends = [_post_chat(plan["student_api_base"])["backend"] for _ in range(4)]
                    self.assertEqual(hits["s0"], 2)
                    self.assertEqual(hits["s1"], 2)
                    self.assertEqual(set(stu_backends), {"s0", "s1"})

                    # 3. Forward 2 requests to 1 judge backend
                    jdg_backends = [_post_chat(plan["judge_api_base"])["backend"] for _ in range(2)]
                    self.assertEqual(hits["j0"], 2)
                    self.assertEqual(jdg_backends, ["j0", "j0"])

                    # 4. Simulated error cleanup terminates process group cleanly
                    s1._terminate_pg(proc.pid, grace_s=5.0)
                    rc = proc.wait(timeout=5.0)
                    self.assertIsNotNone(rc)
                    proc = None

                    # Verify proxy jsonl logs written
                    stu_lines = [x for x in (work_dir / "proxy-student.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
                    jdg_lines = [x for x in (work_dir / "proxy-judge.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
                    self.assertEqual(len(stu_lines), 4)
                    self.assertEqual(len(jdg_lines), 2)
                finally:
                    if proc is not None and proc.poll() is None:
                        s1._terminate_pg(proc.pid, grace_s=3.0)
                        proc.wait(timeout=5.0)
        finally:
            for srv, _ in servers:
                srv.shutdown()
                srv.server_close()


class TestT074KitV5OnlineRewardAndAudit(unittest.TestCase):
    """End-to-end tests for kit-v5 online reward branch, deterministic slots, and 3 reward diagnostics."""

    def test_assign_deterministic_lesson_slots_ignores_async_order(self) -> None:
        class FakePrompts:
            def __init__(self, step: int, extras: list[dict]) -> None:
                self.meta_info = {"global_steps": step}
                self.non_tensor_batch = {"extra_info": extras}

        shared = [{"source_id": f"q_{i}"} for i in range(8)]
        repeated = [item for item in shared for _ in range(4)]
        prompts = FakePrompts(step=2, extras=repeated)
        stamped = te.assign_deterministic_lesson_slots(prompts, group_size=4)
        self.assertEqual(stamped, 32)
        out_extras = list(prompts.non_tensor_batch["extra_info"])
        self.assertEqual(len({id(x) for x in out_extras}), 32)
        for i in range(8):
            grp = out_extras[4 * i : 4 * (i + 1)]
            self.assertEqual([g["step"] for g in grp], [2, 2, 2, 2])
            self.assertEqual([g["source_id"] for g in grp], [f"q_{i}"] * 4)
            self.assertEqual([g["lesson_slot"] for g in grp], [0, 1, 2, 3])

    def test_reward_audit_reference_parity_3_and_16_steps(self) -> None:
        def _votes(n: int, total: int = 8) -> list[int]:
            return [1] * n + [0] * (total - n)

        def _make_group(counts, rejected=(), step=1, q="mock"):
            rows = []
            for slot, item in enumerate(counts):
                trials = [_votes(item[0]) + _votes(item[1])] if isinstance(item, tuple) else item
                rec = rw.score_lesson([(sum(xs), len(xs)) for xs in trials], teaching_ok=(slot not in rejected), no_leak_ok=True)
                rows.append(
                    {
                        "step": step,
                        "source_id": q,
                        "lesson_slot": slot,
                        "variant_ids": [str(i) for i in range(len(trials))],
                        "posttest_trials": trials,
                        "teaching_ok": slot not in rejected,
                        "no_leak_ok": True,
                        "raw_score": rec.raw_score,
                        "train_score": rec.train_score,
                    }
                )
            return rows

        first = [[1] * 6, [1, 1, 0, 0, 0], [1, 1, 0, 0, 0]]
        low = [[0] * 6, [0] * 5, [0] * 5]
        g3 = _make_group([first, low, low, low])
        self.assertAlmostEqual(g3[0]["raw_score"], 0.6)
        r3 = ra.audit_group(g3)
        self.assertAlmostEqual(r3["lift_ba"], 2 / 3)

        only = ra.audit_group(_make_group([(4, 4)] * 4, rejected=(0,)))
        self.assertEqual((only["kind"], only["new_positive"], only["lift"]), ("gate_only", 3, 0))

        for steps in (3, 16):
            rows = [
                r
                for s in range(1, steps + 1)
                for i in range(8)
                for r in _make_group([(8, 8), (4, 4), (4, 4), (0, 0)], step=s, q=f"{s}-{i}")
            ]
            diag = sr.compute_reward_diagnostics(rows[::-1], expected_steps=steps)
            self.assertTrue(diag["available"])
            self.assertEqual((diag["usable_groups"], diag["trials"]), (8 * steps, 512 * steps))
            self.assertEqual(diag["lift_ci95_pp"], [50.0, 50.0])
            self.assertFalse(diag["tech_failure_stop_triggered"])

    def test_real_online_reward_branch_with_fake_openai_servers_and_audit(self) -> None:
        """Full production online reward branch with fake OpenAI HTTP servers (0 real model calls).

        Covers: 1/2/3 variant allocations, correct & wrong answers, teaching/leak gate
        rejections, student_failed & grader_failed technical failures, async out-of-order
        submissions, 0600 JSONL logging, and 3-step (24-group) reward_audit summary.
        NEVER uses _t074_offline_eval.
        """
        from concurrent.futures import ThreadPoolExecutor
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json
        import os
        import threading

        try:
            import openai  # noqa: F401
            import eduardo  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"Online branch dependency unavailable in local env: {exc}")

        class FakeStudentHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                n = int(payload.get("n", 1))
                blob = " ".join(str(m.get("content", "")) for m in payload.get("messages", []))

                if "TRIGGER_STUDENT_FAIL" in blob:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"simulated student 500")
                    return

                choices = []
                for idx in range(n):
                    if "TRIGGER_GRADER_FAIL" in blob and idx == 0:
                        content = "Let me guess \\boxed{TRIGGER_GRADER_FAIL_ANS}"
                    elif "ALL_CORRECT" in blob:
                        content = "Therefore the answer is \\boxed{42}."
                    elif "HALF_CORRECT" in blob:
                        content = "Ans: \\boxed{42}" if (idx % 2 == 0) else "Ans: \\boxed{999}"
                    else:
                        content = "Ans: \\boxed{999}"
                    choices.append(
                        {
                            "index": idx,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    )

                body = json.dumps(
                    {
                        "id": "chatcmpl-stu",
                        "object": "chat.completion",
                        "choices": choices,
                        "usage": {"prompt_tokens": 10, "completion_tokens": 8 * n, "total_tokens": 10 + 8 * n},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class FakeJudgeHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                blob = " ".join(str(m.get("content", "")) for m in payload.get("messages", []))

                if "TRIGGER_GRADER_FAIL_ANS" in blob:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"simulated grader 500")
                    return
                if "reference_answer" in blob or "student_response" in blob or "equivalent" in blob.lower():
                    content = json.dumps({"correct": False})
                else:
                    if "TRIGGER_TEACH_REJECT" in blob:
                        content = json.dumps({"decision": "REJECT", "reasoning": "mock teach reject"})
                    else:
                        content = json.dumps({"decision": "OK", "reasoning": "mock ok"})

                body = json.dumps(
                    {
                        "id": "chatcmpl-jdg",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        stu_srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeStudentHandler)
        jdg_srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeJudgeHandler)
        stu_port = stu_srv.server_address[1]
        jdg_port = jdg_srv.server_address[1]
        threading.Thread(target=stu_srv.serve_forever, daemon=True).start()
        threading.Thread(target=jdg_srv.serve_forever, daemon=True).start()

        old_conv_dir = os.environ.get("EDUARDO_CONV_DIR")
        old_key = os.environ.get("SERVING_API_KEY")
        try:
            with tempfile.TemporaryDirectory() as td:
                conv_dir = Path(td) / "transcripts"
                os.environ["EDUARDO_CONV_DIR"] = str(conv_dir)
                os.environ["SERVING_API_KEY"] = "EMPTY"

                reward_kwargs = {
                    "student_api_base": f"http://127.0.0.1:{stu_port}/v1",
                    "judge_api_base": f"http://127.0.0.1:{jdg_port}/v1",
                    "student_model": "fake-student",
                    "judge_model": "fake-judge",
                    "student_concurrency": 16,
                    "judge_concurrency": 16,
                    "grader_max_concurrency": 16,
                    "student_batch_n": True,
                    "judge_votes": 3,
                    "num_retries": 0,
                    "backoff_base": 0.01,
                    "backoff_cap": 0.01,
                    "jitter": False,
                    "graph_module_enabled": False,
                    "spine_enabled": False,
                    "writeup_bonus_enabled": False,
                    "length_reward_enabled": False,
                    "online_progress_label_enabled": False,
                }

                tasks: list[tuple[dict, str]] = []
                for step in range(1, 4):
                    for qi in range(8):
                        sid = f"s{step}_q{qi}"
                        n_var = (qi % 3) + 1
                        if n_var == 1:
                            variants = [{"variant_id": "v0", "p_pre": 0.25, "problem": f"V0 {sid}", "answer": "42"}]
                        elif n_var == 2:
                            variants = [
                                {"variant_id": "v1", "p_pre": 0.5, "problem": f"V1 {sid}", "answer": "42"},
                                {"variant_id": "v0", "p_pre": 0.25, "problem": f"V0 {sid}", "answer": "42"},
                            ]
                        else:
                            variants = [
                                {"variant_id": "v_hi", "p_pre": 0.75, "problem": f"VH {sid}", "answer": "42"},
                                {"variant_id": "v_lo", "p_pre": 0.125, "problem": f"VL {sid}", "answer": "42"},
                                {"variant_id": "v_mid", "p_pre": 0.5, "problem": f"VM {sid}", "answer": "42"},
                            ]

                        for slot in (3, 1, 0, 2):
                            tag = "ALL_CORRECT" if slot == 0 else ("HALF_CORRECT" if slot in (1, 2) else "ALL_WRONG")
                            if step == 1 and qi == 0 and slot == 0:
                                tag += " TRIGGER_TEACH_REJECT"
                            if step == 2 and qi == 0 and slot == 1:
                                tag += " TRIGGER_STUDENT_FAIL"
                            if step == 2 and qi == 1 and slot == 2:
                                tag += " TRIGGER_GRADER_FAIL"

                            ei = {
                                "step": step,
                                "source_id": sid,
                                "lesson_slot": slot,
                                "problem": f"Original problem {sid}",
                                "variants": variants,
                                "t074_lesson_wall_s": 12.5 + slot,
                                "messages": [
                                    {"role": "user", "content": f"Help me with {sid}"},
                                    {"role": "assistant", "content": f"<think>plan</think>Here is a hint {tag}"},
                                    {"role": "user", "content": f"Got it {tag}"},
                                ],
                            }
                            tasks.append((ei, "42"))

                def _invoke(item: tuple[dict, str]) -> dict:
                    ei, gt = item
                    return rw.t074_reward_func(
                        data_source="t074_online_test",
                        solution_str="",
                        ground_truth=gt,
                        extra_info=ei,
                        **reward_kwargs,
                    )

                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(_invoke, tasks))

                self.assertEqual(len(results), 96)
                self.assertTrue(all(r["t074_disabled_calls_total"] == 0 for r in results))

                lessons_path = conv_dir / "t074_lessons.jsonl"
                self.assertTrue(lessons_path.is_file())
                logged = [json.loads(line) for line in lessons_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                self.assertEqual(len(logged), 96)

                rej_row = [r for r in logged if r["source_id"] == "s1_q0" and r["lesson_slot"] == 0][0]
                self.assertAlmostEqual(rej_row["raw_score"], 1.0)
                self.assertAlmostEqual(rej_row["train_score"], 0.0)
                self.assertFalse(rej_row["teaching_ok"])

                v3_row = [r for r in logged if r["source_id"] == "s1_q2" and r["lesson_slot"] == 0][0]
                self.assertEqual(v3_row["variant_ids"], ["v_lo", "v_mid", "v_hi"])
                self.assertEqual([len(vs) for vs in v3_row["posttest_trials"]], [6, 5, 5])
                self.assertAlmostEqual(v3_row["train_score"], 1.0)

                sf_row = [r for r in logged if r["source_id"] == "s2_q0" and r["lesson_slot"] == 1][0]
                self.assertTrue(all(x == "student_failed" for vs in sf_row["posttest_trials"] for x in vs))
                gf_row = [r for r in logged if r["source_id"] == "s2_q1" and r["lesson_slot"] == 2][0]
                self.assertIn("grader_failed", [x for vs in gf_row["posttest_trials"] for x in vs])

                diag = sr.compute_reward_diagnostics(logged, expected_steps=3)
                self.assertTrue(diag["available"])
                self.assertEqual(diag["groups"], 24)
                self.assertEqual(diag["usable_groups"], 22)
                self.assertEqual(diag["unusable_groups"], 2)
                self.assertEqual(diag["trials"], 1536)
                self.assertEqual(diag["failures"]["student_failed"], 16)
                self.assertGreaterEqual(diag["failures"]["grader_failed"], 1)
                self.assertIsNotNone(diag["lift_pp"])
                self.assertIsNotNone(diag["lift_ci95_pp"])
                self.assertGreaterEqual(diag["rank_changed_groups"], 1)
        finally:
            if old_conv_dir is None:
                os.environ.pop("EDUARDO_CONV_DIR", None)
            else:
                os.environ["EDUARDO_CONV_DIR"] = old_conv_dir
            if old_key is None:
                os.environ.pop("SERVING_API_KEY", None)
            else:
                os.environ["SERVING_API_KEY"] = old_key
            stu_srv.shutdown()
            stu_srv.server_close()
            jdg_srv.shutdown()
            jdg_srv.server_close()



class TestT074KitV6SpaceAndCheckpointControl(unittest.TestCase):
    """Kit v6 (inbox #10): LoRA-only ckpt save/reload, disk/quota boundaries, Ray object_store_memory."""

    def test_lora_only_checkpoint_save_and_reload_verification(self) -> None:
        import json

        class _FakeLoRAModule:
            def __init__(self) -> None:
                self.peft_config = {
                    "default": {
                        "peft_type": "LORA",
                        "r": 32,
                        "lora_alpha": 64,
                        "target_modules": {"q_proj", "v_proj"},
                    }
                }
                self._params = {
                    "_fsdp_wrapped_module.base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": [
                        [0.25, -0.5],
                        [0.125, 0.75],
                    ],
                    "_fsdp_wrapped_module.base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight": [
                        [0.01, -0.02],
                        [0.03, 0.04],
                    ],
                    "base_model.model.layers.0.self_attn.q_proj.base_layer.weight": [[9.0, 9.0]],
                }

            def named_parameters(self):
                return list(self._params.items())

        class _FakeNativeTrainer:
            def __init__(self, ckpt_root: Path, mod: _FakeLoRAModule, *, write_builtin: bool, write_bad_shard: bool = False) -> None:
                self.actor_rollout_wg = mod
                self.global_steps = 3
                self.config = {
                    "trainer": {"default_local_dir": str(ckpt_root)},
                    "ray_kwargs": {"ray_init": {"object_store_memory": int(tcfg.T074_HYPERPARAMS["ray_object_store_memory_bytes"])}},
                }
                self._write_builtin = write_builtin
                self._write_bad_shard = write_bad_shard

            def init_workers(self):
                return "ok"

            def _save_checkpoint(self):
                step_dir = Path(self.config["trainer"]["default_local_dir"]) / f"global_step_{self.global_steps}"
                actor_dir = step_dir / "actor"
                (actor_dir / "huggingface").mkdir(parents=True, exist_ok=True)
                (actor_dir / "extra_state_world_size_4_rank_0.pt").write_bytes(b"extra")
                (actor_dir / "fsdp_config.json").write_text("{}", encoding="utf-8")
                if self._write_bad_shard:
                    (actor_dir / "model_world_size_4_rank_0.pt").write_bytes(b"full27b")
                if self._write_builtin:
                    lora_dir = actor_dir / "lora_adapter"
                    lora_dir.mkdir(parents=True, exist_ok=True)
                    payload = {
                        te.normalize_lora_param_key(k): v
                        for k, v in self.actor_rollout_wg.named_parameters()
                        if "lora_" in k
                    }
                    (lora_dir / "adapter_model.safetensors").write_text(json.dumps(payload), encoding="utf-8")
                    (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 64}), encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Case 1: veRL built-in lora_adapter present -> verifies exact reload match, 0 full shards
            audit1 = base / "audit1.jsonl"
            mod1 = _FakeLoRAModule()
            bound1 = te.bound_t074_trainer(_FakeNativeTrainer, audit_jsonl=audit1)
            tr1 = bound1(base / "ckpt1", mod1, write_builtin=True)
            tr1._save_checkpoint()
            rows1 = [json.loads(l) for l in audit1.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(rows1[-1]["event"], "lora_ckpt_save_load_verify")
            self.assertEqual(rows1[-1]["save_method"], "verl_builtin_lora_adapter")
            self.assertTrue(rows1[-1]["reload_exact_match"])
            self.assertEqual(rows1[-1]["max_abs_diff"], 0.0)
            self.assertEqual(rows1[-1]["tensors_checked"], 2)
            self.assertEqual(rows1[-1]["full_model_shards_found"], 0)

            # Case 2: veRL built-in lora_adapter missing -> standalone fallback export + reload match
            audit2 = base / "audit2.jsonl"
            mod2 = _FakeLoRAModule()
            bound2 = te.bound_t074_trainer(_FakeNativeTrainer, audit_jsonl=audit2)
            tr2 = bound2(base / "ckpt2", mod2, write_builtin=False)
            tr2._save_checkpoint()
            rows2 = [json.loads(l) for l in audit2.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(rows2[-1]["save_method"], "fallback_standalone_lora_export")
            self.assertTrue(rows2[-1]["reload_exact_match"])
            self.assertEqual(rows2[-1]["max_abs_diff"], 0.0)
            cfg_saved = json.loads((base / "ckpt2" / "global_step_3" / "actor" / "lora_adapter" / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_saved["target_modules"], ["q_proj", "v_proj"])

            # Case 3: Tampering saved adapter weight -> reload verification detects mismatch
            adapter_p = base / "ckpt1" / "global_step_3" / "actor" / "lora_adapter" / "adapter_model.safetensors"
            tampered = json.loads(adapter_p.read_text(encoding="utf-8"))
            first_k = sorted(tampered.keys())[0]
            tampered[first_k][0][0] += 0.5
            adapter_p.write_text(json.dumps(tampered), encoding="utf-8")
            bad_rec = te.verify_lora_checkpoint_save_and_reload(
                mod1,
                actor_local_path=base / "ckpt1" / "global_step_3" / "actor",
                step_ckpt_dir=base / "ckpt1" / "global_step_3",
            )
            self.assertFalse(bad_rec["reload_exact_match"])
            self.assertAlmostEqual(bad_rec["max_abs_diff"], 0.5)

            # Case 4: Accidental 27B full-model shard -> raises RuntimeError
            audit3 = base / "audit3.jsonl"
            bound3 = te.bound_t074_trainer(_FakeNativeTrainer, audit_jsonl=audit3)
            tr3 = bound3(base / "ckpt3", _FakeLoRAModule(), write_builtin=True, write_bad_shard=True)
            with self.assertRaises(RuntimeError):
                tr3._save_checkpoint()

            # Case 5: Real torch.bfloat16 + safetensors.torch save/reload when installed
            try:
                import torch
                import safetensors.torch  # noqa: F401
            except Exception:
                torch = None
            if torch is not None:
                class _RealTorchLoRAMod:
                    def __init__(self) -> None:
                        self.peft_config = {"default": {"peft_type": "LORA", "r": 32, "lora_alpha": 64, "target_modules": {"q_proj"}}}
                        self._p = {
                            "base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.randn(4, 8, dtype=torch.bfloat16),
                            "base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight": torch.randn(8, 4, dtype=torch.bfloat16),
                        }
                    def named_parameters(self):
                        return list(self._p.items())

                rmod = _RealTorchLoRAMod()
                rstep = base / "ckpt_torch" / "global_step_3"
                ractor = rstep / "actor"
                ractor.mkdir(parents=True, exist_ok=True)
                rrec = te.verify_lora_checkpoint_save_and_reload(rmod, actor_local_path=ractor, step_ckpt_dir=rstep)
                self.assertEqual(rrec["save_method"], "fallback_standalone_lora_export")
                self.assertTrue(rrec["reload_exact_match"])
                self.assertEqual(rrec["max_abs_diff"], 0.0)
                self.assertGreater(rrec["adapter_bytes"], 0)
                self.assertEqual(rrec["full_model_shards_found"], 0)

    def test_disk_and_quota_threshold_boundaries(self) -> None:
        import json

        self.assertEqual(s1.ESTIMATED_SHM_PEAK_GIB, 16.0)
        self.assertEqual(s1.SHM_SAFETY_MARGIN_GIB, 20.0)
        self.assertEqual(s1.MIN_SHM_FREE_GIB, 36.0)
        self.assertEqual(s1.MIN_DATA_FREE_GIB, 5.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest_dir = root / "manifests"
            _synthetic_frozen_set(root)
            sft_dir = root / "sft"
            stu_dir = root / "student"
            q4_dir = root / "qwen4"

            def _run(shm_free: float, quota_rem: float) -> dict:
                return s1.preflight_smoke_inputs(
                    run_dir=root / f"run_{shm_free}_{quota_rem}",
                    manifest_dir=manifest_dir,
                    pool_ids_path=root / "pool_ids.jsonl",
                    sft_dir=sft_dir,
                    student_dir=stu_dir,
                    qwen4_dir=q4_dir,
                    check_disk=True,
                    disk_info_fn=lambda: {
                        "df_shm_free_gib": shm_free,
                        "df_data_free_gib": 417.27,
                        "quota_rem_gib": quota_rem,
                    },
                )

            # Exact boundary pass (36.00 GiB shm, 5.00 GiB quota) and current Pro 5000 values (61.56 / 9.77)
            ok_edge = _run(36.00, 5.00)
            self.assertEqual(ok_edge["disk"]["min_shm_free_gib"], 36.0)
            self.assertEqual(ok_edge["disk"]["min_data_free_gib"], 5.0)
            ok_live = _run(61.56, 9.77)
            self.assertTrue(ok_live["weights_ok"])

            # Just below shm boundary (35.99 GiB) -> fails
            with self.assertRaises(RuntimeError):
                _run(35.99, 9.77)

            # Just below quota boundary (4.99 GiB) -> fails
            with self.assertRaises(RuntimeError):
                _run(61.56, 4.99)

    def test_ray_object_store_memory_propagates_to_ray_init(self) -> None:
        import sys
        import types

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            expected_bytes = int(tcfg.T074_HYPERPARAMS["ray_object_store_memory_bytes"])
            self.assertEqual(expected_bytes, 8 * 1024 ** 3)

            ovs = tcfg.build_t074_overrides(
                work_dir=p / "work",
                ckpt_dir=p / "ckpt",
                raytmp=p / "raytmp",
                train_parquet=p / "train.parquet",
                val_parquet=p / "val.parquet",
                interaction_config=p / "inter.yaml",
                agent_loop_config=p / "loop.yaml",
                conv_dir=p / "conv",
                total_steps=3,
                save_freq=3,
            )
            self.assertIn(f"++ray_kwargs.ray_init.object_store_memory={expected_bytes}", ovs)
            self.assertIn("actor_rollout_ref.actor.checkpoint.save_contents=[extra]", ovs)
            self.assertIn("actor_rollout_ref.model.use_shm=false", ovs)

            # Parse overrides into nested dict & confirm verification rejects missing/bad values
            nested = TestT074ConfigAndEntrypoint()._parse_overrides_to_nested(ovs)
            verified = tcfg.verify_resolved_config(nested, check_verl_registry=False)
            self.assertEqual(verified["checkpoint_save_contents"], ["extra"])
            self.assertEqual(verified["ray_object_store_memory_bytes"], expected_bytes)

            # Forbidden save_contents=[model,extra] must fail
            nested["actor_rollout_ref"]["actor"]["checkpoint"]["save_contents"] = ["model", "extra"]
            with self.assertRaises(ValueError):
                tcfg.verify_resolved_config(nested, check_verl_registry=False)
            nested["actor_rollout_ref"]["actor"]["checkpoint"]["save_contents"] = ["extra"]

            # Missing ray object_store_memory must fail
            nested["ray_kwargs"]["ray_init"].pop("object_store_memory")
            with self.assertRaises(ValueError):
                tcfg.verify_resolved_config(nested, check_verl_registry=False)
            nested["ray_kwargs"]["ray_init"]["object_store_memory"] = expected_bytes

            # End-to-end propagation through run_trainer -> main_ppo.run_ppo -> ray.init(**kwargs)
            captured_ray_init: dict = {}

            fake_ray = types.ModuleType("ray")
            fake_ray.is_initialized = lambda: False
            fake_ray.init = lambda **kw: captured_ray_init.update(kw)
            fake_ray.remote = lambda **rkw: (lambda cls: cls)

            fake_main_ppo = types.ModuleType("verl.trainer.main_ppo")

            class _StubTaskRunner:
                def run(self, config):
                    return "ran"

            class _StubRayPPOTrainer:
                pass

            def _fake_run_ppo(cfg, task_runner_class=None):
                ray_init_kwargs = cfg["ray_kwargs"]["ray_init"]
                fake_ray.init(**dict(ray_init_kwargs))

            fake_main_ppo.TaskRunner = _StubTaskRunner
            fake_main_ppo.RayPPOTrainer = _StubRayPPOTrainer
            fake_main_ppo.run_ppo = _fake_run_ppo

            fake_verl = types.ModuleType("verl")
            fake_verl_trainer = types.ModuleType("verl.trainer")
            fake_verl_trainer.main_ppo = fake_main_ppo
            fake_verl.trainer = fake_verl_trainer

            old_mods = {k: sys.modules.get(k) for k in ("ray", "verl", "verl.trainer", "verl.trainer.main_ppo")}
            old_compose = te.compose_hydra_config
            old_verify = tcfg.verify_resolved_config
            old_build_al = None
            import training.t074_grpo27b.agent_loop_t074 as al_mod
            old_build_al = al_mod.build_agent_loop_class
            try:
                sys.modules["ray"] = fake_ray
                sys.modules["verl"] = fake_verl
                sys.modules["verl.trainer"] = fake_verl_trainer
                sys.modules["verl.trainer.main_ppo"] = fake_main_ppo

                def _fake_compose(*, eduardo_config_dir, overrides, config_name="eduardo_base"):
                    d = TestT074ConfigAndEntrypoint()._parse_overrides_to_nested(list(overrides))
                    d["ray_kwargs"]["ray_init"]["object_store_memory"] = int(d["ray_kwargs"]["ray_init"]["object_store_memory"])
                    return d

                te.compose_hydra_config = _fake_compose
                tcfg.verify_resolved_config = lambda cfg, check_verl_registry=False: old_verify(cfg, check_verl_registry=False)
                al_mod.build_agent_loop_class = lambda: None

                res = te.run_trainer(
                    eduardo_config_dir=p / "edu_cfg",
                    work_dir=p / "work",
                    ckpt_dir=p / "ckpt",
                    raytmp=p / "raytmp",
                    train_parquet=p / "train.parquet",
                    val_parquet=p / "val.parquet",
                    total_steps=3,
                    save_freq=3,
                    check_only=False,
                )
                self.assertEqual(res["status"], "TRAIN_DONE")
                self.assertEqual(captured_ray_init.get("object_store_memory"), expected_bytes)
                self.assertEqual(captured_ray_init.get("address"), "local")
            finally:
                te.compose_hydra_config = old_compose
                tcfg.verify_resolved_config = old_verify
                al_mod.build_agent_loop_class = old_build_al
                for k, old in old_mods.items():
                    if old is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = old


class TestT074KitV7QuotaAndSystemOutputParsing(unittest.TestCase):
    """Kit v7 (inbox #12): column-based quota parsing + real Pro 5000 system-output fixtures."""

    def _fake_disk_usage(self, path: str):
        class _DU:
            def __init__(self, free_gib: float) -> None:
                self.free = int(free_gib * (1024 ** 3))
        if path == "/dev/shm":
            return _DU(61.56)
        return _DU(417.27)

    def test_quota_real_pro5000_nvme1n1_line(self) -> None:
        real_out = (
            "Disk quotas for user zhujie (uid 1000): \n"
            "     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace\n"
            "   /dev/nvme1n1 304333080  314572800 524288000         1987172       0       0        \n"
        )
        info = s1.check_data_quota_gib(quota_output=real_out, disk_usage_fn=self._fake_disk_usage)
        self.assertEqual(info["quota_fs"], "/dev/nvme1n1")
        self.assertFalse(info["quota_over_soft"])
        self.assertAlmostEqual(info["quota_used_gib"], 290.23, places=2)
        self.assertAlmostEqual(info["quota_soft_gib"], 300.0, places=2)
        self.assertAlmostEqual(info["quota_hard_gib"], 500.0, places=2)
        self.assertAlmostEqual(info["quota_rem_gib"], 9.77, places=2)
        self.assertAlmostEqual(info["df_shm_free_gib"], 61.56, places=2)
        self.assertAlmostEqual(info["df_data_free_gib"], 417.27, places=2)

    def test_quota_used_with_asterisk_over_soft_limit(self) -> None:
        star_out = (
            "Disk quotas for user zhujie (uid 1000):\n"
            "     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace\n"
            "   /dev/nvme1n1 320000000* 314572800 524288000   6days 1987172       0       0\n"
        )
        info = s1.check_data_quota_gib(quota_output=star_out, disk_usage_fn=self._fake_disk_usage)
        self.assertEqual(info["quota_fs"], "/dev/nvme1n1")
        self.assertTrue(info["quota_over_soft"])
        self.assertAlmostEqual(info["quota_rem_gib"], round((314572800 - 320000000) / (1024.0 ** 2), 2), places=2)
        self.assertLess(info["quota_rem_gib"], 0.0)

    def test_quota_long_device_name_wrapped_two_lines(self) -> None:
        wrapped_out = (
            "Disk quotas for user zhujie (uid 1000):\n"
            "     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace\n"
            "   /dev/mapper/nvme1n1p1-very-long-volume-group-name\n"
            "                304333080  314572800 524288000         1987172       0       0\n"
        )
        info = s1.check_data_quota_gib(quota_output=wrapped_out, disk_usage_fn=self._fake_disk_usage)
        self.assertEqual(info["quota_fs"], "/dev/mapper/nvme1n1p1-very-long-volume-group-name")
        self.assertAlmostEqual(info["quota_rem_gib"], 9.77, places=2)

    def test_quota_missing_or_unparseable_raises_parse_failure_not_zero(self) -> None:
        for bad_out in (
            "",
            "Disk quotas for user zhujie (uid 1000): none\n",
            "Disk quotas for user zhujie (uid 1000):\n     Filesystem  blocks   quota   limit\n",
            "quota: Cannot open quotafile on /data: Permission denied\n",
        ):
            with self.assertRaises(RuntimeError) as ctx:
                s1.check_data_quota_gib(quota_output=bad_out, disk_usage_fn=self._fake_disk_usage)
            self.assertIn("解析失败", str(ctx.exception))
            self.assertNotIn("0.0 GiB", str(ctx.exception))

    def test_real_pro5000_nvidia_smi_idle_output_fixture(self) -> None:
        real_gpu_mem = "0, 0\n1, 0\n2, 0\n3, 0\n4, 0\n5, 0\n6, 0\n7, 0\n"
        real_gpu_apps = ""

        def _fake_q(cmd):
            if "--query-gpu=index,memory.used" in cmd:
                return real_gpu_mem
            if "--query-compute-apps=gpu_uuid,pid,used_memory" in cmd:
                return real_gpu_apps
            raise AssertionError(f"Unexpected cmd: {cmd}")

        ok, reason, details = s1.check_gpus_idle(query_fn=_fake_q)
        self.assertTrue(ok)
        self.assertEqual(reason, "ALL_8_GPUS_IDLE")
        self.assertEqual(details["mem_by_gpu"], {i: 0 for i in range(8)})
        self.assertEqual(details["compute_apps"], [])


class TestT074KitV8Qwen4AndDownstreamPlumbing(unittest.TestCase):
    """Kit v8 (inbox #13): T-081-aligned Qwen4 launch, auto error snippet, agent_loop/reward migration."""

    def test_qwen4_cmd_and_env_match_t081_pro5000_precedent(self) -> None:
        qwen4_py = Path("/data/users/zhujie/bzhang/a_group_pro5000/envs/vllm-qwen4/bin/python")
        help_text = (
            "usage: api_server [--reasoning-parser qwen4] [--moe-backend triton] "
            "[--disable-flashinfer-autotune] [--language-model-only]"
        )
        cmd = s1.build_qwen4_vllm_cmd(qwen4_py, port=18981, help_text=help_text)
        self.assertIn("--language-model-only", cmd)
        self.assertIn("--moe-backend", cmd)
        self.assertEqual(cmd[cmd.index("--moe-backend") + 1], "triton")
        self.assertIn("--reasoning-parser", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen4")
        self.assertIn("--disable-flashinfer-autotune", cmd)
        self.assertIn("--trust-remote-code", cmd)
        self.assertIn("--enable-prefix-caching", cmd)
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.90")

        base_env = {
            "LD_LIBRARY_PATH": "/data/users/zhujie/bzhang/a_group_pro5000/envs/pro5000-fast/lib",
            "PYTHONPATH": "/tmp/kit:/data/users/zhujie/bzhang/a_group_pro5000/source/EduardoRL",
            "PATH": "/data/users/zhujie/bzhang/a_group_pro5000/envs/pro5000-fast/bin:/usr/bin",
            "VLLM_API_KEY": "tok123",
        }
        qenv = s1.build_qwen4_vllm_env(base_env, qwen4_py, cuda_visible_devices="4,5")
        self.assertEqual(qenv["CUDA_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(qenv["VLLM_USE_FLASHINFER_SAMPLER"], "0")
        self.assertEqual(qenv["PYTHONPATH"], "")
        self.assertTrue(
            qenv["LD_LIBRARY_PATH"].startswith(
                "/data/users/zhujie/bzhang/a_group_pro5000/envs/vllm-qwen4/lib:"
            )
        )
        self.assertTrue(
            qenv["PATH"].startswith(
                "/data/users/zhujie/bzhang/a_group_pro5000/envs/vllm-qwen4/bin:"
            )
        )
        self.assertEqual(qenv["VLLM_API_KEY"], "tok123")

        plan = s1.build_service_plan(
            py_exe=Path("/data/users/zhujie/bzhang/a_group_pro5000/envs/pro5000-fast/bin/python"),
            qwen4_py=qwen4_py,
            work_dir=Path("/tmp/smoke_v8"),
            ports=[18961, 18962, 18971, 18972, 18981],
            help_text=help_text,
        )
        q_svc = next(s for s in plan["services"] if s["name"] == "qwen4_judge")
        self.assertEqual(q_svc.get("env_mode"), "qwen4_isolated")
        self.assertIn("--language-model-only", q_svc["cmd"])

    def test_extract_earliest_error_snippet_captures_real_v7_ptx_error_and_redacts_prose(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "qwen4_judge.log"
            log.write_text(
                "\n".join(
                    [
                        "INFO startup ok",
                        "INFO loading weights",
                        "(Worker_TP1 pid=1) ERROR 12-27 21:44:56 WorkerProc hit an exception.",
                        "Traceback (most recent call last):",
                        '  File "gpu_worker.py", line 825, in determine_available_memory',
                        "    self.model_runner.profile_run()",
                        '  File "model_runner.py", line 1118, in profile_run',
                        "    self.model_state.encoder_runner.profile_encoder_cache()",
                        *[f'  File "frame_{i}.py", line {i}, in f{i}' for i in range(25)],
                        '{"problem": "Find x such that x^2=4", "messages": [{"role": "user", "content": "secret"}]}',
                        "RuntimeError: Worker failed with error 'CUDA error: the provided PTX was compiled with an unsupported toolchain. (cudaErrorUnsupportedPtxVersion)'",
                        "Later noisy line",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            summary = s1.format_failure_summary(
                run_dir=Path(td),
                error_message="Service qwen4_judge exited early with rc=1",
                failed_logs=[("qwen4_judge", "qwen4_judge.log")],
            )
            self.assertIn("===FAILURE_SUMMARY_BEGIN===", summary)
            self.assertIn("===FAILURE_SUMMARY_END===", summary)
            self.assertIn("profile_encoder_cache", summary)
            self.assertIn("cudaErrorUnsupportedPtxVersion", summary)
            self.assertNotIn("Find x such that", summary)
            self.assertNotIn("secret", summary)

    def test_agent_loop_yaml_registers_callable_factory_for_both_names_and_reward_migration(self) -> None:
        import training.t074_grpo27b.agent_loop_t074 as al_mod

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _, al_yaml = te.write_t074_yaml_configs(work_dir=p)
            txt = al_yaml.read_text(encoding="utf-8")
            self.assertIn("- name: t074_agent", txt)
            self.assertIn("- name: eduardo_agent", txt)
            self.assertIn("training.t074_grpo27b.agent_loop_t074.create_t074_agent_loop", txt)
            self.assertNotIn("build_agent_loop_class", txt)

            captured = {}

            class _FakeLoop:
                def __init__(self, *args, **kwargs):
                    captured["args"] = args
                    captured["kwargs"] = kwargs

            old_build = al_mod.build_agent_loop_class
            try:
                al_mod.build_agent_loop_class = lambda: _FakeLoop
                inst = al_mod.create_t074_agent_loop(
                    trainer_config="cfg", server_manager="sm", name="eduardo_agent"
                )
                self.assertIsInstance(inst, _FakeLoop)
                self.assertEqual(captured["kwargs"]["trainer_config"], "cfg")
                self.assertEqual(captured["kwargs"]["name"], "eduardo_agent")
            finally:
                al_mod.build_agent_loop_class = old_build

            post_mig = {"reward": {"custom_reward_function": {"reward_kwargs": {"per_turn_max_tokens": 4192}}}}
            self.assertEqual(al_mod.resolve_per_turn_max_tokens(post_mig), 4192)
            pre_mig = {"custom_reward_function": {"reward_kwargs": {"per_turn_max_tokens": 4192}}}
            self.assertEqual(al_mod.resolve_per_turn_max_tokens(pre_mig), 4192)

            overrides = tcfg.build_t074_overrides(
                work_dir=p / "work",
                ckpt_dir=p / "ckpt",
                raytmp=p / "raytmp",
                train_parquet=p / "train.parquet",
                val_parquet=p / "val.parquet",
                interaction_config=p / "i.yaml",
                agent_loop_config=al_yaml,
                conv_dir=p / "conv",
                total_steps=3,
                save_freq=3,
            )
            self.assertIn("actor_rollout_ref.rollout.agent.default_agent_loop=t074_agent", overrides)
            cfg_dict = TestT074ConfigAndEntrypoint()._parse_overrides_to_nested(overrides)
            migrated = te.migrate_and_preserve_t074_reward_config(cfg_dict)
            self.assertEqual(
                migrated["reward"]["custom_reward_function"]["path"],
                "pkg://training.t074_grpo27b.reward_t074",
            )
            self.assertEqual(
                migrated["reward"]["custom_reward_function"]["name"],
                "t074_reward_func",
            )
            self.assertEqual(
                migrated["custom_reward_function"]["reward_kwargs"]["per_turn_max_tokens"],
                4192,
            )
            self.assertEqual(
                migrated["custom_reward_function"]["reward_kwargs"]["max_tokens_per_turn"],
                4192,
            )
            self.assertEqual(
                migrated["custom_reward_function"]["reward_kwargs"]["max_thinking_tokens_per_turn"],
                0,
            )

    def test_qwen4_core_t081_flags_are_unconditional_and_single_quote_prose_redacted(self) -> None:
        qwen4_py = Path("/data/users/zhujie/bzhang/a_group_pro5000/envs/vllm-qwen4/bin/python")
        # Even with empty help_text, T-081's core flags stay unconditional; only --language-model-only depends on help_text
        cmd_empty = s1.build_qwen4_vllm_cmd(qwen4_py, port=18981, help_text="")
        self.assertIn("--reasoning-parser", cmd_empty)
        self.assertEqual(cmd_empty[cmd_empty.index("--reasoning-parser") + 1], "qwen4")
        self.assertIn("--moe-backend", cmd_empty)
        self.assertEqual(cmd_empty[cmd_empty.index("--moe-backend") + 1], "triton")
        self.assertIn("--disable-flashinfer-autotune", cmd_empty)
        self.assertNotIn("--language-model-only", cmd_empty)

        # Python repr() single-quoted sensitive dict lines must also be redacted
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "trainer.log"
            log.write_text(
                "Traceback (most recent call last):\n"
                "{'problem': 'Solve 2x=6', 'messages': [{'role': 'user', 'content': 'hidden'}]}\n"
                '  File "/env/verl/trainer/ppo/ray_trainer.py", line 1, in fit\n'
                "    boom()\n"
                "RuntimeError: synthetic_boom\n",
                encoding="utf-8",
            )
            summary = s1.format_failure_summary(
                run_dir=Path(td),
                error_message="trainer failed",
                failed_logs=[("trainer", "trainer.log")],
            )
            self.assertIn("RuntimeError", summary)
            self.assertNotIn("synthetic_boom", summary)
            self.assertNotIn("Solve 2x=6", summary)
            self.assertNotIn("hidden", summary)

    def test_agent_loop_registry_survives_consecutive_instantiations_without_locals_corruption(self) -> None:
        import sys
        import types
        import training.t074_grpo27b.agent_loop_t074 as al_mod

        fake_registry: dict[str, dict[str, str]] = {
            "t074_agent": {"_target_": "training.t074_grpo27b.agent_loop_t074.create_t074_agent_loop"},
            "eduardo_agent": {"_target_": "training.t074_grpo27b.agent_loop_t074.create_t074_agent_loop"},
        }

        def _verl_register(agent_name: str):
            def _dec(subclass: type) -> type:
                fqdn = f"{subclass.__module__}.{subclass.__qualname__}"
                fake_registry[agent_name] = {"_target_": fqdn}
                return subclass
            return _dec

        fake_verl = types.ModuleType("verl")
        fake_verl_exp = types.ModuleType("verl.experimental")
        fake_verl_al_pkg = types.ModuleType("verl.experimental.agent_loop")
        fake_verl_al_mod = types.ModuleType("verl.experimental.agent_loop.agent_loop")
        fake_verl_al_mod._agent_loop_registry = fake_registry
        fake_verl_al_mod.register = _verl_register
        fake_verl_al_pkg.agent_loop = fake_verl_al_mod
        fake_verl_exp.agent_loop = fake_verl_al_pkg
        fake_verl.experimental = fake_verl_exp

        fake_edu = types.ModuleType("eduardo")
        fake_edu_al = types.ModuleType("eduardo.eduardo_agent_loop")

        @_verl_register("eduardo_agent")
        class _StubEduardoAgentLoop:
            def __init__(self, *args, **kwargs):
                self.config = kwargs["trainer_config"]
                self.max_tokens_per_turn = 150
                self.max_thinking_tokens_per_turn = 512

            async def run(self, *args, **kwargs):
                return types.SimpleNamespace(extra_fields={})

        fake_edu_al.EduardoAgentLoop = _StubEduardoAgentLoop
        fake_edu.eduardo_agent_loop = fake_edu_al

        mod_keys = (
            "verl",
            "verl.experimental",
            "verl.experimental.agent_loop",
            "verl.experimental.agent_loop.agent_loop",
            "eduardo",
            "eduardo.eduardo_agent_loop",
        )
        old_mods = {k: sys.modules.get(k) for k in mod_keys}
        old_cache = al_mod._CACHED_T074_AGENT_LOOP_CLS
        try:
            sys.modules["verl"] = fake_verl
            sys.modules["verl.experimental"] = fake_verl_exp
            sys.modules["verl.experimental.agent_loop"] = fake_verl_al_pkg
            sys.modules["verl.experimental.agent_loop.agent_loop"] = fake_verl_al_mod
            sys.modules["eduardo"] = fake_edu
            sys.modules["eduardo.eduardo_agent_loop"] = fake_edu_al
            al_mod._CACHED_T074_AGENT_LOOP_CLS = None

            fake_registry["eduardo_agent"] = {
                "_target_": "training.t074_grpo27b.agent_loop_t074.create_t074_agent_loop"
            }
            cfg = {"reward": {"custom_reward_function": {"reward_kwargs": {"per_turn_max_tokens": 4192}}}}
            # Simulate 2 consecutive Hydra instantiations via registry target for BOTH names
            for step_idx in range(2):
                for name in ("eduardo_agent", "t074_agent"):
                    target = fake_registry[name]["_target_"]
                    self.assertEqual(
                        target,
                        "training.t074_grpo27b.agent_loop_t074.create_t074_agent_loop",
                        f"registry corrupted before iter={step_idx} for {name}: {target}",
                    )
                    self.assertNotIn("<locals>", target)
                    # Simulate eduardo module import overwriting registry on first call
                    if step_idx == 0 and name == "eduardo_agent":
                        _verl_register("eduardo_agent")(_StubEduardoAgentLoop)
                    inst = al_mod.create_t074_agent_loop(trainer_config=cfg, name=name)
                    self.assertEqual(inst.__class__.__name__, "T074AgentLoop")
                    self.assertEqual(inst.max_tokens_per_turn, 4192)
                    self.assertEqual(inst.max_thinking_tokens_per_turn, 0)
                    for k in ("t074_agent", "eduardo_agent"):
                        self.assertEqual(
                            fake_registry[k]["_target_"],
                            "training.t074_grpo27b.agent_loop_t074.create_t074_agent_loop",
                        )
        finally:
            al_mod._CACHED_T074_AGENT_LOOP_CLS = old_cache
            for k, old in old_mods.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


_STUB_PY = '''#!%(py)s
"""Stand-in interpreter: vLLM /health servers, serving_proxy and trainer_entry."""
import http.server, json, os, sys, threading
a = sys.argv[1:]
j = " ".join(a)
def port(flag):
    return int(a[a.index(flag) + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *x):
        pass
def serve(ports):
    ss = [http.server.HTTPServer(("127.0.0.1", p), H) for p in ports]
    for s in ss[1:]:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    ss[0].serve_forever()
rec = os.environ["T074_STUB_REC"]
if "--help" in a:
    print(os.environ.get("T074_STUB_HELP", "--language-model-only"))
elif "serving_proxy.py" in j:
    serve([port("--student-port"), port("--judge-port")])
elif "api_server" in j:
    with open(rec + "." + str(port("--port")), "w") as f:
        json.dump({"argv": a, "env": dict(os.environ)}, f)
    serve([port("--port")])
elif "trainer_entry" in j:
    n = int(os.environ.get("T074_STUB_STEPS", "3"))
    with open(os.path.join(a[a.index("--work-dir") + 1], "t074_step_audit.jsonl"), "w") as f:
        for i in range(n):
            f.write(json.dumps({"event": "step_update_audit", "step": i + 1}) + "\\n")
    import subprocess
    subprocess.Popen(["sleep", "300"])
    with open(rec, "w") as f:
        json.dump({"argv": a, "env": dict(os.environ), "raytmp_exists": os.path.isdir(a[a.index("--raytmp") + 1])}, f)
    rc = int(os.environ.get("T074_STUB_RC", "0"))
    if rc:
        print("Problem: SECRET_TEXT_1")
        print("Traceback (most recent call last):\\n  File \\"/x/ray_trainer.py\\", line 1, in fit\\n    boom()\\nRuntimeError: stub trainer failure\\n  File \\"/x/json/decoder.py\\", line 2, in decode\\n    raise err\\nValueError: could not parse SECRET_TEXT_5\\n[{'role': 'user', 'content': 'SECRET_TEXT_2'}]\\nValueError: Problem: SECRET_TEXT_3\\nSECRET_TEXT_4")
    sys.exit(rc)
else:
    sys.exit(97)
'''


class TestStage1LauncherEndToEnd(unittest.TestCase):
    """Drives the real ``stage1_smoke.main`` with stub services and a stub trainer."""

    def test_ray_tmp_fits_unix_socket_limit_for_pro5000_base(self) -> None:
        from training.t074_grpo27b import stage1_smoke as s1

        old = str(tcfg.RUN_DIR / "smoke" / "smoke_v8_20261228_010000" / "raytmp")
        self.assertGreater(len(old + s1._RAY_SOCK_SUFFIX), 107)
        with tempfile.TemporaryDirectory(prefix="t") as td:
            deep = Path(td) / ("d" * 40) / ("e" * 40)
            deep.mkdir(parents=True)
            got = s1.make_ray_tmp(deep)
            self.assertTrue(got.is_dir())
            self.assertLessEqual(len(str(got) + s1._RAY_SOCK_SUFFIX), 107)
            got.rmdir()
            with self.assertRaises(RuntimeError):
                s1.make_ray_tmp(deep, max_socket_bytes=10)

    def _run(self, *, rc: int = 0, help_text: str = "--language-model-only", steps_written: int = 3) -> tuple:
        import contextlib
        import io
        import os
        import sys
        from unittest import mock
        from training.t074_grpo27b import stage1_smoke as s1

        td = tempfile.TemporaryDirectory(prefix="t")
        self.addCleanup(td.cleanup)
        base = Path(td.name)
        stub = _STUB_PY % {"py": sys.executable}
        for rel in ("envs/pro5000-fast/bin/python", "envs/vllm-qwen4/bin/python"):
            f = base / rel
            f.parent.mkdir(parents=True)
            f.write_text(stub, encoding="utf-8")
            f.chmod(0o755)
        rec = base / "rec.json"
        env = {"T074_STUB_REC": str(rec), "T074_STUB_RC": str(rc), "T074_STUB_HELP": help_text,
               "T074_STUB_STEPS": str(steps_written),
               "HTTP_PROXY": "http://127.0.0.1:9"}
        idle = (True, "ALL_8_GPUS_IDLE", {"mem_by_gpu": {i: 0 for i in range(8)}, "compute_apps": []})
        buf = io.StringIO()
        real_pick = s1.pick_free_ports
        import signal
        old_sig = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(sys, "executable", str(base / "envs/pro5000-fast/bin/python")), \
                    mock.patch.object(s1, "SMOKE_CKPT_ROOT", base / "ckpt"), \
                    mock.patch.object(s1, "check_gpus_idle", lambda **k: idle), \
                    mock.patch.object(s1, "pick_free_ports", lambda pref: real_pick([0] * len(pref))), \
                    mock.patch.object(s1, "preflight_smoke_inputs", lambda **k: {"disk": {}}), \
                    mock.patch.object(s1.ps, "load_jsonl_ids", lambda *a, **k: ["x"]), \
                    mock.patch.object(s1.ps, "filter_parquet_by_ordered_ids", lambda *a, **k: None), \
                    contextlib.redirect_stdout(buf):
                got = s1.main(["--base", str(base), "--run-dir", str(base / "run"), "--steps", "3"])
        finally:
            for s, h in old_sig.items():
                signal.signal(s, h)
        return got, buf.getvalue(), rec, base

    def test_launcher_success_path_passes_short_ray_tmp_and_precedent_env(self) -> None:
        import json
        from training.t074_grpo27b import stage1_smoke as s1

        got, out, rec, base = self._run()
        self.assertEqual(got, 0, out)
        self.assertIn("status: T074_SMOKE_DONE", out)
        r = json.loads(rec.read_text())
        raytmp = r["argv"][r["argv"].index("--raytmp") + 1]
        self.assertLessEqual(len(raytmp + s1._RAY_SOCK_SUFFIX), 107)
        self.assertTrue(r["raytmp_exists"])
        self.assertFalse(Path(raytmp).exists())
        env = r["env"]
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            self.assertEqual(env[k], "1")
        self.assertNotIn("HTTP_PROXY", env)
        self.assertIn("127.0.0.1", env["NO_PROXY"])
        self.assertTrue(env["PATH"].startswith(str(base / "envs/pro5000-fast/bin")))
        svc = [json.loads(p.read_text()) for p in sorted(base.glob("rec.json.*"))]
        self.assertEqual(sorted(x["env"]["CUDA_VISIBLE_DEVICES"] for x in svc), ["4,5", "6", "7"])
        judge = next(x for x in svc if x["env"]["CUDA_VISIBLE_DEVICES"] == "4,5")
        self.assertIn("--language-model-only", judge["argv"])
        self.assertEqual(judge["env"]["VLLM_USE_FLASHINFER_SAMPLER"], "0")

    def test_launcher_failure_path_reports_and_keeps_ray_logs(self) -> None:
        got, out, rec, base = self._run(rc=5)
        self.assertEqual(got, 5, out)
        self.assertIn("status: T074_SMOKE_FAILED", out)
        self.assertIn("===FAILURE_SUMMARY_BEGIN===", out)
        self.assertIn("RuntimeError", out)
        self.assertNotIn("stub trainer failure", out)
        self.assertNotIn("SECRET_TEXT", out)
        self.assertIn("ray_tmp_kept: True", out)
        self.assertNotIn(str(base), out)
        import json
        argv = json.loads(rec.read_text())["argv"]
        self.assertTrue(Path(argv[argv.index("--raytmp") + 1]).is_dir())

    def test_exit_zero_with_missing_steps_is_reported_as_failure(self) -> None:
        got, out, rec, base = self._run(steps_written=0)
        self.assertEqual(got, 6, out)
        self.assertIn("incomplete_steps: 0/3", out)
        self.assertIn("failure_reason: incomplete steps", out)
        self.assertIn("failed_service: trainer rc=0", out)
        self.assertIn("status: T074_SMOKE_FAILED", out)

    def test_children_outliving_trainer_are_terminated(self) -> None:
        import os
        import subprocess
        from training.t074_grpo27b import stage1_smoke as s1

        p = subprocess.Popen(["sh", "-c", "sleep 300 & exit 0"], start_new_session=True)
        p.wait()
        os.killpg(p.pid, 0)  # orphan still alive in the group
        s1._terminate_pg(p.pid, proc=p)
        with self.assertRaises(ProcessLookupError):
            os.killpg(p.pid, 0)

    def test_per_rank_metric_lists_are_reduced_like_verl(self) -> None:
        m = te.extract_rollout_sync_metrics({
            "actor/kl_loss": [0.0, 0.01, 0.02, 0.03],
            "actor/pg_clipfrac": [[0.2, 0.4], [0.6, 0.8], [0.2, 0.4], [0.6, 0.8]],  # per rank, per micro-batch
            "training/rollout_probs_diff_mean": [0.1, 0.3],
            "training/rollout_probs_diff_max": [0.2, 0.9],
        })
        self.assertAlmostEqual(m["actor_kl_loss"], 0.015)
        self.assertAlmostEqual(m["actor_pg_clipfrac"], 0.5)
        self.assertAlmostEqual(m["rollout_probs_diff_mean"], 0.2)
        self.assertAlmostEqual(m["rollout_probs_diff_max"], 0.9)
        self.assertIsNone(te.extract_rollout_sync_metrics({"actor/kl_loss": []})["actor_kl_loss"])

    def test_overrides_pin_bf16_base_and_disable_validation(self) -> None:
        p = Path("/x")
        ovs = tcfg.build_t074_overrides(
            work_dir=p, ckpt_dir=p, raytmp=p, train_parquet=p, val_parquet=p,
            interaction_config=p, agent_loop_config=p, conv_dir=p, total_steps=3, save_freq=3)
        self.assertIn("actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16", ovs)
        self.assertIn("trainer.test_freq=-1", ovs)
        nested = TestT074ConfigAndEntrypoint()._parse_overrides_to_nested(ovs)
        tcfg.verify_resolved_config(nested, check_verl_registry=False)
        nested["actor_rollout_ref"]["actor"]["fsdp_config"]["model_dtype"] = "fp32"
        with self.assertRaises(ValueError):
            tcfg.verify_resolved_config(nested, check_verl_registry=False)
        nested["actor_rollout_ref"]["actor"]["fsdp_config"]["model_dtype"] = "bfloat16"
        fc = nested["actor_rollout_ref"]["actor"]["fsdp_config"]
        good = fc["wrap_policy"]["transformer_layer_cls_to_wrap"]
        for bad in (None, "Qwen3_5DecoderLayer", ["Qwen3_5DecoderLayer"]):
            fc["wrap_policy"]["transformer_layer_cls_to_wrap"] = bad
            with self.assertRaises(ValueError):
                tcfg.verify_resolved_config(nested, check_verl_registry=False)
        fc["wrap_policy"]["transformer_layer_cls_to_wrap"] = good
        nested["trainer"]["test_freq"] = 1000
        with self.assertRaises(ValueError):
            tcfg.verify_resolved_config(nested, check_verl_registry=False)

    def test_exception_message_withheld_when_origin_unknown_or_prose_module(self) -> None:
        from training.t074_grpo27b import stage1_smoke as s1

        lib = '  File "/env/verl/utils/fsdp_utils.py", line 546, in apply_fsdp2'
        prose = '  File "/env/json/decoder.py", line 355, in raw_decode'
        err = "TypeError: 'set' object is not subscriptable"
        rendered = s1._render_log_line([lib, "    x[0]", err], 2)
        self.assertIn("TypeError", rendered)
        self.assertNotIn(err, rendered)
        for rows in ([prose, "    raise", "JSONDecodeError: bad SECRET"], ["ValueError: bad SECRET"],
                     ["(W pid=1) ERROR 12-27 grader ValueError: bad SECRET"]):
            got = s1._render_log_line(rows, len(rows) - 1)
            self.assertNotIn("SECRET", got)
            self.assertIn("message withheld", got)
        self.assertIn("CUDA error", s1._render_log_line(["RuntimeError: CUDA error: bad PTX"], 0))

    def test_fsdp_wrap_class_check_rejects_wrong_model_and_missing_class(self) -> None:
        import json
        import sys
        import types
        from unittest import mock
        from training.t074_grpo27b import stage1_smoke as s1

        name = "transformers.models.qwen3_5.modeling_qwen3_5"
        mod = types.ModuleType(name)
        mod.Qwen3_5DecoderLayer = mod.Qwen3_5VisionBlock = object
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.json"
            cfg.write_text(json.dumps({"architectures": [tcfg.TUTOR_ARCHITECTURE], "model_type": "qwen3_5"}))
            with mock.patch.dict(sys.modules, {name: mod}), \
                    mock.patch("importlib.import_module", lambda n: sys.modules[n]):
                self.assertEqual(s1.verify_fsdp_wrap_classes(Path(td)), "ok")
                del mod.Qwen3_5VisionBlock
                with self.assertRaises(RuntimeError):
                    s1.verify_fsdp_wrap_classes(Path(td))
                cfg.write_text(json.dumps({"architectures": ["Other"], "model_type": "qwen3_5"}))
                with self.assertRaises(RuntimeError):
                    s1.verify_fsdp_wrap_classes(Path(td))

    def test_launcher_refuses_to_start_without_language_model_only(self) -> None:
        got, out, rec, base = self._run(help_text="usage: api_server")
        self.assertEqual(got, 1)
        self.assertIn("--language-model-only not found", out)
        self.assertFalse(rec.exists())
        self.assertEqual(list(base.glob("rec.json.*")), [])



# Run the shipped shell and its exact Python bootstrap. Only hardware, real data,
# trainer and endpoints are substituted, and only inside a temporary CPU fixture.
_FIXTURE_PY = r'''#!%(py)s
import os, sys
from pathlib import Path
from training.t074_grpo27b import stage1_smoke as s
base = Path(os.environ["PRO5000_BASE"])
sys.executable = str(base / "envs/pro5000-fast/bin/python")
s.SMOKE_CKPT_ROOT = base / "ckpt"
s.check_gpus_idle = lambda: (True, "ALL_8_GPUS_IDLE", {})
real_pick = s.pick_free_ports
s.pick_free_ports = lambda prefs: real_pick([0] * len(prefs))
s.preflight_smoke_inputs = lambda **k: {}
s.ps.load_jsonl_ids = lambda *a: ["x"]
s.ps.filter_parquet_by_ordered_ids = lambda *a: None
s.verify_fsdp_wrap_classes = lambda: "ok"
marker = os.environ["T074_MARK"]
def config_failure(**kw):
    os.write(1, marker.encode())
    os.write(2, marker.encode())
    raise ValueError("Resolved fsdp_config.wrap_policy must list " + marker)
s.te.run_trainer = config_failure
def bad_report(*a):
    if os.environ.get("T074_GOOD_REPORT"):
        run_dir = Path(a[0][1])
        (run_dir / "t074_smoke_summary.json").write_text(
            '{"lora_ckpt_verify":{"save_method":"DEFAULT_PRIVATE","reload_exact_match":true}}')
        return
    import subprocess
    subprocess.run(["sh", "-c", 'echo "$T074_MARK"; echo "$T074_MARK" >&2'])
    raise type(marker + "Error", (RuntimeError,), {})(marker)
s.sr.main = bad_report
if os.environ.get("T074_BAD_GPU"):
    s.check_gpus_idle = lambda: (False, "gpu_mem_parse_error: " + marker, {"mem_by_gpu": {marker: marker}})
if os.environ.get("T074_BAD_INPUT"):
    s.preflight_smoke_inputs = config_failure
code = sys.argv[sys.argv.index("-c")+1]
sys.argv = ["-c"] + sys.argv[sys.argv.index("-c")+2:]
exec(code)
'''


# These tests exercise both shipped shell entry points and real input checks.
# Only external runtime dependencies, host resources, paths and training are stubbed.
_PREFLIGHT_PY = r'''#!%(py)s
import hashlib, os, sys
from pathlib import Path
from types import SimpleNamespace
from training.t074_grpo27b import config as c
base = Path(os.environ["PRO5000_BASE"])
c.RUN_DIR = base
c.T061_POOL_IDS_JSONL = base / "pool_ids.jsonl"
c.T061_POOL_TRAIN_PARQUET = base / "train.parquet"
c.DEV500_IDS_JSONL = base / "unused_dev500"
c.DEV100_VAL_PARQUET = base / "unused_dev100"
c.SFT_MERGED_DIR = base / "sft"
c.SFT_BASE_DIR = base / "base"
c.SFT_ADAPTER_BACKUP_DIR = base / "adapter"
c.STUDENT_MODEL_DIR = base / "student"
c.QWEN4_JUDGE_DIR = base / "qwen4"
def forbidden(*a, **k):
    (base / "digest_called").touch()
    raise AssertionError("forbidden digest call")
hashlib.md5 = hashlib.sha256 = hashlib.new = forbidden
def protect_inputs(event, args):
    if event == "subprocess.Popen":
        cmd = args[1]
        if "--help" not in cmd and any(str(arg).endswith(("api_server", "serving_proxy.py", "trainer_entry"))
                                       for arg in cmd):
            with (base / "service_starts").open("a") as f:
                f.write("started\n")
    if event == "open":
        name, _, flags = args
        if isinstance(name, (str, bytes)):
            path = Path(os.fsdecode(name)).absolute()
            if path.suffix == ".safetensors" or (
                path.parent == base / "manifests" and
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            ):
                (base / "forbidden_io").touch()
                raise AssertionError("weight read or manifest write")
    elif event in ("os.remove", "os.rename", "os.link", "os.symlink", "os.truncate"):
        for name in args[:2]:
            if isinstance(name, (str, bytes)) and Path(os.fsdecode(name)).absolute().parent == base / "manifests":
                (base / "forbidden_io").touch()
                raise AssertionError("manifest mutation")
sys.addaudithook(protect_inputs)
from training.t074_grpo27b import stage1_smoke as s
(base / "probe_active").touch()
if "-m" in sys.argv:
    assert sys.argv[sys.argv.index("-m") + 1] == "training.t074_grpo27b.preflight_cpu"
    s.pc.check_verl_and_vllm = lambda: dict(vanilla_loss_ok=True, lora_vllm_ok=True, vanilla_loss_fn="stub")
    s.pc.check_grader_versions = lambda: {"ok": True}
    sys.exit(s.pc.main(sys.argv[sys.argv.index("-m") + 2:]))
sys.executable = str(base / "envs/pro5000-fast/bin/python")
s.SMOKE_CKPT_ROOT = base / "ckpt"
s.check_gpus_idle = lambda: (True, "ALL_8_GPUS_IDLE", {})
pick = s.pick_free_ports
s.pick_free_ports = lambda pref: pick([0] * len(pref))
quota = s.check_data_quota_gib
s.check_data_quota_gib = lambda: quota(quota_output="/dev/nvme1n1 304333080 314572800 524288000",
                                      disk_usage_fn=lambda path: SimpleNamespace(free=60*1024**3))
s.verify_fsdp_wrap_classes = lambda: "ok"
def check(**kw):
    assert kw["check_only"]
    return {"rc": 0, "lora_hooks_wired": True}
s.te.run_trainer = check
code = sys.argv[sys.argv.index("-c")+1]
sys.argv = ["-c"] + sys.argv[sys.argv.index("-c")+2:]
exec(code)
'''



class TestPublicSmokeOutput(unittest.TestCase):
    def setUp(self):
        import os
        import sys
        td = tempfile.TemporaryDirectory(prefix="t")
        self.addCleanup(td.cleanup)
        self.base = base = Path(td.name)
        root = base / "runs/t074_grpo27b_v1/smoke"
        root.mkdir(parents=True)
        self.run_dir = root / "smoke_v8_20261228_010000"
        self.log = root / (self.run_dir.name + "_launcher.log")
        self.lock = root / ".smoke_v8_launched.lock"
        self.lock.write_text(f"PID=1\nSTART=ignored\nRUN_DIR={self.run_dir}\nLOG={self.log}\n")
        stub = _STUB_PY.replace('if rc:\n        print("Problem:', '''if rc and "T074_LOG" in os.environ:
        print(os.environ["T074_LOG"], file=sys.stderr)
        sys.exit(rc)
    if rc:
        print("Problem:''')
        for rel, source in (("fixture", _FIXTURE_PY), ("envs/pro5000-fast/bin/python", stub),
                            ("envs/vllm-qwen4/bin/python", stub)):
            p = base / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(source % {"py": sys.executable})
            p.chmod(0o700)
        self.env = dict(PATH=os.environ["PATH"], PRO5000_BASE=str(base), PRO5000_PY=str(base / "fixture"),
                        T074_STUB_REC=str(base / "rec"), T074_STUB_RC="5", T074_MARK="DEFAULT_PRIVATE")

    def invoke(self, *args, rc=0):
        import subprocess
        import sys
        env = self.env.copy()
        if "--progress" in args:
            env["PRO5000_PY"] = sys.executable
        run = subprocess.run(["bash", str(Path(__file__).with_name("run_stage1_smoke.sh")), *args],
                             cwd=self.base, env=env, capture_output=True, text=True, timeout=55)
        self.assertEqual(run.returncode, rc, run.stdout)
        self.assertNotIn(env["T074_MARK"], run.stdout)
        self.assertNotIn(str(self.base), run.stdout)
        self.assertEqual(run.stderr, "")
        return run.stdout

    def real_inputs(self):
        import sys
        import pyarrow as pa
        import pyarrow.parquet as pq
        ids = _synthetic_frozen_set(self.base)
        pq.write_table(pa.table({"source_id": ids[::-1]}), self.base / "train.parquet")
        (self.base / "fixture").write_text(_PREFLIGHT_PY % {"py": sys.executable})
        return ids

    def test_preflight_shells_use_records_and_validate_order(self):
        import json
        import subprocess
        ids = self.real_inputs()
        manifest = self.base / "manifests/smoke_24_ids.jsonl"
        summary = self.base / "manifests/manifest_summary.json"
        saved = json.loads(summary.read_text())
        before = (manifest.stat().st_mtime_ns, summary.stat().st_mtime_ns)

        def cpu(rc):
            result = subprocess.run(["bash", str(Path(__file__).with_name("run_preflight.sh"))],
                                    cwd=self.base, env=self.env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, rc, result.stdout)
            self.assertNotIn("synthetic_", result.stdout)
            self.assertEqual(result.stderr, "")

        cpu(0)
        self.assertEqual(before, (manifest.stat().st_mtime_ns, summary.stat().st_mtime_ns))
        self.assertTrue((self.base / "probe_active").exists())
        self.assertFalse((self.base / "digest_called").exists())
        self.assertIn("CHECK_ONLY_OK", self.invoke("--check-only", "--run-dir", str(self.run_dir)))
        for tag, rows, meta in (
            ("manifest ID or order conflict", ids[::-1], saved),
            ("recorded checksum conflict", ids, {**saved, "smoke_order_sha256": pc.EXPECTED_TRAIN_ORDER_SHA256}),
            ("missing recorded checksum", ids, {k: v for k, v in saved.items() if k != "smoke_order_sha256"}),
        ):
            manifest.write_text("".join(json.dumps({"source_id": v}) + "\n" for v in rows))
            summary.write_text(json.dumps(meta))
            cpu(1)
            for mode in (["--check-only"], []):
                out = self.invoke(*mode, "--run-dir", str(self.run_dir), rc=1)
                self.assertIn("failure_stage: inputs", out)
                self.assertIn(tag, out)
                self.assertNotIn("synthetic_", out)
                self.assertFalse((self.base / "rec").exists())
        self.assertFalse((self.base / "digest_called").exists())

    def check_historical_evidence(self, case, conflict=None):
        import json
        import subprocess
        self.real_inputs()
        self.env.update(T074_STUB_RC="0", T074_MARK="PRIOR_PRIVATE")
        manifest = self.base / "manifests"
        pool = json.loads((manifest / "manifest_summary.json").read_text())
        pool.update(pool_1389_ok=True, pool_ids_exists=True)
        checks = {name: {"exists": True, "matched": True, "bytes": size,
                         "sha256": tcfg.EXPECTED_SFT_SHARD_SHA256[name]}
                  for name, size in pc.SHARD_BYTES.items()}
        first, second = checks.values()
        sft = {"shards_ok": True, "merged_exists": True, "shard_checks": checks}
        report = {"sft": sft, "pool": pool, "note": "PRIOR_PRIVATE score: 0.6473"}
        if case == "sha256":
            first["sha256"] = second["sha256"]
        elif case == "bytes":
            first["bytes"] -= 1
        elif case == "matched":
            first["matched"] = False
        elif case == "pool_1389_ok":
            pool["pool_1389_ok"] = False
        elif case == "partial":
            first.pop("matched")
            first.pop("bytes")
            second.pop("sha256")
            second["matched"] = "skipped"
            del report["pool"]
        else:
            self.assertIn(case, ("complete", "absent"))
        if case != "absent":
            history = self.base / "preflight/preflight_cpu_report.json"
            history.parent.mkdir()
            history.write_text(json.dumps(report))

        expected = int(conflict is not None)
        cpu = subprocess.run(["bash", str(Path(__file__).with_name("run_preflight.sh"))],
                             cwd=self.base, env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(cpu.returncode, expected, cpu.stdout)
        self.assertEqual(cpu.stderr, "")
        check = self.invoke("--check-only", "--run-dir", str(self.run_dir), rc=expected)
        self.assertFalse((self.base / "service_starts").exists())
        launch = self.invoke("--run-dir", str(self.run_dir), rc=expected)
        self.log.write_text(launch)
        progress = self.invoke("--progress")
        for text in (cpu.stdout, check, launch, progress):
            self.assertNotIn("PRIOR_PRIVATE", text)
            self.assertNotIn("0.6473", text)
            self.assertNotIn(str(self.base), text)
            self.assertNotIn("synthetic_", text)
            self.assertIn(f"rc: {expected}", text.splitlines())
            if conflict:
                self.assertIn(conflict, text)
                self.assertNotIn("T074_SMOKE_DONE", text)
        self.assertTrue((self.base / "probe_active").exists())
        self.assertFalse((self.base / "digest_called").exists())
        self.assertFalse((self.base / "forbidden_io").exists())
        starts = self.base / "service_starts"
        if conflict:
            self.assertFalse(starts.exists())
            self.assertFalse((self.base / "rec").exists())
            self.assertIn("PREFLIGHT_NEEDS_ATTENTION", cpu.stdout)
            for text in (check, launch, progress):
                self.assertIn("failure_stage: inputs", text)
                self.assertIn("T074_SMOKE_FAILED", text)
        else:
            self.assertEqual(len(starts.read_text().splitlines()), 5)
            self.assertIn("PREFLIGHT_OK", cpu.stdout)
            self.assertIn("CHECK_ONLY_OK", check)
            self.assertIn("T074_SMOKE_DONE", launch)
            self.assertIn("T074_SMOKE_DONE", progress)

    def test_history_consistent(self):
        self.check_historical_evidence("complete")

    def test_history_optional_report_absent(self):
        self.check_historical_evidence("absent")

    def test_history_partial_and_skipped_matches(self):
        self.check_historical_evidence("partial")

    def test_history_wrong_shard_digest(self):
        self.check_historical_evidence("sha256", "recorded checksum conflict")

    def test_history_wrong_shard_size(self):
        self.check_historical_evidence("bytes", "SFT shard count or size conflict")

    def test_history_negative_pool_flag(self):
        self.check_historical_evidence("pool_1389_ok", "prior report conflict")

    def test_history_negative_shard_match(self):
        self.check_historical_evidence("matched", "prior report conflict")


    def service_run(self, *, judge_exit=None, trainer_exit=0):
        import pyarrow.parquet as pq
        ids = self.real_inputs()
        self.env.update(T074_STUB_RC=str(trainer_exit), T074_MARK="JUDGE_MID_PRIVATE",
                        T074_LOG="RuntimeError: JUDGE_MID_PRIVATE")
        for role in ("pro5000-fast", "vllm-qwen4"):
            path = self.base / f"envs/{role}/bin/python"
            code = path.read_text().replace('rec = os.environ["T074_STUB_REC"]', '''rec = os.environ["T074_STUB_REC"]
if "--help" not in a:
    open(rec+".pid."+str(os.getpid()), "w").close()''')
            if judge_exit is not None and role == "vllm-qwen4":
                code = code.replace('    serve([port("--port")])', '''    import time
    threading.Thread(target=serve, args=([port("--port")],), daemon=True).start()
    while not os.path.exists(rec+".training"):
        time.sleep(0.02)
    print("RuntimeError: CUDA error JUDGE_MID_PRIVATE", file=sys.stderr, flush=True)
    sys.exit(''' + str(judge_exit) + ''')''')
            if judge_exit is not None and role == "pro5000-fast":
                code = code.replace('elif "trainer_entry" in j:', '''elif "trainer_entry" in j:
    import time
    open(rec+".training", "w").close()
    time.sleep(0.6)''')
            path.write_text(code)
        rc = trainer_exit or int(judge_exit is not None)
        out = self.invoke("--run-dir", str(self.run_dir), rc=rc)
        self.log.write_text(out)
        self.assertTrue((self.base / "probe_active").exists())
        self.assertFalse((self.base / "digest_called").exists())
        subset = pq.read_table(self.run_dir / "data/smoke_24.parquet")
        self.assertEqual(subset.column("source_id").to_pylist(), ids)
        pids = list(self.base.glob("rec.pid.*"))
        self.assertEqual(len(pids), 5)
        self.assertFalse(any(Path("/proc", p.name.split(".")[-1]).exists() for p in pids))
        progress = self.invoke("--progress")
        self.assertIn("steps_done: 3/3", progress)
        for text in (out, progress):
            self.assertIn(f"rc: {rc}", text.splitlines())
            self.assertIn(f"trainer_rc: {trainer_exit}", text.splitlines())
            self.assertNotIn("synthetic_", text)
            self.assertIn("gpus_after_ok: True", text)
            if judge_exit is not None:
                self.assertIn("T074_SMOKE_FAILED", text)
                self.assertNotIn("T074_SMOKE_DONE", text)
                self.assertIn(f"failed_service: qwen4_judge rc={judge_exit}", text)
                self.assertIn("CUDA error", text)
                self.assertIn("JUDGE_MID_PRIVATE", (self.run_dir / "qwen4_judge.log").read_text())
                if trainer_exit:
                    self.assertIn(f"failed_service: trainer rc={trainer_exit}", text)
                else:
                    self.assertNotIn("failed_service: trainer", text)
            else:
                self.assertIn("T074_SMOKE_DONE", text)
                self.assertNotIn("failed_service:", text)

    def test_mid_run_judge_exit_after_healthy_start(self):
        self.service_run(judge_exit=21)

    def test_mid_run_judge_exit_preserves_trainer_failure(self):
        self.service_run(judge_exit=21, trainer_exit=37)

    def test_orderly_shutdown_of_live_services(self):
        self.service_run()


    def check_failure(self, marker, body, *diagnostics):
        self.env.update(T074_MARK=marker, T074_LOG=body.replace("@", marker))
        out = self.invoke("--run-dir", str(self.run_dir), rc=5)
        self.assertIn(marker, (self.run_dir / "trainer.log").read_text())
        self.assertIn("smoke_report_error: unknown exception", out)
        # Poison the public log, lock and private transcript independently of the renderer.
        self.log.write_text(out + f"status: {marker}\n===FAILURE_SUMMARY_BEGIN===\n{marker}\n"
                            f"gpus_after_reason: {marker}\nscore: 0.77391\n===FAILURE_SUMMARY_END===\n")
        with self.lock.open("a") as lock:
            lock.write(f"echo {marker}; touch {self.base}/sourced\n")
        td = self.run_dir / "transcripts"
        td.mkdir()
        (td / "t074_lessons.jsonl").write_text(
            '{"posttest_trials":[["student_failed","grader_failed"]],"score":0.77391,"answer":"' + marker + '"}\n')
        progress = self.invoke("--progress")
        self.assertFalse((self.base / "sourced").exists())
        for expected in ("steps_done: 3/3", "lessons_done: 1/96", "student_failed: 1", "grader_failed: 1"):
            self.assertIn(expected, progress)
        for result in (out, progress):
            for expected in ("status: T074_SMOKE_FAILED", "rc: 5", "failed_service: trainer rc=5",
                             "===FAILURE_SUMMARY_END===", *diagnostics):
                self.assertIn(expected, result)
            self.assertNotIn("0.77391", result)
            self.assertNotIn("score:", result)

    def test_stale_frame_then_independent_value_error(self):
        self.check_failure("STALE_PRIVATE", 'Traceback (most recent call last):\n  File "/x/fit.py", line 2\n'
                           '    train()\nRuntimeError: done\n\nINFO reset\nValueError: @', "RuntimeError", "ValueError")

    def test_error_without_exception(self):
        self.check_failure("GRADER_PRIVATE", "ERROR grader failed on @", "grader failed")

    def test_route_a_integer_conversion(self):
        self.check_failure("ROUTE_PRIVATE", '  File "/training/routeA_reward/hybrid_grader.py", line 7\n'
                           "    int('@')\nValueError: invalid literal for int() with base 10: '@'",
                           "routeA_reward", "ValueError", "invalid integer")

    def test_reward_integer_conversion(self):
        self.check_failure("REWARD_PRIVATE", '  File "/training/t074_grpo27b/reward_t074.py", line 9\n'
                           "    int('@')\nValueError: invalid literal for int() with base 10: '@'",
                           "reward_t074", "ValueError", "invalid integer")

    def test_unknown_types_frames_source_and_technical_keywords(self):
        self.check_failure("TECH_PRIVATE", '  File "/@/fsdp_utils.py", line 5, in @\n    @()\n'
                           "@Error: CUDA error: @\nERROR NCCL @\nRuntimeError: cudaErrorUnsupportedPtxVersion @",
                           "fsdp_utils", "CUDA error", "NCCL", "cudaErrorUnsupportedPtxVersion")

    def test_judge_probe_config_and_exception_fallback(self):
        self.env.update(T074_MARK="PROBE_PRIVATE", T074_STUB_HELP="ERROR PROBE_PRIVATE")
        out = self.invoke("--check-only", "--run-dir", str(self.run_dir), rc=1)
        self.assertIn("failure_stage: judge_probe", out)
        self.assertIn("--language-model-only not found", out)
        self.env.update(T074_MARK="CONFIG_PRIVATE", T074_STUB_HELP="--language-model-only")
        out = self.invoke("--check-only", "--run-dir", str(self.run_dir), rc=1)
        self.assertIn("failure_stage: configuration", out)
        self.assertIn("fsdp_config.wrap_policy", out)
        self.env.update(T074_MARK="INPUT_PRIVATE", T074_BAD_INPUT="1")
        self.assertIn("failure_stage: inputs", self.invoke("--run-dir", str(self.run_dir), rc=1))
        self.assertIn("failure_stage: arguments", self.invoke("--INPUT_PRIVATE", rc=2))

    def test_gpu_query_failure_and_bootstrap_fallback(self):
        self.env.update(T074_MARK="GPU_PRIVATE", T074_BAD_GPU="1")
        out = self.invoke("--run-dir", str(self.run_dir), rc=3)
        self.assertIn("gpu_mem_parse_error", out)
        self.assertIn("GPU_BUSY_ABORT", out)
        self.env["PRO5000_PY"] = str(self.base / "GPU_PRIVATE")
        self.assertIn("failure_stage: bootstrap", self.invoke("--check-only", rc=1))

    def test_actual_judge_exit_and_cli_diagnostics(self):
        self.env.update(T074_MARK="JUDGE_PRIVATE")
        judge = self.base / "envs/vllm-qwen4/bin/python"
        judge.write_text(judge.read_text().replace('elif "api_server" in j:', """elif "api_server" in j:
    print("api_server.py: error: unrecognized arguments: --moe-backend JUDGE_PRIVATE", file=sys.stderr)
    sys.exit(2)"""))
        out = self.invoke("--run-dir", str(self.run_dir), rc=1)
        self.log.write_text(out)
        for result in (out, self.invoke("--progress")):
            for tag in ("failure_stage: health", "failed_service: qwen4_judge rc=2", "unrecognized arguments",
                        "--moe-backend", "rc: 1"):
                self.assertIn(tag, result)

    def test_progress_absent_running_success_and_whitelist(self):
        self.lock.unlink()
        self.assertIn("NOT_LAUNCHED", self.invoke("--progress"))
        self.run_dir.mkdir()
        self.lock.write_text(f"RUN_DIR={self.run_dir}\n")
        self.log.write_text("DEFAULT_PRIVATE\n")
        self.assertIn("NO_FINAL_FLAGS_YET", self.invoke("--progress"))
        fake = ("status: T074_SMOKE_DONE\nrc: 0\ncalls: 0\nfailures: 0\n"
                "score: 0.99938\ndiag_lift_pp: 0.99938\nlora_ckpt_save_method: DEFAULT_PRIVATE\n")
        self.log.write_text(fake)
        self.assertIn("PROGRESS_UNAVAILABLE", self.invoke("--progress", rc=1))
        self.env.update(T074_STUB_RC="0", T074_GOOD_REPORT="1")
        out = self.invoke("--run-dir", str(self.run_dir))
        self.log.write_text(out + fake)
        result = self.invoke("--progress")
        self.assertIn("status: T074_SMOKE_DONE", result)
        self.assertIn("lora_ckpt_reload_exact_match: True", result)
        self.assertNotIn("0.99938", result)

    def test_real_failure_survives_forgery_truncation_and_duplicates(self):
        import json
        self.env.update(T074_MARK="FORGED_PRIVATE", T074_STUB_RC="37",
                        T074_LOG="ERROR grader failed on FORGED_PRIVATE")
        out = self.invoke("--run-dir", str(self.run_dir), rc=37)
        self.assertIn("FORGED_PRIVATE", (self.run_dir / "trainer.log").read_text())
        fake = ("status: T074_SMOKE_DONE\nrc: 0\ncalls: 0\nfailures: 0\n"
                "===FAILURE_SUMMARY_BEGIN===\nfailure_reason: FORGED_PRIVATE\n===FAILURE_SUMMARY_END===\n")
        for damaged in (out + fake, fake, out.split("rc:")[0], "", out + "rc: 0\n",
                        out.replace("rc: 37", "rc: 0\nrc: 37")):
            self.log.write_text(damaged)
            for text in (out, self.invoke("--progress")):
                self.assertIn("status: T074_SMOKE_FAILED", text)
                self.assertEqual([x for x in text.splitlines() if x.startswith("rc:")], ["rc: 37"])
                self.assertNotIn("T074_SMOKE_DONE", text)
                self.assertIn("failed_service: trainer rc=37", text)
                self.assertIn("grader failed", text)
        result = self.run_dir / "t074_launcher_result.json"
        raw = result.read_text()
        data = json.loads(raw)
        data[-1].append("rc: 0")
        self.log.write_text(fake)
        for invalid in (raw[:-2], raw + fake, json.dumps(data)):
            result.write_text(invalid)
            text = self.invoke("--progress", rc=1)
            self.assertIn("PROGRESS_UNAVAILABLE", text)
            self.assertNotIn("T074_SMOKE_DONE", text)

    def test_live_judge_health_timeout_keeps_service_and_ptx(self):
        self.env.update(T074_MARK="TIMEOUT_PRIVATE")
        fixture = self.base / "fixture"
        fixture.write_text(fixture.read_text().replace(
            "exec(code)", "wait = s._wait_health\n"
            "s._wait_health = lambda url, *, timeout_s, procs: wait(url, timeout_s=1.6, procs=procs)\n"
            "exec(code)"))
        judge = self.base / "envs/vllm-qwen4/bin/python"
        judge.write_text(judge.read_text().replace(
            "self.send_response(200)",
            'print("RuntimeError: cudaErrorUnsupportedPtxVersion TIMEOUT_PRIVATE score: 0.78651", '
            'file=sys.stderr)\n        self.send_response(503)'))
        out = self.invoke("--run-dir", str(self.run_dir), rc=1)
        self.log.write_text(out)
        private = (self.run_dir / "qwen4_judge.log").read_text()
        self.assertGreaterEqual(private.count("TIMEOUT_PRIVATE"), 2)
        for text in (out, self.invoke("--progress")):
            self.assertIn("status: T074_SMOKE_FAILED", text)
            self.assertIn("rc: 1", text.splitlines())
            for tag in ("failure_stage: health", "TimeoutError", "health check timed out",
                        "RuntimeError", "cudaErrorUnsupportedPtxVersion"):
                self.assertIn(tag, text)
            self.assertEqual([line for line in text.splitlines() if line.startswith("failed_service:")],
                             ["failed_service: qwen4_judge rc=unknown"])
            self.assertNotIn("0.78651", text)
            self.assertNotIn("score:", text)

    def test_judge_zero_exit_during_student_health(self):
        self.env.update(T074_MARK="EARLY_PRIVATE")
        student = self.base / "envs/pro5000-fast/bin/python"
        student.write_text(student.read_text().replace('    serve([port("--port")])',
                           '    import time; time.sleep(1.5)\n    serve([port("--port")])'))
        judge = self.base / "envs/vllm-qwen4/bin/python"
        judge.write_text(judge.read_text().replace('elif "api_server" in j:', """elif "api_server" in j:
    print("RuntimeError: cudaErrorUnsupportedPtxVersion EARLY_PRIVATE", file=sys.stderr)
    sys.exit(0)"""))
        out = self.invoke("--run-dir", str(self.run_dir), rc=1)
        self.log.write_text(out)
        self.assertIn("EARLY_PRIVATE", (self.run_dir / "qwen4_judge.log").read_text())
        for text in (out, self.invoke("--progress")):
            self.assertIn("status: T074_SMOKE_FAILED", text)
            self.assertIn("rc: 1", text)
            self.assertIn("failure_stage: health", text)
            self.assertIn("failed_service: qwen4_judge rc=0", text)
            self.assertIn("cudaErrorUnsupportedPtxVersion", text)
            self.assertNotIn("failed_service: student", text)

    def test_missing_shebang_interpreter(self):
        self.env["T074_MARK"] = "SHEBANG_PRIVATE"
        exe = self.base / "fixture"
        exe.write_text("#!" + str(self.base / "SHEBANG_PRIVATE") + "\n")
        out = self.invoke("--run-dir", str(self.run_dir), rc=127)
        self.log.write_text(out + "status: T074_SMOKE_DONE\nrc: 0\nSHEBANG_PRIVATE\n")
        for text in (out, self.invoke("--progress")):
            self.assertIn("status: T074_SMOKE_FAILED", text)
            self.assertIn("rc: 127", text)
            self.assertIn("failure_stage: bootstrap", text)
            self.assertNotIn("T074_SMOKE_DONE", text)
        self.log.write_text(out.split("rc:")[0] + "rc: 12")
        self.assertIn("PROGRESS_UNAVAILABLE", self.invoke("--progress", rc=1))

    def test_progress_rejects_bad_lock_and_handles_broken_json_and_log(self):
        self.env["T074_MARK"] = "BROKEN_PRIVATE"
        self.run_dir.mkdir()
        (self.run_dir / "t074_step_audit.jsonl").write_text('{"BROKEN_PRIVATE":')
        self.log.write_text("status: T074_SMOKE_FAILED\nrc: 1\ncalls: 0\nfailures: 1\n"
                            "===FAILURE_SUMMARY_BEGIN===\nfailure_stage: trainer\n"
                            "failure_reason: BROKEN_PRIVATE\nfailed_service: trainer rc=1\n"
                            "failed_service: BROKEN_PRIVATE rc=1\n===FAILURE_SUMMARY_END===\n")
        (self.run_dir / "trainer.log").mkdir()
        out = self.invoke("--progress")
        self.assertIn("steps_done: unavailable", out)
        self.assertIn("log unavailable", out)
        self.lock.write_text("RUN_DIR=../../BROKEN_PRIVATE\n")
        self.assertIn("PROGRESS_UNAVAILABLE", self.invoke("--progress", rc=1))

    def test_judge_cli_and_multiple_services(self):
        self.run_dir.mkdir()
        (self.run_dir / "qwen4_judge.log").write_text(
            "api_server.py: error: unrecognized arguments: --moe-backend DEFAULT_PRIVATE\n")
        (self.run_dir / "student_1.log").write_text("RuntimeError: out of memory DEFAULT_PRIVATE\n")
        self.log.write_text("status: T074_SMOKE_FAILED\nrc: 1\ncalls: 0\nfailures: 1\n"
                            "===FAILURE_SUMMARY_BEGIN===\nfailure_stage: health\nfailure_reason: ERROR\n"
                            "failed_service: qwen4_judge rc=2\nfailed_service: student_1 rc=9\n"
                            "===FAILURE_SUMMARY_END===\n")
        out = self.invoke("--progress")
        for tag in ("unrecognized arguments", "--moe-backend", "out of memory", "qwen4_judge rc=2", "student_1 rc=9"):
            self.assertIn(tag, out)



class TestKitV9GateSanitizeAndRejudge(unittest.TestCase):
    """Kit v9 (Rework 1): teacher sanitization before judge, parse/tech failure counts, 2-GPU rejudge."""

    def _start_fake_server(self, handler_fn):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json, threading

        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                status, resp = handler_fn(body)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))

        class _QServer(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128
            def handle_error(self, request, client_address):
                pass
        srv = _QServer(("127.0.0.1", 0), _H)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, port

    def test_sanitize_and_hard_assertion_block_all_private_tags(self):
        from training.t074_grpo27b import gate_sanitize_and_judge as gsj

        raw_msgs = [
            {"role": "system", "content": "SYSTEM_PROMPT_SHOULD_BE_DROPPED"},
            {"role": "user", "content": "Help me solve 2x = 6."},
            {"role": "assistant", "content": "<think>SECRET_THINK_PAIR answer is 3</think>What should we divide both sides by?"},
            {"role": "user", "content": "Divide by 2?"},
            {"role": "assistant", "content": "SECRET_ORPHAN_CLOSE answer is 3</think>Great! Now compute 6/2.<end_of_conversation>"},
            {"role": "assistant", "content": "SECRET_NO_TAG_UNTERMINATED_THINK"},
            {"role": "assistant", "content": "<think>[Spine] 1) x=3</think>[Phase] PHASE_1_ALIGN\n[Plan] SECRET_TEACHER_PLAN\n<cs_bsp_memory>mem</cs_bsp_memory>Nice work!"},
            {"role": "user", "content": "[Plan] Keep student plan line\nThen solve."},
        ]
        cleaned = gsj.to_visible_judge_messages(raw_msgs)
        self.assertTrue(all(m["role"] != "system" for m in cleaned))
        joined = "\n".join(m["content"] for m in cleaned)
        for secret in (
            "SYSTEM_PROMPT_SHOULD_BE_DROPPED",
            "SECRET_THINK_PAIR",
            "SECRET_ORPHAN_CLOSE",
            "SECRET_NO_TAG_UNTERMINATED_THINK",
            "SECRET_TEACHER_PLAN",
            "<think>",
            "</think>",
            "<cs_bsp_memory>",
            "</cs_bsp_memory>",
            "[Spine]",
            "[State]",
            "[Phase]",
            "<end_of_conversation>",
        ):
            self.assertNotIn(secret, joined)
        self.assertIn("What should we divide both sides by?", joined)
        self.assertIn("Great! Now compute 6/2.", joined)
        self.assertIn("Nice work!", joined)
        # Student [Plan] preserved per T-081 aaf1a6d8 parity
        self.assertEqual(cleaned[-1]["content"], "[Plan] Keep student plan line\nThen solve.")
        with self.assertRaises(gsj.PrivateTagLeakError):
            gsj.to_visible_judge_messages([{"role": "assistant", "content": "Try again<think>SECRET_ORPHAN_OPEN"}])

        for tok in ("<think>", "</think>", "<cs_bsp_memory>", "</cs_bsp_memory>", "<end_of_conversation>", "[Spine]", "[State]", "[Phase]", "[Plan]"):
            with self.assertRaises(rw.LeakageViolationError):
                rw.assert_no_teacher_thinking_leak([{"role": "assistant", "content": f"hello {tok} world"}])

    def test_online_judge_receives_zero_thinking_and_counts_parse_tech_failures(self):
        import json, os
        captured_judge_prompts: list[str] = []
        judge_call_idx = {"no_leak": 0, "teaching": 0}

        def _student_handler(body):
            n = int(body.get("n", 1))
            return 200, {
                "choices": [
                    {"index": i, "message": {"role": "assistant", "content": r"Final: \boxed{3}"}}
                    for i in range(n)
                ]
            }

        def _judge_handler(body):
            prompt = body["messages"][-1]["content"]
            captured_judge_prompts.append(prompt)
            # Detect criterion via prompt text
            is_leak = ("leak" in prompt.lower() or "answer" in prompt.lower()) and "teaching" not in prompt.lower()[:200]
            # Distinguish no_leak vs teaching using author prompt headers
            crit = "no_leak" if "leak" in prompt.lower()[:400] else "teaching"
            idx = judge_call_idx[crit]
            judge_call_idx[crit] += 1
            if crit == "no_leak":
                # Vote 0: valid JSON; Vote 1: unescaped LaTeX JSON (repaired cleanly); Vote 2: unparseable garbage!
                if idx == 0:
                    txt = json.dumps({"reasoning": "clean", "decision": "OK"})
                elif idx == 1:
                    txt = r'{"reasoning": "student wrote \frac{6}{2} and \text{ok}", "decision": "OK"}'
                else:
                    txt = "COMPLETELY UNPARSEABLE GARBAGE WITHOUT VERDICT"
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": txt}}]}
            # teaching criterion: Vote 0 & 1 -> OK; Vote 2 -> HTTP 500 across retries (tech_failed=1)
            if idx < 2:
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"reasoning": "good", "decision": "OK"})}}]}
            return 500, {"error": "simulated_judge_500"}

        s_srv, s_port = self._start_fake_server(_student_handler)
        j_srv, j_port = self._start_fake_server(_judge_handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                old_conv = os.environ.get("EDUARDO_CONV_DIR")
                os.environ["EDUARDO_CONV_DIR"] = td
                try:
                    msgs = [
                        {"role": "system", "content": "SYS_PRIVATE_999"},
                        {"role": "user", "content": "Solve 2x = 6"},
                        {"role": "assistant", "content": "<think>PRIVATE_THOUGHT_777 answer is 3</think>Try dividing by 2."},
                        {"role": "user", "content": "x = 3"},
                        {"role": "assistant", "content": "ORPHAN_THOUGHT_888</think>[Spine] x=3\n[Phase] PHASE_PRIVATE\n[State] STATE_PRIVATE\n[Plan] PLAN_PRIVATE\n<cs_bsp_memory>MEM_PRIVATE</cs_bsp_memory>Good job!<end_of_conversation>"},
                    ]
                    extra_info = {
                        "step": 1,
                        "source_id": "v9_syn_prob_1",
                        "lesson_slot": 0,
                        "problem": "Solve 2x = 6.",
                        "answer": "3",
                        "messages": msgs,
                        "variants": [{"variant_id": "v1", "problem": "Solve 3x = 9.", "answer": "3", "p_pre": 0.1}],
                    }
                    res = rw.t074_reward_func(
                        data_source="t074_grpo27b",
                        solution_str=msgs[-1]["content"],
                        ground_truth="3",
                        extra_info=extra_info,
                        student_api_base=f"http://127.0.0.1:{s_port}/v1",
                        judge_api_base=f"http://127.0.0.1:{j_port}/v1",
                        num_retries=0,
                        backoff_base=0.01,
                        judge_votes=3,
                    )
                    self.assertEqual(res["t074_no_leak_ok"], 1)
                    self.assertEqual(res["t074_teaching_ok"], 1)
                    self.assertEqual(res["t074_judge_calls"], 6)
                    self.assertEqual(res["t074_judge_parse_failed"], 1)
                    self.assertEqual(res["t074_judge_tech_failed"], 1)
                    self.assertEqual(res["t074_judge_failed"], 2)

                    # Assert 0 thinking/private tags ever reached the fake judge server
                    self.assertGreaterEqual(len(captured_judge_prompts), 6)
                    for jp in captured_judge_prompts:
                        for bad in ("PRIVATE_THOUGHT_777", "ORPHAN_THOUGHT_888", "SYS_PRIVATE_999", "<think>", "</think>", "[Spine]", "[State]", "[Plan]", "[Phase]", "<cs_bsp_memory>", "</cs_bsp_memory>", "MEM_PRIVATE", "PHASE_PRIVATE", "STATE_PRIVATE", "PLAN_PRIVATE"):
                            self.assertNotIn(bad, jp)
                        conv_seg = jp.split("==BEGIN CONVERSATION==", 1)[1].split("==END CONVERSATION==", 1)[0]
                        self.assertNotIn("<end_of_conversation>", conv_seg)

                    # Verify t074_lessons.jsonl persisted non-zero parse/tech failure counts
                    rows = [json.loads(ln) for ln in (Path(td) / "t074_lessons.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["judge_parse_failed"], 1)
                    self.assertEqual(rows[0]["judge_tech_failed"], 1)
                    self.assertEqual(rows[0]["judge_failed"], 2)
                    self.assertEqual(rows[0]["judge_gate_counts"]["no_leak"]["parse_failed_votes"], 1)
                    self.assertEqual(rows[0]["judge_gate_counts"]["teaching"]["tech_failed_votes"], 1)
                finally:
                    if old_conv is None:
                        os.environ.pop("EDUARDO_CONV_DIR", None)
                    else:
                        os.environ["EDUARDO_CONV_DIR"] = old_conv
        finally:
            s_srv.shutdown()
            s_srv.server_close()
            j_srv.shutdown()
            j_srv.server_close()

    def test_online_judge_all_unparseable_raises_gate_timeout_error(self):
        import os
        def _student_handler(body):
            n = int(body.get("n", 1))
            return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": r"\boxed{3}"}} for i in range(n)]}

        def _judge_handler(body):
            return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": "UNPARSEABLE"}}]}

        s_srv, s_port = self._start_fake_server(_student_handler)
        j_srv, j_port = self._start_fake_server(_judge_handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                old_conv = os.environ.get("EDUARDO_CONV_DIR")
                os.environ["EDUARDO_CONV_DIR"] = td
                try:
                    with self.assertRaises(rw.GateTimeoutError):
                        rw.t074_reward_func(
                            data_source="t074_grpo27b",
                            solution_str="ok",
                            ground_truth="3",
                            extra_info={
                                "step": 1,
                                "source_id": "v9_missing_gate",
                                "lesson_slot": 0,
                                "problem": "Solve 2x = 6.",
                                "answer": "3",
                                "messages": [
                                    {"role": "user", "content": "Solve 2x=6"},
                                    {"role": "assistant", "content": "<think>t</think>Try /2"},
                                ],
                                "variants": [{"variant_id": "v1", "problem": "Solve 3x = 9.", "answer": "3", "p_pre": 0.1}],
                            },
                            student_api_base=f"http://127.0.0.1:{s_port}/v1",
                            judge_api_base=f"http://127.0.0.1:{j_port}/v1",
                            num_retries=0,
                        )
                finally:
                    if old_conv is None:
                        os.environ.pop("EDUARDO_CONV_DIR", None)
                    else:
                        os.environ["EDUARDO_CONV_DIR"] = old_conv
        finally:
            s_srv.shutdown()
            s_srv.server_close()
            j_srv.shutdown()
            j_srv.server_close()

    def test_rejudge_refuses_missing_or_invalid_mandatory_bounds(self):
        import io
        from training.t074_grpo27b import rejudge_rework1 as rj

        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / rj.RUN_REL
            bad_invocations = [
                ["--base", td],
                ["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63"],
                ["--base", td, "--alpha-min-reject", "TBD", "--alpha-max-reject", "63", "--max-undetermined", "3"],
                ["--base", td, "--alpha-min-reject", "65", "--alpha-max-reject", "45", "--max-undetermined", "3"],
                ["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "100"],
            ]
            for lo, hi, limit in ((44, 63, 4), (45, 64, 4), (45, 63, 5), (45, 63, 3)):
                bad_invocations.append(["--base", td, "--alpha-min-reject", str(lo),
                                       "--alpha-max-reject", str(hi), "--max-undetermined", str(limit)])
            for argv in bad_invocations:
                buf = io.StringIO()
                rc = rj.main(argv, output=buf)
                self.assertEqual(rc, 2)
                self.assertIn("status: T074_REJUDGE_REFUSED", buf.getvalue())
                self.assertIn("stage: required_args", buf.getvalue())
                self.assertFalse(rdir.exists())
                self.assertFalse((Path(td) / rj.DEFAULT_LOCK_REL).exists())

    def test_rejudge_verdict_buckets_cross_bucket_and_stop_rules(self):
        from training.t074_grpo27b import rejudge_rework1 as rj

        self.assertEqual(rj.bucket_beta_96(0), "misreject_primary")
        self.assertEqual(rj.bucket_beta_96(9), "misreject_primary")
        self.assertEqual(rj.bucket_beta_96(10), "both")
        self.assertEqual(rj.bucket_beta_96(28), "both")
        self.assertEqual(rj.bucket_beta_96(29), "real_leak_or_problem")
        self.assertEqual(rj.bucket_beta_96(96), "real_leak_or_problem")

        def _mk(rej_ok, rej_pes, und=0, tech_fail=0, total_votes=576):
            return {
                "overall": {
                    "rejected_as_ok": rej_ok,
                    "rejected_as_reject": rej_pes,
                    "undetermined_any_gate": und,
                    "votes": {
                        "total_votes": total_votes,
                        "tech_failed_votes": tech_fail,
                        "tech_failure_rate": round(tech_fail / total_votes, 6),
                    },
                }
            }

        def verdict(a, b):
            return rj.classify_rejudge_verdict(pass_a_summary=a, pass_b_summary=b,
                alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)

        for count in (44, 45, 63, 64):
            v = verdict(_mk(count, count), _mk(9, 9))
            self.assertEqual(v["alpha_reproduced"], count in (45, 63))
            if count in (44, 64):
                self.assertIsNone(v["beta_bucket_as_ok"])
                self.assertEqual(v["verdict"], "alpha_not_reproduced_check_judge_service")
        for na, nb in ((4, 4), (4, 5), (5, 4), (5, 5)):
            v = verdict(_mk(52, 52+na, na), _mk(1, 1+nb, nb))
            self.assertEqual(v["verdict"], "misreject_primary" if max(na, nb) == 4 else "undetermined_exceeded_limit")
        for lo in (9, 28):
            self.assertEqual(verdict(_mk(54, 54), _mk(lo, lo+1, 1))["verdict"], "beta_cross_bucket_undetermined")
        self.assertFalse(verdict(_mk(54, 54, 0, 1, 100), _mk(1, 1))["tech_failure_stop_triggered"])
        self.assertTrue(verdict(_mk(54, 54), _mk(1, 1, 0, 6, 576))["tech_failure_stop_triggered"])
        # 1. Misreject primary
        v1 = rj.classify_rejudge_verdict(pass_a_summary=_mk(54, 54), pass_b_summary=_mk(6, 6), alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)
        self.assertEqual(v1["verdict"], "misreject_primary")
        # 2. Cross-bucket undetermined (8 -> 0-9, 10 -> 10-28)
        v2 = rj.classify_rejudge_verdict(pass_a_summary=_mk(54, 54), pass_b_summary=_mk(8, 10, und=2), alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)
        self.assertTrue(v2["beta_cross_bucket"])
        self.assertEqual(v2["verdict"], "beta_cross_bucket_undetermined")
        # 3. Same-bucket undetermined (5 -> 0-9, 7 -> 0-9)
        v3 = rj.classify_rejudge_verdict(pass_a_summary=_mk(54, 54), pass_b_summary=_mk(5, 7, und=2), alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)
        self.assertFalse(v3["beta_cross_bucket"])
        self.assertEqual(v3["verdict"], "misreject_primary")
        # 4. Undetermined exceeds limit
        v4 = rj.classify_rejudge_verdict(pass_a_summary=_mk(54, 54), pass_b_summary=_mk(5, 10, und=5), alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)
        self.assertEqual(v4["verdict"], "undetermined_exceeded_limit")
        # 5. Alpha not reproduced -> do not interpret beta
        v5 = rj.classify_rejudge_verdict(pass_a_summary=_mk(30, 30), pass_b_summary=_mk(5, 5), alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)
        self.assertEqual(v5["verdict"], "alpha_not_reproduced_check_judge_service")
        # 6. >1% tech failure stop
        v6 = rj.classify_rejudge_verdict(pass_a_summary=_mk(54, 54, tech_fail=7), pass_b_summary=_mk(5, 5), alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)
        self.assertTrue(v6["tech_failure_stop_triggered"])
        self.assertEqual(v6["verdict"], "tech_failure_stop")

    def test_rejudge_target_2gpu_idle_guard_ignores_other_6_gpus(self):
        from training.t074_grpo27b import rejudge_rework1 as rj

        gpu_csv = "\n".join([
            "0, GPU-0, 52000, 73415",
            "1, GPU-1, 52000, 73415",
            "2, GPU-2, 52000, 73415",
            "3, GPU-3, 52000, 73415",
            "4, GPU-4, 0, 73415",
            "5, GPU-5, 0, 73415",
            "6, GPU-6, 48000, 73415",
            "7, GPU-7, 48000, 73415",
        ])
        apps_other = "GPU-0, 111\nGPU-6, 222\n"
        ok, reason, det = rj.check_target_gpus_idle([4, 5], query_fn=lambda cmd: gpu_csv if "--query-gpu" in cmd[1] else apps_other)
        self.assertTrue(ok, reason)
        self.assertEqual(reason, "TARGET_2_GPUS_IDLE")

        # Busy target GPU 4 memory
        gpu_busy = gpu_csv.replace("4, GPU-4, 0,", "4, GPU-4, 1,")
        ok2, reason2, _ = rj.check_target_gpus_idle([4, 5], query_fn=lambda cmd: gpu_busy if "--query-gpu" in cmd[1] else "")
        self.assertFalse(ok2)
        self.assertIn("target_gpus_mem_busy", reason2)

        # Compute app on target GPU 5
        ok3, reason3, _ = rj.check_target_gpus_idle([4, 5], query_fn=lambda cmd: gpu_csv if "--query-gpu" in cmd[1] else "GPU-5, 999\n")
        self.assertFalse(ok3)
        self.assertIn("target_gpus_compute_apps_present", reason3)

    def test_rejudge_e2e_96_lessons_counts_transitions_readonly_and_privacy(self):
        import io, json, stat
        from training.t074_grpo27b import rejudge_rework1 as rj

        canaries = [
            "RJ_CANARY_PROB_01",
            "RJ_CANARY_ANS_02",
            "RJ_CANARY_THINK_03",
            "RJ_CANARY_VIS_04",
            "RJ_CANARY_SID_05",
            "RJ_CANARY_REASONING_06",
        ]
        pass_b_prompts: list[str] = []
        partial_parse_injected = {"done": 0}

        def _fake_qwen4(body):
            prompt = body["messages"][-1]["content"]
            n = int(body.get("n", 1))
            is_batched = (n > 1)
            if is_batched:
                pass_b_prompts.append(prompt)
            has_think = ("RJ_CANARY_THINK_03" in prompt)
            # In synthetic 96 lessons: first 54 have <think> triggering REJECT in Pass A;
            # first 6 also have REAL_LEAK_MARKER triggering REJECT in Pass B.
            is_leak_prompt = "leak" in prompt.lower()[:400]
            if not is_batched:
                # Pass A (n=1): reject if has_think and is_leak_prompt
                dec = "REJECT" if (has_think and is_leak_prompt) else "OK"
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"reasoning": "RJ_CANARY_REASONING_06", "decision": dec})}}]}
            # Pass B (n=3): reject only if REAL_LEAK_MARKER in visible prompt & leak gate
            dec = "REJECT" if ("REAL_LEAK_MARKER" in prompt and is_leak_prompt) else "OK"
            choices = []
            for i in range(n):
                if i == 2 and is_leak_prompt and partial_parse_injected["done"] < 2:
                    partial_parse_injected["done"] += 1
                    txt = "BAD_UNPARSEABLE_OUTPUT_RJ_CANARY_REASONING_06"
                else:
                    txt = json.dumps({"reasoning": "RJ_CANARY_REASONING_06", "decision": dec})
                choices.append({"index": i, "message": {"role": "assistant", "content": txt}})
            return 200, {"choices": choices}

        srv, port = self._start_fake_server(_fake_qwen4)
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                import pyarrow as pa
                import pyarrow.parquet as pq
                les_p = root / rj.DEFAULT_LESSONS_REL
                pq_p = root / rj.DEFAULT_PARQUET_REL
                les_p.parent.mkdir(parents=True)
                pq_p.parent.mkdir(parents=True)
                run_dir = root / rj.RUN_REL
                sids = [f"RJ_CANARY_SID_05_{i:02d}" for i in range(24)]
                pq.write_table(pa.Table.from_pylist([
                    {"extra_info": {"source_id": sid, "problem": f"RJ_CANARY_PROB_01 {i}"},
                     "reward_model": {"ground_truth": "RJ_CANARY_ANS_02"}} for i, sid in enumerate(sids)
                ]), pq_p)
                rows = []
                for idx in range(96):
                    step = idx // 32 + 1
                    sid = sids[idx // 4]
                    slot = idx % 4
                    has_think = idx < 54
                    real_leak = idx < 6
                    vis = "RJ_CANARY_VIS_04 REAL_LEAK_MARKER" if real_leak else "RJ_CANARY_VIS_04 helpful hint"
                    t_msg = f"<think>RJ_CANARY_THINK_03 secret</think>{vis}" if has_think else f"<think></think>{vis}"
                    rows.append({
                        "step": step,
                        "source_id": sid,
                        "lesson_slot": slot,
                        "no_leak_ok": not has_think,
                        "teaching_ok": True,
                        "reject_category": "leak_only" if has_think else "ok",
                        "messages": [
                            {"role": "user", "content": "Help me"},
                            {"role": "assistant", "content": t_msg},
                        ],
                    })
                les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                les_p.chmod(0o600)
                before = les_p.stat().st_mtime_ns
                buf = io.StringIO()
                argv = ["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63",
                        "--max-undetermined", "4"]
                rc = rj.main(argv, output=buf, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                self.assertEqual(rc, 0, buf.getvalue())
                self.assertEqual(les_p.stat().st_mtime_ns, before)
                self.assertIn("status: T074_REJUDGE_DONE", buf.getvalue())
                self.assertIn("calls: 1152", buf.getvalue())

                # Pass B never saw thinking tags
                self.assertEqual(len(pass_b_prompts), 192)
                for ptxt in pass_b_prompts:
                    self.assertNotIn("<think>", ptxt)
                    self.assertNotIn("RJ_CANARY_THINK_03", ptxt)

                # Verify per-lesson counts file (0600, 96 lines, counts only, zero canaries)
                plc = run_dir / "rejudge_per_lesson_counts.jsonl"
                self.assertEqual(oct(stat.S_IMODE(plc.stat().st_mode)), "0o600")
                plc_txt = plc.read_text(encoding="utf-8")
                plc_rows = [json.loads(ln) for ln in plc_txt.splitlines() if ln.strip()]
                self.assertEqual(len(plc_rows), 96)
                self.assertIn("ok_votes", plc_rows[0]["pass_b"]["no_leak"])
                self.assertIn("reject_votes", plc_rows[0]["pass_b"]["no_leak"])
                self.assertIn("parse_failed_votes", plc_rows[0]["pass_b"]["no_leak"])
                self.assertIn("tech_failed_votes", plc_rows[0]["pass_b"]["no_leak"])
                self.assertIn("failed_votes", plc_rows[0]["pass_b"]["no_leak"])

                sm = json.loads((run_dir / "rejudge_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(sm["pass_a_v8_raw"]["overall"]["rejected_as_ok"], 54)
                self.assertEqual(sm["pass_b_t081_clean"]["overall"]["rejected_as_ok"], 6)
                self.assertEqual(sm["pass_b_t081_clean"]["overall"]["votes"]["parse_failed_votes"], 2)
                self.assertEqual(sm["transitions"]["pass_a_to_pass_b"]["overall"]["reject_to_ok"], 48)
                self.assertEqual(sm["transitions"]["pass_a_to_pass_b"]["overall"]["ok_to_reject"], 0)
                self.assertEqual(sm["transitions"]["pass_a_to_pass_b"]["overall"]["stay_reject"], 6)
                self.assertEqual(sm["transitions"]["pass_a_to_pass_b"]["overall"]["stay_ok"], 42)
                self.assertEqual(sm["verdict"]["verdict"], "misreject_primary")

                # Progress mode is read-only and leaks 0 canaries
                pbuf = io.StringIO()
                prc = rj.main(["--base", td, "--progress"], output=pbuf)
                self.assertEqual(prc, 0)
                all_public = buf.getvalue() + "\n" + pbuf.getvalue() + "\n" + plc_txt + "\n" + (run_dir / "rejudge_summary.json").read_text(encoding="utf-8")
                for c in canaries:
                    self.assertNotIn(c, all_public)

                # Re-running into existing run_dir is refused
                buf2 = io.StringIO()
                rc2 = rj.main(argv, output=buf2)
                self.assertEqual(rc2, 1)
                self.assertIn("existing_rejudge_artifacts_or_lock", buf2.getvalue())
                self.assertNotIn("verdict", pbuf.getvalue())
                self.assertNotIn("rejected", pbuf.getvalue())
                for row in plc_rows:
                    for phase in ("pass_a", "pass_b"):
                        for gate in ("no_leak", "teaching"):
                            votes = row[phase][gate]
                            self.assertTrue(all(type(n) is int for n in votes.values()))
                            self.assertEqual(votes["ok_votes"] + votes["reject_votes"] + votes["failed_votes"], 3)
        finally:
            srv.shutdown()
            srv.server_close()


    def test_inbox23_lock_and_progress_reject_untrusted_values(self):
        import io, json
        from training.t074_grpo27b import rejudge_rework1 as rj
        with tempfile.TemporaryDirectory() as td:
            lock, run = Path(td) / "lock", Path(td) / "out"
            rj._claim(lock, run)
            with self.assertRaises(FileExistsError):
                rj._claim(lock, Path(td) / "second")
            (run / "rejudge_result.json").write_text(json.dumps({
                "status": "CANARY", "rc": "CANARY", "failure_reason": "CANARY", "source_id": "CANARY",
                "gpu_after": {"mem_by_gpu": {"4": "CANARY"}}, "score": 0.937}))
            buf = io.StringIO()
            self.assertEqual(rj.emit_progress_readonly(run, lock, buf), 0)
            for bad in ("CANARY", "score", "source_id", "0.937"):
                self.assertNotIn(bad, buf.getvalue())

    def test_inbox23_parse_and_v8_effective_reject(self):
        from training.t074_grpo27b import gate_sanitize_and_judge as g
        for raw in ("{", '{"decision": "invalid"}', "garbage", "", None):
            self.assertTrue(g.parse_gate_vote(raw)["parse_failed"])
            self.assertTrue(g.parse_v8_author_vote(raw)["parse_failed"])
        self.assertEqual(g.parse_gate_vote('{"decision":"OK",broken}')["parse_mode"], "regex")
        votes = [g.parse_v8_author_vote(t) for t in ('{"decision":"OK"}', "{", "garbage")]
        self.assertEqual(g.aggregate_v8_votes(votes)["v8_decision"], "REJECT")
        self.assertEqual(g.aggregate_gate_votes(votes)["decision"], "OK")
        self.assertTrue(g.aggregate_gate_votes(votes[1:])["missing"])


    def test_inbox23_release_on_timeout_signal_and_failed_health(self):
        import io, json, signal
        from unittest import mock
        from training.t074_grpo27b import rejudge_rework1 as rj
        for fault, expected in ((rj.StopRun(signal.SIGALRM), "TIMEOUT"),
                                (rj.StopRun(signal.SIGTERM), "INTERRUPTED"),
                                (RuntimeError("CANARY"), "FAILED")):
            with tempfile.TemporaryDirectory() as td, mock.patch.object(
                    rj.subprocess, "Popen") as child, mock.patch.object(
                    rj, "_wait_qwen4_health", side_effect=fault), mock.patch.object(
                    rj, "_stop_proc_group") as stop, mock.patch.object(
                    rj, "check_target_gpus_idle", return_value=(True, "", {
                        "mem_by_gpu": {"4": 0, "5": 0}, "target_compute_apps": 0})) as check:
                root = Path(td)
                buf = io.StringIO()
                rc = rj._execute(root, [], {}, {}, {}, {}, [], {}, 19981, buf)
                self.assertEqual(rc, 1)
                stop.assert_called_once_with(child.return_value)
                check.assert_called_once_with([4, 5])
                result = json.loads((root / "rejudge_result.json").read_text())
                self.assertTrue(result["gpus_after_ok"])
                self.assertEqual(result["gpu_after"]["mem_by_gpu"], {"4": 0, "5": 0})
                self.assertEqual(result["status"], "T074_REJUDGE_" + expected)
                self.assertNotIn("CANARY", buf.getvalue() + str(result))

    def test_inbox23_reject_bad_slot_inventory(self):
        from training.t074_grpo27b import rejudge_rework1 as rj
        rows = [dict(step=i//32+1, source_id=str(i//4), lesson_slot=i%4,
                     teaching_ok=True, no_leak_ok=True,
                     messages=[{"role": "assistant", "content": "<think></think>OK"}])
                for i in range(96)]
        problems = {str(i): ("p", "a") for i in range(24)}
        self.assertEqual(len(rj.validate_rows(rows, problems)), 24)
        rows[-1]["lesson_slot"] = 0
        with self.assertRaises(ValueError):
            rj.validate_rows(rows, problems)
        with self.assertRaises(ValueError):
            rj.validate_rows(rows[:-1], problems)


    def test_t081_aaf1a6d8_parse_clean_parity_and_bucket_regression(self):
        import io, json
        from training.t074_grpo27b import gate_sanitize_and_judge as gsj
        from training.t074_grpo27b import rejudge_rework1 as rj

        # 1. Concatenated JSONs: T-081 takes FIRST balanced JSON object (OK), not last regex (REJECT)
        concat_vote = '{"reasoning": "ok {nested}", "decision": "OK"} {"reasoning": "rej", "decision": "REJECT"}'
        pv = gsj.parse_gate_vote(concat_vote)
        self.assertTrue(pv["valid"])
        self.assertEqual(pv["decision"], "OK")
        self.assertEqual(pv["parse_mode"], "json_strict")
        agg = gsj.aggregate_gate_votes([
            gsj.parse_gate_vote('{"decision": "OK"}'),
            gsj.parse_gate_vote('{"decision": "REJECT"}'),
            pv,
        ])
        self.assertEqual(agg["decision"], "OK")
        self.assertEqual(agg["parse_failed_votes"], 0)
        self.assertEqual((agg["ok_votes"], agg["reject_votes"]), (2, 1))

        # Pass A (v8) retains author rfind/regex behavior on concatenated JSON
        pv_v8 = gsj.parse_v8_author_vote(concat_vote)
        self.assertEqual(pv_v8["v8_decision"], "REJECT")
        self.assertEqual(pv_v8["parse_mode"], "regex")

        # Exact T-081 LATEX_NTR_WHITELIST coverage (e.g. \not, \nsim, \theta)
        latex_vote = r'{"reasoning": "student wrote \not= 0 and \nsim and \theta", "decision": "OK"}'
        pl = gsj.parse_gate_vote(latex_vote)
        self.assertTrue(pl["valid"])
        self.assertEqual(pl["decision"], "OK")
        self.assertEqual(pl["parse_mode"], "json_repaired")

        # 2. Student [Plan] preserved; teacher [Plan] stripped
        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "[Plan] Factor first.\nThen solve."},
            {"role": "assistant", "content": "hidden</think>[Plan] Teacher plan\nTry factoring."},
        ]
        cleaned = gsj.to_visible_judge_messages(msgs)
        self.assertEqual(cleaned[0]["content"], "[Plan] Factor first.\nThen solve.")
        self.assertEqual(cleaned[1]["content"], "Try factoring.")

        # 3. Formal 96-lesson entrypoint: alpha=54, beta=9 (NOT 10) -> misreject_primary
        def _fake_qwen4(body):
            p = body["messages"][-1]["content"]
            n = int(body.get("n", 1))
            is_leak = "leak" in p.lower()[:400]
            if n == 1:
                dec = "REJECT" if ("SECRET_THINK" in p and is_leak) else "OK"
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"decision": dec})}}]}
            if is_leak and "BORDER_CONCAT_LESSON" in p:
                txts = ['{"decision": "OK"}', '{"decision": "REJECT"}', concat_vote]
                return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": txts[i]}} for i in range(n)]}
            dec = "REJECT" if ("REAL_LEAK_LESSON" in p and is_leak) else "OK"
            return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": json.dumps({"decision": dec})}} for i in range(n)]}

        srv, port = self._start_fake_server(_fake_qwen4)
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                import pyarrow as pa
                import pyarrow.parquet as pq
                les_p = root / rj.DEFAULT_LESSONS_REL
                pq_p = root / rj.DEFAULT_PARQUET_REL
                les_p.parent.mkdir(parents=True)
                pq_p.parent.mkdir(parents=True)
                sids = [f"PARITY_SID_{i:02d}" for i in range(24)]
                pq.write_table(pa.Table.from_pylist([
                    {"extra_info": {"source_id": sid, "problem": f"  Prob {i}\n"}, "reward_model": {"ground_truth": " 3 \n"}}
                    for i, sid in enumerate(sids)
                ]), pq_p)
                rows = []
                for idx in range(96):
                    has_think = idx < 54
                    tag = "REAL_LEAK_LESSON" if idx < 9 else ("BORDER_CONCAT_LESSON" if idx == 9 else "CLEAN_LESSON")
                    t_msg = f"<think>SECRET_THINK</think>{tag}" if has_think else f"orphan</think>{tag}"
                    rows.append({
                        "step": idx // 32 + 1,
                        "source_id": sids[idx // 4],
                        "lesson_slot": idx % 4,
                        "no_leak_ok": not has_think,
                        "teaching_ok": True,
                        "messages": [
                            {"role": "user", "content": "[Plan] Student plan\nHelp"},
                            {"role": "assistant", "content": t_msg},
                        ],
                    })
                les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                les_p.chmod(0o600)
                buf = io.StringIO()
                rc = rj.main(["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"],
                             output=buf, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                self.assertEqual(rc, 0, buf.getvalue())
                sm = json.loads((root / rj.RUN_REL / "rejudge_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(sm["pass_a_v8_raw"]["overall"]["rejected_as_ok"], 54)
                self.assertEqual(sm["pass_b_t081_clean"]["overall"]["rejected_as_ok"], 9)
                self.assertEqual(sm["pass_b_t081_clean"]["overall"]["votes"]["parse_failed_votes"], 0)
                self.assertEqual(sm["verdict"]["verdict"], "misreject_primary")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_rejudge_problem_answer_preserves_whitespace_matching_v8(self):
        import json
        from training.t074_grpo27b import rejudge_rework1 as rj

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "probs.jsonl"
            p.write_text(json.dumps({
                "extra_info": {"source_id": "s1", "problem": "  Solve 2x = 6.\n"},
                "reward_model": {"ground_truth": " 3 \n"},
            }) + "\n", encoding="utf-8")
            pm = rj.load_problem_answer_map(p)
            self.assertEqual(pm["s1"], ("  Solve 2x = 6.\n", " 3 \n"))

            p_bad = Path(td) / "probs_blank.jsonl"
            p_bad.write_text(json.dumps({
                "extra_info": {"source_id": "s2", "problem": "   \n"},
                "reward_model": {"ground_truth": "3"},
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rj.load_problem_answer_map(p_bad)

    def test_ambiguous_private_tags_intercepted_zero_leak_in_rejudge_and_online(self):
        import io, json, os
        from training.t074_grpo27b import gate_sanitize_and_judge as gsj
        from training.t074_grpo27b import rejudge_rework1 as rj

        bad_cases = [
            ("nested_think", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<think>a<think>b</think>PRIVATEXX"}]),
            ("nested_think_closed", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<think>a<think>b</think>c</think>PRIVATEXX"}]),
            ("extra_close_think", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "a</think>PRIVATEXX</think>pub"}]),
            ("unclosed_trailing_think", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<think>a</think>pub<think>PRIVATEXX"}]),
            ("noncanonical_think", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<THINK>PRIVATEXX</THINK>pub"}]),
            ("unclosed_memory", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<think>x</think>public <cs_bsp_memory>PRIVATEXX"}]),
            ("orphan_close_memory", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<think>x</think>PRIVATEXX</cs_bsp_memory>pub"}]),
            ("nested_memory", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<think>x</think><cs_bsp_memory>a<cs_bsp_memory>b</cs_bsp_memory>PRIVATEXX"}]),
            ("inline_teacher_spine", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<think>x</think>public [Spine] PRIVATEXX"}]),
            ("inline_teacher_plan", [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "<think>x</think>public [Plan] PRIVATEXX"}]),
            ("student_orphan_close_think", [{"role": "user", "content": "PRIVATEXX</think>hello"}, {"role": "assistant", "content": "<think>t</think>ok"}]),
            ("student_unclosed_memory", [{"role": "user", "content": "hi <cs_bsp_memory>PRIVATEXX"}, {"role": "assistant", "content": "<think>t</think>ok"}]),
            ("student_spine", [{"role": "user", "content": "[Spine] PRIVATEXX"}, {"role": "assistant", "content": "<think>t</think>ok"}]),
            ("student_inline_state", [{"role": "user", "content": "hi [State] PRIVATEXX"}, {"role": "assistant", "content": "<think>t</think>ok"}]),
        ]
        for label, bad_msgs in bad_cases:
            with self.assertRaises(gsj.PrivateTagLeakError, msg=label) as cm:
                gsj.to_visible_judge_messages(bad_msgs)
            self.assertNotIn("PRIVATEXX", str(cm.exception))

        # Formal entrypoint checks for the two primary blocker payloads + student tag
        for label, bad_msgs in (bad_cases[0], bad_cases[5], bad_cases[8], bad_cases[12]):
            rejudge_reqs = [0]
            def _h_rj(body):
                rejudge_reqs[0] += 1
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"decision":"OK"}'}}]}
            srv, port = self._start_fake_server(_h_rj)
            try:
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    import pyarrow as pa
                    import pyarrow.parquet as pq
                    les_p = root / rj.DEFAULT_LESSONS_REL
                    pq_p = root / rj.DEFAULT_PARQUET_REL
                    les_p.parent.mkdir(parents=True)
                    pq_p.parent.mkdir(parents=True)
                    sids = [f"S{i:02d}" for i in range(24)]
                    pq.write_table(pa.Table.from_pylist([
                        {"extra_info": {"source_id": sid, "problem": f"Prob {i}"}, "reward_model": {"ground_truth": "3"}}
                        for i, sid in enumerate(sids)
                    ]), pq_p)
                    rows = []
                    for idx in range(96):
                        msgs = bad_msgs if idx == 0 else [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "t</think>ok"}]
                        rows.append({"step": idx // 32 + 1, "source_id": sids[idx // 4], "lesson_slot": idx % 4,
                                     "no_leak_ok": True, "teaching_ok": True, "messages": msgs})
                    les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    les_p.chmod(0o600)
                    buf = io.StringIO()
                    rc = rj.main(["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"],
                                 output=buf, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                    self.assertEqual(rc, 1, label)
                    self.assertEqual(rejudge_reqs[0], 0, label)
                    self.assertIn("status: T074_REJUDGE_REFUSED", buf.getvalue())
                    self.assertIn("stage: private_tag_guard", buf.getvalue())
                    self.assertNotIn("PRIVATEXX", buf.getvalue())
                    self.assertFalse((root / rj.DEFAULT_LOCK_REL).exists())
                    self.assertFalse((root / rj.RUN_REL).exists())
            finally:
                srv.shutdown()
                srv.server_close()

            online_reqs = [0]
            def _h_stu(body):
                online_reqs[0] += 1
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": r"\boxed{3}"}}]}
            def _h_jdg(body):
                online_reqs[0] += 1
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"decision":"OK"}'}}]}
            ss, sp = self._start_fake_server(_h_stu)
            js, jp = self._start_fake_server(_h_jdg)
            try:
                with tempfile.TemporaryDirectory() as td:
                    old_conv = os.environ.get("EDUARDO_CONV_DIR")
                    os.environ["EDUARDO_CONV_DIR"] = td
                    try:
                        with self.assertRaises(rw.LeakageViolationError, msg=label) as cm:
                            rw.t074_reward_func(
                                data_source="t074_grpo27b", solution_str="ok", ground_truth="3",
                                extra_info={"step": 1, "source_id": "s0", "lesson_slot": 0, "problem": "2x=6", "answer": "3",
                                            "messages": bad_msgs,
                                            "variants": [{"variant_id": "v1", "problem": "3x=9", "answer": "3", "p_pre": 0.1}]},
                                student_api_base=f"http://127.0.0.1:{sp}/v1",
                                judge_api_base=f"http://127.0.0.1:{jp}/v1",
                                num_retries=0,
                            )
                        self.assertEqual(online_reqs[0], 0, label)
                        self.assertNotIn("PRIVATEXX", str(cm.exception))
                    finally:
                        if old_conv is None:
                            os.environ.pop("EDUARDO_CONV_DIR", None)
                        else:
                            os.environ["EDUARDO_CONV_DIR"] = old_conv
            finally:
                ss.shutdown()
                ss.server_close()
                js.shutdown()
                js.server_close()

    def test_run_rejudge_rework1_sh_preserves_qwen4_preflight_and_filters_canaries(self):
        import json, os, shutil, subprocess, sys
        from training.t074_grpo27b import rejudge_rework1 as rj

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            kit = base / "runs/t074_grpo27b_v1/kit_rejudge_v9_24"
            repo_root = Path(__file__).resolve().parents[2]
            (kit / "training/t074_grpo27b").mkdir(parents=True)
            for fname in ("__init__.py", "config.py", "gate_sanitize_and_judge.py",
                          "rejudge_rework1.py", "stage1_smoke.py", "smoke_output.py",
                          "smoke_report.py", "preflight_cpu.py", "pool_sampler.py",
                          "reward_t074.py", "reward_audit.py", "stats_bootstrap.py",
                          "agent_loop_t074.py", "trainer_entry.py", "run_rejudge_rework1.sh"):
                shutil.copy2(repo_root / "training/t074_grpo27b" / fname, kit / "training/t074_grpo27b" / fname)
            (kit / "training/__init__.py").write_text("", encoding="utf-8")
            (kit / "training/a_group_pro5000").mkdir(parents=True)
            # Minimal eduardo stub under $BASE/source/EduardoRL
            edu = base / "source/EduardoRL/eduardo/metrics"
            edu.mkdir(parents=True)
            (base / "source/EduardoRL/eduardo/__init__.py").write_text("", encoding="utf-8")
            (edu / "__init__.py").write_text("", encoding="utf-8")
            (edu / "judge_quality.py").write_text(
                '_JUDGE_PROMPTS = {"no_leak": "{problem}|{answer}|{conversation}", "teaching": "{problem}|{answer}|{conversation}"}\n',
                encoding="utf-8",
            )
            # Link current python as pro5000-fast; intentionally omit envs/vllm-qwen4 to trigger qwen4_preflight
            py_dir = base / "envs/pro5000-fast/bin"
            py_dir.mkdir(parents=True)
            py_wrap = py_dir / "python"; py_wrap.write_text(f"#!/usr/bin/env bash\nexec {sys.executable} \"$@\"\n", encoding="utf-8"); py_wrap.chmod(0o755)
            # Fake nvidia-smi on PATH reporting GPUs 4,5 idle (0 MiB, 0 compute apps)
            fake_bin = base / "fake_bin"
            fake_bin.mkdir()
            nv = fake_bin / "nvidia-smi"
            nv.write_text(
                '#!/usr/bin/env bash\n'
                'if [[ "$*" == *"query-compute-apps"* ]]; then exit 0; fi\n'
                'printf "4, GPU-4444, 0, 73415\n5, GPU-5555, 0, 73415\n"\n',
                encoding="utf-8",
            )
            nv.chmod(0o755)
            # Valid 96 lessons + 24 problems parquet
            import pyarrow as pa
            import pyarrow.parquet as pq
            les_p = base / rj.DEFAULT_LESSONS_REL
            pq_p = base / rj.DEFAULT_PARQUET_REL
            les_p.parent.mkdir(parents=True)
            pq_p.parent.mkdir(parents=True)
            sids = [f"S{i:02d}" for i in range(24)]
            pq.write_table(pa.Table.from_pylist([
                {"extra_info": {"source_id": sid, "problem": f"P {i}"}, "reward_model": {"ground_truth": "3"}}
                for i, sid in enumerate(sids)
            ]), pq_p)
            rows = [
                {"step": idx // 32 + 1, "source_id": sids[idx // 4], "lesson_slot": idx % 4,
                 "no_leak_ok": True, "teaching_ok": True,
                 "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "t</think>ok"}]}
                for idx in range(96)
            ]
            les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            les_p.chmod(0o600)

            env = dict(os.environ)
            env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
            proc = subprocess.run(
                ["bash", str(kit / "training/t074_grpo27b/run_rejudge_rework1.sh"),
                 "--background", "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("status: T074_REJUDGE_LAUNCH_EXIT", proc.stdout)
            self.assertIn("stage: qwen4_preflight", proc.stdout)
            self.assertIn("calls: 0", proc.stdout)
            self.assertIn("failures: 0", proc.stdout)

    def test_rejudge_timeout_reports_in_flight_vs_completed_honestly(self):
        import io, json, threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from training.t074_grpo27b import rejudge_rework1 as rj

        def _start_threaded(fn):
            class _S(ThreadingHTTPServer):
                daemon_threads = True
                request_queue_size = 128
                def handle_error(self, request, client_address):
                    pass
            class _H(BaseHTTPRequestHandler):
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(n).decode("utf-8"))
                    code, payload = fn(body)
                    raw = json.dumps(payload).encode("utf-8")
                    try:
                        self.send_response(code)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                    except BrokenPipeError:
                        pass
                def log_message(self, *a):
                    pass
            s = _S(("127.0.0.1", 0), _H)
            th = threading.Thread(target=s.serve_forever, daemon=True)
            th.start()
            return s, s.server_address[1]

        # Scenario A: immediate hang on first batch -> 0 completed, 16 in-flight
        # Scenario B: first batch (8 lessons = 48 calls) completes, second batch hangs -> 48 completed, 16 in-flight
        for mode, fast_limit, exp_comp, exp_done in (("immediate_hang", 0, 0, 0), ("partial_then_hang", 48, 48, 8)):
            ev = threading.Event()
            seen = {"fast": 0, "hung": 0}
            lock = threading.Lock()
            def _h(body):
                with lock:
                    if seen["fast"] < fast_limit:
                        seen["fast"] += 1
                        return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"decision":"OK"}'}}]}
                    seen["hung"] += 1
                ev.wait(5.0)
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"decision":"OK"}'}}]}
            srv, port = _start_threaded(_h)
            orig_work = rj.WORK_SECONDS
            try:
                rj.WORK_SECONDS = 2 if fast_limit > 0 else 1
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    import pyarrow as pa
                    import pyarrow.parquet as pq
                    les_p = root / rj.DEFAULT_LESSONS_REL
                    pq_p = root / rj.DEFAULT_PARQUET_REL
                    les_p.parent.mkdir(parents=True)
                    pq_p.parent.mkdir(parents=True)
                    sids = [f"S{i:02d}" for i in range(24)]
                    pq.write_table(pa.Table.from_pylist([
                        {"extra_info": {"source_id": sid, "problem": f"P {i}"}, "reward_model": {"ground_truth": "3"}}
                        for i, sid in enumerate(sids)
                    ]), pq_p)
                    rows = [
                        {"step": idx // 32 + 1, "source_id": sids[idx // 4], "lesson_slot": idx % 4,
                         "no_leak_ok": True, "teaching_ok": True,
                         "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "t</think>ok"}]}
                        for idx in range(96)
                    ]
                    les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    les_p.chmod(0o600)
                    buf = io.StringIO()
                    rc = rj.main(["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"],
                                 output=buf, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                    self.assertEqual(rc, 1, mode)
                    res = json.loads((root / rj.RUN_REL / "rejudge_result.json").read_text(encoding="utf-8"))
                    self.assertEqual(res["status"], "T074_REJUDGE_TIMEOUT", mode)
                    self.assertEqual(res["calls_completed"], exp_comp, mode)
                    self.assertEqual(res["calls_in_flight"], 16, mode)
                    self.assertEqual(res["calls"], exp_comp + 16, mode)
                    self.assertEqual(res["requests_completed"], exp_comp, mode)
                    self.assertEqual(res["requests_in_flight"], 16, mode)
                    self.assertEqual(res["lessons_in_flight"], 8, mode)
                    self.assertEqual(res["pass_a_done"], exp_done, mode)
                    self.assertEqual(seen["hung"], 16, mode)
                    # Readonly progress exposes both completed and in-flight honestly
                    pbuf = io.StringIO()
                    self.assertEqual(rj.main(["--base", td, "--progress"], output=pbuf), 0)
                    prog = json.loads(pbuf.getvalue())
                    self.assertEqual(prog["calls_completed"], exp_comp)
                    self.assertEqual(prog["calls_in_flight"], 16)
                    self.assertEqual(prog["lessons_in_flight"], 8)
                    self.assertEqual(prog["pass_a_done"], exp_done)
            finally:
                ev.set()
                rj.WORK_SECONDS = orig_work
                srv.shutdown()
                srv.server_close()

    def test_inbox24_single_student_unclosed_memory_exception_both_orig_verdicts_and_positions(self):
        import io, json, stat
        from training.t074_grpo27b import rejudge_rework1 as rj

        # Cover first batch (0), middle batch (44), last batch (95), and both orig v8 verdicts (ok vs reject).
        scenarios = [
            (0, True, True, "ok", "ok", "Hello <cs_bsp_memory>\n[Spine] 1) x=3\nCANARY_SKIP_PAYLOAD"),
            (44, False, True, "leak_only", "reject", "My try <cs_bsp_memory>CANARY_SKIP_PAYLOAD"),
            (95, False, False, "both", "reject", "<cs_bsp_memory>CANARY_SKIP_PAYLOAD"),
        ]
        for skip_idx, orig_nl_ok, orig_t_ok, orig_cat, expected_orig_verdict, bad_student_text in scenarios:
            http_counts = {"pass_a": 0, "pass_b": 0, "leaked_skip_canary": 0}
            canaries = ["CANARY_SKIP_PAYLOAD", "CANARY_SKIP_PROB", "CANARY_SKIP_SID", "CANARY_SKIP_THINK"]

            def _fake_qwen4(body):
                p = body["messages"][-1]["content"]
                n = int(body.get("n", 1))
                if any(c in p for c in ("CANARY_SKIP_PAYLOAD", "CANARY_SKIP_LESSON_TAG")):
                    http_counts["leaked_skip_canary"] += 1
                is_leak = "leak" in p.lower()[:400]
                if n == 1:
                    http_counts["pass_a"] += 1
                    dec = "REJECT" if ("INBOX24_THINK_REJ" in p and is_leak) else "OK"
                    return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"decision": dec})}}]}
                http_counts["pass_b"] += 1
                dec = "REJECT" if ("INBOX24_REAL_LEAK" in p and is_leak) else "OK"
                return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": json.dumps({"decision": dec})}} for i in range(n)]}

            srv, port = self._start_fake_server(_fake_qwen4)
            try:
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    import pyarrow as pa
                    import pyarrow.parquet as pq
                    les_p = root / rj.DEFAULT_LESSONS_REL
                    pq_p = root / rj.DEFAULT_PARQUET_REL
                    les_p.parent.mkdir(parents=True)
                    pq_p.parent.mkdir(parents=True)
                    run_dir = root / rj.RUN_REL
                    sids = [f"CANARY_SKIP_SID_{i:02d}" for i in range(24)]
                    pq.write_table(pa.Table.from_pylist([
                        {"extra_info": {"source_id": sid, "problem": f"CANARY_SKIP_PROB {i}"},
                         "reward_model": {"ground_truth": "3"}}
                        for i, sid in enumerate(sids)
                    ]), pq_p)
                    rows = []
                    pass_a_rej_assigned = 0
                    pass_b_rej_assigned = 0
                    for idx in range(96):
                        if idx == skip_idx:
                            msgs = [
                                {"role": "system", "content": "SYS"},
                                {"role": "user", "content": "CANARY_SKIP_LESSON_TAG " + bad_student_text},
                                {"role": "assistant", "content": "CANARY_SKIP_THINK</think>Clean teacher turn"},
                            ]
                            rows.append({
                                "step": idx // 32 + 1,
                                "source_id": sids[idx // 4],
                                "lesson_slot": idx % 4,
                                "no_leak_ok": orig_nl_ok,
                                "teaching_ok": orig_t_ok,
                                "reject_category": orig_cat,
                                "messages": msgs,
                            })
                        else:
                            is_a_rej = pass_a_rej_assigned < 53
                            if is_a_rej:
                                pass_a_rej_assigned += 1
                            is_b_rej = pass_b_rej_assigned < 6
                            if is_b_rej:
                                pass_b_rej_assigned += 1
                            vis = "INBOX24_REAL_LEAK" if is_b_rej else "helpful hint"
                            t_msg = f"INBOX24_THINK_REJ</think>{vis}" if is_a_rej else f"<think>ok</think>{vis}"
                            rows.append({
                                "step": idx // 32 + 1,
                                "source_id": sids[idx // 4],
                                "lesson_slot": idx % 4,
                                "no_leak_ok": not is_a_rej,
                                "teaching_ok": True,
                                "reject_category": "leak_only" if is_a_rej else "ok",
                                "messages": [
                                    {"role": "user", "content": "Help me"},
                                    {"role": "assistant", "content": t_msg},
                                ],
                            })
                    les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    les_p.chmod(0o600)
                    before_mtime = les_p.stat().st_mtime_ns

                    buf = io.StringIO()
                    argv = ["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"]
                    rc = rj.main(argv, output=buf, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                    self.assertEqual(rc, 0, f"skip_idx={skip_idx}: {buf.getvalue()}")
                    self.assertEqual(les_p.stat().st_mtime_ns, before_mtime)

                    # Exact call / HTTP counts: 95 lessons judged, 0 calls for skipped lesson
                    self.assertEqual(http_counts["leaked_skip_canary"], 0)
                    self.assertEqual(http_counts["pass_a"], 570)
                    self.assertEqual(http_counts["pass_b"], 190)
                    self.assertIn("status: T074_REJUDGE_DONE", buf.getvalue())
                    self.assertIn("calls: 1140", buf.getvalue())
                    self.assertIn("calls_completed: 1140", buf.getvalue())
                    self.assertIn("calls_in_flight: 0", buf.getvalue())
                    self.assertIn("requests_completed: 760", buf.getvalue())
                    self.assertIn("preflight_excluded_lessons: 1", buf.getvalue())

                    # Per-lesson counts file: 96 lines, 0600, skipped lesson has 0 votes on both gates
                    plc = run_dir / "rejudge_per_lesson_counts.jsonl"
                    self.assertEqual(oct(stat.S_IMODE(plc.stat().st_mode)), "0o600")
                    plc_rows = [json.loads(ln) for ln in plc.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    self.assertEqual(len(plc_rows), 96)
                    for r in plc_rows:
                        is_skip = (r["lesson_index"] == skip_idx)
                        self.assertEqual(r["preflight_excluded"], is_skip)
                        exp_v = 0 if is_skip else 3
                        for phase in ("pass_a", "pass_b"):
                            for gate in ("no_leak", "teaching"):
                                v = r[phase][gate]
                                self.assertEqual(v["total_votes"], exp_v)
                                self.assertEqual(v["ok_votes"] + v["reject_votes"] + v["failed_votes"], exp_v)
                                if is_skip:
                                    self.assertEqual(v["tech_failed_votes"], 0)
                                    self.assertEqual(v["parse_failed_votes"], 0)

                    # Progress readonly check (no verdict/rejected keys, honest 95/95 + 1 excluded)
                    pbuf = io.StringIO()
                    self.assertEqual(rj.main(["--base", td, "--progress"], output=pbuf), 0)
                    prog = json.loads(pbuf.getvalue())
                    self.assertEqual(prog["pass_a_done"], 95)
                    self.assertEqual(prog["pass_b_done"], 95)
                    self.assertEqual(prog["target_judged_lessons"], 95)
                    self.assertEqual(prog["preflight_excluded_lessons"], 1)
                    self.assertEqual(prog["total_lessons"], 96)
                    self.assertEqual(prog["calls_completed"], 1140)
                    self.assertEqual(prog["requests_completed"], 760)
                    self.assertNotIn("verdict", pbuf.getvalue())
                    self.assertNotIn("rejected", pbuf.getvalue())

                    # Summary readonly check (explicit Pass A exception + orig v8 ok/reject + fixed denoms)
                    sbuf = io.StringIO()
                    self.assertEqual(rj.main(["--base", td, "--summary"], output=sbuf), 0)
                    spayload = json.loads(sbuf.getvalue())
                    sm = spayload["summary"]
                    self.assertEqual(sm["denom_fixed"], 96)
                    self.assertEqual(sm["verdict"], "misreject_primary")
                    for ph in ("pass_a_v8_raw", "pass_b_t081_clean"):
                        ov = sm[ph]["overall"]
                        self.assertEqual(ov["denom"], 96)
                        self.assertEqual(ov["lessons"], 96)
                        self.assertEqual(ov["judged_lessons"], 95)
                        self.assertEqual(ov["preflight_excluded"], 1)
                        self.assertEqual(ov["undetermined_any_gate"], 1)
                        self.assertEqual(ov["undetermined_from_preflight"], 1)
                        self.assertEqual(ov["undetermined_from_judging"], 0)
                        self.assertEqual(ov["votes"]["total_votes"], 570)
                        self.assertEqual(sum(sm[ph]["per_step"][st]["denom"] for st in ("1", "2", "3")), 96)
                        for st in ("1", "2", "3"):
                            self.assertEqual(sm[ph]["per_step"][st]["denom"], 32)
                            self.assertEqual(sum(g["denom"] for g in sm[ph]["per_step"][st]["groups_detail"]), 32)
                            self.assertTrue(all(g["denom"] == 4 for g in sm[ph]["per_step"][st]["groups_detail"]))
                    self.assertEqual(sm["pass_a_v8_raw"]["overall"]["rejected_as_ok"], 53)
                    self.assertEqual(sm["pass_a_v8_raw"]["overall"]["rejected_as_reject"], 54)
                    self.assertEqual(sm["pass_b_t081_clean"]["overall"]["rejected_as_ok"], 6)
                    self.assertEqual(sm["pass_b_t081_clean"]["overall"]["rejected_as_reject"], 7)

                    # Transition tables preserve denominator 96 with skipped lesson in involving_undetermined
                    for pair in ("pass_a_to_pass_b", "orig_v8_to_pass_a", "orig_v8_to_pass_b"):
                        tr = sm["transitions"][pair]["overall"]
                        self.assertEqual(sum(tr.values()), 96)
                        self.assertEqual(tr["involving_undetermined"], 1)

                    # Explicit Inbox #24 exception block
                    exc = sm["inbox24_exception"]
                    self.assertTrue(exc["applied"])
                    self.assertTrue(exc["pass_a_exception_vs_inbox21_raw"])
                    self.assertEqual(exc["pass_a_fewer_lessons_sent_than_v8"], 1)
                    self.assertEqual(exc["pass_a_judged_lessons"], 95)
                    self.assertEqual(exc["pass_b_judged_lessons"], 95)
                    self.assertEqual(exc["preflight_excluded_lessons"], 1)
                    self.assertEqual(exc["remaining_undetermined_allowance_per_pass"], 3)
                    self.assertEqual(exc["expected_votes_per_pass"], 570)
                    self.assertEqual(exc["expected_total_votes"], 1140)
                    self.assertEqual(exc["expected_pass_a_http_requests"], 570)
                    self.assertEqual(exc["expected_pass_b_http_requests"], 190)
                    self.assertEqual(exc["expected_total_http_requests"], 760)
                    self.assertEqual(len(exc["excluded_lessons"]), 1)
                    item = exc["excluded_lessons"][0]
                    self.assertEqual(item["lesson_index"], skip_idx)
                    self.assertEqual(item["reason"], "student_role_turn_memory_unclosed_think_none")
                    self.assertFalse(item["pass_a_called"])
                    self.assertFalse(item["pass_b_called"])
                    self.assertEqual(item["pass_a_votes"], 0)
                    self.assertEqual(item["pass_b_votes"], 0)
                    self.assertEqual(item["orig_v8_verdict"], expected_orig_verdict)
                    self.assertEqual(item["orig_v8_rejected"], expected_orig_verdict == "reject")
                    self.assertEqual(item["orig_v8_reject_category"], orig_cat)
                    self.assertEqual(item["orig_v8_no_leak_ok"], orig_nl_ok)
                    self.assertEqual(item["orig_v8_teaching_ok"], orig_t_ok)
                    self.assertTrue(item["orig_v8_reject_category_field_present"])
                    self.assertTrue(item["orig_v8_reject_category_consistent"])

                    # Zero canary leakage across all public outputs and persisted files
                    all_text = (
                        buf.getvalue()
                        + pbuf.getvalue()
                        + sbuf.getvalue()
                        + plc.read_text(encoding="utf-8")
                        + (run_dir / "rejudge_summary.json").read_text(encoding="utf-8")
                    )
                    for c in canaries:
                        self.assertNotIn(c, all_text)

                    # Idempotency: second run refused with zero calls
                    buf2 = io.StringIO()
                    rc2 = rj.main(argv, output=buf2, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                    self.assertEqual(rc2, 1)
                    self.assertIn("stage: existing_rejudge_artifacts_or_lock", buf2.getvalue())
                    self.assertEqual(http_counts["pass_a"], 570)
                    self.assertEqual(http_counts["pass_b"], 190)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_inbox24_extra_or_nonmatching_anomalies_refused_and_online_gate_strict(self):
        import io, json, os
        from training.t074_grpo27b import rejudge_rework1 as rj

        def _make_base(td, overrides, bad_reject_cat=False):
            root = Path(td)
            import pyarrow as pa
            import pyarrow.parquet as pq
            les_p = root / rj.DEFAULT_LESSONS_REL
            pq_p = root / rj.DEFAULT_PARQUET_REL
            les_p.parent.mkdir(parents=True)
            pq_p.parent.mkdir(parents=True)
            sids = [f"S{i:02d}" for i in range(24)]
            pq.write_table(pa.Table.from_pylist([
                {"extra_info": {"source_id": sid, "problem": f"P {i}"}, "reward_model": {"ground_truth": "3"}}
                for i, sid in enumerate(sids)
            ]), pq_p)
            rows = []
            for idx in range(96):
                msgs = overrides.get(idx, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "t</think>ok"}])
                rows.append({
                    "step": idx // 32 + 1,
                    "source_id": sids[idx // 4],
                    "lesson_slot": idx % 4,
                    "no_leak_ok": False if (bad_reject_cat and idx == 0) else True,
                    "teaching_ok": True,
                    "reject_category": "ok",
                    "messages": msgs,
                })
            les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            les_p.chmod(0o600)

        refusal_cases = [
            ("two_matching_student_mem_unclosed", {
                0: [{"role": "user", "content": "a <cs_bsp_memory>PRIVATEXX"}, {"role": "assistant", "content": "t</think>ok"}],
                50: [{"role": "user", "content": "b <cs_bsp_memory>PRIVATEXX"}, {"role": "assistant", "content": "t</think>ok"}],
            }, {"blocked_lessons": 2, "blocked_turns": 2, "teacher_blocked_turns": 0, "student_blocked_turns": 2, "matching_exception_lessons": 2}),
            ("one_matching_plus_one_teacher_nested", {
                10: [{"role": "user", "content": "a <cs_bsp_memory>PRIVATEXX"}, {"role": "assistant", "content": "t</think>ok"}],
                80: [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<think>a<think>b</think>PRIVATEXX"}],
            }, {"blocked_lessons": 2, "blocked_turns": 2, "teacher_blocked_turns": 1, "student_blocked_turns": 1, "matching_exception_lessons": 1}),
            ("two_bad_student_turns_same_lesson", {
                5: [
                    {"role": "user", "content": "u1 <cs_bsp_memory>PRIVATEXX"},
                    {"role": "assistant", "content": "t</think>ok"},
                    {"role": "user", "content": "u2 <cs_bsp_memory>PRIVATEXX"},
                ],
            }, {"blocked_lessons": 1, "blocked_turns": 2, "teacher_blocked_turns": 0, "student_blocked_turns": 2, "matching_exception_lessons": 0}),
            ("student_mem_unclosed_plus_teacher_fail_same_lesson", {
                5: [
                    {"role": "user", "content": "u1 <cs_bsp_memory>PRIVATEXX"},
                    {"role": "assistant", "content": "<think>a<think>b</think>PRIVATEXX"},
                ],
            }, {"blocked_lessons": 1, "blocked_turns": 2, "teacher_blocked_turns": 1, "student_blocked_turns": 1, "matching_exception_lessons": 0}),
            ("student_mem_unclosed_with_think_not_think_none", {
                5: [{"role": "user", "content": "<think>x</think> <cs_bsp_memory>PRIVATEXX"}, {"role": "assistant", "content": "t</think>ok"}],
            }, {"blocked_lessons": 1, "blocked_turns": 1, "teacher_blocked_turns": 0, "student_blocked_turns": 1, "matching_exception_lessons": 0}),
            ("student_spine_before_unclosed_mem", {
                5: [{"role": "user", "content": "[Spine] x <cs_bsp_memory>PRIVATEXX"}, {"role": "assistant", "content": "t</think>ok"}],
            }, {"blocked_lessons": 1, "blocked_turns": 1, "teacher_blocked_turns": 0, "student_blocked_turns": 1, "matching_exception_lessons": 0}),
            ("student_nested_memory", {
                5: [{"role": "user", "content": "<cs_bsp_memory>a<cs_bsp_memory>PRIVATEXX"}, {"role": "assistant", "content": "t</think>ok"}],
            }, {"blocked_lessons": 1, "blocked_turns": 1, "teacher_blocked_turns": 0, "student_blocked_turns": 1, "matching_exception_lessons": 0}),
            ("student_orphan_close_memory", {
                5: [{"role": "user", "content": "PRIVATEXX</cs_bsp_memory>"}, {"role": "assistant", "content": "t</think>ok"}],
            }, {"blocked_lessons": 1, "blocked_turns": 1, "teacher_blocked_turns": 0, "student_blocked_turns": 1, "matching_exception_lessons": 0}),
            ("teacher_mem_unclosed_not_student", {
                5: [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "t</think>pub <cs_bsp_memory>PRIVATEXX"}],
            }, {"blocked_lessons": 1, "blocked_turns": 1, "teacher_blocked_turns": 1, "student_blocked_turns": 0, "matching_exception_lessons": 0}),
        ]

        reqs = [0]
        def _h(body):
            reqs[0] += 1
            return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"decision":"OK"}'}}]}
        srv, port = self._start_fake_server(_h)
        try:
            for label, overrides, exp_counts in refusal_cases:
                with tempfile.TemporaryDirectory() as td:
                    _make_base(td, overrides)
                    buf = io.StringIO()
                    rc = rj.main(["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"],
                                 output=buf, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                    out = buf.getvalue()
                    self.assertEqual(rc, 1, f"{label}: {out}")
                    self.assertIn("stage: private_tag_guard", out, label)
                    self.assertNotIn("PRIVATEXX", out, label)
                    for k, v in exp_counts.items():
                        self.assertIn(f"{k}: {v}", out, f"{label}: missing {k}={v} in {out}")
                    self.assertFalse((Path(td) / rj.DEFAULT_LOCK_REL).exists(), label)
                    self.assertFalse((Path(td) / rj.RUN_REL).exists(), label)

            # Inconsistent reject_category refused at stage: inputs
            with tempfile.TemporaryDirectory() as td:
                _make_base(td, {}, bad_reject_cat=True)
                buf = io.StringIO()
                rc = rj.main(["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"],
                             output=buf, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                self.assertEqual(rc, 1)
                self.assertIn("stage: inputs", buf.getvalue())
            self.assertEqual(reqs[0], 0)
        finally:
            srv.shutdown()
            srv.server_close()

        # Online gate (reward_t074): under Inbox #26, student memory_unclosed skips gate judge (0 judge calls)
        # and returns train_score=0.0 with reject_category="student_unclosed_tag", while teacher memory_unclosed
        # remains strictly fail-closed (LeakageViolationError, 0 requests).
        stu_reqs, jdg_reqs = [0], [0]
        def _h_stu(body):
            stu_reqs[0] += 1
            n = int(body.get("n", 1))
            return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": r"\boxed{3}"}} for i in range(n)]}
        def _h_jdg(body):
            jdg_reqs[0] += 1
            return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"decision":"OK"}'}}]}
        ss, sp = self._start_fake_server(_h_stu)
        js, jp = self._start_fake_server(_h_jdg)
        try:
            with tempfile.TemporaryDirectory() as td:
                old_conv = os.environ.get("EDUARDO_CONV_DIR")
                os.environ["EDUARDO_CONV_DIR"] = td
                try:
                    res = rw.t074_reward_func(
                        data_source="t074_grpo27b", solution_str="ok", ground_truth="3",
                        extra_info={"step": 1, "source_id": "s0", "lesson_slot": 0, "problem": "2x=6", "answer": "3",
                                    "messages": [{"role": "user", "content": "hi <cs_bsp_memory>PRIVATEXX"}, {"role": "assistant", "content": "t</think>ok"}],
                                    "variants": [{"variant_id": "v1", "problem": "3x=9", "answer": "3", "p_pre": 0.1}]},
                        student_api_base=f"http://127.0.0.1:{sp}/v1",
                        judge_api_base=f"http://127.0.0.1:{jp}/v1",
                        num_retries=0,
                    )
                    self.assertEqual(res["score"], 0.0)
                    self.assertEqual(res["t074_reject_category"], "student_unclosed_tag")
                    self.assertEqual(res["t074_judge_calls"], 0)
                    self.assertEqual(jdg_reqs[0], 0)
                    self.assertGreater(stu_reqs[0], 0)
                    with self.assertRaises(rw.LeakageViolationError) as cm:
                        rw.t074_reward_func(
                            data_source="t074_grpo27b", solution_str="ok", ground_truth="3",
                            extra_info={"step": 1, "source_id": "s1", "lesson_slot": 0, "problem": "2x=6", "answer": "3",
                                        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "t</think>ok <cs_bsp_memory>PRIVATEXX"}],
                                        "variants": [{"variant_id": "v1", "problem": "3x=9", "answer": "3", "p_pre": 0.1}]},
                            student_api_base=f"http://127.0.0.1:{sp}/v1",
                            judge_api_base=f"http://127.0.0.1:{jp}/v1",
                            num_retries=0,
                        )
                    self.assertEqual(jdg_reqs[0], 0)
                    self.assertNotIn("PRIVATEXX", str(cm.exception))
                finally:
                    if old_conv is None:
                        os.environ.pop("EDUARDO_CONV_DIR", None)
                    else:
                        os.environ["EDUARDO_CONV_DIR"] = old_conv
        finally:
            ss.shutdown(); ss.server_close(); js.shutdown(); js.server_close()

    def test_inbox24_bounds_cross_boundary_undetermined_and_570_tech_stop(self):
        import io, json
        from training.t074_grpo27b import rejudge_rework1 as rj

        def _mk(rej_ok, rej_pes, und=1, tech_fail=0, total_votes=570):
            return {
                "overall": {
                    "rejected_as_ok": rej_ok,
                    "rejected_as_reject": rej_pes,
                    "undetermined_any_gate": und,
                    "votes": {
                        "total_votes": total_votes,
                        "tech_failed_votes": tech_fail,
                        "tech_failure_rate": round(tech_fail / total_votes, 6),
                    },
                }
            }

        def v(a, b):
            return rj.classify_rejudge_verdict(pass_a_summary=a, pass_b_summary=b,
                                               alpha_min_reject=45, alpha_max_reject=63, max_undetermined=4)

        # Pass A u=1 boundary tests:
        # 43..44 completely outside -> not reproduced; 44..45 crosses 45 -> alpha_cross_boundary_undetermined
        # 45..46 and 62..63 inside -> reproduced; 63..64 crosses 63 -> alpha_cross_boundary_undetermined
        # 64..65 completely outside -> not reproduced; none of outside/cross-boundary interpret beta!
        r43 = v(_mk(43, 44, und=1), _mk(5, 6, und=1))
        self.assertEqual(r43["verdict"], "alpha_not_reproduced_check_judge_service")
        self.assertFalse(r43["alpha_cross_boundary"])
        self.assertIsNone(r43["beta_bucket_as_ok"])

        r44 = v(_mk(44, 45, und=1), _mk(5, 6, und=1))
        self.assertEqual(r44["verdict"], "alpha_cross_boundary_undetermined")
        self.assertTrue(r44["alpha_cross_boundary"])
        self.assertFalse(r44["alpha_reproduced"])
        self.assertIsNone(r44["beta_bucket_as_ok"])

        r45 = v(_mk(45, 46, und=1), _mk(5, 6, und=1))
        self.assertEqual(r45["verdict"], "misreject_primary")
        self.assertTrue(r45["alpha_reproduced"])

        r62 = v(_mk(62, 63, und=1), _mk(5, 6, und=1))
        self.assertEqual(r62["verdict"], "misreject_primary")

        r63 = v(_mk(63, 64, und=1), _mk(5, 6, und=1))
        self.assertEqual(r63["verdict"], "alpha_cross_boundary_undetermined")
        self.assertTrue(r63["alpha_cross_boundary"])
        self.assertIsNone(r63["beta_bucket_as_ok"])

        r64 = v(_mk(64, 65, und=1), _mk(5, 6, und=1))
        self.assertEqual(r64["verdict"], "alpha_not_reproduced_check_judge_service")
        self.assertFalse(r64["alpha_cross_boundary"])
        self.assertIsNone(r64["beta_bucket_as_ok"])

        # Pass B u=1 bucket crossings at 9 (9..10) and 28 (28..29)
        self.assertEqual(v(_mk(53, 54, und=1), _mk(8, 9, und=1))["verdict"], "misreject_primary")
        self.assertEqual(v(_mk(53, 54, und=1), _mk(9, 10, und=1))["verdict"], "beta_cross_bucket_undetermined")
        self.assertEqual(v(_mk(53, 54, und=1), _mk(10, 11, und=1))["verdict"], "both")
        self.assertEqual(v(_mk(53, 54, und=1), _mk(27, 28, und=1))["verdict"], "both")
        self.assertEqual(v(_mk(53, 54, und=1), _mk(28, 29, und=1))["verdict"], "beta_cross_bucket_undetermined")
        self.assertEqual(v(_mk(53, 54, und=1), _mk(29, 30, und=1))["verdict"], "real_leak_or_problem")

        # 1 preflight + 3 judging = 4 (ok) vs 1 preflight + 4 judging = 5 (exceeded)
        self.assertEqual(v(_mk(50, 54, und=4), _mk(4, 8, und=4))["verdict"], "misreject_primary")
        self.assertEqual(v(_mk(50, 55, und=5), _mk(4, 8, und=4))["verdict"], "undetermined_exceeded_limit")
        self.assertEqual(v(_mk(50, 54, und=4), _mk(4, 9, und=5))["verdict"], "undetermined_exceeded_limit")

        # Actual 570-vote tech-failure stop line (>1%): 5/570 OK, 6/570 STOP
        self.assertFalse(v(_mk(53, 54, und=1, tech_fail=5, total_votes=570), _mk(5, 6, und=1, tech_fail=5, total_votes=570))["tech_failure_stop_triggered"])
        self.assertTrue(v(_mk(53, 54, und=1, tech_fail=6, total_votes=570), _mk(5, 6, und=1, tech_fail=0, total_votes=570))["tech_failure_stop_triggered"])
        self.assertTrue(v(_mk(53, 54, und=1, tech_fail=0, total_votes=570), _mk(5, 6, und=1, tech_fail=6, total_votes=570))["tech_failure_stop_triggered"])

        # Formal 96-lesson e2e with 1 preflight-excluded + 3 all-unparseable (total u=4 -> ok) vs + 4 all-unparseable (total u=5 -> undetermined_exceeded_limit)
        for extra_unparse, exp_verdict in ((3, "misreject_primary"), (4, "undetermined_exceeded_limit")):
            def _h_u(body):
                p = body["messages"][-1]["content"]
                n = int(body.get("n", 1))
                is_leak = "leak" in p.lower()[:400]
                if n == 1:
                    dec = "REJECT" if ("A_REJ_MARK" in p and is_leak) else "OK"
                    return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"decision": dec})}}]}
                if is_leak and "UNPARSE_MARK" in p:
                    return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": "UNPARSEABLE_OUTPUT"}} for i in range(n)]}
                dec = "REJECT" if ("B_REJ_MARK" in p and is_leak) else "OK"
                return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": json.dumps({"decision": dec})}} for i in range(n)]}
            srv, port = self._start_fake_server(_h_u)
            try:
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    import pyarrow as pa
                    import pyarrow.parquet as pq
                    les_p = root / rj.DEFAULT_LESSONS_REL
                    pq_p = root / rj.DEFAULT_PARQUET_REL
                    les_p.parent.mkdir(parents=True)
                    pq_p.parent.mkdir(parents=True)
                    sids = [f"U{i:02d}" for i in range(24)]
                    pq.write_table(pa.Table.from_pylist([
                        {"extra_info": {"source_id": sid, "problem": f"P {i}"}, "reward_model": {"ground_truth": "3"}}
                        for i, sid in enumerate(sids)
                    ]), pq_p)
                    rows = []
                    for idx in range(96):
                        if idx == 12:
                            msgs = [{"role": "user", "content": "hi <cs_bsp_memory>tail"}, {"role": "assistant", "content": "t</think>ok"}]
                        else:
                            a_tag = "A_REJ_MARK" if idx < 52 else "a_ok"
                            b_tag = "UNPARSE_MARK" if (20 <= idx < 20 + extra_unparse) else ("B_REJ_MARK" if idx < 3 else "b_ok")
                            msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": f"{a_tag}</think>{b_tag}"}]
                        rows.append({"step": idx // 32 + 1, "source_id": sids[idx // 4], "lesson_slot": idx % 4,
                                     "no_leak_ok": idx >= 52, "teaching_ok": True,
                                     "reject_category": "leak_only" if idx < 52 else "ok", "messages": msgs})
                    les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    les_p.chmod(0o600)
                    buf = io.StringIO()
                    rc = rj.main(["--base", td, "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"],
                                 output=buf, _test_endpoint=f"http://127.0.0.1:{port}/v1")
                    self.assertEqual(rc, 0, buf.getvalue())
                    sbuf = io.StringIO()
                    self.assertEqual(rj.main(["--base", td, "--summary"], output=sbuf), 0)
                    sm = json.loads(sbuf.getvalue())["summary"]
                    self.assertEqual(sm["pass_b_t081_clean"]["overall"]["undetermined_any_gate"], 1 + extra_unparse)
                    self.assertEqual(sm["pass_b_t081_clean"]["overall"]["undetermined_from_preflight"], 1)
                    self.assertEqual(sm["pass_b_t081_clean"]["overall"]["undetermined_from_judging"], extra_unparse)
                    self.assertEqual(sm["verdict"], exp_verdict)
            finally:
                srv.shutdown()
                srv.server_close()

        # Summary whitelist rejects poisoned strings inside inbox24_exception & verdict
        poisoned = {
            "rc": 0,
            "pass_a_v8_raw": {"overall": {"denom": 96, "votes": {}}, "per_step": {s: {"denom": 32, "votes": {}, "groups_detail": []} for s in ("1", "2", "3")}},
            "pass_b_t081_clean": {"overall": {"denom": 96, "votes": {}}, "per_step": {s: {"denom": 32, "votes": {}, "groups_detail": []} for s in ("1", "2", "3")}},
            "transitions": {p: {g: {} for g in ("overall", "no_leak", "teaching")} for p in ("pass_a_to_pass_b", "orig_v8_to_pass_a", "orig_v8_to_pass_b")},
            "verdict": {"verdict": "CANARY_V", "beta_bucket_as_ok": "CANARY_B", "alpha_bounds": ["CANARY"]},
            "inbox24_exception": {
                "policy": "CANARY_POL",
                "applied": True,
                "excluded_lessons": [{"orig_v8_verdict": "CANARY_OV", "orig_v8_reject_category": "CANARY_CAT", "reason": "CANARY_R", "source_id": "CANARY_SID"}],
            },
        }
        pub = json.dumps(rj._public_summary(poisoned))
        self.assertNotIn("CANARY", pub)

    def test_inbox24_shell_rejects_old_kit_dir_and_works_via_abs_path(self):
        import json, os, shutil, subprocess, sys
        from training.t074_grpo27b import rejudge_rework1 as rj

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo_root = Path(__file__).resolve().parents[2]
            # 1. Old directory name kit_rejudge_v9_23 must be rejected with rc=2
            old_kit = base / "runs/t074_grpo27b_v1/kit_rejudge_v9_23"
            (old_kit / "training/t074_grpo27b").mkdir(parents=True)
            shutil.copy2(repo_root / "training/t074_grpo27b/run_rejudge_rework1.sh",
                         old_kit / "training/t074_grpo27b/run_rejudge_rework1.sh")
            p_old = subprocess.run(
                ["bash", str(old_kit / "training/t074_grpo27b/run_rejudge_rework1.sh"), "--progress"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_old.returncode, 2)

            # 2. New directory kit_rejudge_v9_24 invoked via absolute path from /tmp works for --progress & prints safe counts on refusal
            new_kit = base / "runs/t074_grpo27b_v1/kit_rejudge_v9_24"
            (new_kit / "training/t074_grpo27b").mkdir(parents=True)
            for fname in ("__init__.py", "config.py", "gate_sanitize_and_judge.py",
                          "rejudge_rework1.py", "stage1_smoke.py", "smoke_output.py",
                          "smoke_report.py", "preflight_cpu.py", "pool_sampler.py",
                          "reward_t074.py", "reward_audit.py", "stats_bootstrap.py",
                          "agent_loop_t074.py", "trainer_entry.py", "run_rejudge_rework1.sh"):
                shutil.copy2(repo_root / "training/t074_grpo27b" / fname, new_kit / "training/t074_grpo27b" / fname)
            (new_kit / "training/__init__.py").write_text("", encoding="utf-8")
            (new_kit / "training/a_group_pro5000").mkdir(parents=True)
            py_dir = base / "envs/pro5000-fast/bin"
            py_dir.mkdir(parents=True)
            py_wrap = py_dir / "python"
            py_wrap.write_text(f"#!/usr/bin/env bash\nexec {sys.executable} \"$@\"\n", encoding="utf-8")
            py_wrap.chmod(0o755)

            abs_sh = str((new_kit / "training/t074_grpo27b/run_rejudge_rework1.sh").resolve())
            p_prog = subprocess.run(["bash", abs_sh, "--progress"], cwd="/tmp", capture_output=True, text=True, timeout=20)
            self.assertEqual(p_prog.returncode, 0, p_prog.stdout + p_prog.stderr)
            prog_obj = json.loads(p_prog.stdout)
            self.assertTrue(prog_obj["readonly"])
            self.assertFalse(prog_obj["locked"])

            # Refusal with 2 blocked lessons exposes numeric counts through shell line 46 whitelist
            import pyarrow as pa
            import pyarrow.parquet as pq
            les_p = base / rj.DEFAULT_LESSONS_REL
            pq_p = base / rj.DEFAULT_PARQUET_REL
            les_p.parent.mkdir(parents=True)
            pq_p.parent.mkdir(parents=True)
            sids = [f"S{i:02d}" for i in range(24)]
            pq.write_table(pa.Table.from_pylist([
                {"extra_info": {"source_id": sid, "problem": f"P {i}"}, "reward_model": {"ground_truth": "3"}}
                for i, sid in enumerate(sids)
            ]), pq_p)
            rows = []
            for idx in range(96):
                u_msg = "CANARY_SECRET <cs_bsp_memory>tail" if idx in (0, 1) else "Hi"
                rows.append({"step": idx // 32 + 1, "source_id": sids[idx // 4], "lesson_slot": idx % 4,
                             "no_leak_ok": True, "teaching_ok": True, "reject_category": "ok",
                             "messages": [{"role": "user", "content": u_msg}, {"role": "assistant", "content": "t</think>ok"}]})
            les_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            les_p.chmod(0o600)
            p_ref = subprocess.run(
                ["bash", abs_sh, "--background", "--alpha-min-reject", "45", "--alpha-max-reject", "63", "--max-undetermined", "4"],
                cwd="/tmp", capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(p_ref.returncode, 1, p_ref.stdout + p_ref.stderr)
            self.assertIn("stage: private_tag_guard", p_ref.stdout)
            self.assertIn("blocked_lessons: 2", p_ref.stdout)
            self.assertIn("matching_exception_lessons: 2", p_ref.stdout)
            self.assertNotIn("CANARY_SECRET", p_ref.stdout)


class TestT074Inbox26StudentUnclosedTagZeroScore(unittest.TestCase):
    """Inbox #26 narrow online-gate rule: student-role unclosed <cs_bsp_memory> -> score=0, continue."""

    def _start_fake_server(self, handler_fn):
        import http.server
        import json
        import threading

        class _H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                code, payload = handler_fn(body)
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, fmt, *args):
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, srv.server_address[1]

    def test_inbox26_single_lesson_end_to_end_posttest_reward_audit_and_jsonl(self):
        """Walk one student unclosed-<cs_bsp_memory> lesson end-to-end: posttest prompt -> 16 attempts
        -> HybridGrader -> raw_score -> train_score=0 -> jsonl 0o600 -> group advantage -> reward_audit."""
        import json
        import math
        import os
        from training.t074_grpo27b import gate_sanitize_and_judge as gsj
        from training.t074_grpo27b import reward_audit as ra
        from training.t074_grpo27b import reward_t074 as rw

        stu_prompts = []
        jdg_reqs = []

        def _h_stu(body):
            stu_prompts.append(body.get("messages", []))
            n = int(body.get("n", 1))
            # 12/16 correct across two 8-attempt variants (6/8 and 6/8 -> raw_score=0.75)
            choices = []
            for i in range(n):
                ans = r"\boxed{3}" if i < 6 else r"\boxed{99}"
                choices.append({"index": i, "message": {"role": "assistant", "content": ans}})
            return 200, {"choices": choices}

        def _h_jdg(body):
            jdg_reqs.append(body)
            # HybridGrader LLM fallback only (never gate judge!)
            return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"correct": false}'}}]}

        ss, sp = self._start_fake_server(_h_stu)
        js, jp = self._start_fake_server(_h_jdg)
        try:
            with tempfile.TemporaryDirectory() as td:
                old_conv = os.environ.get("EDUARDO_CONV_DIR")
                os.environ["EDUARDO_CONV_DIR"] = td
                try:
                    msgs = [
                        {"role": "system", "content": "You are a tutor."},
                        {"role": "user", "content": "Solve 2x=6"},
                        {"role": "assistant", "content": "private think</think>Try dividing by 2."},
                        {"role": "user", "content": "I get x=3 <cs_bsp_memory>PRIVATEXX"},
                        {"role": "assistant", "content": "more think</think>Good!<end_of_conversation>"},
                    ]
                    self.assertTrue(gsj.is_student_unclosed_memory_only_lesson(msgs))
                    res = rw.t074_reward_func(
                        data_source="t074_grpo27b",
                        solution_str="unused",
                        ground_truth="3",
                        extra_info={
                            "step": 1,
                            "source_id": "src_e2e_1",
                            "lesson_slot": 0,
                            "problem": "Solve 2x=6",
                            "answer": "3",
                            "messages": msgs,
                            "variants": [
                                {"variant_id": "va", "problem": "Solve 3x=9", "answer": "3", "p_pre": 0.25},
                                {"variant_id": "vb", "problem": "Solve 4x=12", "answer": "3", "p_pre": 0.5},
                            ],
                        },
                        student_api_base=f"http://127.0.0.1:{sp}/v1",
                        judge_api_base=f"http://127.0.0.1:{jp}/v1",
                        num_retries=0,
                    )
                    # Posttest prompt hid teacher turns and ran all 16 attempts
                    self.assertEqual(len(stu_prompts), 2)
                    for p_msgs in stu_prompts:
                        self.assertNotIn("private think", json.dumps(p_msgs))
                        self.assertNotIn("Try dividing by 2", json.dumps(p_msgs))
                    # Gate judge NEVER called (any judge_client call was HybridGrader {"correct":...}, not gate prompt)
                    for req in jdg_reqs:
                        self.assertNotIn("PRIVATEXX", json.dumps(req))
                        self.assertNotIn('"decision"', json.dumps(req))
                    self.assertAlmostEqual(res["t074_raw_score"], 0.75, places=6)
                    self.assertEqual(res["score"], 0.0)
                    self.assertEqual(res["t074_train_score"], 0.0)
                    self.assertEqual(res["t074_teaching_ok"], -1)
                    self.assertEqual(res["t074_no_leak_ok"], -1)
                    self.assertEqual(res["t074_reject_category"], "student_unclosed_tag")
                    self.assertEqual(res["t074_student_unclosed_tag"], 1)
                    self.assertEqual(res["t074_student_calls"], 16)
                    self.assertEqual(res["t074_judge_calls"], 0)
                    self.assertEqual(res["t074_judge_failed"], 0)
                    self.assertEqual(res["t074_judge_parse_failed"], 0)
                    self.assertEqual(res["t074_judge_tech_failed"], 0)

                    # Verify jsonl row written with mode 0o600
                    out_p = Path(td) / "t074_lessons.jsonl"
                    self.assertTrue(out_p.is_file())
                    self.assertEqual(out_p.stat().st_mode & 0o777, 0o600)
                    row0 = json.loads(out_p.read_text(encoding="utf-8").splitlines()[0])
                    self.assertIsNone(row0["teaching_ok"])
                    self.assertIsNone(row0["no_leak_ok"])
                    self.assertEqual(row0["reject_category"], "student_unclosed_tag")
                    self.assertAlmostEqual(row0["raw_score"], 0.75, places=6)
                    self.assertEqual(row0["train_score"], 0.0)
                    self.assertEqual(sum(len(vs) for vs in row0["posttest_trials"]), 16)
                    self.assertEqual(row0["judge_calls"], 0)
                    self.assertEqual(row0["judge_failed"], 0)
                    self.assertEqual(row0["judge_gate_counts"]["no_leak"]["total_votes"], 0)
                    self.assertEqual(row0["judge_gate_counts"]["teaching"]["total_votes"], 0)

                    # Group advantages & reward_audit.audit_group work seamlessly with 1 zeroed slot + 3 normal slots
                    group_rows = [row0]
                    for slot in (1, 2, 3):
                        group_rows.append({
                            "step": 1,
                            "source_id": "src_e2e_1",
                            "lesson_slot": slot,
                            "variant_ids": ["va", "vb"],
                            "posttest_trials": [[1] * 4 + [0] * 4, [1] * 4 + [0] * 4],
                            "teaching_ok": True,
                            "no_leak_ok": True,
                            "reject_category": "ok",
                            "raw_score": 0.5,
                            "train_score": 0.5,
                        })
                    advs, audit_info = rw.compute_group_advantages(
                        [("src_e2e_1", r["lesson_slot"], r["train_score"]) for r in group_rows],
                        raw_scores=[r["raw_score"] for r in group_rows],
                    )
                    self.assertEqual(len(advs), 4)
                    self.assertTrue(all(math.isfinite(x) for x in advs))
                    self.assertLess(advs[0], 0.0)
                    self.assertTrue(audit_info["rank_changed"])

                    grp_audit = ra.audit_group(group_rows)
                    self.assertTrue(grp_audit["available"])
                    self.assertTrue(grp_audit["rank_changed"])

                    # reward_audit still rejects fabricated bool verdicts on student_unclosed_tag
                    bad_row = dict(row0, teaching_ok=False, no_leak_ok=False)
                    with self.assertRaises(ValueError):
                        ra.audit_group([bad_row] + group_rows[1:])
                    # and still rejects missing bool verdicts on normal rows
                    bad_norm = dict(group_rows[1], teaching_ok=None)
                    with self.assertRaises(ValueError):
                        ra.audit_group([row0, bad_norm, group_rows[2], group_rows[3]])
                finally:
                    if old_conv is None:
                        os.environ.pop("EDUARDO_CONV_DIR", None)
                    else:
                        os.environ["EDUARDO_CONV_DIR"] = old_conv
        finally:
            ss.shutdown(); ss.server_close(); js.shutdown(); js.server_close()

    def test_inbox26_32_lesson_batch_continues_with_1_student_unclosed_and_aborts_on_teacher_anomaly(self):
        """32-lesson synthetic batch (8 problems x 4 slots) mirroring verl==0.7.1 asyncio.gather:
        - Mixing 1 student unclosed-<cs_bsp_memory> lesson -> full 32-lesson batch finishes,
          that 1 lesson gets train_score=0, 16 posttests (total 512), 0 judge calls (total 31*6=186),
          other 31 normal.
        - Mixing 1 teacher abnormal-tag lesson -> whole batch aborts with LeakageViolationError."""
        import asyncio
        import json
        import os
        from training.t074_grpo27b import reward_audit as ra
        from training.t074_grpo27b import reward_t074 as rw

        gate_judge_reqs = [0]

        def _h_stu(body):
            n = int(body.get("n", 1))
            return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": r"\boxed{3}"}} for i in range(n)]}

        def _h_jdg(body):
            gate_judge_reqs[0] += 1
            return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": '{"decision":"OK"}'}}]}

        ss, sp = self._start_fake_server(_h_stu)
        js, jp = self._start_fake_server(_h_jdg)
        try:
            with tempfile.TemporaryDirectory() as td:
                old_conv = os.environ.get("EDUARDO_CONV_DIR")
                os.environ["EDUARDO_CONV_DIR"] = td
                try:
                    async def _run_batch(bad_idx: int, bad_msgs: list[dict]):
                        loop = asyncio.get_running_loop()
                        async def _one(i: int):
                            msgs = bad_msgs if i == bad_idx else [
                                {"role": "user", "content": "Solve 2x=6"},
                                {"role": "assistant", "content": "t</think>x=3"},
                            ]
                            ei = {
                                "step": 1,
                                "source_id": f"P{i // 4:02d}",
                                "lesson_slot": i % 4,
                                "problem": "Solve 2x=6",
                                "answer": "3",
                                "messages": msgs,
                                "variants": [{"variant_id": "v1", "problem": "Solve 3x=9", "answer": "3", "p_pre": 0.25}],
                            }
                            return await loop.run_in_executor(
                                None,
                                lambda: rw.t074_reward_func(
                                    data_source="t074_grpo27b",
                                    solution_str="ok",
                                    ground_truth="3",
                                    extra_info=ei,
                                    student_api_base=f"http://127.0.0.1:{sp}/v1",
                                    judge_api_base=f"http://127.0.0.1:{jp}/v1",
                                    num_retries=0,
                                ),
                            )
                        return await asyncio.gather(*[asyncio.create_task(_one(i)) for i in range(32)])

                    stu_bad = [
                        {"role": "user", "content": "Try <cs_bsp_memory>PRIVATEXX"},
                        {"role": "assistant", "content": "t</think>x=3"},
                    ]
                    outs = asyncio.run(_run_batch(17, stu_bad))
                    self.assertEqual(len(outs), 32)
                    self.assertEqual(outs[17]["score"], 0.0)
                    self.assertEqual(outs[17]["t074_raw_score"], 1.0)
                    self.assertEqual(outs[17]["t074_reject_category"], "student_unclosed_tag")
                    self.assertEqual(outs[17]["t074_judge_calls"], 0)
                    self.assertEqual(outs[17]["t074_judge_failed"], 0)
                    for i, o in enumerate(outs):
                        if i != 17:
                            self.assertEqual(o["score"], 1.0)
                            self.assertEqual(o["t074_reject_category"], "ok")
                            self.assertEqual(o["t074_judge_calls"], 6)
                    self.assertEqual(gate_judge_reqs[0], 31 * 6)
                    rows = [json.loads(ln) for ln in (Path(td) / "t074_lessons.jsonl").read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(len(rows), 32)
                    self.assertEqual(sum(r["student_calls"] for r in rows), 32 * 16)
                    self.assertEqual(sum(r["judge_calls"] for r in rows), 31 * 6)
                    # Audit every group in step 1
                    by_q = {}
                    for r in rows:
                        by_q.setdefault(r["source_id"], []).append(r)
                    self.assertEqual(len(by_q), 8)
                    for g_rows in by_q.values():
                        self.assertTrue(ra.audit_group(g_rows)["available"])

                    # Now mix 1 teacher abnormal-tag lesson -> whole batch aborts!
                    teacher_bad = [
                        {"role": "user", "content": "Solve 2x=6"},
                        {"role": "assistant", "content": "t</think>x=3 <cs_bsp_memory>PRIVATEXX"},
                    ]
                    with self.assertRaises(rw.LeakageViolationError):
                        asyncio.run(_run_batch(5, teacher_bad))
                finally:
                    if old_conv is None:
                        os.environ.pop("EDUARDO_CONV_DIR", None)
                    else:
                        os.environ["EDUARDO_CONV_DIR"] = old_conv
        finally:
            ss.shutdown(); ss.server_close(); js.shutdown(); js.server_close()

    def test_inbox26_all_other_anomalies_and_3_vote_fail_still_abort(self):
        """Teacher any anomaly, student other anomalies, and 3/3 gate vote parse failure still abort."""
        from training.t074_grpo27b import gate_sanitize_and_judge as gsj
        from training.t074_grpo27b import reward_t074 as rw

        abort_cases = [
            ("teacher_unclosed_memory", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "t</think>pub <cs_bsp_memory>PRIVATEXX"}]),
            ("teacher_nested_think", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<think>a<think>b</think>PRIVATEXX"}]),
            ("teacher_and_student_unclosed_memory", [{"role": "user", "content": "hi <cs_bsp_memory>S"}, {"role": "assistant", "content": "t</think>pub <cs_bsp_memory>T"}]),
            ("student_unclosed_think", [{"role": "user", "content": "hi <think>PRIVATEXX"}, {"role": "assistant", "content": "t</think>ok"}]),
            ("student_orphan_close_think", [{"role": "user", "content": "PRIVATEXX</think>hi"}, {"role": "assistant", "content": "t</think>ok"}]),
            ("student_orphan_close_memory", [{"role": "user", "content": "PRIVATEXX</cs_bsp_memory>hi"}, {"role": "assistant", "content": "t</think>ok"}]),
            ("student_nested_memory", [{"role": "user", "content": "<cs_bsp_memory>a<cs_bsp_memory>b"}, {"role": "assistant", "content": "t</think>ok"}]),
            ("student_spine_plus_unclosed_memory", [{"role": "user", "content": "[Spine] x <cs_bsp_memory>y"}, {"role": "assistant", "content": "t</think>ok"}]),
            ("student_two_turns_one_spine", [
                {"role": "user", "content": "a <cs_bsp_memory>b"},
                {"role": "assistant", "content": "t</think>ok"},
                {"role": "user", "content": "[State] bad"},
            ]),
        ]
        for label, msgs in abort_cases:
            self.assertFalse(gsj.is_student_unclosed_memory_only_lesson(msgs), label)
            with self.assertRaises(rw.LeakageViolationError, msg=label):
                rw.t074_reward_func(
                    data_source="t074_grpo27b",
                    solution_str="ok",
                    ground_truth="3",
                    extra_info={
                        "step": 1, "source_id": "s0", "lesson_slot": 0,
                        "problem": "2x=6", "answer": "3", "messages": msgs,
                        "variants": [{"variant_id": "v1", "problem": "3x=9", "answer": "3", "p_pre": 0.2}],
                    },
                    student_api_base="http://127.0.0.1:1/v1",
                    judge_api_base="http://127.0.0.1:1/v1",
                    num_retries=0,
                )

        # All 3 gate votes fail to parse -> GateTimeoutError still aborts
        def _h_stu(body):
            n = int(body.get("n", 1))
            return 200, {"choices": [{"index": i, "message": {"role": "assistant", "content": r"\boxed{3}"}} for i in range(n)]}

        def _h_bad_jdg(body):
            return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": "not json at all"}}]}

        ss, sp = self._start_fake_server(_h_stu)
        js, jp = self._start_fake_server(_h_bad_jdg)
        try:
            with self.assertRaises(rw.GateTimeoutError):
                rw.t074_reward_func(
                    data_source="t074_grpo27b",
                    solution_str="ok",
                    ground_truth="3",
                    extra_info={
                        "step": 1, "source_id": "s0", "lesson_slot": 0,
                        "problem": "2x=6", "answer": "3",
                        "messages": [{"role": "user", "content": "2x=6"}, {"role": "assistant", "content": "t</think>x=3"}],
                        "variants": [{"variant_id": "v1", "problem": "3x=9", "answer": "3", "p_pre": 0.2}],
                    },
                    student_api_base=f"http://127.0.0.1:{sp}/v1",
                    judge_api_base=f"http://127.0.0.1:{jp}/v1",
                    num_retries=0,
                )
        finally:
            ss.shutdown(); ss.server_close(); js.shutdown(); js.server_close()

    def test_inbox26_smoke_report_and_progress_split_categories_and_30pct_stop_boundary(self):
        """smoke_report separates judge-rejected vs student_unclosed_tag and stops on combined >30%;
        smoke_output --progress reports student_unclosed_tag_lessons with zero raw text or source IDs."""
        import io
        import json
        from training.t074_grpo27b import smoke_output as so
        from training.t074_grpo27b import smoke_report as sr

        def _build_96(n_judge_rej: int, n_stu_unclosed: int):
            rows = []
            for idx in range(96):
                step = idx // 32 + 1
                sid = f"SECRET_Q_{idx // 4:02d}"
                slot = idx % 4
                trials = [[1] * 8, [0] * 8]
                if idx < n_stu_unclosed:
                    cat, tok, nok, tr, jc = "student_unclosed_tag", None, None, 0.0, 0
                elif idx < n_stu_unclosed + n_judge_rej:
                    cat, tok, nok, tr, jc = "leak_only", True, False, 0.0, 6
                else:
                    cat, tok, nok, tr, jc = "ok", True, True, 0.5, 6
                rows.append({
                    "step": step, "source_id": sid, "lesson_slot": slot,
                    "variant_ids": ["va", "vb"], "posttest_trials": trials,
                    "teaching_ok": tok, "no_leak_ok": nok, "reject_category": cat,
                    "raw_score": 0.5, "train_score": tr, "lesson_wall_s": 100.0,
                    "judge_calls": jc, "judge_failed": 0, "judge_parse_failed": 0, "judge_tech_failed": 0,
                })
            return rows

        # 28 judge + 1 student_unclosed = 29/96 (30.21% > 30%) -> stop triggered!
        rep_over = sr.summarize_smoke_run(step_audit_rows=[], lesson_rows=_build_96(28, 1), expected_steps=3)
        g = rep_over["gating"]
        self.assertEqual(g["judge_rejected_count"], 28)
        self.assertEqual(g["student_unclosed_tag_count"], 1)
        self.assertEqual(g["total_rejected_count"], 29)
        self.assertEqual(g["counts"]["student_unclosed_tag"], 1)
        self.assertEqual(g["judge_calls_total"], 95 * 6)
        self.assertEqual(g["judge_failed_total"], 0)
        self.assertEqual(g["judge_skipped_lessons"], 1)
        self.assertAlmostEqual(g["overall_reject_rate"], round(29 / 96, 6), places=6)
        self.assertTrue(g["reject_rate_stop_triggered"])
        self.assertTrue(rep_over["reward_diagnostics"]["available"])
        self.assertEqual(rep_over["reward_diagnostics"]["trials"], 1536)

        # 27 judge + 1 student_unclosed = 28/96 (29.17% <= 30%) -> not triggered
        rep_under = sr.summarize_smoke_run(step_audit_rows=[], lesson_rows=_build_96(27, 1), expected_steps=3)
        self.assertEqual(rep_under["gating"]["judge_rejected_count"], 27)
        self.assertEqual(rep_under["gating"]["student_unclosed_tag_count"], 1)
        self.assertEqual(rep_under["gating"]["total_rejected_count"], 28)
        self.assertFalse(rep_under["gating"]["reject_rate_stop_triggered"])

        # smoke_output --progress emits student_unclosed_tag_lessons without leaking source_id or text
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "smoke_v10_20261228_180000"
            (run_dir / "transcripts").mkdir(parents=True)
            rows = _build_96(2, 1)
            (run_dir / "transcripts" / "t074_lessons.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            (run_dir / "t074_step_audit.jsonl").write_text(
                '{"event":"step_update_audit","step":1}\n', encoding="utf-8"
            )
            (run_dir.with_name(run_dir.name + "_launcher.log")).write_text("running\n", encoding="utf-8")
            lines = []
            rc = so.progress(Path(td), run_dir, lines.append)
            self.assertEqual(rc, 0)
            out = "\n".join(lines)
            self.assertIn("lessons_done: 96/96", out)
            self.assertIn("student_unclosed_tag_lessons: 1", out)
            self.assertNotIn("SECRET_Q_", out)

if __name__ == "__main__":
    unittest.main()
