"""T-077 Stage 3 entry unit tests (0 GPU, CPU only, covers all 5 Stage 3 entry conditions)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import importlib.util
import sys
import types

if importlib.util.find_spec("eduardo") is None:
    _edu = types.ModuleType("eduardo")
    _edu_metrics = types.ModuleType("eduardo.metrics")
    _edu_corr = types.ModuleType("eduardo.metrics.correctness")
    _edu_utils = types.ModuleType("eduardo.utils")
    _edu_utils.grade_math_answer = lambda *a, **kw: False
    _edu_utils.strip_teacher_controls = lambda s: s
    _edu_utils.call_openai_with_retries = None
    _edu_utils.get_async_openai_client = None
    _edu_utils.get_concurrency_semaphore = None
    _edu_jq = types.ModuleType("eduardo.metrics.judge_quality")
    _edu_metrics.correctness = _edu_corr
    _edu_metrics.judge_quality = _edu_jq
    sys.modules["eduardo.metrics.judge_quality"] = _edu_jq
    _edu.metrics = _edu_metrics
    _edu_rf = types.ModuleType("eduardo.reward_function")
    _edu.utils = _edu_utils
    _edu.reward_function = _edu_rf
    sys.modules["eduardo.reward_function"] = _edu_rf
    sys.modules["eduardo"] = _edu
    sys.modules["eduardo.metrics"] = _edu_metrics
    sys.modules["eduardo.metrics.correctness"] = _edu_corr
    sys.modules["eduardo.utils"] = _edu_utils

from training.t077_state_sft.stage3_runner import SimpleVariant, compute_weighted_norm_reward
from training.t077_state_sft.eval_a7_b3_dev100 import (
    build_interleaved_schedule,
    summarize_a7_vs_b3,
)
from training.t077_state_sft.stage3_runner import (
    assert_a7_b3_config_parity,
    build_and_assert_a7_b3_arm_configs,
    compute_gw_via_simple_reward,
    verify_or_remerge_arm_weight,
    verify_t070_a7_gw_parity,
)
from training.t077_state_sft.train_b3_27b import sha256_dir_manifest
from training.t077_state_sft.verify_v4_data_lock import sha256_file


class TestStage3WeightLocksAndRemerge(unittest.TestCase):
    def test_verify_present_remerge_on_missing_and_refuse_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "base"
            adapter_dir = root / "b3_adapter_backup"
            merged_dir = root / "b3_merged"
            base_dir.mkdir()
            adapter_dir.mkdir()
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"b3_adapter_bytes")
            exp_adapter = sha256_file(adapter_dir / "adapter_model.safetensors")

            # Prepare expected merged shard content via mock remerge_fn
            def _fake_remerge(_base: Path, _ad: Path, dst: Path) -> int:
                dst.mkdir(parents=True, exist_ok=True)
                (dst / "model-00001-of-00002.safetensors").write_bytes(b"shard1_exact")
                (dst / "model-00002-of-00002.safetensors").write_bytes(b"shard2_exact")
                (dst / "config.json").write_text('{"ok": true}', encoding="utf-8")
                return 0

            # Compute expected hashes from a reference dir
            ref_dir = root / "ref_merged"
            _fake_remerge(base_dir, adapter_dir, ref_dir)
            exp_shards = {
                "model-00001-of-00002.safetensors": sha256_file(ref_dir / "model-00001-of-00002.safetensors"),
                "model-00002-of-00002.safetensors": sha256_file(ref_dir / "model-00002-of-00002.safetensors"),
            }
            exp_manifest = sha256_dir_manifest(ref_dir)["manifest_sha256"]

            # 1. Missing merged_dir + allow_remerge=True -> re-merges and passes!
            r1 = verify_or_remerge_arm_weight(
                arm_id="B3",
                merged_dir=merged_dir,
                adapter_dir=adapter_dir,
                base_model_dir=base_dir,
                expected_adapter_sha256=exp_adapter,
                expected_shards=exp_shards,
                expected_manifest_sha256=exp_manifest,
                allow_remerge=True,
                remerge_fn=_fake_remerge,
            )
            self.assertTrue(r1["ok"])
            self.assertTrue(r1["remerged"])
            self.assertEqual(r1["manifest_sha256"], exp_manifest)

            # 2. Second call with present merged_dir -> passes without remerge
            r2 = verify_or_remerge_arm_weight(
                arm_id="B3",
                merged_dir=merged_dir,
                adapter_dir=adapter_dir,
                base_model_dir=base_dir,
                expected_adapter_sha256=exp_adapter,
                expected_shards=exp_shards,
                expected_manifest_sha256=exp_manifest,
                allow_remerge=True,
                remerge_fn=_fake_remerge,
            )
            self.assertTrue(r2["ok"])
            self.assertFalse(r2["remerged"])

            # 3. Post-remerge hash mismatch MUST refuse!
            bad_dir = root / "b3_bad_remerge"

            def _bad_remerge(_base: Path, _ad: Path, dst: Path) -> int:
                dst.mkdir(parents=True, exist_ok=True)
                (dst / "model-00001-of-00002.safetensors").write_bytes(b"WRONG_BYTES")
                (dst / "model-00002-of-00002.safetensors").write_bytes(b"shard2_exact")
                (dst / "config.json").write_text('{"ok": true}', encoding="utf-8")
                return 0

            with self.assertRaises(ValueError):
                verify_or_remerge_arm_weight(
                    arm_id="B3",
                    merged_dir=bad_dir,
                    adapter_dir=adapter_dir,
                    base_model_dir=base_dir,
                    expected_adapter_sha256=exp_adapter,
                    expected_shards=exp_shards,
                    expected_manifest_sha256=exp_manifest,
                    allow_remerge=True,
                    remerge_fn=_bad_remerge,
                )

            # 4. Tampered /data adapter backup MUST refuse!
            with self.assertRaises(ValueError):
                verify_or_remerge_arm_weight(
                    arm_id="B3",
                    merged_dir=merged_dir,
                    adapter_dir=adapter_dir,
                    base_model_dir=base_dir,
                    expected_adapter_sha256="0" * 64,
                    expected_shards=exp_shards,
                    expected_manifest_sha256=exp_manifest,
                )


class TestStage3ConfigParityAndGWParity(unittest.TestCase):
    def test_two_arm_config_byte_exact_parity_and_rejection(self) -> None:
        tmpl = "You are a helpful math tutor.\nProblem: {problem}"
        cfgs = build_and_assert_a7_b3_arm_configs(
            teacher_prompt_template=tmpl,
            a7_model_path="/dev/shm/a7",
            b3_model_path="/dev/shm/b3",
            a7_endpoint="http://127.0.0.1:8001/v1",
            b3_endpoint="http://127.0.0.1:8002/v1",
            a7_weight_sha256="a7_hash",
            b3_weight_sha256="b3_hash",
        )
        p = assert_a7_b3_config_parity(cfgs)
        self.assertTrue(p["parity_ok"])

        # 1-char difference in B3 prompt MUST be rejected
        bad = {k: dict(v) for k, v in cfgs.items()}
        bad["B3"]["system_prompt_template"] = tmpl + " "
        with self.assertRaises(ValueError):
            assert_a7_b3_config_parity(bad)

        # Protocol addon marker in prompt MUST be rejected
        with self.assertRaises(ValueError):
            build_and_assert_a7_b3_arm_configs(
                teacher_prompt_template=tmpl + "\n<cs_bsp_protocol>",
                a7_model_path="/dev/shm/a7",
                b3_model_path="/dev/shm/b3",
                a7_endpoint="http://127.0.0.1:8001/v1",
                b3_endpoint="http://127.0.0.1:8002/v1",
                a7_weight_sha256="a7_hash",
                b3_weight_sha256="b3_hash",
            )

    def test_gw_bit_exact_with_simple_reward_and_t070_parity(self) -> None:
        # Multi-tier synthetic A7 dialogue records scored directly by simple_reward.compute_weighted_norm_reward
        cases = [
            (
                [{"p_pre": 0.25, "tier": "easy"}, {"p_pre": 0.125, "tier": "hard"}],
                [0.75, 0.5],
            ),
            (
                [{"p_pre": 0.0, "tier": "hard"}, {"p_pre": 1.0, "tier": "easy"}],
                [0.5, 1.0],
            ),
            (
                [{"p_pre": 0.5, "tier": "moderate"}],
                [0.25],
            ),
        ]
        stored_records: list[dict[str, Any]] = []
        for idx, (vs, posts) in enumerate(cases):
            svs = [
                SimpleVariant(
                    variant_id=f"v{j}",
                    problem="",
                    answer="",
                    p_pre=float(v["p_pre"]),
                    n_correct_hybrid=int(round(float(v["p_pre"]) * 16.0)),
                )
                for j, v in enumerate(vs)
            ]
            ref = compute_weighted_norm_reward(
                variants=svs, per_variant_p_post=posts, u=0.0, no_leak="OK", teaching="OK"
            )
            got = compute_gw_via_simple_reward(variants=vs, per_variant_p_post=posts)
            self.assertEqual(float(got["g_over_w"]), float(ref["g_over_w"]))
            stored_records.append(
                {
                    "arm_id": "A7",
                    "source_id": f"dev_{idx:03d}",
                    "wnorm_g_over_w": float(ref["g_over_w"]),
                    "per_variant_details": [
                        {"p_pre": v["p_pre"], "tier": v["tier"], "p_post": pp}
                        for v, pp in zip(vs, posts)
                    ],
                }
            )

        parity_ok = verify_t070_a7_gw_parity(stored_records)
        self.assertTrue(parity_ok["ok"])
        self.assertEqual(parity_ok["n_checked"], 3)
        self.assertEqual(parity_ok["max_abs_diff"], 0.0)

        # Tampered stored G/W (e.g. from hand-rolled bug) MUST fail parity check!
        tampered = [dict(r) for r in stored_records]
        tampered[0]["wnorm_g_over_w"] = float(tampered[0]["wnorm_g_over_w"]) + 1e-4
        parity_bad = verify_t070_a7_gw_parity(tampered)
        self.assertFalse(parity_bad["ok"])
        self.assertEqual(parity_bad["n_mismatches"], 1)

    def test_preregistered_descriptive_metrics_and_denominators(self) -> None:
        sids = ["p0", "p1", "p2"]
        sched = build_interleaved_schedule(sids, dialogues_per_problem=1)
        recs: list[dict[str, Any]] = []
        for s in sched:
            is_a7 = s["arm_id"] == "A7"
            recs.append(
                {
                    "arm_id": s["arm_id"],
                    "source_id": s["source_id"],
                    "dialogue_idx": s["dialogue_idx"],
                    "tiered_gw": 0.30 if is_a7 else 0.20,
                    "eduardo_g": 0.25 if is_a7 else 0.15,
                    "ever_solved": True,
                    "hit_max_turns": False,
                    "stopped_by_token_budget": False,
                    "tutor_turns": 2,
                    "blanked_turns": 0,
                    "no_leak": "OK",
                    "teaching": "OK",
                    "thinking_tokens": 300 if is_a7 else 100,
                    "visible_tokens": 120,
                    "prompt_tokens": 900,
                    "completion_tokens": 420 if is_a7 else 220,
                    "token_count_source": "native",
                    "messages": [
                        {
                            "role": "assistant",
                            "content": (
                                "step1\n[Spine] a\n[State] b\n[Phase] PHASE_1_ALIGN\n[Plan] c\n</think>\n\nHi"
                                if is_a7
                                else "</think>\n\nHi"
                            ),
                        },
                        {"role": "assistant", "content": "ok\n</think>\n\nDone <end_of_conversation>"},
                    ],
                }
            )
        summary = summarize_a7_vs_b3(recs, expected_schedule=sched, n_bootstrap=200, seed=42)
        self.assertTrue(summary["reconciliation"]["ok"])
        self.assertAlmostEqual(summary["paired_contrasts"]["A7_minus_B3_tiered_gw"]["point_pp"], 10.0, places=2)
        # Empty-think turn rate explicitly reported with turn_denominator
        self.assertEqual(summary["arms"]["B3"]["spontaneous_state"]["turn_denominator"], 6)
        self.assertEqual(summary["arms"]["B3"]["spontaneous_state"]["empty_think_turn_count"], 3)
        self.assertAlmostEqual(summary["arms"]["B3"]["spontaneous_state"]["empty_think_turn_rate"], 0.5)
        self.assertEqual(summary["arms"]["A7"]["spontaneous_state"]["empty_think_turn_count"], 0)
        # Spontaneous 4-line state rates explicitly reported with denominators
        self.assertAlmostEqual(summary["arms"]["A7"]["spontaneous_state"]["all4_state_turn_rate"], 0.5)
        self.assertAlmostEqual(summary["arms"]["A7"]["spontaneous_state"]["dialogue_all4_state_rate"], 1.0)
        self.assertAlmostEqual(summary["arms"]["B3"]["spontaneous_state"]["all4_state_turn_rate"], 0.0)




class TestStage3ShellGuardsAndAntiTestLeak(unittest.TestCase):
    def test_sanctioned_simple_reward_file_origin(self) -> None:
        fname = compute_weighted_norm_reward.__code__.co_filename.replace("\\", "/")
        self.assertTrue(
            fname.endswith("training/routeA_reward/simple_reward.py"),
            f"unexpected origin: {fname}",
        )

    def test_stage3_shell_rejects_invalid_mode_and_no_testset_path(self) -> None:
        import subprocess
        sh = Path(__file__).resolve().parent / "run_stage3_eval.sh"
        res = subprocess.run(
            ["bash", str(sh), "--mode", "invalid_mode"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("must pass --mode smoke or --mode full", res.stdout + res.stderr)
        runner_src = (Path(__file__).resolve().parent / "stage3_runner.py").read_text(encoding="utf-8")
        for forbidden in ("test_500", "test500_v", "test_set_parquet", "testset"):
            self.assertNotIn(forbidden, runner_src.lower())


if __name__ == "__main__":
    unittest.main()
