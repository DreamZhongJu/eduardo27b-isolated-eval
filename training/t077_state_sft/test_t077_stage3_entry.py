"""T-077 Stage 3 entry unit tests (0 GPU, CPU only, covers all 5 Stage 3 entry conditions)."""
from __future__ import annotations

import json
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

    def _make_real_prob_and_records(self, n_records: int, *, include_outcomes: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

        probs: dict[str, Any] = {}
        recs: list[dict[str, Any]] = []
        # 3 distinct realistic Dev-100 problem templates (3 variants with distinct generation tiers: easier/nearby/harder)
        templates = [
            (
                [
                    {"variant_id": "v1", "problem": "p1", "answer": "1", "p_pre": 12 / 16.0, "n_correct_hybrid": 12, "b": -1.0, "generation_tier": "easier", "pretest_tier": "easy", "gen_tier_3band": "easy"},
                    {"variant_id": "v2", "problem": "p2", "answer": "2", "p_pre": 6 / 16.0, "n_correct_hybrid": 6, "b": 0.5, "generation_tier": "nearby", "pretest_tier": "moderate", "gen_tier_3band": "moderate"},
                    {"variant_id": "v3", "problem": "p3", "answer": "3", "p_pre": 2 / 16.0, "n_correct_hybrid": 2, "b": 1.8, "generation_tier": "harder", "pretest_tier": "hard", "gen_tier_3band": "hard"},
                ],
                # alloc for 3 variants: lowest p_pre (v3) gets 6, v1 gets 5, v2 gets 5
                [(5, 4), (5, 3), (6, 3)],
            ),
            (
                [
                    {"variant_id": "v1", "problem": "p1", "answer": "1", "p_pre": 0.0, "n_correct_hybrid": 0, "b": 3.5, "generation_tier": "harder", "pretest_tier": "hard", "gen_tier_3band": "hard"},
                    {"variant_id": "v2", "problem": "p2", "answer": "2", "p_pre": 1.0, "n_correct_hybrid": 16, "b": -3.5, "generation_tier": "easier", "pretest_tier": "easy", "gen_tier_3band": "easy"},
                ],
                [(8, 4), (8, 8)],
            ),
            (
                [
                    {"variant_id": "v1", "problem": "p1", "answer": "1", "p_pre": 8 / 16.0, "n_correct_hybrid": 8, "b": 0.0, "generation_tier": "nearby", "pretest_tier": "moderate", "gen_tier_3band": "moderate"},
                ],
                [(16, 4)],
            ),
        ]
        for idx in range(n_records):
            vars_tpl, pairs = templates[idx % len(templates)]
            sid = f"dev_{idx:03d}"
            prob = {"source_id": sid, "problem": "orig", "answer": "0", "selfbuilt_variants": [dict(v) for v in vars_tpl]}
            probs[sid] = prob
            post_sb = {"variants": [{"n_scored": ns, "n_correct": nc} for ns, nc in pairs]}
            scored = score_dialogue_t051_parity(prob, post_sb, None)
            rec: dict[str, Any] = {
                "arm_id": "CS-BSP-27B-SFT",
                "source_id": sid,
                "dialogue_idx": 0,
                **scored,
            }
            if include_outcomes:
                rec["per_variant_outcomes"] = [[1] * nc + [0] * (ns - nc) for ns, nc in pairs]
            recs.append(rec)
        return probs, recs

    def test_gw_bit_exact_with_simple_reward_and_t070_parity(self) -> None:
        # 1. Real per_variant_outcomes schema: positive (50 records), tampered negative, and <50 count negative
        probs_out, recs_out = self._make_real_prob_and_records(50, include_outcomes=True)
        parity_ok = verify_t070_a7_gw_parity(recs_out, problems_by_source_id=probs_out, min_checked=50, max_records=100)
        self.assertTrue(parity_ok["ok"])
        self.assertEqual(parity_ok["n_checked"], 50)
        self.assertEqual(parity_ok["n_mismatches"], 0)
        self.assertLessEqual(parity_ok["max_abs_diff"], 1e-12)
        self.assertEqual(parity_ok["source_modes"], {"per_variant_outcomes": 50})
        self.assertEqual(parity_ok["scorer"], "training.cs_bsp_t052.eval_dev100_4b.score_dialogue_t051_parity")

        tampered_out = [dict(r) for r in recs_out]
        tampered_out[0]["wnorm_g_over_w"] = float(tampered_out[0]["wnorm_g_over_w"]) + 1e-4
        parity_bad = verify_t070_a7_gw_parity(tampered_out, problems_by_source_id=probs_out, min_checked=50, max_records=100)
        self.assertFalse(parity_bad["ok"])
        self.assertEqual(parity_bad["n_mismatches"], 1)

        parity_short = verify_t070_a7_gw_parity(recs_out[:49], problems_by_source_id=probs_out, min_checked=50, max_records=100)
        self.assertFalse(parity_short["ok"])
        self.assertEqual(parity_short["n_checked"], 49)

        # 2. Real T-053 dev100_27b_eval.jsonl schema (tier_gw_groups without per_variant_outcomes): positive + tampered negative
        probs_t53, recs_t53 = self._make_real_prob_and_records(50, include_outcomes=False)
        parity_t53_ok = verify_t070_a7_gw_parity(recs_t53, problems_by_source_id=probs_t53, min_checked=50, max_records=100)
        self.assertTrue(parity_t53_ok["ok"])
        self.assertEqual(parity_t53_ok["n_checked"], 50)
        self.assertEqual(parity_t53_ok["n_mismatches"], 0)
        self.assertLessEqual(parity_t53_ok["max_abs_diff"], 1e-12)
        self.assertEqual(parity_t53_ok["source_modes"], {"tier_gw_groups_singleton_exact": 50})

        tampered_t53 = [dict(r) for r in recs_t53]
        tampered_t53[0]["wnorm_g_over_w"] = float(tampered_t53[0]["wnorm_g_over_w"]) + 1e-4
        parity_t53_bad = verify_t070_a7_gw_parity(tampered_t53, problems_by_source_id=probs_t53, min_checked=50, max_records=100)
        self.assertFalse(parity_t53_bad["ok"])
        self.assertEqual(parity_t53_bad["n_mismatches"], 1)

    def test_preflight_exits_2_on_missing_a7_jsonl(self) -> None:
        import argparse
        from unittest.mock import patch
        from training.t077_state_sft import stage3_runner as sr

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            llama_dir = root / "llama"
            llama_dir.mkdir()
            (llama_dir / "config.json").write_text("{}", encoding="utf-8")
            fake_args = argparse.Namespace(
                base=str(root),
                base_model=str(root / "base"),
                base_manifest_lock="",
                a7_merged_dir=str(root / "a7m"),
                a7_adapter_dir=str(root / "a7a"),
                b3_merged_dir=str(root / "b3m"),
                b3_adapter_dir=str(root / "b3a"),
                qwen4_dir=str(root / "q4"),
                student_dir=str(llama_dir),
                pretest_ckpt=str(root / "pretest.jsonl"),
                expect_pretest_keys=278,
                t070_a7_jsonl=str(root / "nonexistent_dev100_27b_eval.jsonl"),
                allow_remerge=False,
                out_json="",
            )
            fake_pretest = {(f"s{i}", "v1"): {"n_scored": 16, "n_correct_hybrid": 8} for i in range(278)}
            import contextlib
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(sr, "verify_base_model_and_lock", return_value={"manifest_sha256": sr.LOCKED_BASE_MANIFEST_SHA256}))
                stack.enter_context(patch.object(sr, "sha256_file", return_value=sr.LOCKED_LLAMA8B_CONFIG_SHA256))
                stack.enter_context(patch("training.t070_csbsp_supplement.live_rollout.verify_qwen4_weight_lock", return_value={"qwen4_ok": True}))
                stack.enter_context(patch.object(sr, "verify_or_remerge_arm_weight", side_effect=[{"manifest_sha256": "a7_sha"}, {"manifest_sha256": "b3_sha"}]))
                stack.enter_context(patch("training.t049_test_sw.pretest.load_pretest_ckpt", return_value=fake_pretest))
                rc = sr._cmd_preflight(fake_args)
            self.assertEqual(rc, 2)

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
    def test_live_eval_imports_and_fair27b_spec_wiring(self) -> None:
        from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
        from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
        from training.cs_bsp_t052.batch_n_clients import (
            Qwen4BatchedGateJudge,
            evaluate_student_variants_batched,
            load_author_student_prompt_template,
            to_visible_judge_messages,
        )
        from training.cs_bsp_t052.eval_dev100_4b import (
            _seed_t051_author_lookup_cache,
            attach_t051_pretest_strict,
            score_dialogue_t051_parity,
        )
        from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
        from training.cs_bsp_t053.eval_dev100_27b import Fair27BArmSpec, rollout_27b_dialogue
        from training.routeA_reward.stage2_dev_sim import STUDENT_OPENING_TEMPLATE
        from training.t070_csbsp_supplement.stats import ArmModeFailureTracker

        tmpl, tsha = load_author_teacher_prompt_template()
        stmpl, ssha = load_author_student_prompt_template()
        spec = Fair27BArmSpec(
            arm_id="A7",
            display_name="A7",
            model_path="/tmp/a7",
            tokenizer_path="/tmp/base",
            api_base="http://127.0.0.1:8001/v1",
            served_model_name="tutor-a7",
            tutor_family="qwen36_27b",
            system_prompt_template=tmpl,
            system_prompt_sha256=tsha,
            student_prompt_template=stmpl,
            student_prompt_sha256=ssha,
            student_opening_template=STUDENT_OPENING_TEMPLATE,
            history_think="keep",
            enable_thinking=True,
            temperature=0.6,
            top_p=0.95,
            max_user_turns=10,
            max_tokens_per_turn=4192,
            max_response_length=16384,
            student_posttest_k=16,
            student_posttest_chunk_n=8,
            omit_teacher_turns=True,
            gate_num_votes=3,
            gate_batch_n=True,
        )
        self.assertEqual(spec.max_tokens_per_turn, 4192)
        self.assertEqual(spec.max_response_length, 16384)
        self.assertTrue(callable(load_t051_dev100_dataset))
        self.assertTrue(callable(attach_t051_pretest_strict))
        self.assertTrue(callable(score_dialogue_t051_parity))
        self.assertTrue(callable(rollout_27b_dialogue))
        self.assertTrue(callable(evaluate_student_variants_batched))
        self.assertTrue(callable(to_visible_judge_messages))
        self.assertTrue(callable(_seed_t051_author_lookup_cache))
        self.assertIsNotNone(Qwen4HybridGrader)
        self.assertIsNotNone(Qwen4BatchedGateJudge)
        self.assertIsNotNone(load_verified_author_gate_prompts)
        self.assertIsNotNone(ArmModeFailureTracker)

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




class TestStage3RecordSummaryAndFieldCheckV13(unittest.TestCase):
    """Inbox #16 (kit-v13): real rollout_27b_dialogue return structure positive & negative tests."""

    def _build_fixture(self):
        from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity
        from training.t077_state_sft.stage3_runner import (
            build_final_tech_failure_gate,
            build_stage3_dialogue_record,
            verify_stage3_field_check,
        )

        sids = ["dev_001", "dev_002", "dev_003"]
        sched = build_interleaved_schedule(sids, dialogues_per_problem=1)
        probs = {
            sid: {
                "source_id": sid,
                "problem": f"prob {sid}",
                "answer": "42",
                "selfbuilt_variants": [
                    {"variant_id": "v1", "problem": "p1", "answer": "1", "p_pre": 0.25, "n_correct_hybrid": 4, "b": 1.0, "generation_tier": "harder", "pretest_tier": "hard", "gen_tier_3band": "hard"},
                    {"variant_id": "v2", "problem": "p2", "answer": "2", "p_pre": 0.75, "n_correct_hybrid": 12, "b": -1.0, "generation_tier": "easier", "pretest_tier": "easy", "gen_tier_3band": "easy"},
                ],
                "author_variant": {"variant_id": "author_transfer", "problem": "ap", "answer": "9", "p_pre": 0.5, "n_correct_hybrid": 8, "b": 0.0},
            }
            for sid in sids
        }
        # 3 distinct realistic rollout_27b_dialogue return shapes: normal EOC, hit_10, token_budget
        roll_templates = {
            "dev_001": {
                "messages": [
                    {"role": "assistant", "content": "step\n[Spine] s\n[State] st\n[Phase] PHASE_1_ALIGN\n[Plan] pl\n</think>\n\nHi"},
                    {"role": "user", "content": "ok 42"},
                    {"role": "assistant", "content": "good\n</think>\n\nDone <end_of_conversation>"},
                ],
                "tutor_turns": 2,
                "teacher_turns": 2,
                "student_turns": 1,
                "blanked_turns": 0,
                "eoc_used": True,
                "truncated_seq": False,
                "finish_reason": "end_of_conversation",
                "conversation_tokens_final": 1200,
                "ever_solved": True,
                "solved_turn": 2,
                "worked_boxed_correct": True,
                "hit_10": False,
                "hit_max_turns": False,
                "thinking_tokens_total": 300,
                "visible_tokens_total": 120,
                "calls": 10,
                "failures": 0,
            },
            "dev_002": {
                "messages": [
                    {"role": "assistant", "content": "</think>\n\nTry step 1"},
                    {"role": "user", "content": "hmm"},
                ],
                "tutor_turns": 11,
                "teacher_turns": 11,
                "student_turns": 10,
                "blanked_turns": 0,
                "eoc_used": False,
                "truncated_seq": False,
                "finish_reason": "max_teacher_turns",
                "conversation_tokens_final": 8400,
                "ever_solved": False,
                "solved_turn": None,
                "worked_boxed_correct": False,
                "hit_10": True,
                "hit_max_turns": True,
                "thinking_tokens_total": 2400,
                "visible_tokens_total": 900,
                "calls": 21,
                "failures": 0,
            },
            "dev_003": {
                "messages": [
                    {"role": "assistant", "content": "long\n</think>\n\nLet us continue"},
                    {"role": "user", "content": "ok"},
                ],
                "tutor_turns": 5,
                "teacher_turns": 5,
                "student_turns": 4,
                "blanked_turns": 0,
                "eoc_used": False,
                "truncated_seq": True,
                "finish_reason": "token_budget",
                "conversation_tokens_final": 16400,
                "ever_solved": False,
                "solved_turn": None,
                "worked_boxed_correct": False,
                "hit_10": False,
                "hit_max_turns": False,
                "thinking_tokens_total": 14000,
                "visible_tokens_total": 2400,
                "calls": 15,
                "failures": 0,
            },
        }
        recs = []
        for idx, s in enumerate(sched):
            arm = s["arm_id"]
            sid = s["source_id"]
            prob = probs[sid]
            roll = dict(roll_templates[sid])
            post_sb = {"variants": [{"n_scored": 8, "n_correct": 6 if arm == "A7" else 4}, {"n_scored": 8, "n_correct": 7}]}
            post_auth = {"variants": [{"n_scored": 16, "n_correct": 12 if arm == "A7" else 10}]}
            gate = {"no_leak": "OK", "teaching": "OK"}
            scores = score_dialogue_t051_parity(prob, post_sb, post_auth)
            rec = build_stage3_dialogue_record(
                arm_id=arm,
                sid=sid,
                d_idx=0,
                cache_key=f"ck_{arm}_{sid}",
                prob=prob,
                roll=roll,
                post_sb=post_sb,
                post_auth=post_auth,
                gate=gate,
                scores=scores,
                tok_est={"thinking_tokens": roll["thinking_tokens_total"], "visible_tokens": roll["visible_tokens_total"]},
                calls_n=80 + idx,
                fails_n=0,
            )
            recs.append(rec)
        return sched, recs, build_final_tech_failure_gate, verify_stage3_field_check

    def test_v13_real_rollout_record_summary_and_field_check_pass(self) -> None:
        sched, recs, build_final_tech_failure_gate, verify_stage3_field_check = self._build_fixture()
        summary = summarize_a7_vs_b3(recs, expected_schedule=sched, n_bootstrap=200, seed=42)
        summary["tech_failure_gate"] = build_final_tech_failure_gate(recs)
        fc = verify_stage3_field_check(recs, summary, expected_count=len(sched))
        self.assertTrue(fc["ok"], f"field check failed: {fc}")
        self.assertEqual(fc["n_null_in_summary"], 0)
        self.assertEqual(fc["gate_calls_sum"], sum(r["calls"] for r in recs))
        for arm in ("A7", "B3"):
            proc = summary["arms"][arm]["process"]
            self.assertEqual(proc["hit_10_count"], 1)
            self.assertEqual(proc["token_budget_stop_count"], 1)
            self.assertEqual(proc["limit_union_count"], 2)
            outc = summary["arms"][arm]["outcomes"]
            for k in ("tiered_pre_mean", "tiered_post_mean", "eduardo_pre_mean", "eduardo_post_mean"):
                self.assertIsNotNone(outc[k])
        by_sid = {(r["arm_id"], r["source_id"]): r for r in recs}
        self.assertEqual(by_sid[("A7", "dev_003")]["finish_reason"], "token_budget")
        self.assertTrue(by_sid[("A7", "dev_003")]["truncated_seq"])
        self.assertTrue(by_sid[("A7", "dev_003")]["stopped_by_token_budget"])
        self.assertEqual(by_sid[("A7", "dev_002")]["teacher_turns"], 11)
        self.assertTrue(by_sid[("A7", "dev_002")]["hit_10"])
        self.assertEqual(len(by_sid[("A7", "dev_001")]["per_variant_outcomes"]), 2)

    def test_v13_field_check_rejects_null_fields_fake_zero_and_call_mismatch(self) -> None:
        sched, recs, build_final_tech_failure_gate, verify_stage3_field_check = self._build_fixture()
        summary = summarize_a7_vs_b3(recs, expected_schedule=sched, n_bootstrap=200, seed=42)
        summary["tech_failure_gate"] = build_final_tech_failure_gate(recs)

        bad_recs = [dict(r) for r in recs]
        for r in bad_recs:
            if r["source_id"] == "dev_003":
                r["stopped_by_token_budget"] = False
        fc1 = verify_stage3_field_check(bad_recs, summary, expected_count=len(sched))
        self.assertFalse(fc1["ok"])
        self.assertTrue(any("stopped_by_token_budget" in e for e in fc1["errors"]))

        bad_recs2 = [dict(r) for r in recs]
        bad_recs2[0]["finish_reason"] = None
        bad_sum = json.loads(json.dumps(summary))
        bad_sum["arms"]["A7"]["outcomes"]["tiered_pre_mean"] = None
        fc2 = verify_stage3_field_check(bad_recs2, bad_sum, expected_count=len(sched))
        self.assertFalse(fc2["ok"])
        self.assertTrue(any("finish_reason" in e for e in fc2["errors"]))
        self.assertTrue(any("tiered_pre_mean" in e for e in fc2["errors"]))

        bad_sum3 = json.loads(json.dumps(summary))
        bad_sum3["tech_failure_gate"]["by_arm"]["A7:eval"]["calls"] = 0
        fc3 = verify_stage3_field_check(recs, bad_sum3, expected_count=len(sched))
        self.assertFalse(fc3["ok"])
        self.assertTrue(any("tech_failure_gate_calls_mismatch" in e for e in fc3["errors"]))


if __name__ == "__main__":
    unittest.main()
