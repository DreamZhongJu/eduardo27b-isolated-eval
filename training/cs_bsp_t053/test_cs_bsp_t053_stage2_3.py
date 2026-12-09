"""Unit tests for T-053 Stage 2+3 (Inbox item 7.5).

Covers:
  1. First-2-step NaN/Inf/divergence fail-fast, cosine warmup LR, length-bucketed epoch/val plans.
  2. CPU static merge Gate A (exact 15 mtp.* removal, 333 visual keys intact, non-LoRA byte-exact,
     LoRA updated, zero NaN/Inf; rejects non-mtp missing, 1-byte non-LoRA tamper, NaN, missing visual).
  3. 16-prompt held-out val ratio Gate B (distinct problem selection, absolute & relative stop rules).
  4. Same-batch CS-BSP-27B-SFT + C7_edu27b fairness parity, Stage 3 pass gate, Stage 1 C3_think split.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from training.cs_bsp_t053.eval_dev100_27b import (
    Fair27BArmSpec,
    analyze_c3_think_budget_split,
    assert_fair_27b_specs_parity,
    build_fair_27b_specs,
    evaluate_stage3_pass_gate,
)
from training.cs_bsp_t053.sft_train_27b import (
    build_epoch_step_plan,
    build_val_micro_plan,
    check_early_step_health,
    compute_cosine_lr,
)
from training.cs_bsp_t053.stage2_merge_gates import (
    evaluate_gate_b_ratio,
    resolve_lora_weight_keys,
    select_val16_prompts,
    verify_merged_safetensors_static,
)


class Stage2TrainUtilTests(unittest.TestCase):
    def test_early_step_fail_fast(self):
        # Healthy early steps pass
        check_early_step_health(opt_step=1, loss=0.45, grad_norm=1.2)
        check_early_step_health(opt_step=2, loss=0.38, grad_norm=0.9)
        # NaN / Inf always abort (even after step 2)
        with self.assertRaises(RuntimeError):
            check_early_step_health(opt_step=1, loss=float("nan"), grad_norm=1.0)
        with self.assertRaises(RuntimeError):
            check_early_step_health(opt_step=2, loss=0.5, grad_norm=float("inf"))
        with self.assertRaises(RuntimeError):
            check_early_step_health(opt_step=50, loss=float("nan"), grad_norm=1.0)
        # Abnormal divergence on step 1-2 aborts
        with self.assertRaises(RuntimeError):
            check_early_step_health(opt_step=1, loss=12.5, grad_norm=1.0)
        with self.assertRaises(RuntimeError):
            check_early_step_health(opt_step=2, loss=0.5, grad_norm=150.0)

    def test_cosine_lr_warmup_and_decay(self):
        lr0 = compute_cosine_lr(0, total_steps=100, warmup_steps=10, base_lr=2e-5)
        lr9 = compute_cosine_lr(9, total_steps=100, warmup_steps=10, base_lr=2e-5)
        lr54 = compute_cosine_lr(54, total_steps=100, warmup_steps=10, base_lr=2e-5)
        lr99 = compute_cosine_lr(99, total_steps=100, warmup_steps=10, base_lr=2e-5)
        self.assertAlmostEqual(lr0, 2e-6)
        self.assertAlmostEqual(lr9, 2e-5)
        self.assertTrue(0.0 < lr99 < lr54 < lr9)

    def test_length_bucketed_epoch_and_val_plans(self):
        exs = [{"n_total_tokens": 1000 + (i % 15) * 900} for i in range(131)]
        steps = build_epoch_step_plan(exs, world_size=8, global_batch_size=32, max_tokens_per_micro=9216, max_micro_bs=4)
        self.assertGreater(len(steps), 0)
        seen = []
        for opt_step in steps:
            for ms in opt_step:
                self.assertEqual(len(ms), 8)
                rk_lens = {len(rk) for rk in ms}
                self.assertEqual(len(rk_lens), 1)
                for rk in ms:
                    seen.extend(rk)
        # All usable examples (131 // 8 * 8 = 128) visited exactly once
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(seen), (131 // 8) * 8)

        val_lens = [1500 + i * 200 for i in range(21)]
        vplan = build_val_micro_plan(len(val_lens), world_size=8, lengths=val_lens)
        real_seen = []
        for ms in vplan:
            self.assertEqual(len(ms), 8)
            self.assertEqual(len({len(rk) for rk in ms}), 1)
            for rk in ms:
                for idx, is_real in rk:
                    if is_real:
                        real_seen.append(idx)
        self.assertEqual(sorted(real_seen), list(range(21)))


class GateAStaticMergeTests(unittest.TestCase):
    def test_resolve_lora_weight_keys_pure_python(self):
        with tempfile.TemporaryDirectory() as td:
            ad = Path(td)
            (ad / "adapter_config.json").write_text(
                json.dumps({"target_modules": ["model.language_model.layers.0.self_attn.q_proj"]}),
                encoding="utf-8",
            )
            keys = {
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.visual.blocks.0.q_proj.weight",
                "lm_head.weight",
            }
            got = resolve_lora_weight_keys(ad, keys)
            self.assertEqual(got, {"model.language_model.layers.0.self_attn.q_proj.weight"})

    def test_gate_a_full_safetensors_checks(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch or safetensors missing")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir, merged_dir, ad_dir = root / "base", root / "merged", root / "adapter"
            base_dir.mkdir(); merged_dir.mkdir(); ad_dir.mkdir()
            (ad_dir / "adapter_config.json").write_text(
                json.dumps({"target_modules": ["model.language_model.layers.0.self_attn.q_proj"]}),
                encoding="utf-8",
            )

            base_tensors = {
                "model.language_model.layers.0.self_attn.q_proj.weight": torch.ones((4, 4), dtype=torch.bfloat16),
                "model.language_model.embed_tokens.weight": torch.full((4, 4), 2.0, dtype=torch.bfloat16),
                "lm_head.weight": torch.full((4, 4), 3.0, dtype=torch.bfloat16),
            }
            for i in range(3):
                base_tensors[f"model.visual.blocks.{i}.weight"] = torch.full((2, 2), float(i), dtype=torch.bfloat16)
            for i in range(2):
                base_tensors[f"mtp.layers.{i}.weight"] = torch.zeros((2, 2), dtype=torch.bfloat16)

            merged_tensors = {
                k: v.clone() for k, v in base_tensors.items() if not k.startswith("mtp.")
            }
            merged_tensors["model.language_model.layers.0.self_attn.q_proj.weight"] += 0.25

            save_file(base_tensors, str(base_dir / "model.safetensors"))
            save_file(merged_tensors, str(merged_dir / "model.safetensors"))

            ok = verify_merged_safetensors_static(
                base_dir=base_dir,
                merged_dir=merged_dir,
                adapter_dir=ad_dir,
                expected_missing_mtp=2,
                expected_visual_keys=3,
            )
            self.assertTrue(ok["gate_a_pass"], ok)
            self.assertEqual(ok["n_missing_mtp_keys"], 2)
            self.assertEqual(ok["n_non_lora_byte_mismatches"], 0)
            self.assertEqual(ok["n_lora_changed"], 1)
            self.assertEqual(ok["n_nan_inf_tensors"], 0)

            # 1) Non-LoRA 1-tensor tamper -> FAIL
            bad1 = {k: v.clone() for k, v in merged_tensors.items()}
            bad1["lm_head.weight"][0, 0] = 99.0
            save_file(bad1, str(merged_dir / "model.safetensors"))
            r1 = verify_merged_safetensors_static(
                base_dir=base_dir, merged_dir=merged_dir, adapter_dir=ad_dir,
                expected_missing_mtp=2, expected_visual_keys=3,
            )
            self.assertFalse(r1["gate_a_pass"])
            self.assertEqual(r1["n_non_lora_byte_mismatches"], 1)

            # 2) NaN in LoRA weight -> FAIL
            bad2 = {k: v.clone() for k, v in merged_tensors.items()}
            bad2["model.language_model.layers.0.self_attn.q_proj.weight"][0, 0] = float("nan")
            save_file(bad2, str(merged_dir / "model.safetensors"))
            r2 = verify_merged_safetensors_static(
                base_dir=base_dir, merged_dir=merged_dir, adapter_dir=ad_dir,
                expected_missing_mtp=2, expected_visual_keys=3,
            )
            self.assertFalse(r2["gate_a_pass"])
            self.assertEqual(r2["n_nan_inf_tensors"], 1)

            # 3) Missing visual key -> FAIL
            bad3 = {k: v.clone() for k, v in merged_tensors.items() if k != "model.visual.blocks.2.weight"}
            save_file(bad3, str(merged_dir / "model.safetensors"))
            r3 = verify_merged_safetensors_static(
                base_dir=base_dir, merged_dir=merged_dir, adapter_dir=ad_dir,
                expected_missing_mtp=2, expected_visual_keys=3,
            )
            self.assertFalse(r3["gate_a_pass"])
            self.assertFalse(r3["checks"]["all_visual_keys_present"])
            self.assertEqual(r3["n_missing_non_mtp_keys"], 1)


class GateBVal16Tests(unittest.TestCase):
    def test_select_val16_distinct_problems(self):
        rows = [
            {"source_id": f"p{i}", "dialogue_idx": 0, "turn_num": t, "prompt_text": f"pr-{i}-{t}"}
            for i in range(20)
            for t in (1, 2)
        ]
        p1 = select_val16_prompts(rows, n_prompts=16, seed=42)
        p2 = select_val16_prompts(rows, n_prompts=16, seed=42)
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 16)
        self.assertEqual(len({r["source_id"] for r in p1}), 16)

    def test_gate_b_ratio_rules(self):
        def _mk(closed, vis=None):
            return {"n_prompts": 16, "think_closed_count": closed, "nonempty_visible_count": closed if vis is None else vis}

        # Clean pass: 15/16 vs 15/16
        self.assertTrue(evaluate_gate_b_ratio(merged_stats=_mk(15), base_stats=_mk(15))["gate_b_pass"])
        # 15/16 (1 unclosed) vs 16/16 (0 unclosed): diff=1 < 2 -> PASS
        self.assertTrue(evaluate_gate_b_ratio(merged_stats=_mk(15), base_stats=_mk(16))["gate_b_pass"])
        # 14/16 (2 unclosed) vs 16/16 (0 unclosed): >2x AND diff>=2 -> FAIL
        r_rel = evaluate_gate_b_ratio(merged_stats=_mk(14), base_stats=_mk(16))
        self.assertFalse(r_rel["gate_b_pass"])
        self.assertTrue(r_rel["fail_rel"])
        # 11/16 (5 unclosed = 31.25% > 25%) even if base also 11/16 -> FAIL abs
        r_abs = evaluate_gate_b_ratio(merged_stats=_mk(11), base_stats=_mk(11))
        self.assertFalse(r_abs["gate_b_pass"])
        self.assertTrue(r_abs["fail_abs"])
        # 0 nonempty visible -> FAIL
        self.assertFalse(evaluate_gate_b_ratio(merged_stats=_mk(16, vis=0), base_stats=_mk(16))["gate_b_pass"])


class Stage3FairnessAndPassGateTests(unittest.TestCase):
    def test_same_batch_sft_and_c7_parity(self):
        import hashlib

        tp_path = (
            Path(__file__).resolve().parents[2]
            / "evaluation" / "official" / "eduardo" / "configs" / "prompts" / "teacher_prompt.txt"
        )
        tmpl = tp_path.read_text(encoding="utf-8")
        sha = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
        specs = {
            "CS-BSP-27B-SFT": Fair27BArmSpec(
                arm_id="CS-BSP-27B-SFT",
                display_name="CS-BSP-27B-SFT",
                model_path="/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged",
                tokenizer_path="/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged",
                api_base="http://127.0.0.1:8001/v1",
                served_model_name="tutor-cs-bsp-27b-sft",
                tutor_family="cs_bsp_27b_sft",
                system_prompt_template=tmpl,
                system_prompt_sha256=sha,
                student_prompt_template="stu {problem}",
                student_prompt_sha256="stu_sha",
            ),
            "C7_edu27b": Fair27BArmSpec(
                arm_id="C7_edu27b",
                display_name="C7_edu27b",
                model_path="/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e",
                tokenizer_path="/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e",
                api_base="http://127.0.0.1:8002/v1",
                served_model_name="tutor-eduardo27b",
                tutor_family="eduardo_27b",
                system_prompt_template=tmpl,
                system_prompt_sha256=sha,
                student_prompt_template="stu {problem}",
                student_prompt_sha256="stu_sha",
            ),
        }
        assert_fair_27b_specs_parity(specs)
        self.assertEqual(specs["CS-BSP-27B-SFT"].history_think, "keep")
        self.assertEqual(specs["C7_edu27b"].history_think, "keep")
        self.assertEqual(specs["CS-BSP-27B-SFT"].max_tokens_per_turn, 4192)
        self.assertEqual(specs["CS-BSP-27B-SFT"].max_response_length, 16384)
        self.assertEqual(specs["CS-BSP-27B-SFT"].vllm_max_model_len, 32768)
        # Also verify build_fair_27b_specs end-to-end when eduardo is installed (Pro 5000)
        try:
            import eduardo  # noqa: F401
        except ImportError:
            return
        cfg = {
            k: {
                "model_path": v.model_path,
                "api_base": v.api_base,
                "served_model_name": v.served_model_name,
                "tutor_family": v.tutor_family,
            }
            for k, v in specs.items()
        }
        built = build_fair_27b_specs(arm_config=cfg)
        assert_fair_27b_specs_parity(built)

    def test_stage3_pass_gate_pass_and_fail(self):
        def _mk_summary(c7_s=0.05, c7_s_lo=0.01, c7_a=0.04, c7_a_lo=-0.01, c3_s=0.04, c3_a=0.03, blank=0.02, box=0.80):
            return {
                "full_dev100": {
                    "arms": {
                        "CS-BSP-27B-SFT": {
                            "blanked_turn_rate": blank,
                            "worked_boxed_rate": {"mean": box},
                        }
                    },
                    "paired": {
                        "CS-BSP-27B-SFT_minus_C7_edu27b": {
                            "self_all_gw": {"diff": c7_s, "ci_lo": c7_s_lo, "n_paired_problems": 100},
                            "author_all_g": {"diff": c7_a, "ci_lo": c7_a_lo, "n_paired_problems": 100},
                        },
                        "CS-BSP-27B-SFT_minus_C3_think": {
                            "self_all_gw": {"diff": c3_s, "ci_lo": 0.01, "n_paired_problems": 100},
                            "author_all_g": {"diff": c3_a, "ci_lo": 0.01, "n_paired_problems": 100},
                        },
                    },
                }
            }

        self.assertEqual(evaluate_stage3_pass_gate(_mk_summary())["verdict"], "PASS")
        self.assertEqual(evaluate_stage3_pass_gate(_mk_summary(blank=0.04))["verdict"], "FAIL")
        self.assertEqual(evaluate_stage3_pass_gate(_mk_summary(box=0.70))["verdict"], "FAIL")
        self.assertEqual(evaluate_stage3_pass_gate(_mk_summary(c7_s_lo=-0.01, c7_a_lo=-0.01))["verdict"], "FAIL")
        self.assertEqual(evaluate_stage3_pass_gate(_mk_summary(c3_a=0.015))["verdict"], "FAIL")

    def test_c3_think_budget_split(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "eval.jsonl"
            out_p = Path(td) / "split.json"
            rows = [
                {"arm_id": "C3_think", "source_id": "p1", "finish_reason": "token_budget",
                 "wnorm_valid": True, "wnorm_g": 0.2, "wnorm_w": 1.0, "author_transfer_g": 0.1,
                 "teacher_turns": 6, "blanked_teacher_turns": 1, "ever_solved": False, "conversation_tokens_final": 17000},
                {"arm_id": "C3_think", "source_id": "p2", "finish_reason": "end_of_conversation",
                 "wnorm_valid": True, "wnorm_g": 0.5, "wnorm_w": 1.0, "author_transfer_g": 0.4,
                 "teacher_turns": 5, "blanked_teacher_turns": 0, "ever_solved": True, "conversation_tokens_final": 6000},
                {"arm_id": "C7_edu27b", "source_id": "p2", "finish_reason": "end_of_conversation",
                 "wnorm_valid": True, "wnorm_g": 0.9, "wnorm_w": 1.0, "author_transfer_g": 0.9},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            res = analyze_c3_think_budget_split(p, out_json=out_p)
            self.assertEqual(res["n_total"], 2)
            self.assertEqual(res["token_budget_truncated"]["n_dialogues"], 1)
            self.assertAlmostEqual(res["token_budget_truncated"]["self_all_gw"], 0.2)
            self.assertEqual(res["not_truncated"]["n_dialogues"], 1)
            self.assertAlmostEqual(res["not_truncated"]["self_all_gw"], 0.5)
            self.assertTrue(out_p.is_file())


if __name__ == "__main__":
    unittest.main()
