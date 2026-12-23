"""T-081 Stage 0 Rework 5 (Inbox #9): Unit tests for all 5 items, including 3-stage E2E pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader, load_verified_author_gate_prompts
from training.cs_bsp_t052.batch_n_clients import Qwen4BatchedGateJudge
from training.cs_bsp_t053.stage2_merge_gates import verify_merged_safetensors_static
from training.t081_rft_r2 import (
    data_builder,
    eval_r2_dev500,
    generate_and_score,
    pro5000_cpu_preflight,
    train_r2_27b,
    weight_preflight,
)
from training.t081_rft_r2.test_t081_e2e_parity import (
    _ByteTokenizer,
    _RecordingClient,
    _qwen4_reply_fn,
    _student_reply_fn,
)

HERE = Path(__file__).resolve().parent


class _PrefixGlitchTokenizer(_ByteTokenizer):
    """Triggers a BPE boundary prefix_violation on a specific marker substring in full text."""

    def __init__(self, glitch_marker: str) -> None:
        self.glitch_marker = glitch_marker

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if self.glitch_marker in text and "</think>" in text:
            # Flip first byte ONLY when completion containing glitch_marker is concatenated
            if ids:
                ids[0] = (ids[0] + 1) % 256
        return ids


def _parse_shell_var(script_text: str, var_name: str) -> str:
    m = re.search(rf'^{re.escape(var_name)}="([^"]+)"', script_text, flags=re.MULTILINE)
    if not m:
        raise AssertionError(f"Could not find {var_name}= in launch script")
    return m.group(1)


class TestRework5All5Items(unittest.TestCase):
    def test_item1_stage2_reads_formal_stage1_verifies_sha256_and_refuses_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            formal_dir = root / "stage1_full" / "frozen"
            formal_dir.mkdir(parents=True)
            sel_p = formal_dir / "r2_sel_dialogues.jsonl"
            rand_p = formal_dir / "r2_rand_dialogues.jsonl"
            sel_p.write_text('{"source_id": "p1"}\n', encoding="utf-8")
            rand_p.write_text('{"source_id": "p1"}\n', encoding="utf-8")
            import hashlib

            sel_sha = hashlib.sha256(sel_p.read_bytes()).hexdigest()
            rand_sha = hashlib.sha256(rand_p.read_bytes()).hexdigest()
            sum_p = formal_dir / "stage1_full_summary.json"
            sum_p.write_text(
                json.dumps(
                    {
                        "mode": "full",
                        "r2_sel_dialogues_sha256": sel_sha,
                        "r2_rand_dialogues_sha256": rand_sha,
                    }
                ),
                encoding="utf-8",
            )
            ok = data_builder.verify_stage1_frozen_inputs(
                r2_sel_path=sel_p, r2_rand_path=rand_p, stage1_summary_json=sum_p
            )
            self.assertTrue(ok["ok"])

            # Tampering with r2_sel_dialogues.jsonl must fail SHA-256 check
            sel_p.write_text('{"source_id": "p1", "tampered": true}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "STAGE2_FROZEN_SHA256_MISMATCH"):
                data_builder.verify_stage1_frozen_inputs(
                    r2_sel_path=sel_p, r2_rand_path=rand_p, stage1_summary_json=sum_p
                )

            # Smoke directory MUST be refused for formal training
            smoke_dir = root / "stage1_smoke" / "frozen"
            smoke_dir.mkdir(parents=True)
            s_sel = smoke_dir / "r2_sel_dialogues.jsonl"
            s_rand = smoke_dir / "r2_rand_dialogues.jsonl"
            s_sum = smoke_dir / "stage1_smoke_summary.json"
            s_sel.write_text("{}\n", encoding="utf-8")
            s_rand.write_text("{}\n", encoding="utf-8")
            s_sum.write_text(json.dumps({"mode": "smoke"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "STAGE2_REFUSED_SMOKE_INPUT"):
                data_builder.verify_stage1_frozen_inputs(
                    r2_sel_path=s_sel, r2_rand_path=s_rand, stage1_summary_json=s_sum
                )

    def test_item2_t053_per_example_drop_preserves_segment_and_paired_problems(self) -> None:
        """Inbox #9 Item 2: one turn in R2-sel triggers prefix_violation; ONLY that turn is dropped,
        the segment is kept, and R2-sel & R2-rand still have identical problems & segments.
        """
        tok = _PrefixGlitchTokenizer(glitch_marker="GLITCH_TURN_ONLY")
        sel_rec = {
            "source_id": "p_001",
            "dialogue_idx": 0,
            "problem": "Solve 2x + 3 = 11.",
            "messages": [
                {"role": "user", "content": "Help."},
                {"role": "assistant", "content": "<think>step1</think>GLITCH_TURN_ONLY subtract 3."},
                {"role": "user", "content": "2x = 8."},
                {"role": "assistant", "content": "<think>step2</think>Now divide by 2."},
                {"role": "user", "content": "\\boxed{4}"},
                {"role": "assistant", "content": "<think>step3</think>Correct! <end_of_conversation>"},
            ],
        }
        rand_rec = {
            "source_id": "p_001",
            "dialogue_idx": 1,
            "problem": "Solve 2x + 3 = 11.",
            "messages": [
                {"role": "user", "content": "Help."},
                {"role": "assistant", "content": "<think>r1</think>Try subtracting 3."},
                {"role": "user", "content": "2x = 8."},
                {"role": "assistant", "content": "<think>r2</think>Divide both sides by 2."},
                {"role": "user", "content": "\\boxed{4}"},
                {"role": "assistant", "content": "<think>r3</think>Well done! <end_of_conversation>"},
            ],
        }
        splits = data_builder.build_paired_r2_sft_splits([sel_rec], [rand_rec], tokenizer=tok)
        comp = splits["comparison"]
        self.assertEqual(comp["n_problems"], 1)
        self.assertEqual(comp["n_segments"], 1)
        self.assertEqual(comp["r2_sel_examples"], 2)  # 3 turns - 1 dropped prefix_violation = 2 kept
        self.assertEqual(comp["r2_rand_examples"], 3)
        self.assertEqual(comp["r2_sel_examples_dropped_prefix_violation"], 1)
        self.assertEqual(comp["r2_sel_examples_dropped_total"], 1)
        self.assertEqual(comp["r2_rand_examples_dropped_total"], 0)

        # Segment with ALL turns dropped (too long) IS dropped as 0 remaining examples
        ex_empty, st_empty = data_builder.build_turn_sft_examples([rand_rec], tokenizer=tok, max_seq_len=10)
        self.assertEqual(len(ex_empty), 0)
        self.assertEqual(st_empty["n_segments_kept"], 0)
        self.assertEqual(st_empty["segments_dropped_zero_examples"], 1)
        self.assertEqual(st_empty["examples_dropped_too_long"], 3)

    def test_item3_merge_gate_qwen_base_vs_a7_base_small_weights(self) -> None:
        """Inbox #9 Item 3: tiny safetensors weights test both Qwen base (15 MTP keys missing)
        and A7 base (0 MTP keys missing) with real verify_merged_safetensors_static.
        """
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            adapter_dir = root / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"target_modules": ["q_proj"]}), encoding="utf-8"
            )

            common_base = {
                "model.layers.0.self_attn.q_proj.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
                "model.layers.0.mlp.gate_proj.weight": torch.ones((4, 4), dtype=torch.bfloat16),
                "model.visual.blocks.0.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            }
            merged_tensors = {
                "model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), 0.25, dtype=torch.bfloat16),
                "model.layers.0.mlp.gate_proj.weight": torch.ones((4, 4), dtype=torch.bfloat16),
                "model.visual.blocks.0.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            }

            # Case A: Qwen base has 15 mtp.* keys; merged drops those 15 mtp.* keys
            qwen_base_dir = root / "qwen_base"
            qwen_merged_dir = root / "qwen_merged"
            qwen_base_dir.mkdir()
            qwen_merged_dir.mkdir()
            qwen_base_tensors = dict(common_base)
            for i in range(15):
                qwen_base_tensors[f"mtp.layers.{i}.weight"] = torch.zeros((2, 2), dtype=torch.bfloat16)
            save_file(qwen_base_tensors, str(qwen_base_dir / "model.safetensors"))
            save_file(merged_tensors, str(qwen_merged_dir / "model.safetensors"))

            res_qwen_15 = verify_merged_safetensors_static(
                base_dir=qwen_base_dir,
                merged_dir=qwen_merged_dir,
                adapter_dir=adapter_dir,
                expected_missing_mtp=15,
                expected_visual_keys=1,
            )
            self.assertTrue(res_qwen_15["gate_a_pass"])
            res_qwen_0 = verify_merged_safetensors_static(
                base_dir=qwen_base_dir,
                merged_dir=qwen_merged_dir,
                adapter_dir=adapter_dir,
                expected_missing_mtp=0,
                expected_visual_keys=1,
            )
            self.assertFalse(res_qwen_0["gate_a_pass"])
            self.assertFalse(res_qwen_0["checks"]["missing_only_expected_mtp"])

            # Case B: A7 base has 0 mtp.* keys; R2 merged also has 0 mtp.* keys
            a7_base_dir = root / "a7_base"
            r2_merged_dir = root / "r2_merged"
            a7_base_dir.mkdir()
            r2_merged_dir.mkdir()
            save_file(common_base, str(a7_base_dir / "model.safetensors"))
            save_file(merged_tensors, str(r2_merged_dir / "model.safetensors"))

            res_a7_0 = verify_merged_safetensors_static(
                base_dir=a7_base_dir,
                merged_dir=r2_merged_dir,
                adapter_dir=adapter_dir,
                expected_missing_mtp=0,
                expected_visual_keys=1,
            )
            self.assertTrue(res_a7_0["gate_a_pass"])
            res_a7_15 = verify_merged_safetensors_static(
                base_dir=a7_base_dir,
                merged_dir=r2_merged_dir,
                adapter_dir=adapter_dir,
                expected_missing_mtp=15,
                expected_visual_keys=1,
            )
            self.assertFalse(res_a7_15["gate_a_pass"])
            self.assertFalse(res_a7_15["checks"]["missing_only_expected_mtp"])

    def test_item4_pro5000_cpu_preflight_helpers(self) -> None:
        tok = _ByteTokenizer()
        rec = pro5000_cpu_preflight.run_4_scenario_request_parity_with_tokenizer(tok)
        self.assertTrue(rec["all_channels_byte_identical"])
        self.assertEqual(len(rec["scenarios"]), 4)
        with self.assertRaisesRegex(ValueError, "FORBIDDEN_TEST_PATH"):
            pro5000_cpu_preflight._assert_no_test_paths(["/data/author494/test.jsonl"])

    def test_item5_three_stage_e2e_pipeline_using_launch_script_paths(self) -> None:
        """Inbox #9 Item 5: End-to-end 3-stage pipeline test (Stage 1 main() -> Stage 2 data_builder
        + plan -> fake merged weights -> Stage 3 eval_r2_dev500.main()), deriving ALL directory
        paths directly from run_stage1_generate.sh, run_stage2_train.sh, and run_stage3_eval.sh.
        """
        s1_sh = (HERE / "run_stage1_generate.sh").read_text(encoding="utf-8")
        s2_sh = (HERE / "run_stage2_train.sh").read_text(encoding="utf-8")
        s3_sh = (HERE / "run_stage3_eval.sh").read_text(encoding="utf-8")

        # Parse exact path templates from the launch scripts (never hardcoded!)
        s1_out_tpl = _parse_shell_var(s1_sh, "OUT_DIR")  # ${RUN_DIR}/stage1_${MODE}
        s2_frozen_tpl = _parse_shell_var(s2_sh, "STAGE1_FROZEN_DIR")  # ${T081_STAGE1_FROZEN_DIR:-${RUN_DIR}/stage1_full/frozen}
        s2_sft_tpl = _parse_shell_var(s2_sh, "SFT_DIR")  # ${RUN_DIR}/stage2_sft_data
        s3_out_tpl = _parse_shell_var(s3_sh, "OUT_DIR")  # ${RUN_DIR}/stage3_${MODE}

        self.assertIn("stage1_${MODE}", s1_out_tpl)
        self.assertIn("${RUN_DIR}/stage1_full/frozen", s2_frozen_tpl)
        self.assertIn("${RUN_DIR}/stage2_sft_data", s2_sft_tpl)
        self.assertIn("stage3_${MODE}", s3_out_tpl)

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_e2e"
            work_dir = Path(td) / "work_shm"
            work_dir.mkdir(parents=True)

            # Resolve paths strictly from the parsed shell templates
            s1_out_dir = Path(s1_out_tpl.replace("${RUN_DIR}", str(run_dir)).replace("${MODE}", "full"))
            s2_frozen_default = s2_frozen_tpl.split(":-", 1)[1][:-1]
            s2_frozen_dir = Path(s2_frozen_default.replace("${RUN_DIR}", str(run_dir)))
            s2_sft_dir = Path(s2_sft_tpl.replace("${RUN_DIR}", str(run_dir)))
            s3_out_dir = Path(s3_out_tpl.replace("${RUN_DIR}", str(run_dir)).replace("${MODE}", "smoke"))

            # Verify Stage 1 formal frozen dir == Stage 2 input frozen dir
            self.assertEqual(s1_out_dir / "frozen", s2_frozen_dir)

            # --- STAGE 1: run real generate_and_score.main() in full mode on 2 synthetic problems ---
            s1_probs_p = run_dir / "s1_probs.jsonl"
            s1_ids_p = run_dir / "s1_ids.json"
            run_dir.mkdir(parents=True, exist_ok=True)
            s1_probs = [
                {
                    "source_id": f"tr_{i:02d}",
                    "problem": "Solve 2x + 3 = 11.",
                    "answer": "4",
                    "variants": [
                        {
                            "variant_id": "v0",
                            "problem": "Solve 3x = 12.",
                            "answer": "4",
                            "p_pre": 0.1,
                            "n_correct_hybrid": 2,
                            "n_scored": 16,
                            "b": 1.0,
                        }
                    ],
                }
                for i in range(2)
            ]
            s1_probs_p.write_text("\n".join(json.dumps(p) for p in s1_probs) + "\n", encoding="utf-8")
            s1_ids_p.write_text(
                json.dumps(
                    {
                        "problem_ids": [p["source_id"] for p in s1_probs],
                        "a7_val_ids": ["val_0"],
                        "dev100_ids": ["d100_0"],
                        "dev500_ids": ["d500_0"],
                    }
                ),
                encoding="utf-8",
            )

            tok = _ByteTokenizer()
            gate_prompts = load_verified_author_gate_prompts()

            def _stu_worked_fn(idx: int, n: int, _kw):
                if n == 1:
                    if idx % 2 == 0:
                        return ["Let me start by subtracting three from both sides of the equation."]
                    return [
                        "First I subtract 3 from both sides to get 2x = 8, then I divide both sides by 2 to get x = \\boxed{4}."
                    ]
                return ["\\boxed{4}"] * n

            def _q4_e2e_fn(_idx: int, n: int, kw):
                if n == 3:
                    return ['{"decision": "OK"}'] * n
                msgs = kw.get("messages") or []
                txt = str(msgs[-1].get("content", "")) if msgs else ""
                return ['{"correct": true}'] * n if "\\boxed{4}" in txt else ['{"correct": false}'] * n

            def _make_stack():
                tutor = _RecordingClient(
                    comp_script=[
                        ("t1</think>Subtract 3 from both sides.<|im_end|>", "stop"),
                        ("t2</think>Now divide by 2.<|im_end|>", "stop"),
                        ("t3</think>Correct! <end_of_conversation><|im_end|>", "stop"),
                    ]
                    * 20
                )
                stu = _RecordingClient(chat_reply_fn=_stu_worked_fn)
                q4 = _RecordingClient(chat_reply_fn=_q4_e2e_fn)
                grader = Qwen4HybridGrader(client=q4, model="qwen4-35b-a3b")
                gate = Qwen4BatchedGateJudge(
                    prompts=gate_prompts, client=q4, model="qwen4-35b-a3b", num_votes=3, batch_n=True
                )
                return tutor, stu, q4, grader, gate

            t1, st1, q1, gr1, gt1 = _make_stack()
            rc1 = generate_and_score.main(
                [
                    "--mode", "full",
                    "--run-dir", str(s1_out_dir),
                    "--train-problems-jsonl", str(s1_probs_p),
                    "--problem-ids-json", str(s1_ids_p),
                    "--a7-weight-sha256", "a" * 64,
                    "--k-per-problem", "2",
                    "--concurrency", "2",
                ],
                tutor_client=t1,
                student_clients=[st1],
                qwen4_client=q1,
                tokenizer=tok,
                grader=gr1,
                gate_judge=gt1,
                preflight_fn=lambda: {"ok": True},
            )
            self.assertEqual(rc1, 0)
            self.assertTrue((s2_frozen_dir / "stage1_full_summary.json").is_file())

            # --- STAGE 2: data_builder.main() reads Stage 1 formal frozen dir & verifies SHA-256 ---
            rc2 = data_builder.main(
                [
                    "--r2-sel-dialogues", str(s2_frozen_dir / "r2_sel_dialogues.jsonl"),
                    "--r2-rand-dialogues", str(s2_frozen_dir / "r2_rand_dialogues.jsonl"),
                    "--stage1-summary-json", str(s2_frozen_dir / "stage1_full_summary.json"),
                    "--tokenizer-dir", "/unused",
                    "--out-dir", str(s2_sft_dir),
                ],
                tokenizer=tok,
            )
            self.assertEqual(rc2, 0)
            s2_sum = json.loads((s2_sft_dir / "stage2_sft_data_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(s2_sum["input_verification"]["ok"])
            self.assertEqual(s2_sum["comparison"]["n_problems"], 2)

            # Fake merged weights on work_dir (outside /data) & measure real SHA-256 manifests
            arm_shas: dict[str, str] = {}
            for arm_key, folder in (("A7", "a7_merged"), ("R2-sel", "r2_sel_27b_merged"), ("R2-rand", "r2_rand_27b_merged")):
                d = work_dir / folder
                d.mkdir()
                (d / "model.safetensors").write_bytes(f"fake-weights-{arm_key}".encode("utf-8"))
                arm_shas[arm_key] = weight_preflight.measure_required_merged_dir_sha256(arm_key, d)["manifest_sha256"]

            # --- STAGE 3: eval_r2_dev500.main() on Dev-100 smoke list using real measured hashes ---
            s3_probs_p = run_dir / "stage3_dev100_smoke.jsonl"
            s3_ids_p = run_dir / "dev100_ids.json"
            s3_prob = {
                "source_id": "d100_0",
                "problem": "Solve 2x + 3 = 11.",
                "answer": "4",
                "selfbuilt_variants": [
                    {"variant_id": "v0", "problem": "Solve 3x = 12.", "answer": "4", "p_pre": 0.25, "n_correct_hybrid": 4, "n_scored": 16, "b": 1.0}
                ],
                "author_variant": {
                    "variant_id": "author_transfer",
                    "problem": "Solve 5x = 20.",
                    "answer": "4",
                    "p_pre": 0.25,
                    "n_correct_hybrid": 4,
                    "n_scored": 16,
                    "b": 1.0,
                },
            }
            s3_probs_p.write_text(json.dumps(s3_prob) + "\n", encoding="utf-8")
            s3_ids_p.write_text(json.dumps({"dev100_ids": ["d100_0"]}), encoding="utf-8")

            tutors = {arm: _make_stack()[0] for arm in ("A7", "R2-sel", "R2-rand")}
            _, st3, q3, gr3, gt3 = _make_stack()
            rc3 = eval_r2_dev500.main(
                [
                    "--mode", "smoke",
                    "--out-dir", str(s3_out_dir),
                    "--eval-problems-jsonl", str(s3_probs_p),
                    "--dev100-ids-json", str(s3_ids_p),
                    "--a7-weight-sha256", arm_shas["A7"],
                    "--r2-sel-weight-sha256", arm_shas["R2-sel"],
                    "--r2-rand-weight-sha256", arm_shas["R2-rand"],
                    "--a7-model-path", str(work_dir / "a7_merged"),
                    "--r2-sel-model-path", str(work_dir / "r2_sel_27b_merged"),
                    "--r2-rand-model-path", str(work_dir / "r2_rand_27b_merged"),
                    "--smoke-dialogues-per-arm", "1",
                    "--smoke-dialogues-per-problem", "1",
                    "--n-bootstrap", "50",
                    "--concurrency", "2",
                ],
                tutor_clients=tutors,
                student_clients=[st3],
                qwen4_client=q3,
                tokenizer=tok,
                grader=gr3,
                gate_judge=gt3,
                preflight_fn=lambda: {"ok": True},
            )
            self.assertEqual(rc3, 0)
            s3_sum = json.loads((s3_out_dir / "stage3_smoke_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s3_sum["n_slots_completed"], 3)
            self.assertEqual(s3_sum["failures"], 0)


if __name__ == "__main__":
    unittest.main()
