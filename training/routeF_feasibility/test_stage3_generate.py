"""Synthetic unit tests for T-037 Stage 3 (Steps 1-3, strictly fake data)."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

CODE_ROOT = Path(__file__).resolve().parents[2]
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
for _edu_cand in (
    CODE_ROOT.parent / "EduardoRL_A组源码_20261117",
    Path("/data/users/zhujie/bzhang/a_group_pro5000/source/EduardoRL"),
):
    if _edu_cand.is_dir() and str(_edu_cand) not in sys.path:
        sys.path.insert(0, str(_edu_cand))
        break

from eduardo.utils import load_prompt, strip_teacher_controls  # noqa: E402
from training.headroom_test.analysis import compute_dialogue_wnorm_gw  # noqa: E402
from training.headroom_test.eduardo27b_weights import MODEL_FILES as ED27B_MODEL_FILES  # noqa: E402
from training.headroom_test.headroom_runner import _rollout_parameterized_raw_loop  # noqa: E402
from training.routeA2_train.stage2_dev_sim import (  # noqa: E402
    rollout_one_dialogue_agent_loop,
    run_simple_posttest_recorded,
)
from training.routeA_reward.hybrid_grader import GradeResult  # noqa: E402
from training.routeA_reward.simple_reward import (  # noqa: E402
    SimpleVariant,
    compute_weighted_norm_reward,
)
from training.routeF_feasibility.preflight_stage3 import (  # noqa: E402
    estimate_full_resources,
    run_preflight,
)
from training.routeF_feasibility.stage3_generate import (  # noqa: E402
    EDUARDO27B_STAGE3_SPEC,
    _load_existing_transcript_keys,
    save_stage3_transcript_line,
    summarize_stage3_records,
)


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        parts = []
        has_sys = any(m["role"] == "system" for m in messages)
        if not has_sys and len(messages) > 1:
            parts.append("<|im_start|>system\ndefault_system_prompt<|im_end|>\n")
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()

    def decode(self, ids, skip_special_tokens: bool = True):
        txt = " ".join(ids)
        return txt.replace("<|im_end|>", "") if skip_special_tokens else txt


class _FakeRawTutorClient:
    def __init__(self, reply_text: str):
        self.calls = []

        async def _create(**kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(text=reply_text, finish_reason="stop")]
            )

        self.completions = SimpleNamespace(create=_create)


class _FakeStudentClient:
    def __init__(self, reply_text: str, final_text: str):
        self.calls = []

        async def _create(**kwargs):
            self.calls.append(kwargs)
            msgs = kwargs["messages"]
            txt = final_text if any("final" in m["content"].lower() or "solve" in m["content"].lower() for m in msgs[-1:]) else reply_text
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=txt))]
            )

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))


class _FakeGrader:
    async def grade(self, problem: str, answer: str, txt: str):
        ok = "42" in txt
        return GradeResult(
            correct=ok,
            status="correct" if ok else "incorrect",
            source="rule",
            rule_correct=ok,
            incorrect_format=0,
            llm_called=False,
            is_unknown=False,
            technical_failure=False,
            attempts=1,
        )


class TestStage3Generate(unittest.TestCase):
    def test_transcript_roundtrip_required_fields_and_idempotent_keys(self):
        """Saved transcripts/<tutor>.jsonl roundtrips with every required field."""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "transcripts"
            rec = {
                "tutor_id": "a2_step100",
                "source_id": "fake_src_1",
                "dialogue_idx": 3,
                "messages": [
                    {"role": "user", "content": "FAKE_OPENER"},
                    {"role": "assistant", "content": "FAKE_THINK</think>FAKE_VISIBLE"},
                    {"role": "user", "content": "FAKE_STU_REPLY"},
                ],
                "simple_per_variant_outcomes": [[1, 0, 1, 0, 1, 0, 1, 0], [1, 1, 0, 0, 1, 1, 0, 0]],
                "variant_ids": ["v1", "v2"],
                "variant_p_pres": [0.5, 0.25],
                "no_leak": "OK",
                "teaching": "OK",
                "wnorm_g_over_w": 0.125,
                "wnorm_g": 0.35,
                "wnorm_w": 2.8,
                "wnorm_valid": True,
                "simple_g": 0.1,
                "simple_valid": True,
                "u": 0.0,
            }
            out_path = save_stage3_transcript_line(tdir, rec)
            self.assertEqual(out_path.name, "a2_step100.jsonl")
            loaded = json.loads(out_path.read_text(encoding="utf-8").splitlines()[0])
            for key in (
                "tutor_id", "source_id", "dialogue_idx", "messages",
                "simple_per_variant_outcomes", "variant_ids", "variant_p_pres",
                "no_leak", "teaching", "wnorm_g_over_w", "wnorm_g", "wnorm_w",
                "wnorm_valid", "simple_g", "simple_valid", "u",
            ):
                self.assertIn(key, loaded)
            self.assertEqual(loaded["messages"], rec["messages"])
            keys = _load_existing_transcript_keys(tdir)
            self.assertEqual(keys, {"a2_step100::fake_src_1::3"})

            summary = summarize_stage3_records([rec], tdir)
            self.assertEqual(summary["transcript_files_count"], 1)
            self.assertEqual(summary["transcript_lines_total"], 1)
            self.assertGreater(summary["transcript_bytes_total"], 0)
            self.assertNotIn("FAKE_OPENER", json.dumps(summary))

    def test_tutor_only_sees_orig_problem_and_posttest_hides_teacher_turns(self):
        """Both 4B and Eduardo-27B tutors see only orig problem; posttest masks teacher turns."""
        async def _run() -> None:
            t_tmpl = load_prompt("teacher_prompt")
            s_tmpl = load_prompt("student_prompt")
            fake_orig = "FAKE_ORIG_ONLY_PROB_101"
            fake_var1 = "FAKE_SECRET_VARIANT_999"
            fake_ans1 = "FAKE_SECRET_ANS_888"

            tok = _FakeTokenizer()
            t_sys = t_tmpl.format(problem=fake_orig)
            s_sys = s_tmpl.format(problem=fake_orig)

            # 1. 4B rollout
            t_cli_4b = _FakeRawTutorClient("FAKE_PRIVATE_THOUGHT</think>FAKE_TEACHER_REPLY<end_of_conversation>")
            s_cli = _FakeStudentClient("FAKE_STU_STEP", "\\boxed{42}")
            roll_4b = await rollout_one_dialogue_agent_loop(
                problem=fake_orig,
                teacher_sys=t_sys,
                student_sys=s_sys,
                tokenizer=tok,
                tutor_client=t_cli_4b,
                tutor_model="tutor-a2_step100",
                student_client=s_cli,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
            self.assertTrue(t_cli_4b.calls)
            for call in t_cli_4b.calls:
                self.assertIn(fake_orig, call["prompt"])
                self.assertNotIn(fake_var1, call["prompt"])
                self.assertNotIn(fake_ans1, call["prompt"])
                self.assertEqual(call["max_tokens"], 662)
                self.assertAlmostEqual(call["temperature"], 1.15)

            # 2. Eduardo-27B rollout with Stage 3 spec (662 / 8192 / 1.15)
            t_cli_ed = _FakeRawTutorClient("FAKE_ED_THOUGHT</think>FAKE_ED_VISIBLE<end_of_conversation>")
            roll_ed = await _rollout_parameterized_raw_loop(
                spec=EDUARDO27B_STAGE3_SPEC,
                problem=fake_orig,
                teacher_sys=t_sys,
                student_sys=s_sys,
                tokenizer=tok,
                tutor_client=t_cli_ed,
                tutor_model="tutor-eduardo_27b",
                student_client=s_cli,
                student_model="student-local",
                tutor_semaphore=None,
                student_semaphore=None,
                strip_teacher_controls_fn=strip_teacher_controls,
            )
            self.assertTrue(t_cli_ed.calls)
            for call in t_cli_ed.calls:
                self.assertIn(fake_orig, call["prompt"])
                self.assertNotIn(fake_var1, call["prompt"])
                self.assertEqual(call["max_tokens"], 662)
                self.assertAlmostEqual(call["temperature"], 1.15)

            # 3. Post-test must replace teacher turns with (hidden)
            s_cli.calls.clear()
            vars_list = [SimpleVariant("v1", fake_var1, fake_ans1, 10 / 16.0, 10)]
            post = await run_simple_posttest_recorded(
                transcript=roll_4b["transcript"],
                problem=fake_orig,
                variants=vars_list,
                student_client=s_cli,
                student_model="student-local",
                grader=_FakeGrader(),
                total_attempts=16,
            )
            self.assertTrue(post["valid"])
            for call in s_cli.calls:
                joined = json.dumps(call["messages"])
                self.assertIn("(hidden)", joined)
                self.assertNotIn("FAKE_TEACHER_REPLY", joined)
                self.assertNotIn("FAKE_PRIVATE_THOUGHT", joined)

            # 4. Also verify roll_ed transcript contains teacher thinking
            self.assertIn("FAKE_ED_THOUGHT</think>FAKE_ED_VISIBLE", roll_ed["transcript"][1]["content"])

        asyncio.run(_run())

    def test_gw_bit_for_bit_parity_with_t035(self):
        """G/W from compute_dialogue_wnorm_gw matches T-035 compute_weighted_norm_reward bit-for-bit."""
        variants = [
            SimpleVariant("v1", "P1", "1", 10 / 16.0, 10),
            SimpleVariant("v2", "P2", "2", 3 / 16.0, 3),
        ]
        p_posts = [6 / 8.0, 3 / 8.0]
        got = compute_dialogue_wnorm_gw(variants, p_posts)
        ref = compute_weighted_norm_reward(
            variants=variants, per_variant_p_post=p_posts, u=0.0, no_leak="OK", teaching="OK"
        )
        self.assertEqual(struct.pack("!d", got["g_over_w"]), struct.pack("!d", ref["g_over_w"]))
        self.assertEqual(struct.pack("!d", got["g"]), struct.pack("!d", ref["g"]))
        self.assertEqual(struct.pack("!d", got["w"]), struct.pack("!d", ref["w"]))

    def test_preflight_stage3_and_resource_estimates(self):
        """Preflight verifies 4B exports, handles missing A-2 gracefully, and estimates disk/time."""
        import pandas as pd

        est = estimate_full_resources()
        self.assertEqual(est["total_dialogues"], 2560)
        self.assertLess(est["est_total_disk_mb"], 3072.0)
        self.assertEqual(len(est["layout_8gpu"]["eduardo27b_gpus"]), 2)
        self.assertEqual(len(est["layout_8gpu"]["student_gpus"]), 4)
        self.assertEqual(len(est["layout_6gpu"]["student_gpus"]), 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base"
            (base / "models" / "Meta-Llama-3.1-8B-Instruct").mkdir(parents=True)
            (base / "models" / "Meta-Llama-3.1-8B-Instruct" / "config.json").write_text("{}")
            (base / "models" / "Meta-Llama-3.1-8B-Instruct" / "model.safetensors").write_bytes(b"fake")
            (base / "models" / "Qwen3.6-27B").mkdir(parents=True)
            (base / "models" / "Qwen3.6-27B" / "config.json").write_text("{}")
            (base / "models" / "Qwen3.6-27B" / "model.safetensors").write_bytes(b"fake")

            # Fake val.parquet with 96 non-ceiling rows
            rows = []
            for i in range(96):
                rows.append(
                    {
                        "extra_info": json.dumps(
                            {
                                "source_id": f"s_{i}",
                                "problem": f"FAKE_P_{i}",
                                "answer": "1",
                                "variants": [
                                    {
                                        "variant_id": f"v_{i}",
                                        "problem": f"FAKE_VP_{i}",
                                        "answer": "1",
                                        "n_correct_hybrid": 5,
                                        "b": 0.5,
                                    }
                                ],
                            }
                        )
                    }
                )
            vp = root / "val.parquet"
            pd.DataFrame(rows).to_parquet(vp)

            # Fake routea & reproa exports matching sha manifest; a2 pending; ed27b missing
            ra_dir = root / "ra"
            rep_dir = root / "rep"
            for d in (ra_dir, rep_dir):
                exp = d / "exports" / "step_100"
                exp.mkdir(parents=True)
                (exp / "config.json").write_text("{}")
                (exp / "model.safetensors").write_bytes(b"fake")
                lines = []
                for fname in ("config.json", "model.safetensors"):
                    h = hashlib.sha256((exp / fname).read_bytes()).hexdigest()
                    lines.append(f"{h}  {fname}")
                (d / "export_step100_sha256.txt").write_text("\n".join(lines) + "\n")

            from unittest import mock

            with (
                mock.patch("training.routeA2_train.stage2_dev_sim.EXPECTED_VAL_PARQUET_SHA256", hashlib.sha256(vp.read_bytes()).hexdigest()),
                mock.patch(
                    "training.routeF_feasibility.preflight_stage3.EXPECTED_ROUTEA_STEP100_WEIGHTS_SHA256",
                    hashlib.sha256(b"fake").hexdigest(),
                ),
                mock.patch(
                    "training.routeF_feasibility.preflight_stage3.EXPECTED_REPROA_STEP100_WEIGHTS_SHA256",
                    hashlib.sha256(b"fake").hexdigest(),
                ),
            ):
                rep = run_preflight(
                    base=base,
                    run_dir=root / "out",
                    val_parquet=vp,
                    a2_run_dir=root / "a2_missing",
                    routea_run_dir=ra_dir,
                    reproa_run_dir=rep_dir,
                    eduardo27b_dir=root / "ed27b_missing",
                    skip_pkg_check=True,
                )
            self.assertEqual(rep["tutors"]["a2_step100"]["status"], "MISSING_OR_PENDING")
            self.assertEqual(rep["tutors"]["routea_step100"]["status"], "PRESENT_VERIFIED")
            self.assertEqual(rep["tutors"]["reproa_step100"]["status"], "PRESENT_VERIFIED")
            self.assertEqual(rep["tutors"]["eduardo_27b"]["status"], "MISSING")
            self.assertEqual(rep["weights_ready_count"], 2)
            self.assertIsNotNone(rep["eduardo27b_mirror_download_cmd"])
            self.assertNotIn("FAKE_P_", json.dumps(rep))
            self.assertEqual(len(ED27B_MODEL_FILES), 9)


if __name__ == "__main__":
    unittest.main()
