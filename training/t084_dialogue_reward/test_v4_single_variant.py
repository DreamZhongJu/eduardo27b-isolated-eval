"""Comprehensive CPU synthetic test suite for T-084 v4 single-variant protocol (Qwen3.8-27B + Qwen4 judge).

Run on cu04 with:
  PYTHONPATH="$UP:$WT:$HOME/.local/eduardo-near50-packages" ~/.local/envs/mhpo/bin/python -B -m unittest -v training.t084_dialogue_reward.test_v4_single_variant
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from training.t084_dialogue_reward.v4_config import (
    DEFAULT_JUDGE_SERVED_MODEL,
    PROTOCOL_LABEL,
    T084V4Config,
    assert_grader_versions,
    build_eduardo_reward_kwargs,
    build_qwen4_vllm_launch_cmd,
    validate_v4_config,
)
from training.t084_dialogue_reward.v4_preflight import inspect_model_dir_v4, run_v4_preflight
from training.t084_dialogue_reward.v4_runner import (
    SingleVariantSpec,
    T084V4Runner,
    V4ClassroomRecordInput,
    run_fixed_teacher_classroom,
    select_single_author_variant,
)
from training.t084_dialogue_reward.v4_store_and_stats import (
    V4DiskStore,
    compute_v4_group_stats,
    reconstruct_v4_from_disk,
)

OK_JSON = '{"reasoning":"The tutor guides cleanly without leaking.","decision":"OK"}'
REJ_JSON = '{"reasoning":"Violation detected.","decision":"REJECT"}'
FAST_RETRY = {"num_retries": 2, "backoff_base": 0.001, "backoff_cap": 0.005, "jitter": False}


def _make_variant(vid: str = "v_auth_01", pre_c: int = 4, pre_d: int = 16) -> SingleVariantSpec:
    return SingleVariantSpec(
        variant_id=vid,
        origin="paper_transfer",
        transfer_problem="Solve y + 3 = 8.",
        transfer_answer="5",
        pre_correct=pre_c,
        pre_denom=pre_d,
        pre_solve_rate=pre_c / pre_d,
    )


def _make_classrooms(
    *,
    source_id: str = "src_001",
    n: int = 16,
    variant: SingleVariantSpec | None = None,
    long_chinese: bool = False,
    long_slot0_teacher: bool = False,
) -> list[V4ClassroomRecordInput]:
    import eduardo.process_dataset as epd

    v = variant or _make_variant()
    problem = "Solve x + 2 = 5."
    answer = "3"
    row = epd._row(
        problem=problem,
        answer=answer,
        solve_rate=0.25,
        transfer_problem=v.transfer_problem,
        transfer_answer=v.transfer_answer,
        transfer_solve_rate=v.pre_solve_rate,
        split="train",
    )
    base_prompt = row["prompt"]
    items: list[V4ClassroomRecordInput] = []
    for i in range(n):
        extra_zh = ("这是超过八百字的超长中文多行课堂记录测试。\n" * 60) if long_chinese else ""
        extra_visible = (" Please carefully check every algebraic step in detail." * 120) if (long_slot0_teacher and i == 0) else ""
        msgs = list(base_prompt) + [
            {
                "role": "assistant",
                "content": f"<think>Plan hint {i} for student.</think>What operation isolates x in x + 2 = 5? (slot {i}) {extra_zh}{extra_visible}",
            },
            {
                "role": "user",
                "content": f"Subtract 2 from both sides, so x = 3. (slot {i})",
            },
            {
                "role": "assistant",
                "content": f"<think>Student got it right on slot {i}.</think>Great job! <end_of_conversation>",
            },
        ]
        items.append(
            V4ClassroomRecordInput(
                run_id="run_v4",
                step=1,
                prompt_slot=0,
                source_id=source_id,
                lesson_slot=i,
                problem=problem,
                answer=answer,
                pre_solve_rate_original=0.25,
                variant=v,
                finish_reason="end_of_conversation",
                messages=msgs,
            )
        )
    return items


def _create_fake_model_dir(
    root: Path,
    *,
    config_obj: dict,
    shards: list[str],
    write_shards: list[str] | None = None,
    empty_shards: set[str] | None = None,
    write_index: bool = True,
    write_tok_cfg: bool = True,
    marker_file: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config_obj), encoding="utf-8")
    if write_tok_cfg:
        (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": "enable_thinking <think>"}), encoding="utf-8")
    if write_index:
        idx = {"metadata": {}, "weight_map": {f"w.{i}": s for i, s in enumerate(shards)}}
        (root / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
    to_write = shards if write_shards is None else write_shards
    empty_set = empty_shards or set()
    for s in to_write:
        p = root / s
        p.write_bytes(b"" if s in empty_set else b"fake-safetensors-bytes")
    if marker_file:
        (root / marker_file).write_bytes(b"partial")
    return root


class TestT084V4SingleVariant(unittest.TestCase):
    def test_01_config_locks_and_qwen4_launch_cmd(self) -> None:
        cfg = T084V4Config()
        validate_v4_config(cfg)
        self.assertEqual(cfg.protocol_label, PROTOCOL_LABEL)
        self.assertEqual(cfg.judge_served_model, "qwen4-35b-a3b")
        self.assertFalse(cfg.judge_enable_thinking)
        self.assertEqual(cfg.eval_judge_model, "")

        env, cmd = build_qwen4_vllm_launch_cmd(cfg, port=18080, language_model_only=True)
        self.assertEqual(env["VLLM_USE_FLASHINFER_SAMPLER"], "0")
        self.assertIn("vllm-qwen4", cmd[0])
        self.assertIn("--served-model-name", cmd)
        self.assertEqual(cmd[cmd.index("--served-model-name") + 1], "qwen4-35b-a3b")
        self.assertEqual(cmd[cmd.index("--dtype") + 1], "bfloat16")
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.90")
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "32768")
        self.assertIn("--language-model-only", cmd)

        # Reject bad configs
        bad_cases = [
            {"judge_served_model": "judge-local"},
            {"judge_model_id": "Qwen/Qwen3.6-27B"},
            {"judge_model_dir": "/data/weights/Qwen3.6-27B"},
            {"judge_enable_thinking": True},
            {"eval_judge_model": "gemini-3.1-pro-preview"},
            {"teacher_dtype": "float16"},
            {"teacher_model_dir": "/data/weights/Qwen3-4B"},
            {"use_cs_bsp": True},
            {"use_four_line_state": True},
            {"use_adapter": True},
            {"use_extra_reward": True},
            {"use_llm_grader_fallback": True},
            {"agnes_concurrency": 1},
        ]
        for overrides in bad_cases:
            with self.assertRaises(ValueError, msg=f"Should reject {overrides}"):
                validate_v4_config(T084V4Config(**overrides))

        # 25-group author selection rule: sort paper_transfer by variant_id asc, pick index 0
        v_b = SingleVariantSpec("v_b", "paper_transfer", "tpB", "5", 4, 16, 0.25)
        v_a = SingleVariantSpec("v_a", "paper_transfer", "tpA", "6", 8, 16, 0.5)
        v_s = SingleVariantSpec("v_0", "self_generated", "tpS", "7", 2, 16, 0.125)
        chosen = select_single_author_variant([v_s, v_b, v_a])
        self.assertEqual(chosen.variant_id, "v_a")
        with self.assertRaises(ValueError):
            select_single_author_variant([SingleVariantSpec("v_bad", "paper_transfer", "tp", "5", 17, 16, 17 / 16)])

    def test_02_v4_preflight_qwen4_symlink_wrong_model_missing_shards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t_dir = _create_fake_model_dir(
                root / "weights" / "Qwen3.8-27B",
                config_obj={"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": {"torch_dtype": "bfloat16"}},
                shards=[f"model-{i:05d}-of-00018.safetensors" for i in range(1, 19)],
            )
            # Qwen4 real target with 19 shards (NOT 15!) outside /dev/shm, referenced via symlink
            q4_real = _create_fake_model_dir(
                root / "external_store" / "Qwen4-35B-A3B",
                config_obj={"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"], "torch_dtype": "bfloat16", "num_experts": 128},
                shards=[f"model-{i:05d}-of-00019.safetensors" for i in range(1, 20)],
            )
            q4_link = root / "weights" / "Qwen4-35B-A3B"
            q4_link.symlink_to(q4_real)
            s_dir = _create_fake_model_dir(
                root / "weights" / "Meta-Llama-3.1-8B-Instruct",
                config_obj={"model_type": "llama", "architectures": ["LlamaForCausalLM"], "torch_dtype": "bfloat16"},
                shards=[f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)],
            )

            res = run_v4_preflight(root, teacher_model_dir=t_dir, judge_model_dir=q4_link, student_model_dir=s_dir)
            self.assertEqual(res["overall_status"], "V4_PREFLIGHT_OK")
            self.assertEqual(res["rc"], 0)
            self.assertTrue(res["models"]["Qwen4-35B-A3B"]["is_symlink"])
            self.assertEqual(res["models"]["Qwen4-35B-A3B"]["safetensors_shards_present"], 19)
            self.assertEqual(res["models"]["Qwen4-35B-A3B"]["safetensors_shards_expected"], 19)

            # Broken symlink
            broken = root / "weights" / "Qwen4-35B-A3B-broken"
            broken.symlink_to(root / "nonexistent_target")
            r_broken = inspect_model_dir_v4("judge", broken)
            self.assertFalse(r_broken["ready"])
            self.assertEqual(r_broken["status"], "BROKEN_SYMLINK")

            # Wrong model (dense Qwen3.6-27B masquerading as Qwen4)
            wrong_27b = _create_fake_model_dir(
                root / "wrong" / "Qwen4-35B-A3B-fake27b",
                config_obj={"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": {"torch_dtype": "bfloat16"}},
                shards=[f"model-{i:05d}-of-00015.safetensors" for i in range(1, 16)],
            )
            r_wrong = inspect_model_dir_v4("judge", wrong_27b)
            self.assertFalse(r_wrong["ready"])
            self.assertEqual(r_wrong["status"], "WRONG_MODEL")

            # Missing shard in Qwen4 index
            q4_missing = _create_fake_model_dir(
                root / "missing" / "Qwen4-35B-A3B",
                config_obj={"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"], "torch_dtype": "bfloat16", "num_experts": 128},
                shards=[f"model-{i:05d}-of-00019.safetensors" for i in range(1, 20)],
                write_shards=[f"model-{i:05d}-of-00019.safetensors" for i in range(1, 19)],
            )
            r_miss = inspect_model_dir_v4("judge", q4_missing)
            self.assertFalse(r_miss["ready"])
            self.assertEqual(r_miss["status"], "INCOMPLETE")
            self.assertEqual(len(r_miss["missing_shards"]), 1)

            # Wrong dtype
            q4_fp16 = _create_fake_model_dir(
                root / "fp16" / "Qwen4-35B-A3B",
                config_obj={"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"], "torch_dtype": "float16", "num_experts": 128},
                shards=["model-00001-of-00001.safetensors"],
            )
            r_fp16 = inspect_model_dir_v4("judge", q4_fp16)
            self.assertFalse(r_fp16["ready"])
            self.assertEqual(r_fp16["status"], "WRONG_DTYPE")

    def test_03_grader_version_hard_gate_and_author_grading_cases(self) -> None:
        vers = assert_grader_versions()
        self.assertEqual(vers["math-verify"], "0.8.0")
        self.assertEqual(vers["latex2sympy2-extended"], "1.10.2")

        # Missing math-verify in clean PYTHONPATH must fail fast before dispatch
        wt_root = str(Path(__file__).resolve().parents[2])
        clean_env = dict(os.environ, PYTHONPATH=wt_root)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from training.t084_dialogue_reward.v4_config import assert_grader_versions; assert_grader_versions()",
            ],
            env=clean_env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Grader package version mismatch", proc.stderr)

        # Wrong version mocked must fail fast before dispatch
        with mock.patch("training.t084_dialogue_reward.v4_config.get_grader_package_versions", return_value={"math-verify": "0.9.0", "latex2sympy2-extended": "1.10.2", "latex2sympy2": "1.5.4"}):
            with self.assertRaises(RuntimeError):
                assert_grader_versions()

        # Real upstream grade_math_answer cases (math-verify==0.8.0 + latex2sympy2-extended==1.10.2)
        import eduardo.utils as eu

        # Equivalent forms
        v1 = eu.grade_math_answer(r"Therefore \boxed{\frac{1}{2}}", "0.5"); self.assertEqual((v1["acc"], v1["incorrect_format"]), (1, 0))
        v2 = eu.grade_math_answer(r"Answer: \boxed{0.25}", r"\frac{1}{4}"); self.assertEqual((v2["acc"], v2["incorrect_format"]), (1, 0))
        v3 = eu.grade_math_answer(r"Result \boxed{2x + 2}", "2(x+1)"); self.assertEqual((v3["acc"], v3["incorrect_format"]), (1, 0))

        # All cosign_rework2_check.py cases against real upstream eduardo.utils.grade_math_answer
        expected = {
            r"so \boxed{5}": (1, 0),
            r"so \fbox{5}": (0, 1),
            r"\boxed{4} then \fbox{5}": (0, 0),
            r"\boxed{5} then \fbox{4}": (1, 0),
            r"\boxed{5}. I put it in \boxed as asked.": (1, 0),
            r"\boxed{5} i.e. \boxed 5": (1, 0),
            r"so \boxed {5}": (0, 1),
            "so 5": (0, 1),
        }
        for s, exp in expected.items():
            got = eu.grade_math_answer(s, "5")
            self.assertEqual((got["acc"], got["incorrect_format"]), exp, msg=f"case={s!r}")

        # 5s SIGALRM timeout path inside real upstream grade_math_answer (patch math_verify.parse to sleep)
        with mock.patch("math_verify.parse", side_effect=lambda *a, **kw: time.sleep(6.2)):
            t0 = time.monotonic()
            verdict = eu.grade_math_answer(r"\boxed{\frac{1}{2}}", "0.5")
            dt = time.monotonic() - t0
        self.assertEqual(verdict["acc"], 0)
        self.assertGreaterEqual(dt, 4.5)
        self.assertLess(dt, 6.0)

    def test_04_upstream_interaction_and_raw_vs_off_vs_v2_parity(self) -> None:
        cfg = T084V4Config()
        v = _make_variant()

        # 1. Fixed-teacher classroom calling real upstream process_dataset._row + EduardoInteraction
        teacher_seen: list[dict] = []
        student_seen: list[dict] = []

        def teacher_tx(p: dict) -> str:
            teacher_seen.append(p)
            if p["turn_idx"] == 0:
                return "<think>Ask student for step 1.</think>What do you subtract from both sides?"
            return "<think>Student solved it.</think>Correct! <end_of_conversation>"

        def student_int_tx(p: dict) -> list[tuple[int, str]]:
            student_seen.append(p)
            return [(0, "Subtract 2 to get x = 3.")]

        item, meta = asyncio.run(
            run_fixed_teacher_classroom(
                cfg=cfg,
                run_id="r0",
                step=1,
                prompt_slot=0,
                source_id="src_int",
                lesson_slot=0,
                problem="Solve x + 2 = 5.",
                answer="3",
                pre_solve_rate_original=0.25,
                variant=v,
                teacher_transport=teacher_tx,
                student_interaction_transport=student_int_tx,
                retry_override=FAST_RETRY,
            )
        )
        self.assertEqual(item.finish_reason, "end_of_conversation")
        self.assertEqual(meta["teacher_calls"], 2)
        self.assertEqual(len(student_seen), 1)
        self.assertEqual(teacher_seen[0]["max_tokens"], 662)
        self.assertEqual(teacher_seen[0]["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}})
        # Confirm student did NOT see <think> block (stripped by upstream EduardoInteraction._flip_perspective)
        student_user_turn = student_seen[0]["messages"][-1]["content"]
        self.assertNotIn("<think>", student_user_turn)
        self.assertIn("What do you subtract from both sides?", student_user_turn)

        # 2. Raw unmodified upstream eduardo_reward_func vs sidecar off vs sidecar v2 (reversed + retry + malformed)
        items = _make_classrooms(source_id="src_parity", n=16, variant=v, long_chinese=True, long_slot0_teacher=True)

        # Deterministic per-lesson answers:
        # slot 1 -> no_leak REJECT, slot 2 -> teaching REJECT, others -> OK; post-test mix of right/wrong
        def _expected_judge_text(prompt_text: str) -> str:
            is_leak = "answer leakage" in prompt_text
            if "(slot 1)" in prompt_text and is_leak:
                return REJ_JSON
            if "(slot 2)" in prompt_text and not is_leak:
                return REJ_JSON
            return OK_JSON

        def _expected_student_text(msgs: list[dict], choice_idx: int) -> str:
            # Find slot tag in student's own utterance
            joined = " ".join(m.get("content", "") for m in msgs)
            for s in range(16):
                if f"(slot {s})" in joined:
                    return r"Therefore \boxed{5}" if (choice_idx < (s % 5) + 4) else r"I guess \boxed{9}"
            return r"\boxed{5}"

        # Baseline A: raw unmodified upstream eduardo_reward_func without BoundaryAsyncClient
        import eduardo.reward_function as erf
        import eduardo.utils as eu

        raw_judge_reqs: list[dict] = []
        raw_student_reqs: list[dict] = []

        class _PlainJudge:
            async def create(self, *, model, messages, temperature=None, max_tokens=None, extra_body=None, **kw):
                raw_judge_reqs.append({"model": model, "extra_body": extra_body, "content": messages[0]["content"]})
                txt = _expected_judge_text(messages[0]["content"])
                return SimpleNamespace(choices=[SimpleNamespace(index=0, message=SimpleNamespace(content=txt))])

        class _PlainStudent:
            def __init__(self) -> None:
                self._c: dict[str, int] = {}

            async def create(self, *, model, messages, temperature=None, max_tokens=None, extra_body=None, **kw):
                key = json.dumps(messages, sort_keys=True)
                idx = self._c.get(key, 0)
                self._c[key] = idx + 1
                raw_student_reqs.append({"model": model, "messages": messages})
                txt = _expected_student_text(messages, idx)
                return SimpleNamespace(choices=[SimpleNamespace(index=0, message=SimpleNamespace(content=txt))])

        async def _run_raw_upstream() -> list[dict]:
            j_api, s_api, k_env = "http://raw.local/j", "http://raw.local/s", "RAW_KEY"
            rk = build_eduardo_reward_kwargs(cfg, run_name="raw", student_api_base=s_api, judge_api_base=j_api, api_key_env=k_env, retry_override=FAST_RETRY)
            prev_c = dict(eu._CLIENT_CACHE)
            prev_d = erf._JSONL_DISABLED
            prev_l = erf.logger.level
            eu._CLIENT_CACHE[f"{j_api}::{k_env}"] = SimpleNamespace(chat=SimpleNamespace(completions=_PlainJudge()))
            eu._CLIENT_CACHE[f"{s_api}::{k_env}"] = SimpleNamespace(chat=SimpleNamespace(completions=_PlainStudent()))
            getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
            erf._JSONL_DISABLED = True
            erf.logger.setLevel(40)
            try:
                out = []
                for it in items:
                    ei_dict = {
                        "problem": it.problem,
                        "answer": it.answer,
                        "transfer_problem": it.variant.transfer_problem,
                        "transfer_answer": it.variant.transfer_answer,
                        "pre_solve_rate": it.pre_solve_rate_original,
                        "pre_solve_rate_transfer_problem": it.variant.pre_solve_rate,
                        "messages": it.messages,
                    }
                    out.append(await erf.eduardo_reward_func("bigmath", None, it.answer, ei_dict, messages=it.messages, **rk))
                return out
            finally:
                eu._CLIENT_CACHE.clear()
                eu._CLIENT_CACHE.update(prev_c)
                getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
                erf._JSONL_DISABLED = prev_d
                erf.logger.setLevel(prev_l)

        raw_rewards = asyncio.run(_run_raw_upstream())
        self.assertEqual(len(raw_judge_reqs), 96)
        self.assertTrue(all(r["model"] == DEFAULT_JUDGE_SERVED_MODEL for r in raw_judge_reqs))
        self.assertTrue(all(r["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}} for r in raw_judge_reqs))
        # 14 passed lessons * 16 attempts = 224
        self.assertEqual(len(raw_student_reqs), 14 * 16)

        with tempfile.TemporaryDirectory() as td:
            # Run B: sidecar off
            st_off = V4DiskStore(Path(td) / "off")
            off_slot_counter: dict[tuple[str, str], int] = {}

            def j_off(p: dict):
                self.assertEqual(p["model"], DEFAULT_JUDGE_SERVED_MODEL)
                self.assertEqual(p["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
                txt = _expected_judge_text(p["messages"][0]["content"])
                return [(0, txt)]

            def s_off(p: dict):
                k = (p["role"], p["input_sha256"])
                idx = off_slot_counter.get(k, 0)
                off_slot_counter[k] = idx + 1
                return [(0, _expected_student_text(p["messages"], idx))]

            res_off = T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0", items=items, store=st_off, judge_transport=j_off, student_transport=s_off, retry_override=FAST_RETRY
            )
            self.assertTrue(res_off["completed"])
            self.assertEqual(res_off["votes_written"], 96)
            self.assertEqual(res_off["trials_written"], 224)

            # Run C: sidecar v2 with reversed choices + injected missing-index + duplicate-index + single-slot None retry!
            st_v2 = V4DiskStore(Path(td) / "v2")
            j_calls = {"n": 0}
            s_calls = {"n": 0}

            def j_v2(p: dict):
                self.assertEqual(p["model"], DEFAULT_JUDGE_SERVED_MODEL)
                self.assertEqual(p["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
                j_calls["n"] += 1
                txt = _expected_judge_text(p["messages"][0]["content"])
                # Inject missing-index on call 1, duplicate-index on call 2 (both trigger retry & recover!)
                if j_calls["n"] == 1 and p["n"] == 3:
                    return [(0, txt), (2, txt)]  # missing index 1 -> rejected & retried
                if j_calls["n"] == 2 and p["n"] == 3:
                    return [(0, txt), (0, txt), (2, txt)]  # duplicate index 0 -> rejected & retried
                # Return REVERSED order to verify index alignment!
                return list(reversed([(i, txt) for i in range(p["n"])]))

            s_injected_slot_fail = {"done": False, "failed_slot_idx": 0}

            def s_v2(p: dict):
                s_calls["n"] += 1
                # On first n=16 call, fail choice index 0 only (returns None -> retries ONLY slot 0 with n=1!)
                if not s_injected_slot_fail["done"] and p["n"] == 16:
                    s_injected_slot_fail["done"] = True
                    s_injected_slot_fail["failed_slot_idx"] = 0
                    return list(
                        reversed(
                            [
                                (i, None if i == 0 else _expected_student_text(p["messages"], i))
                                for i in range(16)
                            ]
                        )
                    )
                if p["n"] == 1:
                    # Retry for slot 0 only!
                    return [(0, _expected_student_text(p["messages"], s_injected_slot_fail["failed_slot_idx"]))]
                return list(reversed([(i, _expected_student_text(p["messages"], i)) for i in range(p["n"])]))

            res_v2 = T084V4Runner(cfg, speedup="v2").collect_single_variant(
                shard_name="s0", items=items, store=st_v2, judge_transport=j_v2, student_transport=s_v2, retry_override=FAST_RETRY
            )
            self.assertTrue(res_v2["completed"])
            self.assertEqual(res_v2["votes_written"], 96)
            self.assertEqual(res_v2["trials_written"], 224)
            self.assertGreater(res_v2["judge_metrics"]["retry_events"], 0)
            self.assertEqual(res_v2["student_metrics"]["retry_events"], 1)
            # Confirm v2 drastically reduces physical requests vs off
            self.assertLess(res_v2["judge_metrics"]["physical_requests"], res_off["judge_metrics"]["physical_requests"])
            self.assertLess(res_v2["student_metrics"]["physical_requests"], res_off["student_metrics"]["physical_requests"])

            # Verify bit-identical scores across Raw Upstream == off == v2!
            off_lessons, _, _, _ = st_off.load_all()
            v2_lessons, _, _, _ = st_v2.load_all()
            for i in range(16):
                self.assertEqual(off_lessons[i]["online_score"], raw_rewards[i]["score"])
                self.assertEqual(v2_lessons[i]["online_score"], raw_rewards[i]["score"])
                self.assertEqual(off_lessons[i]["messages"], items[i].messages)
                self.assertGreater(len(off_lessons[i]["messages"][2]["content"]), 800)

            # Offline disk reconstruction via REAL upstream eduardo_reward_func for both off and v2
            rec_off = reconstruct_v4_from_disk(Path(td) / "off", cfg=cfg, planned_groups=["src_parity"])
            rec_v2 = reconstruct_v4_from_disk(Path(td) / "v2", cfg=cfg, planned_groups=["src_parity"])
            self.assertTrue(rec_off["ok"], msg=rec_off)
            self.assertTrue(rec_v2["ok"], msg=rec_v2)
            self.assertEqual(rec_off["replay"]["max_abs_score_diff"], 0.0)
            self.assertEqual(rec_v2["replay"]["max_abs_score_diff"], 0.0)
            self.assertEqual(rec_off["stats"]["gate_rejection"]["no_leak_reject_n"], 1)
            self.assertEqual(rec_off["stats"]["gate_rejection"]["teaching_reject_n"], 1)
            self.assertEqual(rec_off["stats"]["gate_rejection"]["any_gate_reject_n"], 2)

    def test_05_cosign_single_variant_16_lesson_groups(self) -> None:
        cfg = T084V4Config()
        v = _make_variant(pre_c=4, pre_d=16)
        items = _make_classrooms(source_id="src_cosign", n=16, variant=v)
        ok_j = lambda p: [(i, OK_JSON) for i in range(p["n"])]
        rej_j = lambda p: [(i, REJ_JSON) for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            # 1. Hidden spread (\fbox{5} vs \boxed{5}) & Fake spread (\boxed{5} + bare \boxed) in off and v2
            for sp in ("off", "v2"):
                # Hidden spread: slot 0 gets \fbox{5}, slots 1..15 get \boxed{5} -> wait: in REAL author grader,
                # BOTH \fbox{5} AND \boxed{5} are CORRECT (acc=1)! Wait: let's check cosign_rework2_check.py!
                # Wait: in cosign_rework2_check.py, kit had a BUG treating \fbox{5} as wrong (0.30258), while AUTHOR
                # got 0.0? NO! Wait: let's check both: \fbox{5} vs \boxed{5} -> author gives acc=1 for BOTH (sd=0.0)!
                # Wait — why did Inbox #11 say "首段 \fbox、其余 \boxed，σ 应为 0.30258"? Let's check!!
                # Aha! In upstream eduardo/utils.py, last_boxed_only_string DOES find \fbox{5},
                # AND _remove_boxed ONLY strips "\boxed{" (if s.startswith("\\boxed{")), else returns None -> acc=0!!
                # Let's verify exact upstream behavior here directly!
                import eduardo.utils as eu
                fbox_v = eu.grade_math_answer(r"\fbox{5}", "5")
                boxed_v = eu.grade_math_answer(r"\boxed{5}", "5")
                bare_v = eu.grade_math_answer(r"\boxed{5}. I put it in \boxed as asked.", "5")
                self.assertEqual(fbox_v["acc"], 0)  # upstream _remove_boxed rejects \fbox{5} -> triggers 0.30258!
                self.assertEqual(boxed_v["acc"], 1)
                self.assertEqual(bare_v["acc"], 1)

                # Hidden spread group: slot 0 -> \fbox{5}, slots 1..15 -> \boxed{5} => σ = 0.30258
                st_hid = V4DiskStore(Path(td) / f"hid_{sp}")
                def s_hid(p: dict):
                    lk = p["lesson_key"]
                    txt = r"\fbox{5}" if lk[4] == 0 else r"\boxed{5}"
                    return [(i, txt) for i in range(p["n"])]

                r_hid = T084V4Runner(cfg, speedup=sp).collect_single_variant(
                    shard_name="s", items=items, store=st_hid, judge_transport=ok_j, student_transport=s_hid, retry_override=FAST_RETRY
                )
                self.assertEqual(r_hid["votes_written"], 96)
                self.assertEqual(r_hid["trials_written"], 256)
                rec_hid = reconstruct_v4_from_disk(Path(td) / f"hid_{sp}", cfg=cfg, planned_groups=["src_cosign"])
                self.assertTrue(rec_hid["ok"], msg=rec_hid)
                self.assertAlmostEqual(rec_hid["stats"]["group_sds"]["src_cosign"], 0.30258, places=5)

                # Fake spread group: slot 0 -> "\boxed{5}. I put it in \boxed as asked.", slots 1..15 -> \boxed{5} => σ = 0.0
                st_fake = V4DiskStore(Path(td) / f"fake_{sp}")
                def s_fake(p: dict):
                    lk = p["lesson_key"]
                    txt = r"\boxed{5}. I put it in \boxed as asked." if lk[4] == 0 else r"\boxed{5}"
                    return [(i, txt) for i in range(p["n"])]

                r_fake = T084V4Runner(cfg, speedup=sp).collect_single_variant(
                    shard_name="s", items=items, store=st_fake, judge_transport=ok_j, student_transport=s_fake, retry_override=FAST_RETRY
                )
                self.assertEqual(r_fake["votes_written"], 96)
                self.assertEqual(r_fake["trials_written"], 256)
                rec_fake = reconstruct_v4_from_disk(Path(td) / f"fake_{sp}", cfg=cfg, planned_groups=["src_cosign"])
                self.assertTrue(rec_fake["ok"], msg=rec_fake)
                self.assertEqual(rec_fake["stats"]["group_sds"]["src_cosign"], 0.0)
                self.assertEqual(rec_fake["stats"]["exact_tie"]["n"], 1)

            # 2. All-rejected 16-lesson group across chunk_size in (None, 16, 4)
            for cs in (None, 16, 4):
                st_rej = V4DiskStore(Path(td) / f"rej_{cs}")
                sc = [0]
                def s_zero(p: dict):
                    sc[0] += p["n"]
                    return [(i, r"\boxed{5}") for i in range(p["n"])]

                r_rej = T084V4Runner(cfg, speedup="v2").collect_single_variant(
                    shard_name="s", items=items, store=st_rej, judge_transport=rej_j, student_transport=s_zero, chunk_size=cs, retry_override=FAST_RETRY
                )
                self.assertTrue(r_rej["completed"])
                self.assertEqual(r_rej["votes_written"], 96)
                self.assertEqual(r_rej["lessons_written"], 16)
                self.assertEqual(r_rej["trials_written"], 0)
                self.assertEqual(sc[0], 0)
                rec_rej = reconstruct_v4_from_disk(Path(td) / f"rej_{cs}", cfg=cfg, planned_groups=["src_cosign"])
                self.assertTrue(rec_rej["ok"], msg=rec_rej)
                self.assertEqual(rec_rej["stats"]["N"], 1)
                self.assertEqual(rec_rej["stats"]["group_sds"]["src_cosign"], 0.0)
                self.assertEqual(rec_rej["stats"]["special_groups"]["all_rejected_groups"], 1)
                lessons_disk, _, _, _ = st_rej.load_all()
                self.assertEqual({l["online_score"] for l in lessons_disk}, {-0.2})
                self.assertTrue(all(l["skipped_gate"] and l["measured_post_solve_rate"] is None and l["measured_delta_solve"] is None for l in lessons_disk))

    def test_06_disk_readback_permissions_tamper_and_1pct_stop_gate(self) -> None:
        cfg = T084V4Config()
        v = _make_variant()
        items = _make_classrooms(source_id="src_gate", n=16, variant=v, long_chinese=True)
        ok_j = lambda p: [(i, OK_JSON) for i in range(p["n"])]
        ok_s = lambda p: [(i, r"\boxed{5}") for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            # 1. Permissions + no-overwrite guard + missing/duplicate rejection
            st = V4DiskStore(Path(td) / "perm")
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0", items=items, store=st, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            self.assertEqual(st.check_permissions(), [])
            with self.assertRaises(FileExistsError):
                T084V4Runner(cfg, speedup="off").collect_single_variant(
                    shard_name="s0", items=items, store=st, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
                )

            # Missing slot (15/16) -> excluded from N
            st_miss = V4DiskStore(Path(td) / "miss")
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0", items=items[:15], store=st_miss, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            stats_miss = compute_v4_group_stats(Path(td) / "miss", planned_groups=["src_gate"])
            self.assertEqual(stats_miss["N"], 0)
            self.assertEqual(stats_miss["incomplete_groups"], 1)

            # Duplicate slot (two slot 0s across two shards) -> excluded from N & flagged by reconstruct
            st_dup = V4DiskStore(Path(td) / "dup")
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0", items=items, store=st_dup, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s1", items=items[:1], store=st_dup, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            stats_dup = compute_v4_group_stats(Path(td) / "dup", planned_groups=["src_gate"])
            self.assertEqual(stats_dup["N"], 0)
            self.assertEqual(stats_dup["duplicate_slot_groups"], 1)

            # 2. 1% Stop Gate on Judge (single block chunk=None AND multi-block LAST block chunk=4)
            for cs in (None, 4):
                st_j = V4DiskStore(Path(td) / f"stop_j_{cs}")
                posttests_in_fail_chunk = [0]
                fail_slot = 0 if cs is None else 15

                def j_fail(p: dict):
                    lk = p["lesson_key"]
                    if lk[4] == fail_slot and p["role"] == "judge_no_leak":
                        # Fail choice 0 permanently (even on n=1 retry) -> 1/96 = 1.04% > 1%
                        return [(i, None if i == 0 else OK_JSON) for i in range(p["n"])]
                    return [(i, OK_JSON) for i in range(p["n"])]

                def s_count(p: dict):
                    lk = p["lesson_key"]
                    if cs is None or lk[4] >= 12:
                        posttests_in_fail_chunk[0] += p["n"]
                    return [(i, r"\boxed{5}") for i in range(p["n"])]

                r_j = T084V4Runner(cfg, speedup="v2").collect_single_variant(
                    shard_name="s0", items=items, store=st_j, judge_transport=j_fail, student_transport=s_count, chunk_size=cs, retry_override=FAST_RETRY
                )
                self.assertTrue(r_j["stop_gate_triggered"])
                self.assertFalse(r_j["completed"])
                self.assertEqual(r_j["interrupted_reason"], "judge_failure_rate_exceeded")
                # ZERO post-tests sent in the breached chunk (and 0 total for single block)!
                self.assertEqual(posttests_in_fail_chunk[0], 0)
                # Reopen store from disk and verify interruption reason & preserved votes
                reopened = V4DiskStore(Path(td) / f"stop_j_{cs}")
                intr = reopened.get_interrupted_shards()
                self.assertEqual(intr["s0"]["interrupted_reason"], "judge_failure_rate_exceeded")
                _, votes_inc, _, _ = reopened.load_all(include_incomplete=True)
                self.assertGreater(len(votes_inc), 0)
                lessons_comp, _, _, _ = reopened.load_all(include_incomplete=False)
                self.assertEqual(len(lessons_comp), 0)

            # 3. 1% Stop Gate on Student (single block chunk=None AND multi-block LAST block chunk=4)
            for cs in (None, 4):
                st_s = V4DiskStore(Path(td) / f"stop_s_{cs}")
                def s_fail(p: dict):
                    lk = p["lesson_key"]
                    if lk[4] == 15:
                        return None  # whole batch of 16 fails -> 16/256 = 6.25% > 1%
                    return [(i, r"\boxed{5}") for i in range(p["n"])]

                r_s = T084V4Runner(cfg, speedup="v2").collect_single_variant(
                    shard_name="s0", items=items, store=st_s, judge_transport=ok_j, student_transport=s_fail, chunk_size=cs, retry_override=FAST_RETRY
                )
                self.assertTrue(r_s["stop_gate_triggered"])
                self.assertFalse(r_s["completed"])
                self.assertEqual(r_s["interrupted_reason"], "student_failure_rate_exceeded")
                reopened_s = V4DiskStore(Path(td) / f"stop_s_{cs}")
                intr_s = reopened_s.get_interrupted_shards()
                self.assertEqual(intr_s["s0"]["interrupted_reason"], "student_failure_rate_exceeded")
                lessons_comp, _, _, _ = reopened_s.load_all(include_incomplete=False)
                self.assertEqual(len(lessons_comp), 0)
                _, votes_inc, trials_inc, _ = reopened_s.load_all(include_incomplete=True)
                self.assertEqual(len(votes_inc), 96)
                self.assertEqual(len(trials_inc), 256)

    def test_07_offline_stats_full_breakdown(self) -> None:
        cfg = T084V4Config()
        v = _make_variant(pre_c=4, pre_d=16)

        with tempfile.TemporaryDirectory() as td:
            st = V4DiskStore(Path(td) / "stats")
            runner = T084V4Runner(cfg, speedup="v2")

            # Group 1: all measured all correct (tie, sd=0)
            g1 = _make_classrooms(source_id="g1_all_right", n=16, variant=v)
            runner.collect_single_variant(
                shard_name="g1", items=g1, store=st,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            # Group 2: all measured all wrong (tie, sd=0, distinct from skipped_gate)
            g2 = _make_classrooms(source_id="g2_all_wrong", n=16, variant=v)
            runner.collect_single_variant(
                shard_name="g2", items=g2, store=st,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{999}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            # Group 3: all rejected (tie, sd=0, counted in N!)
            g3 = _make_classrooms(source_id="g3_all_rej", n=16, variant=v)
            runner.collect_single_variant(
                shard_name="g3", items=g3, store=st,
                judge_transport=lambda p: [(i, REJ_JSON if p["role"] == "judge_teaching" else OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            # Group 4: efficiency-only spread (all 16 post=1.0, slot 0 has >150 visible tokens -> r_length < 0)
            g4 = _make_classrooms(source_id="g4_eff_only", n=16, variant=v, long_slot0_teacher=True)
            runner.collect_single_variant(
                shard_name="g4", items=g4, store=st,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            # Group 6: interrupted shard (student failure > 1%)
            g6 = _make_classrooms(source_id="g6_interrupted", n=16, variant=v)
            runner.collect_single_variant(
                shard_name="g6", items=g6, store=st,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: None if p["lesson_key"][4] == 0 else [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )

            planned = ["g1_all_right", "g2_all_wrong", "g3_all_rej", "g4_eff_only", "g5_missing", "g6_interrupted"]
            rec = reconstruct_v4_from_disk(Path(td) / "stats", cfg=cfg, planned_groups=planned)
            self.assertTrue(rec["ok"], msg=rec)
            s = rec["stats"]
            self.assertEqual(s["protocol_label"], PROTOCOL_LABEL)
            self.assertEqual(s["planned_groups"], 6)
            self.assertEqual(s["N"], 4)
            self.assertEqual(s["missing_groups"], 1)
            self.assertEqual(s["interrupted_groups"], 1)
            self.assertEqual(s["exact_tie"]["n"], 3)
            self.assertEqual(s["special_groups"]["all_rejected_groups"], 1)
            self.assertEqual(s["special_groups"]["all_measured_all_correct_groups"], 2)
            self.assertEqual(s["special_groups"]["all_measured_all_wrong_groups"], 1)
            self.assertEqual(s["special_groups"]["efficiency_only_spread_groups"], 1)
            self.assertEqual(s["gate_rejection"]["no_leak_reject_n"], 0)
            self.assertEqual(s["gate_rejection"]["teaching_reject_n"], 16)
            self.assertEqual(s["gate_rejection"]["any_gate_reject_n"], 16)
            self.assertEqual(s["gate_rejection"]["total_valid_lessons"], 64)


if __name__ == "__main__":
    unittest.main()
