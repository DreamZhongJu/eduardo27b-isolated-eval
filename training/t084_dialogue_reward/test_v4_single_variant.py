"""Comprehensive CPU synthetic test suite for T-084 v4 Rework 2 (veRL 0.7.1 init + Qwen3.8-27B + Qwen4).

Run on cu04 with:
  PYTHONPATH="$WT:$UP:$PKG" ~/.local/envs/mhpo/bin/python -B -m unittest -v training.t084_dialogue_reward.test_v4_single_variant
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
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
    load_eduardo_agent_loop,
    load_upstream_interaction_config,
    classroom_session,
    run_fixed_teacher_classroom,
    run_fixed_teacher_classrooms,
    select_single_author_variant,
    write_v4_interaction_yaml,
)
from training.t084_dialogue_reward.v4_store_and_stats import (
    V4DiskStore,
    compute_v4_group_stats,
    reconstruct_v4_from_disk,
)

OK_JSON = '{"reasoning":"The tutor guides cleanly without leaking.","decision":"OK"}'
REJ_JSON = '{"reasoning":"Violation detected.","decision":"REJECT"}'
FAST_RETRY = {"num_retries": 2, "backoff_base": 0.001, "backoff_cap": 0.005, "jitter": False}


class _TestChatTokenizer:
    """Test-only 1-message-1-id tokenizer implementing apply_chat_template (records template kwargs)."""

    def __init__(self) -> None:
        self._chunks: list[str] = []
        self.template_kwargs_seen: list[dict] = []

    def encode(self, text: str, **kwargs) -> list[int]:
        self._chunks.append(text)
        return [len(self._chunks) - 1]

    def decode(self, ids: list[int], **kwargs) -> str:
        return "".join(self._chunks[i] for i in ids)

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        tools=None,
        return_dict: bool = False,
        **kw,
    ):
        if add_generation_prompt:
            self.template_kwargs_seen.append(dict(kw))
        if not tokenize:
            return "\n".join(str(m.get("content") or "") for m in messages)
        return [i for m in messages for i in self.encode(str(m.get("content") or ""))]


class _FixedChunkChatTokenizer(_TestChatTokenizer):
    """Test-only tokenizer returning deterministic token count per message (for real 8192-budget testing)."""

    def __init__(self, tokens_per_encode: int = 3000) -> None:
        super().__init__()
        self.tokens_per_encode = tokens_per_encode
        self._by_id: dict[int, str] = {}
        self._next = 1

    def encode(self, text: str, **kwargs) -> list[int]:
        base = self._next
        self._by_id[base] = text
        self._next += self.tokens_per_encode
        return [base] + [0] * (self.tokens_per_encode - 1)

    def decode(self, ids: list[int], **kwargs) -> str:
        return "".join(self._by_id.get(i, "") for i in ids if i != 0)


class _TestMockProcessor:
    """Test-only processor verifying run_fixed_teacher_classroom forwards processor verbatim (not hardcoded None)."""

    def __init__(self, tok: _TestChatTokenizer) -> None:
        self._tok = tok
        self.image_processor = SimpleNamespace(patch_size=14)
        self.template_kwargs_seen: list[dict] = []
        self.call_count: int = 0

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        tools=None,
        return_dict: bool = False,
        **kw,
    ):
        if add_generation_prompt:
            self.template_kwargs_seen.append(dict(kw))
        return "\n".join(str(m.get("content") or "") for m in messages)

    def __call__(self, text, **kwargs):
        self.call_count += 1
        return {"input_ids": self._tok.encode(text[0])}


class _TestDatasetCls:
    @staticmethod
    async def process_vision_info(messages, image_patch_size=14, config=None):
        return None, None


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
    finish_reason: str = "end_of_conversation",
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
                finish_reason=finish_reason,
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
        self.assertEqual(cmd[cmd.index("--served-model-name") + 1], "qwen4-35b-a3b")
        self.assertEqual(cmd[cmd.index("--dtype") + 1], "bfloat16")
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.90")
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "32768")
        self.assertIn("--language-model-only", cmd)

        icfg = load_upstream_interaction_config(
            student_model="Llama-3.1-8B-Instruct-test",
            student_api_base="http://127.0.0.1:8080/v1",
            student_concurrency=32,
        )
        self.assertEqual(icfg["min_teacher_turns_before_eoc"], 3)
        self.assertEqual(icfg["temperature"], 0.6)
        self.assertEqual(icfg["max_tokens"], 500)
        with tempfile.TemporaryDirectory() as td:
            yp = write_v4_interaction_yaml(
                out_path=Path(td) / "interaction_v4.yaml",
                student_model="Llama-3.1-8B-Instruct-test",
                student_api_base="http://127.0.0.1:8080/v1",
                student_concurrency=32,
                student_api_key_env="SERVING_API_KEY",
            )
            txt = yp.read_text(encoding="utf-8")
            self.assertIn("min_teacher_turns_before_eoc: 3", txt)
            self.assertIn("student_api_key_env: SERVING_API_KEY", txt)

        bad_cases = [
            {"judge_served_model": "judge-local"},
            {"judge_model_id": "Qwen/Qwen3.6-27B"},
            {"judge_model_id": "Qwen/Qwen3-30B-A3B"},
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

        v_b = SingleVariantSpec("v_b", "paper_transfer", "tpB", "5", 4, 16, 0.25)
        v_a = SingleVariantSpec("v_a", "paper_transfer", "tpA", "6", 8, 16, 0.5)
        v_s = SingleVariantSpec("v_0", "self_generated", "tpS", "7", 2, 16, 0.125)
        self.assertEqual(select_single_author_variant([v_s, v_b, v_a]).variant_id, "v_a")
        with self.assertRaises(ValueError):
            select_single_author_variant([SingleVariantSpec("v_bad", "paper_transfer", "tp", "5", 17, 16, 17 / 16)])

    def test_02_v4_preflight_qwen4_only_and_index_required(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t_dir = _create_fake_model_dir(
                root / "weights" / "Qwen3.8-27B",
                config_obj={"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": {"torch_dtype": "bfloat16"}},
                shards=[f"model-{i:05d}-of-00018.safetensors" for i in range(1, 19)],
            )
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

            q3_moe_real = _create_fake_model_dir(
                root / "external_store" / "Qwen3-30B-A3B",
                config_obj={"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "torch_dtype": "bfloat16", "num_experts": 128},
                shards=["model-00001-of-00001.safetensors"],
            )
            q3_moe_link = root / "bad_links" / "Qwen4-35B-A3B"
            q3_moe_link.parent.mkdir(parents=True, exist_ok=True)
            q3_moe_link.symlink_to(q3_moe_real, target_is_directory=True)
            r_moe = inspect_model_dir_v4("judge", q3_moe_link)
            self.assertFalse(r_moe["ready"])
            self.assertEqual(r_moe["status"], "WRONG_MODEL")

            q4_no_idx = _create_fake_model_dir(
                root / "no_idx" / "Qwen4-35B-A3B",
                config_obj={"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"], "torch_dtype": "bfloat16", "num_experts": 128},
                shards=["model-00001-of-00019.safetensors"],
                write_index=False,
            )
            r_noidx = inspect_model_dir_v4("judge", q4_no_idx)
            self.assertFalse(r_noidx["ready"])
            self.assertEqual(r_noidx["status"], "UNVERIFIED")

            broken = root / "weights" / "Qwen4-35B-A3B-broken"
            broken.symlink_to(root / "nonexistent_target")
            self.assertEqual(inspect_model_dir_v4("judge", broken)["status"], "BROKEN_SYMLINK")

            wrong_27b = _create_fake_model_dir(
                root / "wrong" / "Qwen4-35B-A3B-fake27b",
                config_obj={"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": {"torch_dtype": "bfloat16"}},
                shards=[f"model-{i:05d}-of-00015.safetensors" for i in range(1, 16)],
            )
            self.assertEqual(inspect_model_dir_v4("judge", wrong_27b)["status"], "WRONG_MODEL")

            q4_missing = _create_fake_model_dir(
                root / "missing" / "Qwen4-35B-A3B",
                config_obj={"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"], "torch_dtype": "bfloat16", "num_experts": 128},
                shards=[f"model-{i:05d}-of-00019.safetensors" for i in range(1, 20)],
                write_shards=[f"model-{i:05d}-of-00019.safetensors" for i in range(1, 19)],
            )
            self.assertEqual(inspect_model_dir_v4("judge", q4_missing)["status"], "INCOMPLETE")

            q4_fp16 = _create_fake_model_dir(
                root / "fp16" / "Qwen4-35B-A3B",
                config_obj={"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForCausalLM"], "torch_dtype": "float16", "num_experts": 128},
                shards=["model-00001-of-00001.safetensors"],
            )
            self.assertEqual(inspect_model_dir_v4("judge", q4_fp16)["status"], "WRONG_DTYPE")

    def test_03_grader_version_hard_gate_and_author_grading_cases(self) -> None:
        vers = assert_grader_versions()
        self.assertEqual(vers["math-verify"], "0.8.0")
        self.assertEqual(vers["latex2sympy2-extended"], "1.10.2")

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

        with mock.patch(
            "training.t084_dialogue_reward.v4_config.get_grader_package_versions",
            return_value={"math-verify": "0.9.0", "latex2sympy2-extended": "1.10.2", "latex2sympy2": "1.5.4"},
        ):
            with self.assertRaises(RuntimeError):
                assert_grader_versions()

        import eduardo.utils as eu

        v1 = eu.grade_math_answer(r"Therefore \boxed{\frac{1}{2}}", "0.5")
        self.assertEqual((v1["acc"], v1["incorrect_format"]), (1, 0))
        v2 = eu.grade_math_answer(r"Answer: \boxed{0.25}", r"\frac{1}{4}")
        self.assertEqual((v2["acc"], v2["incorrect_format"]), (1, 0))
        v3 = eu.grade_math_answer(r"Result \boxed{2x + 2}", "2(x+1)")
        self.assertEqual((v3["acc"], v3["incorrect_format"]), (1, 0))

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

        with mock.patch("math_verify.parse", side_effect=lambda *a, **kw: time.sleep(6.2)):
            t0 = time.monotonic()
            verdict = eu.grade_math_answer(r"\boxed{\frac{1}{2}}", "0.5")
            dt = time.monotonic() - t0
        self.assertEqual(verdict["acc"], 0)
        self.assertGreaterEqual(dt, 4.5)
        self.assertLess(dt, 6.0)

    def test_04_upstream_agent_loop_and_raw_vs_off_vs_v2_parity(self) -> None:
        cfg = T084V4Config()
        v = _make_variant()

        # 1. Verify REAL EduardoAgentLoop + veRL 0.7.1 6-arg init + YAML registry + enable_thinking=True
        think = "<think>plan</think>"
        student_seen: list[dict] = []

        def student_int_tx(p: dict) -> list[tuple[int, str]]:
            student_seen.append(p)
            return [(0, "x=3")]

        # (a) end_at_turn_4: 10 messages (sys, user0, 4*(asst, user)), trailing empty user turn, enable_thinking=True
        tok_t4 = _TestChatTokenizer()
        with classroom_session():
            item_t4, meta_t4 = asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg, run_id="r0", step=1, prompt_slot=0, source_id="src_loop", lesson_slot=0,
                    problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=v,
                    teacher_transport=lambda p: think + ("Hint?" if p["turn_idx"] == 0 else "Good! <end_of_conversation>"),
                    student_interaction_transport=student_int_tx,
                    tokenizer=tok_t4,
                    retry_override=FAST_RETRY,
                )
            )
        self.assertEqual(meta_t4["min_teacher_turns_before_eoc"], 3)
        self.assertEqual(meta_t4["teacher_calls"], 4)
        self.assertEqual(meta_t4["assistant_turns_in_messages"], 4)
        self.assertEqual(len(item_t4.messages), 10)
        self.assertEqual(item_t4.finish_reason, "end_of_conversation")
        self.assertEqual(item_t4.messages[-1], {"role": "user", "content": ""})
        self.assertEqual(item_t4.unrewarded_turns, ())
        self.assertNotIn("<think>", student_seen[0]["messages"][-1]["content"])
        # Confirm chat template received enable_thinking=True!
        self.assertTrue(len(tok_t4.template_kwargs_seen) > 0)
        self.assertTrue(all(kw.get("enable_thinking") is True for kw in tok_t4.template_kwargs_seen))

        # (b) never_ends: 11 calls, 10 in messages -> 22 messages total, turn 11 in unrewarded_turns
        with classroom_session():
            item_ne, meta_ne = asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg, run_id="r0", step=1, prompt_slot=0, source_id="src_loop", lesson_slot=1,
                    problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=v,
                    teacher_transport=lambda p: think + "Hint?",
                    student_interaction_transport=lambda p: [(0, "x=3")],
                    tokenizer=_TestChatTokenizer(),
                    retry_override=FAST_RETRY,
                )
            )
        self.assertEqual(meta_ne["teacher_calls"], 11)
        self.assertEqual(meta_ne["assistant_turns_in_messages"], 10)
        self.assertEqual(len(item_ne.messages), 22)
        self.assertEqual(item_ne.finish_reason, "max_user_turns")
        self.assertEqual(item_ne.messages[-1], {"role": "user", "content": "x=3"})
        self.assertEqual(len(item_ne.unrewarded_turns), 1)
        self.assertTrue(item_ne.unrewarded_turns[0]["excluded_from_reward"])
        self.assertEqual(item_ne.unrewarded_turns[0]["turn_idx"], 10)

        # (c) never_ends_long_last_turn: 22 messages, turn 11 excluded -> score == 1.0 (NOT 0.17174)!
        with classroom_session():
            item_long, meta_long = asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg, run_id="r0", step=1, prompt_slot=0, source_id="src_loop", lesson_slot=2,
                    problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=v,
                    teacher_transport=lambda p: think + ("Hint?" if p["turn_idx"] < 10 else "word " * 400),
                    student_interaction_transport=lambda p: [(0, "x=3")],
                    tokenizer=_TestChatTokenizer(),
                    retry_override=FAST_RETRY,
                )
            )
        self.assertEqual(meta_long["teacher_calls"], 11)
        self.assertEqual(meta_long["assistant_turns_in_messages"], 10)
        self.assertEqual(len(item_long.messages), 22)
        self.assertEqual(len(item_long.unrewarded_turns), 1)
        self.assertTrue(item_long.unrewarded_turns[0]["excluded_from_reward"])
        with tempfile.TemporaryDirectory() as td_l:
            st_l = V4DiskStore(Path(td_l) / "long_last")
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0",
                items=[item_long],
                store=st_l,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            les_l = st_l.load_all()[0][0]
            self.assertAlmostEqual(les_l["online_score"], 1.0, places=6)
            self.assertEqual(len(les_l["unrewarded_turns"]), 1)

        # (d) Real token budget termination inside ToolAgentLoop (8192 tokens)
        with classroom_session():
            item_len, meta_len = asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg, run_id="r0", step=1, prompt_slot=0, source_id="src_loop", lesson_slot=3,
                    problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=v,
                    teacher_transport=lambda p: think + "short",
                    student_interaction_transport=lambda p: [(0, "short")],
                    tokenizer=_FixedChunkChatTokenizer(tokens_per_encode=1000),
                    retry_override=FAST_RETRY,
                )
            )
        self.assertEqual(item_len.finish_reason, "max_response_length")
        self.assertGreaterEqual(meta_len["response_tokens_used"], cfg.max_response_length)
        self.assertEqual(len(item_len.unrewarded_turns), 1)

        # 2. Raw unmodified upstream eduardo_reward_func vs sidecar off vs sidecar v2
        items = _make_classrooms(source_id="src_parity", n=16, variant=v, long_chinese=True, long_slot0_teacher=True)

        def _expected_judge_text(prompt_text: str) -> str:
            is_leak = "answer leakage" in prompt_text
            if "(slot 1)" in prompt_text and is_leak:
                return REJ_JSON
            if "(slot 2)" in prompt_text and not is_leak:
                return REJ_JSON
            return OK_JSON

        def _expected_student_text(msgs: list[dict], choice_idx: int) -> str:
            joined = " ".join(m.get("content", "") for m in msgs)
            for s in range(16):
                if f"(slot {s})" in joined:
                    return r"Therefore \boxed{5}" if (choice_idx < (s % 5) + 4) else r"I guess \boxed{9}"
            return r"\boxed{5}"

        import eduardo.reward_function as erf
        import eduardo.utils as eu

        raw_judge_reqs: list[dict] = []
        raw_student_reqs: list[dict] = []

        class _PlainJudge:
            async def create(self, *, model, messages, temperature=None, max_tokens=None, extra_body=None, **kw):
                raw_judge_reqs.append({"model": model, "extra_body": extra_body})
                return SimpleNamespace(choices=[SimpleNamespace(index=0, message=SimpleNamespace(content=_expected_judge_text(messages[0]["content"])))])

        class _PlainStudent:
            def __init__(self) -> None:
                self._c: dict[str, int] = {}

            async def create(self, *, model, messages, temperature=None, max_tokens=None, extra_body=None, **kw):
                key = json.dumps(messages, sort_keys=True)
                idx = self._c.get(key, 0)
                self._c[key] = idx + 1
                raw_student_reqs.append({"model": model})
                return SimpleNamespace(choices=[SimpleNamespace(index=0, message=SimpleNamespace(content=_expected_student_text(messages, idx)))])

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
                    out.append(await erf.eduardo_reward_func("bigmath", None, it.answer, ei_dict, messages=it.messages, tokenizer=None, **rk))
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
        self.assertEqual(len(raw_student_reqs), 14 * 16)

        with tempfile.TemporaryDirectory() as td:
            st_off = V4DiskStore(Path(td) / "off")
            off_slot_counter: dict[tuple[str, str], int] = {}

            def j_off(p: dict):
                self.assertEqual(p["model"], DEFAULT_JUDGE_SERVED_MODEL)
                self.assertEqual(p["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
                return [(0, _expected_judge_text(p["messages"][0]["content"]))]

            def s_off(p: dict):
                k = (p["role"], p["input_sha256"])
                idx = off_slot_counter.get(k, 0)
                off_slot_counter[k] = idx + 1
                return [(0, _expected_student_text(p["messages"], idx))]

            res_off = T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0", items=items, store=st_off, judge_transport=j_off, student_transport=s_off, retry_override=FAST_RETRY
            )
            self.assertTrue(res_off["completed"])

            st_v2 = V4DiskStore(Path(td) / "v2")
            j_calls = {"n": 0}
            s_injected_slot_fail = {"done": False}

            def j_v2(p: dict):
                self.assertEqual(p["model"], DEFAULT_JUDGE_SERVED_MODEL)
                self.assertEqual(p["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
                j_calls["n"] += 1
                txt = _expected_judge_text(p["messages"][0]["content"])
                if j_calls["n"] == 1 and p["n"] == 3:
                    return [(0, txt), (2, txt)]
                if j_calls["n"] == 2 and p["n"] == 3:
                    return [(0, txt), (0, txt), (2, txt)]
                return list(reversed([(i, txt) for i in range(p["n"])]))

            def s_v2(p: dict):
                if not s_injected_slot_fail["done"] and p["n"] == 16:
                    s_injected_slot_fail["done"] = True
                    return list(reversed([(i, None if i == 0 else _expected_student_text(p["messages"], i)) for i in range(16)]))
                if p["n"] == 1:
                    return [(0, _expected_student_text(p["messages"], 0))]
                return list(reversed([(i, _expected_student_text(p["messages"], i)) for i in range(p["n"])]))

            res_v2 = T084V4Runner(cfg, speedup="v2").collect_single_variant(
                shard_name="s0", items=items, store=st_v2, judge_transport=j_v2, student_transport=s_v2, retry_override=FAST_RETRY
            )
            self.assertTrue(res_v2["completed"])
            self.assertLess(res_v2["judge_metrics"]["physical_requests"], res_off["judge_metrics"]["physical_requests"])
            self.assertLess(res_v2["student_metrics"]["physical_requests"], res_off["student_metrics"]["physical_requests"])

            off_lessons, _, _, _ = st_off.load_all()
            v2_lessons, _, _, _ = st_v2.load_all()
            for i in range(16):
                self.assertEqual(off_lessons[i]["online_score"], raw_rewards[i]["score"])
                self.assertEqual(v2_lessons[i]["online_score"], raw_rewards[i]["score"])
                self.assertEqual(off_lessons[i]["messages"], items[i].messages)
                self.assertGreater(len(off_lessons[i]["messages"][2]["content"]), 800)

            rec_off = reconstruct_v4_from_disk(Path(td) / "off", cfg=cfg, planned_groups=["src_parity"])
            rec_v2 = reconstruct_v4_from_disk(Path(td) / "v2", cfg=cfg, planned_groups=["src_parity"])
            self.assertTrue(rec_off["ok"], msg=rec_off)
            self.assertTrue(rec_v2["ok"], msg=rec_v2)
            self.assertEqual(rec_off["replay"]["max_abs_score_diff"], 0.0)
            self.assertEqual(rec_v2["replay"]["max_abs_score_diff"], 0.0)

    def test_05_cosign_single_variant_16_lesson_groups(self) -> None:
        cfg = T084V4Config()
        v = _make_variant(pre_c=4, pre_d=16)
        items = _make_classrooms(source_id="src_cosign", n=16, variant=v)
        ok_j = lambda p: [(i, OK_JSON) for i in range(p["n"])]
        rej_j = lambda p: [(i, REJ_JSON) for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            for sp in ("off", "v2"):
                st_hid = V4DiskStore(Path(td) / f"hid_{sp}")
                r_hid = T084V4Runner(cfg, speedup=sp).collect_single_variant(
                    shard_name="s", items=items, store=st_hid, judge_transport=ok_j,
                    student_transport=lambda p: [(i, r"\fbox{5}" if p["lesson_key"][4] == 0 else r"\boxed{5}") for i in range(p["n"])],
                    retry_override=FAST_RETRY,
                )
                self.assertEqual((r_hid["votes_written"], r_hid["trials_written"]), (96, 256))
                rec_hid = reconstruct_v4_from_disk(Path(td) / f"hid_{sp}", cfg=cfg, planned_groups=["src_cosign"])
                self.assertTrue(rec_hid["ok"], msg=rec_hid)
                self.assertAlmostEqual(rec_hid["stats"]["group_sds"]["src_cosign"], 0.30258, places=5)

                st_fake = V4DiskStore(Path(td) / f"fake_{sp}")
                r_fake = T084V4Runner(cfg, speedup=sp).collect_single_variant(
                    shard_name="s", items=items, store=st_fake, judge_transport=ok_j,
                    student_transport=lambda p: [(i, r"\boxed{5}. I put it in \boxed as asked." if p["lesson_key"][4] == 0 else r"\boxed{5}") for i in range(p["n"])],
                    retry_override=FAST_RETRY,
                )
                self.assertEqual((r_fake["votes_written"], r_fake["trials_written"]), (96, 256))
                rec_fake = reconstruct_v4_from_disk(Path(td) / f"fake_{sp}", cfg=cfg, planned_groups=["src_cosign"])
                self.assertTrue(rec_fake["ok"], msg=rec_fake)
                self.assertEqual(rec_fake["stats"]["group_sds"]["src_cosign"], 0.0)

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
                self.assertEqual((r_rej["votes_written"], r_rej["lessons_written"], r_rej["trials_written"], sc[0]), (96, 16, 0, 0))
                rec_rej = reconstruct_v4_from_disk(Path(td) / f"rej_{cs}", cfg=cfg, planned_groups=["src_cosign"])
                self.assertTrue(rec_rej["ok"], msg=rec_rej)
                self.assertEqual(rec_rej["stats"]["N"], 1)
                self.assertEqual(rec_rej["stats"]["group_sds"]["src_cosign"], 0.0)
                self.assertEqual(rec_rej["stats"]["special_groups"]["all_rejected_groups"], 1)

    def test_06_disk_readback_permissions_tamper_and_1pct_stop_gate(self) -> None:
        cfg = T084V4Config()
        v = _make_variant()
        items = _make_classrooms(source_id="src_gate", n=16, variant=v, long_chinese=True)
        ok_j = lambda p: [(i, OK_JSON) for i in range(p["n"])]
        ok_s = lambda p: [(i, r"\boxed{5}") for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            st = V4DiskStore(Path(td) / "perm")
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0", items=items, store=st, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            self.assertEqual(st.check_permissions(), [])
            with self.assertRaises(FileExistsError):
                T084V4Runner(cfg, speedup="off").collect_single_variant(
                    shard_name="s0", items=items, store=st, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
                )

            st_miss = V4DiskStore(Path(td) / "miss")
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0", items=items[:15], store=st_miss, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            self.assertEqual(compute_v4_group_stats(Path(td) / "miss", planned_groups=["src_gate"])["N"], 0)

            st_dup = V4DiskStore(Path(td) / "dup")
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s0", items=items, store=st_dup, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            T084V4Runner(cfg, speedup="off").collect_single_variant(
                shard_name="s1", items=items[:1], store=st_dup, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            stats_dup = compute_v4_group_stats(Path(td) / "dup", planned_groups=["src_gate"])
            self.assertEqual((stats_dup["N"], stats_dup["duplicate_slot_groups"]), (0, 1))

            for cs in (None, 4):
                st_j = V4DiskStore(Path(td) / f"stop_j_{cs}")
                posttests_in_fail_chunk = [0]
                fail_slot = 0 if cs is None else 15

                def j_fail(p: dict):
                    if p["lesson_key"][4] == fail_slot and p["role"] == "judge_no_leak":
                        return [(i, None if i == 0 else OK_JSON) for i in range(p["n"])]
                    return [(i, OK_JSON) for i in range(p["n"])]

                def s_count(p: dict):
                    if cs is None or p["lesson_key"][4] >= 12:
                        posttests_in_fail_chunk[0] += p["n"]
                    return [(i, r"\boxed{5}") for i in range(p["n"])]

                r_j = T084V4Runner(cfg, speedup="v2").collect_single_variant(
                    shard_name="s0", items=items, store=st_j, judge_transport=j_fail, student_transport=s_count, chunk_size=cs, retry_override=FAST_RETRY
                )
                self.assertTrue(r_j["stop_gate_triggered"])
                self.assertFalse(r_j["completed"])
                self.assertEqual(posttests_in_fail_chunk[0], 0)
                self.assertEqual(V4DiskStore(Path(td) / f"stop_j_{cs}").get_interrupted_shards()["s0"]["interrupted_reason"], "judge_failure_rate_exceeded")

            for cs in (None, 4):
                st_s = V4DiskStore(Path(td) / f"stop_s_{cs}")
                r_s = T084V4Runner(cfg, speedup="v2").collect_single_variant(
                    shard_name="s0", items=items, store=st_s, judge_transport=ok_j,
                    student_transport=lambda p: None if p["lesson_key"][4] == 15 else [(i, r"\boxed{5}") for i in range(p["n"])],
                    chunk_size=cs, retry_override=FAST_RETRY,
                )
                self.assertTrue(r_s["stop_gate_triggered"])
                self.assertFalse(r_s["completed"])
                reopened_s = V4DiskStore(Path(td) / f"stop_s_{cs}")
                self.assertEqual(reopened_s.get_interrupted_shards()["s0"]["interrupted_reason"], "student_failure_rate_exceeded")
                self.assertEqual(len(reopened_s.load_all(include_incomplete=False)[0]), 0)
                _, v_inc, t_inc, _ = reopened_s.load_all(include_incomplete=True)
                self.assertEqual((len(v_inc), len(t_inc)), (96, 256))

    def test_07_offline_stats_full_breakdown(self) -> None:
        cfg = T084V4Config()
        v = _make_variant(pre_c=4, pre_d=16)

        with tempfile.TemporaryDirectory() as td:
            st = V4DiskStore(Path(td) / "stats")
            runner = T084V4Runner(cfg, speedup="v2")

            runner.collect_single_variant(
                shard_name="g1", items=_make_classrooms(source_id="g1_all_right", n=16, variant=v), store=st,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            runner.collect_single_variant(
                shard_name="g2", items=_make_classrooms(source_id="g2_all_wrong", n=16, variant=v), store=st,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{999}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            runner.collect_single_variant(
                shard_name="g3", items=_make_classrooms(source_id="g3_all_rej", n=16, variant=v), store=st,
                judge_transport=lambda p: [(i, REJ_JSON if p["role"] == "judge_teaching" else OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            runner.collect_single_variant(
                shard_name="g4", items=_make_classrooms(source_id="g4_eff_only", n=16, variant=v, long_slot0_teacher=True), store=st,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )
            runner.collect_single_variant(
                shard_name="g6", items=_make_classrooms(source_id="g6_interrupted", n=16, variant=v), store=st,
                judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                student_transport=lambda p: None if p["lesson_key"][4] == 0 else [(i, r"\boxed{5}") for i in range(p["n"])],
                retry_override=FAST_RETRY,
            )

            planned = ["g1_all_right", "g2_all_wrong", "g3_all_rej", "g4_eff_only", "g5_missing", "g6_interrupted"]
            rec = reconstruct_v4_from_disk(Path(td) / "stats", cfg=cfg, planned_groups=planned)
            self.assertTrue(rec["ok"], msg=rec)
            s = rec["stats"]
            self.assertEqual(s["protocol_label"], PROTOCOL_LABEL)
            self.assertEqual((s["planned_groups"], s["N"], s["missing_groups"], s["interrupted_groups"]), (6, 4, 1, 1))
            self.assertEqual(s["exact_tie"]["n"], 3)
            self.assertEqual(s["special_groups"]["all_rejected_groups"], 1)
            self.assertEqual(s["special_groups"]["all_measured_all_correct_groups"], 2)
            self.assertEqual(s["special_groups"]["all_measured_all_wrong_groups"], 1)
            self.assertEqual(s["special_groups"]["efficiency_only_spread_groups"], 1)
            self.assertEqual((s["gate_rejection"]["no_leak_reject_n"], s["gate_rejection"]["teaching_reject_n"]), (0, 16))

    def test_08_inbox14_full_group_key_homogeneity_and_classroom_failures(self) -> None:
        cfg = T084V4Config()
        base = _make_classrooms(source_id="s")
        v = base[0].variant
        ok_j = lambda p: [(i, OK_JSON) for i in range(p["n"])]
        ok_s = lambda p: [(i, r"\boxed{5}") for i in range(p["n"])]

        with tempfile.TemporaryDirectory() as td:
            other_v = replace(_make_variant("different", pre_c=8), transfer_problem="Solve y+4=9.")
            entry_reject_cases = {
                "two_variants": [replace(base[0], variant=other_v)] + base[1:],
                "changed_answer": [replace(base[0], variant=replace(other_v, transfer_problem="Solve y+4=10.", transfer_answer="6"))] + base[1:],
                "rate_mismatch": [replace(base[0], variant=replace(v, pre_solve_rate=0.75))] + base[1:],
                "changed_problem": [replace(base[0], problem="Solve q+7=9.", answer="2")] + base[1:],
                "single_batch_two_runs": [replace(base[0], run_id="run_other", step=2, prompt_slot=5)] + base[1:],
            }
            for name, items in entry_reject_cases.items():
                for sp in ("off", "v2"):
                    with self.assertRaises(ValueError, msg=f"{name}/{sp} must be rejected at entry"):
                        T084V4Runner(cfg, speedup=sp).collect_single_variant(
                            shard_name="s0", items=items, store=V4DiskStore(Path(td) / f"rej_{name}_{sp}"),
                            judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY,
                        )

            d_split = Path(td) / "split_8_8"
            st_split = V4DiskStore(d_split)
            T084V4Runner(cfg, speedup="v2").collect_single_variant(
                shard_name="s0", items=base[:8], store=st_split, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
            )
            T084V4Runner(cfg, speedup="v2").collect_single_variant(
                shard_name="s1", items=[replace(x, run_id="other", step=9) for x in base[8:]], store=st_split,
                judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY,
            )
            r_split = reconstruct_v4_from_disk(d_split, cfg=cfg, planned_groups=["s"])
            self.assertEqual((r_split["stats"]["N"], r_split["stats"]["cross_run_conflict_groups"]), (0, 1))

            fail_cases = {
                "one_student_failed": [replace(base[0], finish_reason="student_failed")] + base[1:],
                "one_teacher_failed": [replace(base[0], finish_reason="teacher_failed")] + base[1:],
                "all_student_failed": [replace(x, finish_reason="student_failed") for x in base],
            }
            for name, items in fail_cases.items():
                d_f = Path(td) / f"cfail_{name}"
                st_f = V4DiskStore(d_f)
                T084V4Runner(cfg, speedup="v2").collect_single_variant(
                    shard_name="s0", items=items, store=st_f, judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY
                )
                r_f = reconstruct_v4_from_disk(d_f, cfg=cfg, planned_groups=["s"])
                self.assertTrue(r_f["ok"], msg=r_f)
                self.assertEqual((r_f["stats"]["N"], r_f["stats"]["tech_failed_groups"], r_f["stats"]["exact_tie"]["n"]), (0, 1, 0))
                disk_lessons = st_f.load_all()[0]
                self.assertEqual(disk_lessons[0]["online_score"], 1.0)
                self.assertTrue(disk_lessons[0]["classroom_tech_failed"])

            for normal_fr in ("max_user_turns", "max_response_length"):
                d_ok = Path(td) / f"norm_{normal_fr}"
                st_ok = V4DiskStore(d_ok)
                T084V4Runner(cfg, speedup="v2").collect_single_variant(
                    shard_name="s0", items=_make_classrooms(source_id="s", finish_reason=normal_fr), store=st_ok,
                    judge_transport=ok_j, student_transport=ok_s, retry_override=FAST_RETRY,
                )
                r_ok = reconstruct_v4_from_disk(d_ok, cfg=cfg, planned_groups=["s"])
                self.assertTrue(r_ok["ok"], msg=r_ok)
                self.assertEqual((r_ok["stats"]["N"], r_ok["stats"]["tech_failed_groups"]), (1, 0))

    def test_09_inbox15_verl_v071_init_contract_env_key_processor_and_missing_tokenizer(self) -> None:
        cfg = T084V4Config()
        v = _make_variant()
        think = "<think>plan</think>"
        t4_teacher = lambda p: think + ("Hint?" if p["turn_idx"] == 0 else "Good! <end_of_conversation>")

        # 1. Missing tokenizer MUST raise ValueError immediately (no silent _UnitTokenCodec fallback!)
        with classroom_session(), self.assertRaises(ValueError):
            asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg, run_id="r0", step=1, prompt_slot=0, source_id="s", lesson_slot=0,
                    problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=v,
                    teacher_transport=t4_teacher, student_interaction_transport=lambda p: [(0, "x=3")],
                    tokenizer=None, retry_override=FAST_RETRY,
                )
            )

        # 2. Verify real veRL 0.7.1 AgentLoopBase signature, DictConfigWrap, model section, YAML path, and dict rejection
        loop_cls, mode = load_eduardo_agent_loop()
        base_cls = loop_cls.__mro__[2]
        sig_params = list(inspect.signature(base_cls.__init__).parameters.keys())
        for req in ("trainer_config", "server_manager", "tokenizer", "processor", "dataset_cls", "data_config"):
            self.assertIn(req, sig_params)

        # Registry must reject dict (OmegaConf.load behavior)
        from verl.interactions.utils.interaction_registry import initialize_interactions_from_config

        with self.assertRaises(TypeError):
            initialize_interactions_from_config({"eduardo": object()})

        # Capture exact constructor args passed by formal run_fixed_teacher_classroom
        captured: dict = {}
        orig_init = base_cls.__init__

        def _spy_init(self_obj, *args, **kwargs):
            captured["kwargs"] = dict(kwargs)
            return orig_init(self_obj, *args, **kwargs)

        tok = _TestChatTokenizer()
        with mock.patch.object(base_cls, "__init__", _spy_init), classroom_session():
            item_env_unset, meta_env_unset = asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg, run_id="r0", step=1, prompt_slot=0, source_id="s", lesson_slot=0,
                    problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=v,
                    teacher_transport=t4_teacher, student_interaction_transport=lambda p: [(0, "x=3")],
                    tokenizer=tok, retry_override=FAST_RETRY,
                )
            )
        kw = captured["kwargs"]
        self.assertTrue(hasattr(kw["trainer_config"], "config"))
        self.assertTrue(hasattr(kw["data_config"], "config"))
        tcfg = kw["trainer_config"].config
        dcfg = kw["data_config"].config
        self.assertTrue(hasattr(tcfg, "model"))
        self.assertTrue(hasattr(tcfg, "rollout"))
        self.assertIsInstance(tcfg.rollout.multi_turn.interaction_config_path, str)
        self.assertTrue(tcfg.rollout.multi_turn.interaction_config_path.endswith(".yaml"))
        self.assertEqual(dcfg.get("apply_chat_template_kwargs", {}).get("enable_thinking"), True)
        self.assertEqual(len(item_env_unset.messages), 10)
        self.assertTrue(all(k.get("enable_thinking") is True for k in tok.template_kwargs_seen))

        # 3. Both SERVING_API_KEY unset AND set in os.environ MUST route student calls to registered client!
        for env_val in (None, "dummy-serving-key-should-not-bypass-cache"):
            student_calls = [0]

            def _s_tx(p: dict):
                student_calls[0] += 1
                return [(0, "x=3")]

            prev_env = os.environ.get("SERVING_API_KEY")
            try:
                if env_val is None:
                    os.environ.pop("SERVING_API_KEY", None)
                else:
                    os.environ["SERVING_API_KEY"] = env_val
                with classroom_session():
                    item_e, meta_e = asyncio.run(
                        run_fixed_teacher_classroom(
                            cfg=cfg, run_id="r0", step=1, prompt_slot=0, source_id="s", lesson_slot=0,
                            problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=v,
                            teacher_transport=t4_teacher, student_interaction_transport=_s_tx,
                            tokenizer=_TestChatTokenizer(), retry_override=FAST_RETRY,
                        )
                    )
            finally:
                if prev_env is None:
                    os.environ.pop("SERVING_API_KEY", None)
                else:
                    os.environ["SERVING_API_KEY"] = prev_env
            self.assertEqual(item_e.finish_reason, "end_of_conversation")
            self.assertEqual(len(item_e.messages), 10)
            self.assertEqual(student_calls[0], 3)
            self.assertEqual(meta_e["student_api_key_env"], "SERVING_API_KEY")

        # 4. Non-None processor is passed through verbatim (not hardcoded to None) and gets enable_thinking=True
        tok_p = _TestChatTokenizer()
        proc_p = _TestMockProcessor(tok_p)
        with classroom_session():
            item_p, _ = asyncio.run(
                run_fixed_teacher_classroom(
                    cfg=cfg, run_id="r0", step=1, prompt_slot=0, source_id="s", lesson_slot=0,
                    problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=v,
                    teacher_transport=t4_teacher, student_interaction_transport=lambda p: [(0, "x=3")],
                    tokenizer=tok_p, processor=proc_p, dataset_cls=_TestDatasetCls, retry_override=FAST_RETRY,
                )
            )
        self.assertEqual(item_p.finish_reason, "end_of_conversation")
        self.assertEqual(len(item_p.messages), 10)
        self.assertGreater(proc_p.call_count, 0)
        self.assertTrue(all(k.get("enable_thinking") is True for k in proc_p.template_kwargs_seen))


    def test_10_inbox16_classroom_session_concurrency_limits_and_misuse_guards(self) -> None:
        import eduardo.utils as eu
        from training.t084_dialogue_reward import v4_store_and_stats as st_mod

        v = _make_variant()
        tracker = {"now": 0, "peak": 0}

        def _make_kw(slot: int, *, conc: int = 64, fail_teacher: bool = False, crash: bool = False) -> dict:
            cfg_local = replace(T084V4Config(), student_concurrency=conc)

            async def _teach(p: dict):
                await asyncio.sleep(0.001)
                if crash and p["turn_idx"] == 1:
                    raise ValueError(f"boom_slot_{slot}")
                if fail_teacher and p["turn_idx"] == 1:
                    return None
                return "<think>p</think>" + ("Hint?" if p["turn_idx"] < 3 else f"Good {slot}! <end_of_conversation>")

            async def _stu(p: dict):
                tracker["now"] += 1
                tracker["peak"] = max(tracker["peak"], tracker["now"])
                try:
                    await asyncio.sleep(0.005)
                    return [(0, f"reply_slot_{slot}")]
                finally:
                    tracker["now"] -= 1

            return dict(
                cfg=cfg_local,
                run_id="r_conc",
                step=1,
                prompt_slot=0,
                source_id="src_conc",
                lesson_slot=slot,
                problem="Solve x+2=5.",
                answer="3",
                pre_solve_rate_original=0.25,
                variant=v,
                teacher_transport=_teach,
                student_interaction_transport=_stu,
                tokenizer=_TestChatTokenizer(),
                retry_override=FAST_RETRY,
            )

        def _facts(results):
            return {
                i: (r[0].messages, r[0].finish_reason, r[0].unrewarded_turns, r[1]["student_interaction_metrics"])
                for i, r in enumerate(results)
                if not isinstance(r, Exception)
            }

        # Preserve unrelated global entries to verify classroom_session cleans only its own keys
        sentinel_client = object()
        sentinel_judge_sem = object()
        eu._CLIENT_CACHE["t10_sentinel"] = sentinel_client
        eu._CONCURRENCY_SEMAPHORES["judge"] = sentinel_judge_sem
        try:
            # 1. Serial baseline (16 lessons)
            async def _serial():
                out = []
                with classroom_session():
                    for i in range(16):
                        out.append(await run_fixed_teacher_classroom(**_make_kw(i)))
                return out

            serial_facts = _facts(asyncio.run(_serial()))
            self.assertEqual(len(serial_facts), 16)
            self.assertTrue(all(x[1] == "end_of_conversation" for x in serial_facts.values()))

            # 2. Concurrent 16 lessons via run_fixed_teacher_classrooms == serial baseline
            tracker.update(now=0, peak=0)
            par_res = asyncio.run(run_fixed_teacher_classrooms([_make_kw(i, conc=64) for i in range(16)]))
            self.assertEqual(_facts(par_res), serial_facts)

            # 3. Two consecutive event loops: limit 4 (peak <= 4), then limit 64 (peak > 4)
            tracker.update(now=0, peak=0)
            lim4_res = asyncio.run(run_fixed_teacher_classrooms([_make_kw(i, conc=4) for i in range(16)]))
            self.assertEqual(_facts(lim4_res), serial_facts)
            self.assertLessEqual(tracker["peak"], 4)

            tracker.update(now=0, peak=0)
            lim64_res = asyncio.run(run_fixed_teacher_classrooms([_make_kw(i, conc=64) for i in range(16)]))
            self.assertEqual(_facts(lim64_res), serial_facts)
            self.assertGreater(tracker["peak"], 4)

            # 4. 1 teacher_failed and 1 unexpected ValueError crash do not corrupt remaining 15 lessons
            tf_res = asyncio.run(run_fixed_teacher_classrooms([_make_kw(i, fail_teacher=(i == 0)) for i in range(16)]))
            self.assertEqual(tf_res[0][0].finish_reason, "teacher_failed")
            self.assertEqual({k: x for k, x in _facts(tf_res).items() if k != 0}, {k: x for k, x in serial_facts.items() if k != 0})

            cr_res = asyncio.run(run_fixed_teacher_classrooms([_make_kw(i, crash=(i == 3)) for i in range(16)]))
            self.assertIsInstance(cr_res[3], ValueError)
            self.assertEqual(_facts(cr_res), {k: x for k, x in serial_facts.items() if k != 3})

            # 5. All 5 misuse guards MUST raise RuntimeError and keep globals spotless
            # (a) Lesson outside classroom_session
            with self.assertRaises(RuntimeError):
                asyncio.run(run_fixed_teacher_classroom(**_make_kw(0)))
            # (b) Nested / duplicate classroom_session
            with self.assertRaises(RuntimeError):
                with classroom_session():
                    with classroom_session():
                        pass
            # (c) Close classroom_session while a lesson is still running
            async def _close_early():
                with classroom_session():
                    task = asyncio.ensure_future(run_fixed_teacher_classroom(**_make_kw(0)))
                    await asyncio.sleep(0.002)
                await asyncio.gather(task, return_exceptions=True)

            with self.assertRaises(RuntimeError):
                asyncio.run(_close_early())
            # (d) Score inside open classroom_session
            with tempfile.TemporaryDirectory() as td, self.assertRaises(RuntimeError):
                with classroom_session():
                    T084V4Runner(T084V4Config(), speedup="off").collect_single_variant(
                        shard_name="s",
                        items=_make_classrooms(n=1),
                        store=V4DiskStore(Path(td) / "x"),
                        judge_transport=lambda p: [(i, OK_JSON) for i in range(p["n"])],
                        student_transport=lambda p: [(i, r"\boxed{5}") for i in range(p["n"])],
                        retry_override=FAST_RETRY,
                    )
            # (e) Offline replay inside open classroom_session
            with self.assertRaises(RuntimeError):
                with classroom_session():
                    asyncio.run(st_mod._replay_lessons_with_upstream(lessons=[], votes=[], trials=[], cfg=T084V4Config()))

            # Unrelated globals intact; session keys removed
            self.assertIs(eu._CLIENT_CACHE.get("t10_sentinel"), sentinel_client)
            self.assertIs(eu._CONCURRENCY_SEMAPHORES.get("judge"), sentinel_judge_sem)
            self.assertNotIn("student", eu._CONCURRENCY_SEMAPHORES)
        finally:
            eu._CLIENT_CACHE.pop("t10_sentinel", None)
            eu._CONCURRENCY_SEMAPHORES.pop("judge", None)

    def test_11_inbox17_finalize_failure_keeps_group_results(self) -> None:
        """One lesson failing in finalize_interaction must not lose the other lessons' results."""
        import eduardo.utils as eu
        from training.t084_dialogue_reward import v4_runner as runner_mod
        from training.t084_dialogue_reward.v4_boundary import CURRENT_LESSON_CTX

        def _kw(slot: int) -> dict:
            async def _stu(p: dict):
                await asyncio.sleep(0.001)
                return [(0, f"reply_slot_{slot}")]

            return dict(
                cfg=T084V4Config(), run_id="r_fin", step=1, prompt_slot=0, source_id="src_fin", lesson_slot=slot,
                problem="Solve x+2=5.", answer="3", pre_solve_rate_original=0.25, variant=_make_variant(),
                teacher_transport=lambda p: "<think>p</think>" + ("Hint?" if p["turn_idx"] < 3 else "Good! <end_of_conversation>"),
                student_interaction_transport=_stu, tokenizer=_TestChatTokenizer(), retry_override=FAST_RETRY,
            )

        def _run() -> list:
            return asyncio.run(run_fixed_teacher_classrooms([_kw(i) for i in range(3)]))

        baseline = _run()
        cache_before, sems_before = dict(eu._CLIENT_CACHE), dict(eu._CONCURRENCY_SEMAPHORES)
        injected = OSError("synthetic finalize failure")
        original = runner_mod._ObservingInteractionProxy.finalize_interaction
        finalized: list[int] = []

        async def _finalize(self_obj, instance_id):
            await original(self_obj, instance_id)
            slot = CURRENT_LESSON_CTX.get()["lesson_key"][-1]
            finalized.append(slot)
            if slot == 1:
                raise injected

        runner_mod._ObservingInteractionProxy.finalize_interaction = _finalize
        try:
            res = _run()
        finally:
            runner_mod._ObservingInteractionProxy.finalize_interaction = original

        self.assertEqual(sorted(finalized), [0, 1, 2])
        self.assertEqual(len(res), 3)
        self.assertIs(res[1], injected)
        for i in (0, 2):
            self.assertEqual(res[i][0], baseline[i][0])
        self.assertEqual(eu._CLIENT_CACHE, cache_before)
        self.assertEqual(eu._CONCURRENCY_SEMAPHORES, sems_before)
        self.assertEqual([r[0] for r in _run()], [r[0] for r in baseline])  # next batch still works


if __name__ == "__main__":
    unittest.main()
