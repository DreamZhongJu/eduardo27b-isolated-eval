"""T-076 Stage 0 CPU synthetic unit tests (Rework 1: positive + negative + 7x3 E2E).

Covers all T-076 v1, Common Spec (2026-12-19), and Inbox #2 acceptance criteria:
  1. 3 cross-backbone prompt pairs exact equality (C1==A1, C2==A3, C3==A6) + A4==C1 before substitution
  2. Forbidden test/train path guard
  3. Sentinel Turn 1 & Turn 2+ memory injection (ONLY A6 & C3), non-empty `messages` contract, student isolation
  4. Native template serialization & stop-token diff probe (Qwen3.6 vs Qwen3.8 vs Eduardo)
  5. Weight locks (18-shard LFS SHA-256, symlink, quantized config rejected) + strict frozen pretest (missing/bad-hash -> rc!=0)
  6. Empty reply, truncation, and wrong service/model routing hard-stop
  7. Two-group E2E through actual `execute_group_run` (7 x 3 = 21 rollouts):
     - non-empty `messages` in every record
     - bit-for-bit scoring parity with T-070 `evaluate_dialogue_posttest_mode` (Tiered-HW G/W, Eduardo G, pre/post acc)
     - exact per-(hw_key, sample_idx) closure (21 x 3 x 16 = 1,008 attempts)
     - judge & posttest latency telemetry recorded
     - idempotent resume (second run computes 0 new slots, reuses all 21)
  8. Negative cache tampering: editing 1 message invalidates that slot; resume recomputes ONLY that 1 slot
  9. Negative reconciliation: missing whole posttest block, missing 1 single attempt (15/16), duplicate slot key -> closed_ok=False
 10. Negative >1% live failure rate: immediate dispatch halt (`skipped_due_to_abort > 0`, `rc=2`)
 11. Paired bootstrap (seed=42, shared draws, DiD) + interleaved rotation + dry-run CLI
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

# Lightweight eduardo stub ONLY when author `eduardo` package is absent (cu04 CPU env)
if "eduardo" not in sys.modules:
    try:
        import eduardo  # noqa: F401
    except ImportError:
        _edu = types.ModuleType("eduardo")
        _edu.__path__ = []
        _eu = types.ModuleType("eduardo.utils")
        _em = types.ModuleType("eduardo.metrics")
        _erf = types.ModuleType("eduardo.reward_function")

        async def _call_openai_with_retries(fn, *args, **kwargs):
            return await fn(*args)

        def _grade_math_answer(pred, gold, **kwargs):
            return str(gold).strip() in str(pred)

        def _correctness(preds, gold, **kwargs):
            return (sum(1.0 for p in preds if _grade_math_answer(p, gold)) / len(preds)) if preds else 0.0

        async def _judge_quality(*args, **kwargs):
            return 1.0

        _eu.call_openai_with_retries = _call_openai_with_retries
        _eu.grade_math_answer = _grade_math_answer
        _eu.get_async_openai_client = lambda *a, **kw: None
        _eu.get_concurrency_semaphore = lambda *a, **kw: None
        _eu.strip_teacher_controls = lambda text: str(text or "").replace("<end_of_conversation>", "").strip()
        _em.correctness = _correctness
        _em.judge_quality = _judge_quality
        _em.judge_pedagogical_quality = _judge_quality
        _em.judge_solution_leakage = _judge_quality
        _edu.utils = _eu
        _edu.metrics = _em
        _edu.reward_function = _erf
        sys.modules["eduardo"] = _edu
        sys.modules["eduardo.utils"] = _eu
        sys.modules["eduardo.metrics"] = _em
        sys.modules["eduardo.reward_function"] = _erf

from training.t070_csbsp_supplement.arm_configs import assert_no_forbidden_stage01_path
from training.t070_csbsp_supplement.live_rollout import evaluate_dialogue_posttest_mode
from training.t076_cross_backbone.arm_configs import (
    MODEL_LOCK_SPECS,
    T076_ALL_ARMS,
    T076_GROUP1_ARMS,
    T076_GROUP2_ARMS,
    T076_MEMORY_ARMS,
    T076_PROMPT_PAIRS,
    T076_SERVED_MODEL_NAMES,
    assert_t076_arm_invariants,
    build_all_t076_arm_specs,
    export_t076_locked_manifest,
)
from training.t076_cross_backbone.rollout_and_cache import (
    check_student_view_isolation,
    compute_conversation_digest,
    run_t076_dialogue_with_telemetry,
    verify_served_model_identity,
)
from training.t076_cross_backbone.runner import (
    build_interleaved_schedule,
    execute_group_run,
    main as runner_main,
)
from training.t076_cross_backbone.stats import (
    compute_t076_full_report,
    reconcile_slots_and_posttest,
)
from training.t076_cross_backbone.weight_locks import (
    main as weight_locks_main,
    probe_template_serialization,
    verify_frozen_pretest_ckpt,
    verify_teacher_weight_lock,
)


class _FakeTokenizer:
    def __init__(self, family: str = "qwen36") -> None:
        self.family = family
        self.eos_token = "<|im_end|>"
        self.pad_token = "<|endoftext|>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i + 1 for i, _ in enumerate((text or "").split())]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(x) for x in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
    ) -> str:
        out: list[str] = []
        xhigh = (
            "Reasoning effort is set to xhigh. Please think carefully through the task, "
            "validate key assumptions, consider plausible alternatives, and prioritize "
            "correctness, consistency, and clarity in the final answer."
            if (self.family in ("qwen38", "eduardo") and enable_thinking)
            else ""
        )
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "system":
                sys_body = (xhigh + "\n\n" + content) if xhigh else content
                out.append(f"<|im_start|>system\n{sys_body}<|im_end|>\n")
            elif role == "user":
                out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "assistant":
                rc = m.get("reasoning_content", "")
                if self.family == "qwen36" and not rc and "</think>" in content:
                    rc = content.split("</think>")[0].split("<think>")[-1].strip()
                    content = content.split("</think>")[-1].strip()
                if preserve_thinking or self.family in ("qwen38", "eduardo"):
                    out.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}<|im_end|>\n")
                else:
                    out.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                out.append("<|im_start|>assistant\n<think>\n")
            else:
                out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(out)


class _RoundTripTokenizer(_FakeTokenizer):
    def __init__(self, family: str = "qwen38") -> None:
        super().__init__(family=family)
        self._store: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = (text or "").split(" ")
        ids = []
        for t in toks:
            k = hash(t) & 0x7FFFFFFF
            self._store[k] = t
            ids.append(k)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        raw = " ".join(self._store.get(i, "") for i in ids)
        if skip_special_tokens:
            raw = raw.replace("<|im_end|>", "")
        return raw


class _FakeUsage:
    def __init__(self, pt: int, ct: int, cached: int = 0) -> None:
        self.prompt_tokens = pt
        self.completion_tokens = ct
        self.prompt_tokens_details = type("_Det", (), {"cached_tokens": cached})()


class _FakeCompResp:
    def __init__(self, text: str, finish_reason: str = "stop", pt: int = 120, ct: int = 40, cached: int = 60) -> None:
        self.choices = [type("_C", (), {"text": text, "finish_reason": finish_reason})()]
        self.usage = _FakeUsage(pt, ct, cached)


class _FakeChatResp:
    def __init__(self, contents: list[str], pt: int = 80, ct: int = 25) -> None:
        self.choices = [
            type("_C", (), {"message": type("_M", (), {"content": c})(), "finish_reason": "stop"})()
            for c in contents
        ]
        self.usage = _FakeUsage(pt, ct, 0)


class _MockTutorClient:
    def __init__(self, replies: list[tuple[str, str]], *, repeat_cycle: bool = False, fail_all: bool = False) -> None:
        self.prompts_seen: list[str] = []
        self._replies = list(replies)
        self._idx = 0
        self._repeat_cycle = repeat_cycle
        self._fail_all = fail_all
        self.completions = type("_Comp", (), {"create": self._create})()

    async def _create(self, **kwargs):
        self.prompts_seen.append(str(kwargs.get("prompt", "")))
        if self._fail_all:
            raise RuntimeError("synthetic tutor server error")
        if not self._replies:
            return _FakeCompResp("done</think>\n\nGreat job! <end_of_conversation>", "stop")
        if self._repeat_cycle:
            txt, fin = self._replies[self._idx % len(self._replies)]
            self._idx += 1
            return _FakeCompResp(txt, fin)
        txt, fin = self._replies.pop(0)
        return _FakeCompResp(txt, fin)


class _MockStudentClient:
    def __init__(self, reply_text: str = "I got \\boxed{42}.") -> None:
        self.messages_seen: list[list[dict[str, str]]] = []
        self.reply_text = reply_text
        self.chat = type("_Chat", (), {"completions": type("_CC", (), {"create": self._create})()})()

    async def _create(self, **kwargs):
        self.messages_seen.append(list(kwargs.get("messages", [])))
        n = int(kwargs.get("n", 1))
        return _FakeChatResp([self.reply_text] * n)


class _MockHybridGrader:
    def __init__(self, *, trigger_llm_on_wrong: bool = True) -> None:
        self.calls = 0
        self.trigger_llm_on_wrong = trigger_llm_on_wrong

    async def grade(self, problem: str, gold: str, pred: str) -> dict[str, object]:
        self.calls += 1
        ok = str(gold).strip() in str(pred)
        used_llm = bool(self.trigger_llm_on_wrong and not ok)
        return {"correct": ok, "used_llm": used_llm, "tech_failed": False, "source": ("qwen4" if used_llm else "rule")}


def _make_synthetic_dev_problems(n: int = 3) -> list[dict[str, object]]:
    probs = []
    for i in range(n):
        sid = f"dev_syn_{i:03d}"
        probs.append(
            {
                "source_id": sid,
                "problem": f"Solve x = {42 + i}.",
                "answer": str(42 + i),
                "selfbuilt_variants": [
                    {
                        "variant_id": f"{sid}_v1",
                        "problem": f"Compute {42 + i}.",
                        "answer": str(42 + i),
                        "p_pre": 0.25,
                        "n_correct_hybrid": 4,
                        "n_scored": 16,
                        "b": 0.8,
                        "pretest_tier": "moderate",
                        "gen_tier_3band": "moderate",
                        "generation_tier": "nearby",
                    },
                    {
                        "variant_id": f"{sid}_v2",
                        "problem": "Compute 999.",
                        "answer": "999",
                        "p_pre": 0.50,
                        "n_correct_hybrid": 8,
                        "n_scored": 16,
                        "b": 0.0,
                        "pretest_tier": "moderate",
                        "gen_tier_3band": "moderate",
                        "generation_tier": "nearby",
                    },
                ],
                "author_variant": {
                    "variant_id": f"{sid}_auth",
                    "problem": f"Author transfer {42 + i}.",
                    "answer": str(42 + i),
                    "p_pre": 0.375,
                    "n_correct_hybrid": 6,
                    "n_scored": 16,
                    "b": 0.4,
                },
            }
        )
    return probs


def _make_synthetic_weight_locks() -> dict[str, dict[str, object]]:
    return {
        mk: {
            "ok": True,
            "model_key": mk,
            "meta_hashes": {
                "model.safetensors.index.json": f"idx_sha_{mk}",
                "chat_template.jinja": f"tmpl_sha_{mk}",
            },
        }
        for mk in ("qwen38_27b", "eduardo_27b", "qwen36_27b")
    }


def _write_synthetic_pretest_ckpt(path: Path, n_sb: int = 178, n_auth: int = 100, k: int = 16) -> str:
    lines = []
    for i in range(n_sb):
        lines.append(
            json.dumps(
                {
                    "source_id": f"dev_{i % 100:03d}",
                    "variant_id": f"sb_{i:03d}",
                    "line": "selfbuilt",
                    "n_scored": k,
                    "n_correct_hybrid": 4,
                    "p_pre": 4 / k,
                    "student_model": "Meta-Llama-3.1-8B-Instruct",
                    "dtype": "bfloat16",
                    "judge_model": "Qwen4-35B-A3B",
                }
            )
        )
    for i in range(n_auth):
        lines.append(
            json.dumps(
                {
                    "source_id": f"dev_{i:03d}",
                    "variant_id": f"auth_{i:03d}",
                    "line": "author",
                    "n_scored": k,
                    "n_correct_hybrid": 6,
                    "p_pre": 6 / k,
                    "student_model": "Meta-Llama-3.1-8B-Instruct",
                    "dtype": "bfloat16",
                    "judge_model": "Qwen4-35B-A3B",
                }
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestT076Stage0(unittest.TestCase):
    def test_01_seven_arms_prompt_pairs_and_invariants(self) -> None:
        specs = build_all_t076_arm_specs()
        self.assertEqual(tuple(specs.keys()), T076_ALL_ARMS)
        for q38_arm, q36_arm in T076_PROMPT_PAIRS:
            self.assertEqual(specs[q38_arm].system_prompt_template, specs[q36_arm].system_prompt_template)
            self.assertEqual(specs[q38_arm].system_prompt_sha256, specs[q36_arm].system_prompt_sha256)
            self.assertEqual(specs[q38_arm].use_cs_bsp_memory, specs[q36_arm].use_cs_bsp_memory)
        self.assertEqual(specs["A4"].system_prompt_template, specs["C1"].system_prompt_template)
        self.assertEqual({a for a, s in specs.items() if s.use_cs_bsp_memory}, set(T076_MEMORY_ARMS))

        bad = dict(specs)
        bad["C1"] = replace(specs["C1"], system_prompt_template=specs["C2"].system_prompt_template)
        with self.assertRaises(AssertionError):
            assert_t076_arm_invariants(bad)

        m1 = export_t076_locked_manifest(specs)
        m2 = export_t076_locked_manifest(specs)
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])
        self.assertEqual(m1["agnes_concurrency"], 0)

    def test_02_forbidden_test_paths_blocked(self) -> None:
        for bad_path in (
            "/data/test500_eval/eval.jsonl",
            "runs/t056_test500/out.jsonl",
            "runs/author494_eval/out.json",
            "data/test.parquet",
            "runs/train_synth/x.jsonl",
        ):
            with self.assertRaises(PermissionError):
                assert_no_forbidden_stage01_path(bad_path)

    def test_03_sentinel_turn1_turn2_memory_real_messages_and_isolation(self) -> None:
        specs = build_all_t076_arm_specs()
        state_turn1 = (
            "plan step 1\n"
            "[Spine] 1) isolate x -> 2) simplify -> 3) x=42\n"
            "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n"
            "[Plan] Ask student to set up the first equation.\n"
            "</think>\n\n"
            "Let's check the sign of the first term."
        )
        state_turn2 = "thinking turn 2</think>\n\nNice! Now try the next step."
        state_turn3 = "thinking turn 3</think>\n\nWell done! <end_of_conversation>"

        async def _run_all() -> None:
            for aid in T076_ALL_ARMS:
                spec = specs[aid]
                fam = "qwen38" if spec.model_key == "qwen38_27b" else ("eduardo" if spec.model_key == "eduardo_27b" else "qwen36")
                tok = _RoundTripTokenizer(family=fam)
                tc = _MockTutorClient([(state_turn1, "stop"), (state_turn2, "stop"), (state_turn3, "stop")])
                sc = _MockStudentClient("I think the answer is \\boxed{42}.")
                res = await run_t076_dialogue_with_telemetry(
                    spec=spec,
                    problem_id="dev_sentinel_001",
                    rollout_idx=0,
                    problem="Solve x = 42.",
                    gold_answer="42",
                    tutor_client=tc,
                    tutor_model=T076_SERVED_MODEL_NAMES[spec.model_key],
                    student_client=sc,
                    student_model="student-8b",
                    grader=_MockHybridGrader(),
                    tokenizer=tok,
                    weight_sha256="wsha_test",
                    template_sha256="tsha_test",
                )
                self.assertGreaterEqual(len(res["messages"]), 4)
                self.assertEqual(res["cache_binding"]["conversation_digest"], compute_conversation_digest(res["messages"]))
                self.assertNotIn("</cs_bsp_memory>", tc.prompts_seen[0], f"{aid} leaked memory on turn 1")
                if aid in T076_MEMORY_ARMS:
                    self.assertIn("</cs_bsp_memory>", tc.prompts_seen[1], f"{aid} missing memory on turn 2")
                else:
                    self.assertNotIn("</cs_bsp_memory>", tc.prompts_seen[1], f"{aid} unexpectedly injected memory")
                self.assertTrue(res["student_view_isolation"]["isolated_ok"])
                for stu_msgs in sc.messages_seen:
                    joined = " ".join(m.get("content", "") for m in stu_msgs)
                    for tag in ("<think>", "</think>", "<cs_bsp_memory>", "[Spine]"):
                        self.assertNotIn(tag, joined, f"{aid} leaked {tag} to student")

        asyncio.run(_run_all())

        with self.assertRaises(ValueError):
            check_student_view_isolation([], arm_id="C3")
        with self.assertRaises(ValueError):
            compute_conversation_digest([])

        bad_msgs = [{"role": "assistant", "content": "ok</think>\n\nHere is <cs_bsp_memory>secret</cs_bsp_memory>"}]
        iso = check_student_view_isolation(bad_msgs, arm_id="C3", assume_thinking=True)
        self.assertFalse(iso["isolated_ok"])

    def test_04_template_serialization_and_stop_token_diff(self) -> None:
        p36 = probe_template_serialization(_FakeTokenizer("qwen36"), model_key="qwen36_27b")
        p38 = probe_template_serialization(_FakeTokenizer("qwen38"), model_key="qwen38_27b")
        ped = probe_template_serialization(_FakeTokenizer("eduardo"), model_key="eduardo_27b")
        self.assertEqual((p36["eos_token"], p38["eos_token"], ped["eos_token"]), ("<|im_end|>", "<|im_end|>", "<|im_end|>"))
        self.assertFalse(p36["turn1_has_xhigh_reasoning_prefix"])
        self.assertTrue(p38["turn1_has_xhigh_reasoning_prefix"])
        self.assertTrue(ped["turn1_has_xhigh_reasoning_prefix"])
        self.assertTrue(p36["turn2_history_think_preserved"])
        self.assertTrue(p38["turn2_history_think_preserved"])
        self.assertTrue(ped["turn2_history_think_preserved"])

    def test_05_weight_locks_and_strict_pretest_negative_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_dir = root / "real_qwen38"
            real_dir.mkdir()
            link_dir = root / "link_qwen38"
            link_dir.symlink_to(real_dir)
            cfg = {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {"dtype": "bfloat16", "max_position_embeddings": 262144},
            }
            (real_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (real_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (real_dir / "generation_config.json").write_text("{}", encoding="utf-8")
            (real_dir / "chat_template.jinja").write_text("tmpl", encoding="utf-8")
            shards = sorted(MODEL_LOCK_SPECS["qwen38_27b"]["shards"].keys())
            (real_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(shards)}}), encoding="utf-8"
            )
            for s in shards:
                (real_dir / s).write_bytes(b"x")

            res = verify_teacher_weight_lock("qwen38_27b", link_dir, strict_metadata_sha=False, verify_shard_sizes=False)
            self.assertTrue(res["ok"])
            self.assertTrue(res["is_symlink"])
            with self.assertRaises(AssertionError):
                verify_teacher_weight_lock("qwen38_27b", link_dir, strict_metadata_sha=False, verify_shard_sizes=False, verify_lfs_sha256=True)
            cfg["quantization_config"] = {"quant_method": "awq", "bits": 4}
            (real_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_teacher_weight_lock("qwen38_27b", link_dir, strict_metadata_sha=False, verify_shard_sizes=False)

            pt = root / "pretest" / "pretest_ckpt.jsonl"
            pt_sha = _write_synthetic_pretest_ckpt(pt)
            ok_pt = verify_frozen_pretest_ckpt(pt, expected_sha256=pt_sha)
            self.assertTrue(ok_pt["ok"], ok_pt)
            self.assertEqual(ok_pt["unique_keys"], 278)

            self.assertFalse(verify_frozen_pretest_ckpt(pt, expected_sha256="0" * 64)["ok"])
            self.assertFalse(verify_frozen_pretest_ckpt(root / "pretest" / "does_not_exist.jsonl")["ok"])

            pt_dup = root / "pretest" / "dup.jsonl"
            pt_dup.write_text(pt.read_text(encoding="utf-8") + pt.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
            self.assertFalse(verify_frozen_pretest_ckpt(pt_dup)["ok"])

            buf = io.StringIO()
            with patch("sys.stdout", buf), patch("sys.stderr", io.StringIO()):
                rc = weight_locks_main(
                    [
                        "--base", str(root),
                        "--pretest-ckpt", str(root / "pretest" / "does_not_exist.jsonl"),
                        "--allow-missing-qwen38",
                        "--out-json", str(root / "out_receipt.json"),
                    ]
                )
            self.assertNotEqual(rc, 0)
            self.assertIn("status: T076_PRECHECK_FAILED", buf.getvalue())

    def test_06_empty_reply_and_wrong_service_routing(self) -> None:
        ok = verify_served_model_identity(
            "http://127.0.0.1:9999/v1",
            "tutor-qwen38-27b",
            models_response_override={"data": [{"id": "tutor-qwen38-27b"}]},
        )
        self.assertTrue(ok["ok"])
        with self.assertRaises(RuntimeError):
            verify_served_model_identity(
                "http://127.0.0.1:9999/v1",
                "tutor-qwen38-27b",
                models_response_override={"data": [{"id": "tutor-qwen36-27b"}]},
            )

        specs = build_all_t076_arm_specs()
        with self.assertRaises(RuntimeError):
            asyncio.run(
                run_t076_dialogue_with_telemetry(
                    spec=specs["C1"],
                    problem_id="p1",
                    rollout_idx=0,
                    problem="1+1=?",
                    gold_answer="2",
                    tutor_client=_MockTutorClient([]),
                    tutor_model="tutor-qwen36-27b",
                    student_client=_MockStudentClient(),
                    student_model="student-8b",
                    grader=_MockHybridGrader(),
                    tokenizer=_RoundTripTokenizer("qwen38"),
                    weight_sha256="w",
                    template_sha256="t",
                )
            )

        async def _run_empty() -> None:
            tc_empty = _MockTutorClient([("only thinking no visible", "length"), ("ok</think>\n\nHi <end_of_conversation>", "stop")])
            res_e = await run_t076_dialogue_with_telemetry(
                spec=specs["C1"],
                problem_id="p_empty",
                rollout_idx=0,
                problem="1+1=?",
                gold_answer="2",
                tutor_client=tc_empty,
                tutor_model="tutor-qwen38-27b",
                student_client=_MockStudentClient("hello"),
                student_model="student-8b",
                grader=_MockHybridGrader(),
                tokenizer=_RoundTripTokenizer("qwen38"),
                weight_sha256="w",
                template_sha256="t",
            )
            self.assertGreaterEqual(int(res_e.get("blanked_turns", 0)), 1)
            self.assertEqual(int(res_e.get("failures", 0)), 0)

        asyncio.run(_run_empty())

    def test_07_two_group_7x3_e2e_parity_closure_and_idempotent_resume(self) -> None:
        probs = _make_synthetic_dev_problems(3)
        wlocks = _make_synthetic_weight_locks()
        toks = {
            "qwen38_27b": _RoundTripTokenizer("qwen38"),
            "eduardo_27b": _RoundTripTokenizer("eduardo"),
            "qwen36_27b": _RoundTripTokenizer("qwen36"),
        }
        probes = {mk: probe_template_serialization(t, model_key=mk) for mk, t in toks.items()}
        tutor_cycle = [
            (
                "think1\n[Spine] 1) a -> 2) b -> 3) c\n"
                "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                "[Phase] PHASE_1_ALIGN\n[Plan] hint\n</think>\n\nTry step 1.",
                "stop",
            ),
            ("think2</think>\n\nNow simplify.", "stop"),
            ("think3</think>\n\nGreat! <end_of_conversation>", "stop"),
        ]

        async def _run_e2e() -> None:
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / "stage1_smoke"
                tutor_clients = {mk: [_MockTutorClient(tutor_cycle, repeat_cycle=True)] for mk in toks}
                stu_clients = [_MockStudentClient("The answer is \\boxed{42}.")]
                grader = _MockHybridGrader(trigger_llm_on_wrong=True)

                r1 = await execute_group_run(
                    mode="smoke",
                    group="qwen38_eduardo_group",
                    run_dir=run_dir,
                    problems=probs,
                    rollouts_per_prob=1,
                    tokenizers=toks,
                    weight_locks=wlocks,
                    template_probes=probes,
                    tutor_clients_by_model=tutor_clients,
                    student_clients=stu_clients,
                    student_model_name="student-8b",
                    grader=grader,
                    concurrency=4,
                    student_concurrency=4,
                    bootstrap_draws=200,
                )
                self.assertEqual(r1["rc"], 0, r1["status"])
                self.assertEqual(r1["report"]["reconciliation"]["observed_unique_slots"], 12)
                self.assertEqual(r1["report"]["reconciliation"]["observed_posttest_attempts"], 12 * 3 * 16)
                self.assertTrue(r1["report"]["reconciliation"]["closed_ok"])
                c1_cost = r1["report"]["per_arm"]["C1"]["cost_and_latency"]
                self.assertEqual(c1_cost["judge_latency_s"]["valid_n"], 3)
                self.assertEqual(c1_cost["student_posttest_latency_s"]["valid_n"], 3)

                r2 = await execute_group_run(
                    mode="smoke",
                    group="qwen36_group",
                    run_dir=run_dir,
                    problems=probs,
                    rollouts_per_prob=1,
                    tokenizers=toks,
                    weight_locks=wlocks,
                    template_probes=probes,
                    tutor_clients_by_model=tutor_clients,
                    student_clients=stu_clients,
                    student_model_name="student-8b",
                    grader=grader,
                    concurrency=4,
                    student_concurrency=4,
                    bootstrap_draws=200,
                )
                self.assertEqual(r2["rc"], 0, r2["status"])
                self.assertEqual(r2["report"]["reconciliation"]["observed_unique_slots"], 9)
                self.assertEqual(r2["report"]["reconciliation"]["observed_posttest_attempts"], 9 * 3 * 16)
                self.assertTrue(r2["report"]["reconciliation"]["closed_ok"])

                g1_jsonl = run_dir / "transcripts" / "t076_smoke_qwen38_eduardo_group_slots.jsonl"
                first_rec = json.loads(g1_jsonl.read_text(encoding="utf-8").splitlines()[0])
                self.assertGreaterEqual(len(first_rec["messages"]), 4)
                p0 = [p for p in probs if p["source_id"] == first_rec["problem_id"]][0]
                t070_pt = await evaluate_dialogue_posttest_mode(
                    prob=p0,
                    dialogue_messages=first_rec["messages"],
                    mode="standard",
                    dialogue_idx=0,
                    student_clients=stu_clients,
                    student_model="student-8b",
                    grader=_MockHybridGrader(trigger_llm_on_wrong=True),
                )
                self.assertAlmostEqual(first_rec["tiered_gw"], t070_pt["wnorm_g_over_w"], places=9)
                self.assertAlmostEqual(first_rec["eduardo_g"], t070_pt["author_transfer_g"], places=9)
                self.assertAlmostEqual(first_rec["eduardo_pre_acc"], t070_pt["author_transfer_p_pre"], places=9)
                self.assertAlmostEqual(first_rec["eduardo_post_acc"], t070_pt["author_transfer_p_post"], places=9)

                r1_again = await execute_group_run(
                    mode="smoke",
                    group="qwen38_eduardo_group",
                    run_dir=run_dir,
                    problems=probs,
                    rollouts_per_prob=1,
                    tokenizers=toks,
                    weight_locks=wlocks,
                    template_probes=probes,
                    tutor_clients_by_model=tutor_clients,
                    student_clients=stu_clients,
                    student_model_name="student-8b",
                    grader=grader,
                    concurrency=4,
                    student_concurrency=4,
                    bootstrap_draws=200,
                )
                self.assertEqual(r1_again["rc"], 0)
                self.assertEqual(r1_again["report"]["newly_computed_slots"], 0)
                self.assertEqual(r1_again["report"]["reused_cached_slots"], 12)

                lines = g1_jsonl.read_text(encoding="utf-8").splitlines()
                rec0 = json.loads(lines[0])
                rec0["messages"][0]["content"] += " [TAMPERED]"
                lines[0] = json.dumps(rec0)
                g1_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

                r1_tamper = await execute_group_run(
                    mode="smoke",
                    group="qwen38_eduardo_group",
                    run_dir=run_dir,
                    problems=probs,
                    rollouts_per_prob=1,
                    tokenizers=toks,
                    weight_locks=wlocks,
                    template_probes=probes,
                    tutor_clients_by_model=tutor_clients,
                    student_clients=stu_clients,
                    student_model_name="student-8b",
                    grader=grader,
                    concurrency=4,
                    student_concurrency=4,
                    bootstrap_draws=200,
                )
                self.assertEqual(r1_tamper["rc"], 0)
                self.assertEqual(r1_tamper["report"]["rejected_cached_lines"], 1)
                self.assertEqual(r1_tamper["report"]["reused_cached_slots"], 11)
                self.assertEqual(r1_tamper["report"]["newly_computed_slots"], 1)

        asyncio.run(_run_e2e())

    def test_08_reconciliation_negative_missing_block_missing_one_dup_key(self) -> None:
        pids = ["p1", "p2"]
        arms = ("C1", "C3")
        hw = {"p1": ["sb::v1", "auth::a1"], "p2": ["sb::v1", "auth::a1"]}

        def _mk(pid: str, arm: str, ridx: int, *, include_pt: bool = True, k: int = 16) -> dict:
            d = {"problem_id": pid, "arm_id": arm, "rollout_idx": ridx, "calls": 100, "failures": 0}
            if include_pt:
                d["posttest_samples"] = {
                    "sb::v1": [{"sample_idx": i} for i in range(k)],
                    "auth::a1": [{"sample_idx": i} for i in range(16)],
                }
            return d

        no_pt = [_mk("p1", "C1", 0, include_pt=False), _mk("p1", "C3", 0), _mk("p2", "C1", 0), _mk("p2", "C3", 0)]
        r_no_pt = reconcile_slots_and_posttest(
            no_pt, expected_problem_ids=pids, expected_arms=arms, rollouts_per_problem=1, expected_hw_keys_by_problem=hw
        )
        self.assertFalse(r_no_pt["closed_ok"])
        self.assertEqual(r_no_pt["missing_posttest_blocks_count"], 1)
        self.assertEqual(r_no_pt["missing_hw_samples_count"], 32)

        miss_one = [_mk("p1", "C1", 0, k=15), _mk("p1", "C3", 0), _mk("p2", "C1", 0), _mk("p2", "C3", 0)]
        r_m1 = reconcile_slots_and_posttest(
            miss_one, expected_problem_ids=pids, expected_arms=arms, rollouts_per_problem=1, expected_hw_keys_by_problem=hw
        )
        self.assertFalse(r_m1["closed_ok"])
        self.assertEqual(r_m1["missing_hw_samples_count"], 1)

        dup_rec = [_mk("p1", "C1", 0), _mk("p1", "C1", 0), _mk("p1", "C3", 0), _mk("p2", "C1", 0), _mk("p2", "C3", 0)]
        r_dup = reconcile_slots_and_posttest(
            dup_rec, expected_problem_ids=pids, expected_arms=arms, rollouts_per_problem=1, expected_hw_keys_by_problem=hw
        )
        self.assertFalse(r_dup["closed_ok"])
        self.assertEqual(r_dup["duplicate_slots_count"], 1)

    def test_09_live_exceed_1pct_fail_rate_aborts_immediately(self) -> None:
        probs = _make_synthetic_dev_problems(3)
        wlocks = _make_synthetic_weight_locks()
        toks = {"qwen36_27b": _RoundTripTokenizer("qwen36")}
        probes = {"qwen36_27b": probe_template_serialization(toks["qwen36_27b"], model_key="qwen36_27b")}

        async def _run_abort() -> None:
            with tempfile.TemporaryDirectory() as td:
                res = await execute_group_run(
                    mode="smoke",
                    group="qwen36_group",
                    run_dir=Path(td) / "abort_test",
                    problems=probs,
                    rollouts_per_prob=1,
                    tokenizers=toks,
                    weight_locks=wlocks,
                    template_probes=probes,
                    tutor_clients_by_model={"qwen36_27b": [_MockTutorClient([], fail_all=True)]},
                    student_clients=[_MockStudentClient()],
                    student_model_name="student-8b",
                    grader=_MockHybridGrader(),
                    concurrency=1,
                    student_concurrency=1,
                    max_retries_per_slot=0,
                    bootstrap_draws=100,
                )
                self.assertEqual(res["rc"], 2)
                self.assertEqual(res["status"], "T076_HARD_STOP_TECH_FAIL_RATE_EXCEEDED")
                self.assertIsNotNone(res["report"]["abort_reason"])
                self.assertGreater(res["report"]["skipped_due_to_abort"], 0)
                self.assertEqual(res["report"]["newly_computed_slots"], 1)

        asyncio.run(_run_abort())

    def test_10_paired_bootstrap_did_schedule_and_dry_run(self) -> None:
        offsets = {"C1": 0.20, "C2": 0.25, "C3": 0.30, "A4": 0.26, "A1": 0.18, "A3": 0.21, "A6": 0.24}
        pids = [f"p{i:02d}" for i in range(20)]
        recs = []
        for idx, pid in enumerate(pids):
            base = 0.005 * (idx % 5)
            for arm in T076_ALL_ARMS:
                recs.append(
                    {
                        "problem_id": pid,
                        "arm_id": arm,
                        "rollout_idx": 0,
                        "tiered_gw": base + offsets[arm],
                        "tiered_pre_acc": 0.30,
                        "tiered_post_acc": 0.30 + offsets[arm],
                        "eduardo_g": base + offsets[arm] * 0.8,
                        "eduardo_pre_acc": 0.35,
                        "eduardo_post_acc": 0.35 + offsets[arm] * 0.8,
                        "ever_solved": True,
                        "tutor_turns": 4,
                        "blanked_turns": 0,
                        "finish_reason": "end_of_conversation",
                        "calls": 10,
                        "failures": 0,
                    }
                )
        rep = compute_t076_full_report(
            recs, expected_problem_ids=pids, expected_arms=T076_ALL_ARMS, rollouts_per_problem=1, bootstrap_draws=1000, seed=42
        )
        comps = {c["label"]: c for c in rep["paired_bootstrap_tiered_gw"]["comparisons"]}
        self.assertAlmostEqual(comps["C3 - C1"]["point_pp"], 10.0, places=3)
        self.assertAlmostEqual(comps["C3 - A4"]["point_pp"], 4.0, places=3)
        self.assertAlmostEqual(rep["paired_bootstrap_tiered_gw"]["did"]["point_pp"], 4.0, places=3)

        sched = build_interleaved_schedule([f"d{i}" for i in range(4)], T076_GROUP1_ARMS, 1)
        self.assertEqual(set(sched[i * 4]["arm_id"] for i in range(4)), set(T076_GROUP1_ARMS))

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = runner_main(["--mode", "dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("status: T076_STAGE0_DRYRUN_OK", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
