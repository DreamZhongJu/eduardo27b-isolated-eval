"""Comprehensive CPU unit tests and synthetic replay verification for T-078 Stage 0.

Runs with GPU 0, Model calls 0, Agnes 0 on both cu04 (Python 3.8+) and Pro 5000 (`pro5000-fast`).
Covers:
  - 6-arm prompt hashes, T-070 frozen parity (A1/A3/A6), B1 zero private fields, B2==B2M static parity.
  - Synthetic B2 vs B2M replay via real bundled Qwen3.6-27B `chat_template.jinja` (full thinking preserved).
  - Memory state machine: Turn 1 empty, Turn 2 first lock, missing field, truncated inherit, multi-turn update,
    problem switch reset, same-problem multi-rollout & async concurrency isolation.
  - Student interaction & omit-teacher posttest zero private leakage (positive + negative counterexamples).
  - Unified stopping rules (normal EOC, teacher_empty failure monitor, token_budget stop).
  - Wrong served-model routing & forbidden test-set path guards.
  - Exact G/W parity against `simple_reward.compute_weighted_norm_reward` (zero hand-rolled formula).
  - Cache binding isolation (B2 vs B2M distinct keys), tamper rejection, and resume.
  - Reconciliation (missing/dup/out-of-order/>1% fail rate/B2 injection violation) & paired bootstrap (10k, seed 42).
  - Independent recount CLI positive pass + 3 counterexamples (15 attempts, missing author line, tampered score/CI).
  - Frozen pretest lock & Stage 2 confirmation gate & GPU/disk budget consistency.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

if "eduardo" not in sys.modules:
    try:
        import eduardo  # noqa: F401
        import eduardo.utils  # noqa: F401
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

from training.cs_bsp_t051.prompts_and_protocol import (
    BUNDLED_QWEN36_CHAT_TEMPLATE_PATH,
    END_OF_CONVERSATION,
    EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256,
)
from training.cs_bsp_t052.batch_n_clients import build_posttest_messages_omit_teacher
from training.routeA_reward.hybrid_grader import GradeResult
from training.routeA_reward.simple_reward import SimpleVariant, compute_weighted_norm_reward
from training.t070_csbsp_supplement.arm_configs import (
    PHASE2_WRAPUP_APPENDIX,
    build_all_t070_arm_specs,
)
from training.t078_state_prompt.arm_configs import (
    FORBIDDEN_B1_PRIVATE_FIELD_TOKENS,
    T078_ALL_ARMS,
    T078_FORBIDDEN_PRIVATE_TOKENS,
    T078_SERVED_MODEL_NAME,
    assert_no_forbidden_t078_path,
    build_all_t078_arm_specs,
    build_prompt_diff_manifest,
    render_t078_system_prompt,
)
from training.t078_state_prompt.gpu_budget import estimate_t078_budget
from training.t078_state_prompt.memory_and_rollout import (
    AbortDueToFailRateError,
    LiveArmMonitor,
    TelemetryClientProxy,
    build_expected_hw_keys_for_problem,
    build_t078_cache_binding,
    check_posttest_messages_isolation,
    check_student_interaction_isolation,
    compute_conversation_digest,
    compute_posttest_digest,
    compute_scores_from_posttest_samples,
    create_empty_t078_memory,
    inspect_memory_for_turn,
    parse_t078_grade_result,
    replay_b2_vs_b2m_synthetic_history,
    run_t078_dialogue_with_telemetry,
    run_t078_posttest_standard_with_samples,
    run_t078_unified_dialogue_loop,
    update_t078_memory_turn,
    validate_t078_cached_slot,
)
from training.t078_state_prompt.pretest_runner import (
    _run_live_pretest,
    assert_safe_t078_pretest_dir,
    execute_t078_dev100_pretest,
    main as pretest_runner_main,
)
from training.t078_state_prompt.recount import main as recount_main, recount_t078_artifacts
from training.t078_state_prompt.runner import (
    _run_live,
    build_t078_interleaved_schedule,
    execute_t078_run,
    main as runner_main,
    select_fixed_smoke_problems,
)
from training.t078_state_prompt.stats import (
    T078_PREREGISTERED_COMPARISONS,
    compute_t078_full_report,
    compute_t078_paired_bootstrap,
    reconcile_t078_records,
)
from training.t078_state_prompt.weight_locks import (
    verify_frozen_dev100_pretest,
    verify_student_weight_lock,
)


class _FakeUsage:
    def __init__(self, pt: int = 120, ct: int = 40, cached: int = 60) -> None:
        self.prompt_tokens = pt
        self.completion_tokens = ct
        self.prompt_tokens_details = type("_Det", (), {"cached_tokens": cached})()


class _FakeChoice:
    def __init__(self, text: str = "", content: str = "", finish_reason: str = "stop") -> None:
        self.text = text
        self.message = type("_Msg", (), {"content": content})()
        self.finish_reason = finish_reason


class _FakeResp:
    def __init__(self, choices: list[_FakeChoice], usage: _FakeUsage | None = None) -> None:
        self.choices = choices
        self.usage = usage or _FakeUsage()


class _FakeTokenizer:
    """Deterministic lightweight tokenizer implementing apply_chat_template via real Qwen3.6 jinja."""

    eos_token = "<|im_end|>"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = True,
        **kwargs,
    ) -> str:
        from training.t078_state_prompt.memory_and_rollout import _render_qwen36_cpu_replay

        rendered, _ = _render_qwen36_cpu_replay(
            messages,
            enable_thinking=enable_thinking,
            add_generation_prompt=add_generation_prompt,
            preserve_thinking=preserve_thinking,
        )
        return rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [ord(c) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        s = "".join(chr(i) for i in ids)
        if skip_special_tokens:
            s = s.replace("<|im_end|>", "").replace("<|im_start|>", "")
        return s


class _ScriptedTutorClient:
    def __init__(self, turn_outputs: list[str], *, capture_prompts: list[str] | None = None) -> None:
        self._outputs = list(turn_outputs)
        self._idx = 0
        self.capture_prompts = capture_prompts if capture_prompts is not None else []
        self.completions = self

    async def create(self, **kwargs):
        self.capture_prompts.append(str(kwargs.get("prompt", "")))
        out = self._outputs[min(self._idx, len(self._outputs) - 1)]
        self._idx += 1
        return _FakeResp([_FakeChoice(text=out, finish_reason="stop")])


class _ScriptedStudentClient:
    def __init__(self, replies: list[str], *, posttest_answer: str = "\\boxed{42}") -> None:
        self._replies = list(replies)
        self._idx = 0
        self._posttest_answer = posttest_answer
        self.chat = type("_Chat", (), {"completions": self})()

    async def create(self, **kwargs):
        n = int(kwargs.get("n", 1) or 1)
        if n > 1:
            return _FakeResp([_FakeChoice(content=self._posttest_answer) for _ in range(n)])
        rep = self._replies[min(self._idx, len(self._replies) - 1)]
        self._idx += 1
        return _FakeResp([_FakeChoice(content=rep)])


class _StubGrader:
    """Native GradeResult stub matching `Qwen4HybridGrader.grade(...)` return type."""

    def __init__(self, correct_answer_token: str = "42") -> None:
        self.token = correct_answer_token

    async def grade(self, problem: str, gold: str, pred: str) -> GradeResult:
        ok = bool(gold in pred or self.token in pred)
        return GradeResult(
            correct=ok,
            status="correct" if ok else "incorrect",
            source="rule" if ok else "llm",
            rule_correct=ok,
            incorrect_format=0,
            llm_called=not ok,
            is_unknown=False,
            technical_failure=False,
            attempts=0 if ok else 1,
        )


def _make_synthetic_problem(pid: str, *, p_pre_sb1: float = 0.25, p_pre_sb2: float = 0.5, p_pre_auth: float = 0.25) -> dict:
    return {
        "problem_id": pid,
        "problem": f"Solve synthetic equation for {pid}: 2x + 6 = 90.",
        "answer": "42",
        "selfbuilt_variants": [
            {
                "variant_id": f"{pid}_v1",
                "problem": f"Variant 1 of {pid}",
                "answer": "42",
                "p_pre": p_pre_sb1,
                "n_correct_hybrid": int(round(p_pre_sb1 * 16)),
                "n_scored": 16,
                "b": 0.5,
                "generation_tier": "same_tier",
            },
            {
                "variant_id": f"{pid}_v2",
                "problem": f"Variant 2 of {pid}",
                "answer": "42",
                "p_pre": p_pre_sb2,
                "n_correct_hybrid": int(round(p_pre_sb2 * 16)),
                "n_scored": 16,
                "b": 1.0,
                "generation_tier": "harder",
            },
        ],
        "author_variant": {
            "variant_id": f"{pid}_auth",
            "problem": f"Author variant of {pid}",
            "answer": "42",
            "p_pre": p_pre_auth,
            "n_correct_hybrid": int(round(p_pre_auth * 16)),
            "n_scored": 16,
        },
    }


def _make_full_posttest_samples(prob: dict, *, n_correct_sb1: int, n_correct_sb2: int, n_correct_auth: int) -> dict:
    sb1_id = prob["selfbuilt_variants"][0]["variant_id"]
    sb2_id = prob["selfbuilt_variants"][1]["variant_id"]
    au_id = prob["author_variant"]["variant_id"]

    def _mk(n_corr: int) -> list[dict]:
        return [
            {"sample_idx": i, "correct": (i < n_corr), "tech_failed": False, "grade_source": "stub"}
            for i in range(16)
        ]

    return {
        f"sb::{sb1_id}": _mk(n_correct_sb1),
        f"sb::{sb2_id}": _mk(n_correct_sb2),
        f"auth::{au_id}": _mk(n_correct_auth),
    }


class TestT078Stage0(unittest.TestCase):
    def test_01_six_arm_prompt_locks_t070_parity_and_diff_manifest(self) -> None:
        specs = build_all_t078_arm_specs()
        self.assertEqual(tuple(specs.keys()), T078_ALL_ARMS)
        self.assertEqual(
            set(specs.keys()),
            {"A1", "A3", "t078_B1", "t078_B2", "t078_B2M", "A6"},
        )

        t070_specs = build_all_t070_arm_specs()
        for aid in ("A1", "A3", "A6"):
            self.assertEqual(specs[aid].system_prompt_template, t070_specs[aid].system_prompt_template)
            self.assertEqual(specs[aid].system_prompt_sha256, t070_specs[aid].system_prompt_sha256)

        # B2 and B2M static prompts byte-identical
        self.assertEqual(specs["t078_B2"].system_prompt_template, specs["t078_B2M"].system_prompt_template)
        self.assertEqual(specs["t078_B2"].system_prompt_sha256, specs["t078_B2M"].system_prompt_sha256)
        self.assertFalse(specs["t078_B2"].inject_cs_bsp_memory)
        self.assertTrue(specs["t078_B2M"].inject_cs_bsp_memory)
        self.assertTrue(specs["t078_B2"].parse_cs_bsp_state)
        self.assertTrue(specs["t078_B2M"].parse_cs_bsp_state)

        # A3..B2M share exact same closing block
        for aid in ("A3", "t078_B1", "t078_B2", "t078_B2M"):
            self.assertTrue(specs[aid].system_prompt_template.endswith(PHASE2_WRAPUP_APPENDIX))

        # B1 zero private-field instructions
        for tok in FORBIDDEN_B1_PRIVATE_FIELD_TOKENS:
            self.assertNotIn(tok, specs["t078_B1"].system_prompt_template)

        # Full thinking history preserved on all 6 arms
        for aid, sp in specs.items():
            self.assertEqual(sp.history_think, "keep")
            self.assertTrue(sp.enable_thinking)
            self.assertTrue(sp.assume_thinking)
            self.assertEqual(sp.dtype, "bfloat16")
            self.assertEqual(sp.max_tokens_per_turn, 4192)
            self.assertEqual(sp.max_response_length, 16384)

        # Non-injecting arm hard-blocks non-empty memory block
        with self.assertRaises(AssertionError):
            render_t078_system_prompt(specs["t078_B2"], "Solve x+1=2", cs_bsp_memory_block="<cs_bsp_memory>\n[Spine] x=1\n</cs_bsp_memory>")

        manifest = build_prompt_diff_manifest(specs)
        self.assertTrue(manifest["b2_b2m_static_prompt_byte_identical"])
        self.assertEqual(len(manifest["arms"]), 6)
        self.assertEqual(len(manifest["pairwise_diffs"]), 6)
        self.assertEqual(len(manifest["manifest_sha256"]), 64)

    def test_02_b2_vs_b2m_synthetic_replay_byte_parity_and_full_thinking_preserved(self) -> None:
        specs = build_all_t078_arm_specs()
        turns_asst = [
            (
                "<think>\nDeriving T1_UNIQUE_THOUGHT_1.\n"
                "[Spine] 1) 2x+6=90 -> 2) 2x=84 -> 3) x=42\n"
                "[State] turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                "[Phase] PHASE_1_ALIGN\n"
                "[Plan] Ask student to subtract 6 from both sides.\n</think>\n"
                "Let's subtract 6 from both sides. What do you get?"
            ),
            (
                "<think>\nChecking T2_UNIQUE_THOUGHT_2.\n"
                "[Spine] 1) DIFFERENT_SPINE_IGNORED\n"
                "[State] turn=2/10 | step=2/3 | diag=CALC_SLIP | conf=VERIFIED\n"
                "[Phase] PHASE_1_ALIGN\n</think>\n"
                "Check 90 - 6 carefully."
            ),
            (
                "<think>\nTruncated T3_UNIQUE_THOUGHT_3 without tags"
            ),
            (
                "<think>\nFinal T4_UNIQUE_THOUGHT_4.\n"
                "[State] turn=4/10 | step=3/3 | diag=SOLVED_RAW | conf=VERIFIED\n"
                "[Phase] PHASE_2_SYNTHESIZE\n"
                "[Plan] Request 3-part worked solution.\n</think>\n"
                "Great! Please write the 3-part worked solution with \\boxed{...}."
            ),
        ]
        turns_stu = ["2x = 80", "Oh 2x = 84", "So x = 42"]
        res = replay_b2_vs_b2m_synthetic_history(
            specs=specs,
            problem="Solve 2x + 6 = 90.",
            turns_assistant_raw=turns_asst,
            turns_student_replies=turns_stu,
            student_opening="Please help me solve 2x + 6 = 90.",
        )
        # Also verify negative control: preserve_thinking=False drops prior <think> whereas True keeps it
        from training.t078_state_prompt.memory_and_rollout import _render_qwen36_cpu_replay

        probe_msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "<think>\nPRIOR_THOUGHT_SENTINEL\n</think>\nVisible1"},
            {"role": "user", "content": "U2"},
        ]
        r_keep, _ = _render_qwen36_cpu_replay(probe_msgs, enable_thinking=True, preserve_thinking=True)
        r_drop, _ = _render_qwen36_cpu_replay(probe_msgs, enable_thinking=True, preserve_thinking=False)
        self.assertIn("PRIOR_THOUGHT_SENTINEL", r_keep)
        self.assertNotIn("PRIOR_THOUGHT_SENTINEL", r_drop)

        self.assertTrue(res["turn1_byte_equal"])
        self.assertTrue(res["all_turns_stripped_byte_equal"])
        self.assertTrue(res["all_turns_prior_think_preserved"])
        self.assertEqual(res["b2_actual_injected_turns"], 0)
        self.assertEqual(res["b2m_injectable_turns"], 3)
        self.assertEqual(res["b2m_actual_injected_turns"], 3)
        self.assertEqual(res["b2m_missing_memory_turns"], 0)
        # Turn 3 inherited [Plan] from Turn 1; Turn 4 inherited [State],[Phase],[Plan] across truncated Turn 3
        self.assertEqual(res["b2m_carried_over_dynamic_turns"], 2)
        self.assertGreater(res["b2m_extra_bytes_total"], 0)
        # Spine stayed locked to Turn 1 value
        self.assertEqual(res["final_memory_b2m"]["spine"], "[Spine] 1) 2x+6=90 -> 2) 2x=84 -> 3) x=42")
        self.assertEqual(res["final_memory_b2m"]["spine_locked_turn"], 1)

    def test_03_memory_state_machine_all_edge_cases(self) -> None:
        # Turn 1: no status lines (empty / truncated before tags) -> Turn 2 missing memory, zero fabrication
        mem = create_empty_t078_memory()
        st1 = inspect_memory_for_turn(mem, turn_idx=0, inject_enabled=True)
        self.assertFalse(st1["eligible"])
        self.assertEqual(st1["memory_block"], "")

        mem, info1 = update_t078_memory_turn(mem, "Just thinking without status lines", turn_number=1)
        self.assertFalse(info1["any_parsed"])
        st2 = inspect_memory_for_turn(mem, turn_idx=1, inject_enabled=True)
        self.assertTrue(st2["eligible"])
        self.assertTrue(st2["missing_memory"])
        self.assertFalse(st2["actual_injected"])
        self.assertEqual(st2["memory_block"], "")

        # Turn 2: first valid parse locks Spine at turn 2
        t2_think = (
            "[Spine] 1) setup A -> 2) step B -> 3) ans=10\n"
            "[State] turn=2/10 | step=1/3 | diag=OFF_SPINE | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n"
            "[Plan] Bridge to equation A."
        )
        mem, info2 = update_t078_memory_turn(mem, t2_think, turn_number=2)
        self.assertTrue(info2["all_4_parsed"])
        self.assertTrue(info2["spine_newly_locked"])
        self.assertEqual(mem["spine_locked_turn"], 2)
        st3 = inspect_memory_for_turn(mem, turn_idx=2, inject_enabled=True)
        self.assertTrue(st3["actual_injected"])
        self.assertFalse(st3["carried_over_dynamic"])
        self.assertTrue(st3["all_4_available"])

        # Turn 3: single field missing ([Plan] omitted), plus attempts to overwrite [Spine]
        t3_think = (
            "[Spine] 1) ATTEMPT_OVERWRITE\n"
            "[State] turn=3/10 | step=2/3 | diag=CALC_SLIP | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n"
        )
        mem, info3 = update_t078_memory_turn(mem, t3_think, turn_number=3)
        self.assertFalse(info3["parsed_fields"]["plan"])
        self.assertEqual(mem["spine"], "[Spine] 1) setup A -> 2) step B -> 3) ans=10")
        self.assertEqual(mem["spine_locked_turn"], 2)
        self.assertEqual(mem["plan"], "[Plan] Bridge to equation A.")
        st4 = inspect_memory_for_turn(mem, turn_idx=3, inject_enabled=True)
        self.assertTrue(st4["carried_over_dynamic"])
        self.assertEqual(st4["inherited_dynamic_fields"], ["plan"])

        # Turn 4: truncated thinking with zero valid status lines -> all 3 dynamic fields inherited, Spine still locked
        mem, info4 = update_t078_memory_turn(mem, "Truncated mid-derivation [Phase] INVALID_VAL", turn_number=4)
        self.assertFalse(info4["any_parsed"])
        st5 = inspect_memory_for_turn(mem, turn_idx=4, inject_enabled=True)
        self.assertTrue(st5["actual_injected"])
        self.assertEqual(st5["inherited_dynamic_fields"], ["state", "phase", "plan"])
        self.assertIn("[Spine] 1) setup A -> 2) step B -> 3) ans=10", st5["memory_block"])

        # Turn 5: multi-turn update refreshes State/Phase/Plan while Spine stays locked
        t5_think = (
            "[State] turn=5/10 | step=3/3 | diag=SOLVED_RAW | conf=VERIFIED\n"
            "[Phase] PHASE_2_SYNTHESIZE\n"
            "[Plan] Ask for 3-part summary."
        )
        mem, _ = update_t078_memory_turn(mem, t5_think, turn_number=5)
        st6 = inspect_memory_for_turn(mem, turn_idx=5, inject_enabled=True)
        self.assertFalse(st6["carried_over_dynamic"])
        self.assertTrue(st6["carried_over_any_field"])  # Spine carried from lock at turn 2
        self.assertIn("PHASE_2_SYNTHESIZE", st6["memory_block"])
        self.assertIn("SOLVED_RAW", st6["memory_block"])
        self.assertIn("Ask for 3-part summary.", st6["memory_block"])

        # Problem switch resets completely
        mem_new = create_empty_t078_memory()
        self.assertIsNone(mem_new["spine"])
        self.assertIsNone(mem_new["state"])
        self.assertIsNone(mem_new["phase"])
        self.assertIsNone(mem_new["plan"])

    def test_04_unified_loop_isolation_same_problem_multi_rollout_and_async_concurrency(self) -> None:
        specs = build_all_t078_arm_specs()
        tok = _FakeTokenizer()

        async def _run_concurrent() -> list[dict]:
            tasks = []
            # 6 concurrent dialogues: same problem (P1 r0 vs r1) + P2 r0, across B2 and B2M
            cases = [
                ("t078_B2", "P1", "SPINE_P1_R0_B2_END"),
                ("t078_B2M", "P1", "SPINE_P1_R0_B2M_END"),
                ("t078_B2M", "P1", "SPINE_P1_R1_B2M_END"),
                ("t078_B2M", "P2", "SPINE_P2_R0_B2M_END"),
                ("t078_B2", "P2", "SPINE_P2_R0_B2_END"),
                ("A6", "P2", "SPINE_P2_R0_A6_END"),
            ]
            for arm_id, pid, spine_tag in cases:
                outs = [
                    (
                        f"<think>\nTHOUGHT_{spine_tag}_T1\n"
                        f"[Spine] {spine_tag}\n"
                        "[State] turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                        "[Phase] PHASE_1_ALIGN\n"
                        "[Plan] Step 1\n</think>\nWhat is step 1?"
                    ),
                    (
                        f"<think>\nTHOUGHT_{spine_tag}_T2\n"
                        "[State] turn=2/10 | step=2/2 | diag=SOLVED_RAW | conf=VERIFIED\n"
                        "[Phase] PHASE_2_SYNTHESIZE\n"
                        "[Plan] Wrap up\n</think>\nWrite 3-part worked solution."
                    ),
                    (
                        f"<think>\nTHOUGHT_{spine_tag}_T3\n"
                        "[State] turn=3/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n"
                        "[Phase] PHASE_3_CLOSE\n"
                        "[Plan] Close\n</think>\nGood job."
                    ),
                    (
                        f"<think>\nTHOUGHT_{spine_tag}_T4\n"
                        "[State] turn=4/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n"
                        "[Phase] PHASE_3_CLOSE\n"
                        f"[Plan] Close\n</think>\nWell done.\n{END_OF_CONVERSATION}"
                    ),
                ]
                t_client = _ScriptedTutorClient(outs)
                s_client = _ScriptedStudentClient(["step 1", "ans=42", "3-part \\boxed{42}"])
                tasks.append(
                    run_t078_unified_dialogue_loop(
                        spec=specs[arm_id],
                        problem=f"Problem {pid}",
                        tokenizer=tok,
                        student_sys=f"Student sys {pid}",
                        student_opening=f"Help with {pid}",
                        tutor_client=t_client,
                        tutor_model=T078_SERVED_MODEL_NAME,
                        student_client=s_client,
                        student_model="student-8b",
                        capture_prompt_trace=True,
                    )
                )
            return await asyncio.gather(*tasks)

        results = asyncio.run(_run_concurrent())
        expected_tags = [
            ("t078_B2", "SPINE_P1_R0_B2_END", False),
            ("t078_B2M", "SPINE_P1_R0_B2M_END", True),
            ("t078_B2M", "SPINE_P1_R1_B2M_END", True),
            ("t078_B2M", "SPINE_P2_R0_B2M_END", True),
            ("t078_B2", "SPINE_P2_R0_B2_END", False),
            ("A6", "SPINE_P2_R0_A6_END", True),
        ]
        all_tags = [t[1] for t in expected_tags]
        for res, (arm_id, my_tag, should_inject) in zip(results, expected_tags):
            self.assertEqual(res["finish_reason"], "end_of_conversation")
            self.assertEqual(res["teacher_turns"], 4)
            mt = res["memory_telemetry"]
            trace = res["prompt_trace"]
            # Full prior thinking preserved on Turn 2+ for every arm
            self.assertIn(f"THOUGHT_{my_tag}_T1", trace[1]["rendered_prompt"])
            if not should_inject:
                self.assertEqual(mt["turn2plus_actual_injected_turns"], 0)
                self.assertEqual(mt["injected_extra_tokens_total"], 0)
                for tr in trace:
                    self.assertNotIn("</cs_bsp_memory>", tr["teacher_sys"])
                    self.assertEqual(tr["teacher_sys"], tr["teacher_sys_stripped"])
            else:
                self.assertEqual(mt["turn2plus_actual_injected_turns"], 3)
                self.assertGreater(mt["injected_extra_tokens_total"], 0)
                self.assertIn(my_tag, trace[1]["teacher_sys"])
                # Zero cross-talk from any other concurrent dialogue!
                for other_tag in all_tags:
                    if other_tag != my_tag:
                        self.assertNotIn(other_tag, trace[1]["rendered_prompt"])

    def test_05_student_and_posttest_zero_private_leak_positive_and_negative(self) -> None:
        clean_transcript = [
            {"role": "user", "content": "Help me solve 2x+6=90."},
            {
                "role": "assistant",
                "content": (
                    "<think>\nSECRET_THOUGHT_XYZ\n[Spine] 2x=84\n[State] turn=1/10 | diag=NO_ATTEMPT\n"
                    "[Phase] PHASE_1_ALIGN\n[Plan] Subtract 6\n</think>\nTry subtracting 6 from both sides."
                ),
            },
            {"role": "user", "content": "Then 2x = 84, so x = 42."},
        ]
        # Clean student view
        student_msgs = [
            {"role": "system", "content": "You are a student solving 2x+6=90."},
            {"role": "assistant", "content": "Help me solve 2x+6=90."},
            {"role": "user", "content": "Try subtracting 6 from both sides."},
            {"role": "assistant", "content": "Then 2x = 84, so x = 42."},
        ]
        self.assertTrue(check_student_interaction_isolation(student_msgs)["ok"])

        # Clean omit-teacher posttest messages
        pt_msgs = build_posttest_messages_omit_teacher(
            clean_transcript, "Solve 3y+9=135.", original_problem="Solve 2x+6=90."
        )
        iso_pt = check_posttest_messages_isolation(
            pt_msgs, forbidden_teacher_snippets=["SECRET_THOUGHT_XYZ", "Try subtracting 6"]
        )
        self.assertTrue(iso_pt["ok"])

        # Negative counterexamples: every single forbidden private token must be caught
        for bad_tok in T078_FORBIDDEN_PRIVATE_TOKENS:
            bad_student = [{"role": "user", "content": f"Hint: {bad_tok} leaked"}]
            self.assertFalse(check_student_interaction_isolation(bad_student)["ok"])
            bad_posttest = [{"role": "user", "content": f"Context: {bad_tok} leaked"}]
            self.assertFalse(check_posttest_messages_isolation(bad_posttest)["ok"])

    def test_06_unified_stopping_rules_normal_blank_empty_and_budget_stop(self) -> None:
        specs = build_all_t078_arm_specs()
        tok = _FakeTokenizer()

        # Case A: teacher_empty explicitly reports 1 failure to LiveArmMonitor (T-076 Rework 4 fix)
        mon = LiveArmMonitor(["t078_B2"], max_fail_rate=1.0)
        t_empty = _ScriptedTutorClient([""])
        s_client = _ScriptedStudentClient(["ok"])
        res_empty = asyncio.run(
            run_t078_unified_dialogue_loop(
                spec=specs["t078_B2"],
                problem="Solve x=1",
                tokenizer=tok,
                student_sys="sys",
                student_opening="help",
                tutor_client=t_empty,
                tutor_model=T078_SERVED_MODEL_NAME,
                student_client=s_client,
                student_model="student-8b",
                monitor=mon,
            )
        )
        self.assertEqual(res_empty["finish_reason"], "teacher_empty")
        self.assertTrue(res_empty["tutor_failed"])
        self.assertEqual(mon.failures["t078_B2"], 1)

        # Case B: token_budget stop when conversation exceeds max_response_length
        small_budget_spec = specs["A1"].__class__(
            **{**specs["A1"].__dict__, "max_response_length": 40}
        )
        t_long = _ScriptedTutorClient(["<think>\nlong thought\n</think>\n" + "x" * 60])
        res_budget = asyncio.run(
            run_t078_unified_dialogue_loop(
                spec=small_budget_spec,
                problem="Solve x=1",
                tokenizer=tok,
                student_sys="sys",
                student_opening="help",
                tutor_client=t_long,
                tutor_model=T078_SERVED_MODEL_NAME,
                student_client=s_client,
                student_model="student-8b",
            )
        )
        self.assertEqual(res_budget["finish_reason"], "token_budget")
        self.assertTrue(res_budget["truncated_seq"])

    def test_07_wrong_model_routing_and_forbidden_test_paths_blocked(self) -> None:
        inner = _ScriptedTutorClient(["<think>\nok\n</think>\nhi"])
        proxy = TelemetryClientProxy(
            inner, role="teacher", expected_model=T078_SERVED_MODEL_NAME
        )
        with self.assertRaises(AssertionError):
            asyncio.run(proxy.completions.create(model="wrong-eduardo-27b", prompt="hi"))

        for bad_path in (
            "/data/t056_test500/out.jsonl",
            "/data/self_built_499/test.parquet",
            "/data/author494_eval/items.json",
            "/data/dev500/split.json",
            "/data/train_synth/data.jsonl",
        ):
            with self.assertRaises(PermissionError):
                assert_no_forbidden_t078_path(bad_path)

    def test_08_gw_scoring_exact_parity_with_simple_reward_no_hand_formula(self) -> None:
        prob = _make_synthetic_problem("P100", p_pre_sb1=0.25, p_pre_sb2=0.625, p_pre_auth=0.125)
        pts = _make_full_posttest_samples(prob, n_correct_sb1=12, n_correct_sb2=14, n_correct_auth=10)
        scored = compute_scores_from_posttest_samples(prob, pts, k_samples=16)
        self.assertTrue(scored["all_posttest_complete"])

        # Direct call to canonical `simple_reward.compute_weighted_norm_reward`
        svs = [
            SimpleVariant(
                variant_id=v["variant_id"],
                problem=v["problem"],
                answer=v["answer"],
                p_pre=v["p_pre"],
                n_correct_hybrid=v["n_correct_hybrid"],
                b=v["b"],
            )
            for v in prob["selfbuilt_variants"]
        ]
        direct = compute_weighted_norm_reward(
            variants=svs,
            per_variant_p_post=[12 / 16.0, 14 / 16.0],
            u=0.0,
            no_leak="OK",
            teaching="OK",
        )
        self.assertAlmostEqual(scored["tiered_gw"], float(direct["g_over_w"]), places=12)
        self.assertAlmostEqual(scored["eduardo_g"], (10 / 16.0) - 0.125, places=12)

        # Technical failure on 1 sample MUST NOT be treated as 0 (wrong); line must become None
        pts_fail = json.loads(json.dumps(pts))
        pts_fail[f"sb::{prob['selfbuilt_variants'][0]['variant_id']}"][0]["tech_failed"] = True
        pts_fail[f"sb::{prob['selfbuilt_variants'][0]['variant_id']}"][0]["correct"] = None
        scored_fail = compute_scores_from_posttest_samples(prob, pts_fail, k_samples=16)
        self.assertFalse(scored_fail["all_posttest_complete"])
        self.assertIsNone(scored_fail["tiered_gw"])
        self.assertEqual(scored_fail["terminal_missing_samples"], 1)

    def test_09_cache_binding_isolation_tamper_and_resume(self) -> None:
        specs = build_all_t078_arm_specs()
        prob = _make_synthetic_problem("P1")
        exp_hks = build_expected_hw_keys_for_problem(prob)
        pts = _make_full_posttest_samples(prob, n_correct_sb1=10, n_correct_sb2=12, n_correct_auth=8)
        sc = compute_scores_from_posttest_samples(prob, pts, k_samples=16)
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<think>\nx\n</think>\ny"}]

        b_b2 = build_t078_cache_binding(
            spec=specs["t078_B2"],
            problem_id="P1",
            rollout_idx=0,
            weight_sha256="wsha",
            template_sha256="tsha",
            conversation_digest=compute_conversation_digest(msgs),
            posttest_digest=compute_posttest_digest(pts),
        )
        b_b2m = build_t078_cache_binding(
            spec=specs["t078_B2M"],
            problem_id="P1",
            rollout_idx=0,
            weight_sha256="wsha",
            template_sha256="tsha",
            conversation_digest=compute_conversation_digest(msgs),
            posttest_digest=compute_posttest_digest(pts),
        )
        # B2 and B2M MUST have distinct cache binding keys!
        self.assertNotEqual(b_b2["binding_key_sha256"], b_b2m["binding_key_sha256"])

        rec = {
            "cache_binding": b_b2,
            "messages": msgs,
            "posttest_samples": pts,
            "final_valid": True,
            "dialogue_tech_failed": False,
            **{k: sc[k] for k in ("tiered_gw", "tiered_pre_acc", "tiered_post_acc", "eduardo_g", "eduardo_pre_acc", "eduardo_post_acc")},
        }
        ok, reason, _ = validate_t078_cached_slot(rec, b_b2, prob=prob, expected_hw_keys=exp_hks)
        self.assertTrue(ok, reason)

        # Reject cross-arm reuse (B2 record validated against B2M binding)
        ok2, reason2, _ = validate_t078_cached_slot(rec, b_b2m, prob=prob, expected_hw_keys=exp_hks)
        self.assertFalse(ok2)
        self.assertIn("binding_mismatch", reason2)

        # Reject tampered messages
        rec_tmsg = json.loads(json.dumps(rec))
        rec_tmsg["messages"][0]["content"] = "tampered"
        ok3, reason3, _ = validate_t078_cached_slot(rec_tmsg, b_b2, prob=prob, expected_hw_keys=exp_hks)
        self.assertFalse(ok3)
        self.assertEqual(reason3, "conversation_digest_mismatch")

        # Reject tampered posttest bit
        rec_tpt = json.loads(json.dumps(rec))
        rec_tpt["posttest_samples"][exp_hks[0]][0]["correct"] = not rec_tpt["posttest_samples"][exp_hks[0]][0]["correct"]
        ok4, reason4, _ = validate_t078_cached_slot(rec_tpt, b_b2, prob=prob, expected_hw_keys=exp_hks)
        self.assertFalse(ok4)
        self.assertEqual(reason4, "posttest_digest_mismatch")

        # Reject tampered score even if digests match
        rec_tsc = json.loads(json.dumps(rec))
        rec_tsc["tiered_gw"] = float(rec_tsc["tiered_gw"]) + 0.01
        ok5, reason5, _ = validate_t078_cached_slot(rec_tsc, b_b2, prob=prob, expected_hw_keys=exp_hks)
        self.assertFalse(ok5)
        self.assertIn("score_consistency_mismatch", reason5)

    def test_10_reconciliation_missing_dup_out_of_order_fail_rate_and_b2_violation(self) -> None:
        probs = [_make_synthetic_problem("P1"), _make_synthetic_problem("P2")]
        probs_by_id = {p["problem_id"]: p for p in probs}
        hw_by_pid = {pid: build_expected_hw_keys_for_problem(p) for pid, p in probs_by_id.items()}

        clean_recs = []
        for pid in ("P1", "P2"):
            for arm in T078_ALL_ARMS:
                pts = _make_full_posttest_samples(probs_by_id[pid], n_correct_sb1=10, n_correct_sb2=12, n_correct_auth=8)
                sc = compute_scores_from_posttest_samples(probs_by_id[pid], pts, k_samples=16)
                clean_recs.append(
                    {
                        "problem_id": pid,
                        "arm_id": arm,
                        "rollout_idx": 0,
                        "final_valid": True,
                        "tech_failed": False,
                        "dialogue_tech_failed": False,
                        "calls": 100,
                        "failures": 0,
                        "posttest_samples": pts,
                        "tiered_gw": sc["tiered_gw"],
                        "eduardo_g": sc["eduardo_g"],
                        "memory_telemetry": {
                            "turn2plus_actual_injected_turns": (2 if arm in ("t078_B2M", "A6") else 0)
                        },
                    }
                )

        # Clean pass
        r_ok = reconcile_t078_records(
            clean_recs,
            expected_problem_ids=["P1", "P2"],
            rollouts_per_problem=1,
            expected_hw_keys_by_problem=hw_by_pid,
            problems_by_id=probs_by_id,
        )
        self.assertTrue(r_ok["closed_ok"])

        # Missing slot
        r_miss = reconcile_t078_records(
            clean_recs[:-1],
            expected_problem_ids=["P1", "P2"],
            rollouts_per_problem=1,
            expected_hw_keys_by_problem=hw_by_pid,
            problems_by_id=probs_by_id,
        )
        self.assertFalse(r_miss["closed_ok"])
        self.assertEqual(r_miss["missing_slots_count"], 1)

        # Duplicate slot + out-of-order
        r_dup = reconcile_t078_records(
            list(reversed(clean_recs)) + [clean_recs[0]],
            expected_problem_ids=["P1", "P2"],
            rollouts_per_problem=1,
            expected_hw_keys_by_problem=hw_by_pid,
            problems_by_id=probs_by_id,
        )
        self.assertFalse(r_dup["closed_ok"])
        self.assertEqual(r_dup["duplicate_slots_count"], 1)
        self.assertGreater(r_dup["out_of_order_count"], 0)

        # >1% tech fail rate
        recs_fail = json.loads(json.dumps(clean_recs))
        recs_fail[0]["calls"] = 50
        recs_fail[0]["failures"] = 2
        r_fr = reconcile_t078_records(
            recs_fail,
            expected_problem_ids=["P1", "P2"],
            rollouts_per_problem=1,
            expected_hw_keys_by_problem=hw_by_pid,
            problems_by_id=probs_by_id,
        )
        self.assertFalse(r_fr["closed_ok"])
        self.assertTrue(r_fr["any_arm_fail_rate_exceeded"])

        # LiveArmMonitor aborts immediately when >1%
        mon = LiveArmMonitor(["A1"])
        with self.assertRaises(AbortDueToFailRateError):
            mon.record("A1", calls_delta=10, failures_delta=1)

        # B2 non-zero injection violation
        recs_b2v = json.loads(json.dumps(clean_recs))
        for r in recs_b2v:
            if r["arm_id"] == "t078_B2":
                r["memory_telemetry"]["turn2plus_actual_injected_turns"] = 1
                break
        r_b2v = reconcile_t078_records(
            recs_b2v,
            expected_problem_ids=["P1", "P2"],
            rollouts_per_problem=1,
            expected_hw_keys_by_problem=hw_by_pid,
            problems_by_id=probs_by_id,
        )
        self.assertFalse(r_b2v["closed_ok"])
        self.assertEqual(r_b2v["b2_injection_violations_count"], 1)

    def test_11_paired_bootstrap_direction_ci_and_all_6_preregistered_comparisons(self) -> None:
        # 20 synthetic problems with strictly ordered arm gains: A1 < A3 < B1 < B2 < B2M == A6
        arm_vals = {
            "A1": 0.10,
            "A3": 0.15,
            "t078_B1": 0.20,
            "t078_B2": 0.25,
            "t078_B2M": 0.35,
            "A6": 0.35,
        }
        recs = []
        for i in range(20):
            noise = (i % 4) * 0.01
            for arm, base_v in arm_vals.items():
                recs.append(
                    {
                        "problem_id": f"P{i:02d}",
                        "arm_id": arm,
                        "rollout_idx": 0,
                        "final_valid": True,
                        "tiered_gw": base_v + noise,
                        "eduardo_g": base_v * 0.5 + noise,
                    }
                )
        boot = compute_t078_paired_bootstrap(recs, metric_key="tiered_gw", n_draws=10000, seed=42)
        self.assertEqual(boot["common_problems"], 20)
        self.assertEqual(boot["bootstrap_draws"], 10000)
        self.assertEqual(boot["bootstrap_seed"], 42)
        by_lbl = {c["label"]: c for c in boot["comparisons"]}
        self.assertEqual(len(by_lbl), len(T078_PREREGISTERED_COMPARISONS))
        self.assertAlmostEqual(by_lbl["B2M - B2"]["point_pp"], 10.0, places=3)
        self.assertEqual(by_lbl["B2M - B2"]["direction"], "positive")
        self.assertAlmostEqual(by_lbl["B2 - B1"]["point_pp"], 5.0, places=3)
        self.assertAlmostEqual(by_lbl["B1 - A3"]["point_pp"], 5.0, places=3)
        self.assertAlmostEqual(by_lbl["A3 - A1"]["point_pp"], 5.0, places=3)
        self.assertAlmostEqual(by_lbl["A6 - B2M"]["point_pp"], 0.0, places=3)
        self.assertAlmostEqual(by_lbl["A6 - B2"]["point_pp"], 10.0, places=3)

        # Verify ZERO_INJECTION_ALARM triggers when B2M has eligible turns but 0 actual injections
        alarm_recs = [
            {
                "problem_id": "P0",
                "arm_id": "t078_B2M",
                "rollout_idx": 0,
                "final_valid": True,
                "teacher_turns": 3,
                "messages": [],
                "memory_telemetry": {
                    "turn2plus_eligible_turns": 2,
                    "turn2plus_injectable_turns": 0,
                    "turn2plus_actual_injected_turns": 0,
                    "turn2plus_missing_memory_turns": 2,
                },
            }
        ]
        rep = compute_t078_full_report(
            alarm_recs, expected_problem_ids=["P0"], expected_arms=("t078_B2M",), rollouts_per_problem=1, n_draws=100
        )
        self.assertEqual(rep["b2m_injection_guard"], "ZERO_INJECTION_ALARM")

    def test_12_recount_positive_and_three_counterexamples_exit_2(self) -> None:
        probs = [_make_synthetic_problem("P01"), _make_synthetic_problem("P02")]
        tok = _FakeTokenizer()
        grader = _StubGrader("42")

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "stage1_synth"
            # Each tutor call returns a valid 4-line state + EOC on turn 4
            t_outs = [
                (
                    "<think>\nT1\n[Spine] 2x=84 -> x=42\n"
                    "[State] turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                    "[Phase] PHASE_1_ALIGN\n[Plan] Subtract 6\n</think>\nSubtract 6."
                ),
                (
                    "<think>\nT2\n[State] turn=2/10 | step=2/2 | diag=SOLVED_RAW | conf=VERIFIED\n"
                    "[Phase] PHASE_2_SYNTHESIZE\n[Plan] Ask worked solution\n</think>\nWrite 3-part solution."
                ),
                (
                    "<think>\nT3\n[State] turn=3/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n"
                    "[Phase] PHASE_3_CLOSE\n[Plan] Close\n</think>\nGreat."
                ),
                (
                    "<think>\nT4\n[State] turn=4/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n"
                    "[Phase] PHASE_3_CLOSE\n[Plan] Close\n</think>\nDone.\n" + END_OF_CONVERSATION
                ),
            ]

            # Fresh scripted clients per slot via factory wrapper
            class _CyclicTutor:
                def __init__(self) -> None:
                    self.completions = self

                async def create(self, **kwargs):
                    prompt = str(kwargs.get("prompt", ""))
                    n_asst = prompt.count("<|im_start|>assistant\n") - 1
                    out = t_outs[min(max(0, n_asst), len(t_outs) - 1)]
                    return _FakeResp([_FakeChoice(text=out, finish_reason="stop")])

            s_client = _ScriptedStudentClient(["2x=84", "x=42", "3-part \\boxed{42}"], posttest_answer="\\boxed{42}")
            res = asyncio.run(
                execute_t078_run(
                    mode="smoke",
                    run_dir=run_dir,
                    problems=probs,
                    rollouts_per_prob=1,
                    tokenizer=tok,
                    weight_sha256="wsha_test",
                    template_sha256="tsha_test",
                    tutor_clients=[_CyclicTutor()],
                    student_clients=[s_client],
                    student_model_name="student-8b",
                    grader=grader,
                    concurrency=4,
                    student_concurrency=4,
                    n_bootstrap_draws=200,
                    bootstrap_seed=42,
                )
            )
            self.assertEqual(res["rc"], 0, res["status"])
            tx_path = run_dir / "transcripts" / "t078_dialogues.jsonl"
            mf_path = run_dir / "problems_manifest_snapshot.json"
            sm_path = run_dir / "summary.json"
            base_rows = [json.loads(l) for l in tx_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(base_rows), 12)  # 2 probs x 6 arms x 1 rollout

            # Positive recount pass (rc == 0)
            rc_pos = recount_main(
                [
                    "--transcripts", str(tx_path),
                    "--problems-manifest", str(mf_path),
                    "--summary-json", str(sm_path),
                    "--rollouts-per-problem", "1",
                    "--bootstrap-draws", "200",
                    "--bootstrap-seed", "42",
                ]
            )
            self.assertEqual(rc_pos, 0)

            # Counterexample 1: 15 attempts instead of 16 on one homework item -> rc == 2
            ce1_path = Path(td) / "ce1_15attempts.jsonl"
            rows1 = json.loads(json.dumps(base_rows))
            first_sb = [k for k in rows1[0]["posttest_samples"] if k.startswith("sb::")][0]
            rows1[0]["posttest_samples"][first_sb] = rows1[0]["posttest_samples"][first_sb][:15]
            ce1_path.write_text("\n".join(json.dumps(r) for r in rows1) + "\n", encoding="utf-8")
            mf_obj = json.loads(mf_path.read_text(encoding="utf-8"))["problems"]
            r1 = recount_t078_artifacts(
                transcripts_path=ce1_path, problems_manifest=mf_obj, summary_json_path=sm_path,
                rollouts_per_problem=1, n_draws=200, seed=42
            )
            self.assertFalse(r1["ok"])
            self.assertEqual(r1["rc"], 2)
            self.assertIn(f"{rows1[0]['arm_id']}::{rows1[0]['problem_id']}::{rows1[0]['rollout_idx']}::{first_sb}", r1["failing_keys"])

            # Counterexample 2: Missing/empty author line on one dialogue -> rc == 2
            ce2_path = Path(td) / "ce2_missing_author.jsonl"
            rows2 = json.loads(json.dumps(base_rows))
            auth_k = [k for k in rows2[1]["posttest_samples"] if k.startswith("auth::")][0]
            del rows2[1]["posttest_samples"][auth_k]
            ce2_path.write_text("\n".join(json.dumps(r) for r in rows2) + "\n", encoding="utf-8")
            r2 = recount_t078_artifacts(
                transcripts_path=ce2_path, problems_manifest=mf_obj, summary_json_path=sm_path,
                rollouts_per_problem=1, n_draws=200, seed=42
            )
            self.assertFalse(r2["ok"])
            self.assertEqual(r2["rc"], 2)
            self.assertIn(f"{rows2[1]['arm_id']}::{rows2[1]['problem_id']}::{rows2[1]['rollout_idx']}::author", r2["failing_keys"])

            # Counterexample 3a: Tampered single-dialogue G/W score -> rc == 2
            ce3_path = Path(td) / "ce3_tampered_gw.jsonl"
            rows3 = json.loads(json.dumps(base_rows))
            rows3[2]["tiered_gw"] = float(rows3[2]["tiered_gw"]) + 1e-4
            ce3_path.write_text("\n".join(json.dumps(r) for r in rows3) + "\n", encoding="utf-8")
            r3 = recount_t078_artifacts(
                transcripts_path=ce3_path, problems_manifest=mf_obj, summary_json_path=sm_path,
                rollouts_per_problem=1, n_draws=200, seed=42
            )
            self.assertFalse(r3["ok"])
            self.assertEqual(r3["rc"], 2)
            self.assertIn(f"{rows3[2]['arm_id']}::{rows3[2]['problem_id']}::{rows3[2]['rollout_idx']}::score", r3["failing_keys"])

            # Counterexample 3b: Tampered summary JSON CI alone -> rc == 2
            ce3b_sum = Path(td) / "ce3b_tampered_summary.json"
            sum_obj = json.loads(sm_path.read_text(encoding="utf-8"))
            sum_obj["paired_bootstrap"]["tiered_gw"]["comparisons"][0]["point_pp"] += 0.5
            ce3b_sum.write_text(json.dumps(sum_obj), encoding="utf-8")
            r3b = recount_t078_artifacts(
                transcripts_path=tx_path, problems_manifest=mf_obj, summary_json_path=ce3b_sum,
                rollouts_per_problem=1, n_draws=200, seed=42
            )
            self.assertFalse(r3b["ok"])
            self.assertEqual(r3b["rc"], 2)
            self.assertTrue(any(k.startswith("summary::tiered_gw::") for k in r3b["failing_keys"]))

    def test_13_frozen_pretest_lock_positive_and_counterexamples(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pretest_ckpt.jsonl"
            rows = []
            for i in range(178):
                rows.append(
                    {
                        "source_id": f"src_{i // 2}",
                        "variant_id": f"v{i}",
                        "line": "selfbuilt",
                        "k_samples": 16,
                        "n_scored": 16,
                        "student_calls": 16,
                        "student_failed": 0,
                        "grader_tech_failed": 0,
                    }
                )
            for i in range(100):
                # Mirrors real T-051 schema: all 100 author items share variant_id="author_transfer"
                rows.append(
                    {
                        "source_id": f"src_{i}",
                        "variant_id": "author_transfer",
                        "line": "author",
                        "k_samples": 16,
                        "n_scored": 16,
                        "student_calls": 16,
                        "student_failed": 0,
                        "grader_tech_failed": 0,
                    }
                )
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            sha = hashlib.sha256(p.read_bytes()).hexdigest()

            # Without sibling provenance, Stage 0 evidence collection passes and lists missing provenance items
            res = verify_frozen_dev100_pretest(p, expected_sha256=sha, stage0_collect_evidence=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["total_keys"], 278)
            self.assertEqual(res["selfbuilt_keys"], 178)
            self.assertEqual(res["author_keys"], 100)
            self.assertEqual(
                res["provenance_audit"]["same_source_status"],
                "unverified_missing_pretest_provenance",
            )

            # Stage 1/2 default (stage0_collect_evidence=False) MUST hard-stop without verified provenance
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(p, expected_sha256=sha, stage0_collect_evidence=False)

            # Missing SHA without stage0_collect_evidence must fail
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(p, expected_sha256=None, stage0_collect_evidence=False)

            # Wrong SHA must fail
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(p, expected_sha256="0" * 64)

            # Duplicate (source_id, variant_id) must fail
            rows_dup = json.loads(json.dumps(rows)) + [rows[0]]
            pdup = Path(td) / "pretest_dup.jsonl"
            pdup.write_text("\n".join(json.dumps(r) for r in rows_dup) + "\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(pdup, stage0_collect_evidence=True)

            # 15 scored attempts on 1 key must fail
            rows_15 = json.loads(json.dumps(rows))
            rows_15[0]["n_scored"] = 15
            p15 = Path(td) / "pretest_15.jsonl"
            p15.write_text("\n".join(json.dumps(r) for r in rows_15) + "\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(p15, stage0_collect_evidence=True)

    def test_14_schedule_smoke_selector_stage2_gate_and_budget(self) -> None:
        probs = [_make_synthetic_problem(f"P{i:03d}") for i in range(10)]
        smoke3 = select_fixed_smoke_problems(probs, n_smoke=3)
        self.assertEqual([p["problem_id"] for p in smoke3], ["P000", "P001", "P002"])

        sched = build_t078_interleaved_schedule(smoke3, rollouts_per_problem=1)
        self.assertEqual(len(sched), 18)
        # First arm rotates across problems
        first_arms = [sched[i * 6]["arm_id"] for i in range(3)]
        self.assertEqual(first_arms, ["A1", "A3", "t078_B1"])

        # Stage 2 without --confirm-stage1-passed must refuse
        with self.assertRaises(RuntimeError):
            runner_main(["--mode", "full"])

        bud = estimate_t078_budget()
        self.assertEqual(bud["new_weights_gib"], 0.0)
        self.assertEqual(bud["stage1_smoke"]["total_dialogues"], 18)
        self.assertEqual(bud["stage2_dev100"]["total_dialogues"], 2400)
        self.assertEqual(bud["stage2_dev100"]["planned_posttest_attempts"], 106752)

    def test_15_frozen_interface_signatures_and_run_live_smoke_18_dialogues_source_id(self) -> None:
        """Inbox #4 #1: verify frozen T-051/T-052 signatures and run 3x6=18 smoke directly via `_run_live`."""
        from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
        from training.cs_bsp_t052.eval_dev100_4b import (
            _seed_t051_author_lookup_cache,
            attach_t051_pretest_strict,
        )
        from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

        # 1. Exact signature binding checks against frozen T-051 / T-052 functions
        base_dummy = Path("/tmp/dummy_base")
        run_dummy = Path("/tmp/dummy_run")
        inspect.signature(_seed_t051_author_lookup_cache).bind(base_dummy, run_dummy)
        inspect.signature(load_t051_dev100_dataset).bind(
            base=base_dummy,
            run_dir=run_dummy,
            val_parquet=DEFAULT_T026_VAL_PARQUET,
            verify_sha256=True,
        )
        inspect.signature(attach_t051_pretest_strict).bind([], {})

        # 2. Full 3-problem x 6-arm = 18-dialogue synthetic run entering directly through `_run_live`
        #    using ONLY `source_id` (no `problem_id`), exact `{"problems": ...}` return shape,
        #    2-tuple `attach_t051_pretest_strict` return, and native `GradeResult`.
        def _mk_source_prob(sid: str, n_sb: int) -> dict:
            sb = [
                {
                    "variant_id": f"{sid}_sb{i}",
                    "problem": f"SB {i} of {sid}",
                    "answer": "42",
                    "p_pre": 0.25,
                    "n_correct_hybrid": 4,
                    "n_scored": 16,
                    "b": 0.5,
                    "generation_tier": "same_tier",
                }
                for i in range(n_sb)
            ]
            return {
                "row_idx": 0,
                "source_id": sid,  # Notice: NO `problem_id` key!
                "is_hard46": False,
                "problem": f"Solve {sid}: 2x + 6 = 90.",
                "answer": "42",
                "selfbuilt_variants": sb,
                "author_variant": {
                    "variant_id": "author_transfer",
                    "problem": f"Author {sid}",
                    "answer": "42",
                    "p_pre": 0.25,
                    "n_correct_hybrid": 4,
                    "n_scored": 16,
                },
            }

        # 5 problems; sorted first 3 have (2+1) + (1+1) + (2+1) = 8 hw items -> 8 * 6 * 16 = 768 attempts
        probs_5 = [
            _mk_source_prob("S03", 2),
            _mk_source_prob("S01", 2),
            _mk_source_prob("S05", 2),
            _mk_source_prob("S02", 1),
            _mk_source_prob("S04", 1),
        ]
        pretest_278 = {(f"src_{i}", f"v{i}"): {"n_scored": 16} for i in range(278)}

        t_outs = [
            (
                "<think>\nT1\n[Spine] 2x=84 -> x=42\n"
                "[State] turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED\n"
                "[Phase] PHASE_1_ALIGN\n[Plan] Subtract 6\n</think>\nSubtract 6."
            ),
            (
                "<think>\nT2\n[State] turn=2/10 | step=2/2 | diag=SOLVED_RAW | conf=VERIFIED\n"
                "[Phase] PHASE_2_SYNTHESIZE\n[Plan] Wrap up\n</think>\nWrite 3-part solution."
            ),
            (
                "<think>\nT3\n[State] turn=3/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n"
                "[Phase] PHASE_3_CLOSE\n[Plan] Close\n</think>\nNice."
            ),
            (
                "<think>\nT4\n[State] turn=4/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n"
                "[Phase] PHASE_3_CLOSE\n[Plan] Close\n</think>\nDone.\n" + END_OF_CONVERSATION
            ),
        ]

        class _LiveMockClient:
            def __init__(self, base_url: str = "", api_key: str = "") -> None:
                self.base_url = base_url
                self.completions = self
                self.chat = type("_Chat", (), {"completions": self})()

            async def create(self, **kwargs):
                if "prompt" in kwargs:
                    prompt = str(kwargs["prompt"])
                    n_asst = prompt.count("<|im_start|>assistant\n") - 1
                    out = t_outs[min(max(0, n_asst), len(t_outs) - 1)]
                    return _FakeResp([_FakeChoice(text=out, finish_reason="stop")])
                n = int(kwargs.get("n", 1) or 1)
                if n > 1:
                    return _FakeResp([_FakeChoice(content="\\boxed{42}") for _ in range(n)])
                return _FakeResp([_FakeChoice(content="x = \\boxed{42}")])

        fake_openai = types.ModuleType("openai")
        fake_openai.AsyncOpenAI = _LiveMockClient
        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = type(
            "_AT", (), {"from_pretrained": staticmethod(lambda *a, **kw: _FakeTokenizer())}
        )

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "stage1_live_entry"
            fake_args = types.SimpleNamespace(
                mode="smoke",
                confirm_stage1_passed=False,
                base=str(Path(td) / "base"),
                run_dir=str(run_dir),
                pretest_ckpt=str(Path(td) / "pretest_ckpt.jsonl"),
                expected_pretest_sha256="a" * 64,
                qwen36_dir=str(Path(td) / "q36"),
                qwen4_dir=str(Path(td) / "q4"),
                student_dir=str(Path(td) / "stu"),
                qwen36_api_bases="http://127.0.0.1:18001/v1,http://127.0.0.1:18002/v1",
                student_api_bases="http://127.0.0.1:18003/v1",
                qwen4_api_base="http://127.0.0.1:18004/v1",
                student_model_name="student-8b",
                qwen4_model_name="qwen4-35b-a3b",
                concurrency=6,
                student_concurrency=6,
            )

            with patch.dict(sys.modules, {"openai": fake_openai, "transformers": fake_tf}), \
                patch(
                    "training.t078_state_prompt.runner.verify_student_weight_lock",
                    return_value={
                        "ok": True,
                        "meta_hashes": {},
                        "shard_sha256_verified": True,
                        "shard_sha256": {"shard1": "a" * 64},
                    },
                ), \
                patch(
                    "training.t078_state_prompt.runner.verify_frozen_dev100_pretest",
                    return_value={
                        "ok": True,
                        "provenance_audit": {"same_source_status": "verified_exact_hash"},
                    },
                ), \
                patch("training.t078_state_prompt.runner.verify_qwen36_weight_lock", return_value={"weight_lock_sha256": "wsha", "template_sha256": "tsha"}), \
                patch("training.t078_state_prompt.runner.verify_qwen4_weight_lock", return_value={"qwen4_ok": True}), \
                patch("training.t078_state_prompt.runner.probe_qwen36_template_serialization", return_value={"ok": True}), \
                patch("training.t078_state_prompt.runner.verify_served_model_identity", return_value={"ok": True}), \
                patch("training.t049_test_sw.pretest.load_pretest_ckpt", return_value=pretest_278), \
                patch("training.cs_bsp_t052.eval_dev100_4b._seed_t051_author_lookup_cache") as mock_seed, \
                patch("training.cs_bsp_t051.dataset_and_pretest.load_t051_dev100_dataset", return_value={"problems": probs_5}) as mock_load, \
                patch("training.cs_bsp_t052.eval_dev100_4b.attach_t051_pretest_strict", return_value=(probs_5, {"attached": 5})) as mock_attach, \
                patch("training.cs_bsp_t051.qwen4_judges.Qwen4HybridGrader", side_effect=lambda **kw: _StubGrader("42")):
                rc = asyncio.run(_run_live(fake_args))

            self.assertEqual(rc, 0)
            mock_seed.assert_called_once_with(Path(fake_args.base), run_dir)
            mock_load.assert_called_once_with(
                base=Path(fake_args.base),
                run_dir=run_dir,
                val_parquet=DEFAULT_T026_VAL_PARQUET,
                verify_sha256=True,
            )
            mock_attach.assert_called_once_with(probs_5, pretest_278)

            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "OK")
            self.assertEqual(summary["selected_problems_count"], 3)
            self.assertEqual(summary["selected_hw_items_count"], 8)
            self.assertEqual(summary["planned_posttest_attempts"], 8 * 6 * 16)
            self.assertEqual(summary["reconciliation"]["expected_slot_count"], 18)
            self.assertEqual(summary["reconciliation"]["observed_valid_tiered_attempts"], 5 * 6 * 16)
            self.assertEqual(summary["reconciliation"]["observed_valid_eduardo_attempts"], 3 * 6 * 16)
            self.assertEqual(summary["reconciliation"]["observed_valid_total_posttest_attempts"], 768)
            self.assertEqual(
                summary["per_arm"]["t078_B2"]["state_and_memory"]["turn2plus_actual_injected_turns"], 0
            )
            self.assertEqual(
                summary["per_arm"]["t078_B2M"]["state_and_memory"]["turn2plus_actual_injected_turns"], 9
            )

            # Independent recount on `_run_live` output must pass rc==0
            mf = json.loads((run_dir / "problems_manifest_snapshot.json").read_text(encoding="utf-8"))["problems"]
            rec_out = recount_t078_artifacts(
                transcripts_path=run_dir / "transcripts" / "t078_dialogues.jsonl",
                problems_manifest=mf,
                summary_json_path=run_dir / "summary.json",
                rollouts_per_problem=1,
            )
            self.assertTrue(rec_out["ok"], rec_out["failing_keys"])
            self.assertEqual(rec_out["counts"]["total_attempts_ok"], 768)

    def test_16_native_grade_result_all_correct_all_wrong_tech_fail_and_mixed(self) -> None:
        """Inbox #4 #2: native GradeResult parsing — all-correct, all-wrong (0/48), tech_failure, mixed & type guard."""
        specs = build_all_t078_arm_specs()
        tok = _FakeTokenizer()
        prob = _make_synthetic_problem("P_GR", p_pre_sb1=0.25, p_pre_sb2=0.5, p_pre_auth=0.25)

        # Reject arbitrary non-GradeResult object (NEVER bool(obj) -> True!)
        with self.assertRaises(TypeError):
            parse_t078_grade_result(object())
        with self.assertRaises(TypeError):
            parse_t078_grade_result("false")

        def _make_gr(correct: bool, *, tech_fail: bool = False, is_unk: bool = False, source: str = "llm") -> GradeResult:
            st = "technical_error" if tech_fail else ("unknown" if is_unk else ("correct" if correct else "incorrect"))
            return GradeResult(
                correct=correct,
                status=st,
                source=source,
                rule_correct=(source == "rule" and correct),
                incorrect_format=0,
                llm_called=(source != "rule"),
                is_unknown=is_unk,
                technical_failure=tech_fail,
                attempts=0 if source == "rule" else 1,
            )

        class _FixedGrader:
            def __init__(self, seq: list[GradeResult]) -> None:
                self._seq = list(seq)
                self._i = 0

            async def grade(self, problem: str, gold: str, pred: str) -> GradeResult:
                res = self._seq[min(self._i, len(self._seq) - 1)]
                self._i += 1
                return res

        t_outs = [
            "<think>\nT1\n</think>\nTry step 1.",
            "<think>\nT2\n</think>\nWrite a 3-part worked solution with \\boxed{...}.",
            "<think>\nT3\n</think>\nGood.",
            "<think>\nT4\n</think>\nDone.\n" + END_OF_CONVERSATION,
        ]

        async def _eval_mode(gr: _FixedGrader, max_fail_rate: float = 1.0) -> tuple[dict, dict, LiveArmMonitor]:
            mon = LiveArmMonitor(["A3"], max_fail_rate=max_fail_rate)
            dlg = await run_t078_dialogue_with_telemetry(
                spec=specs["A3"],
                problem_id="P_GR",
                rollout_idx=0,
                problem=prob["problem"],
                gold_answer=prob["answer"],
                tutor_client=_ScriptedTutorClient(t_outs),
                student_client=_ScriptedStudentClient(["step 1", "ans \\boxed{42}", "3-part \\boxed{42}"]),
                student_model="student-8b",
                grader=gr,
                tokenizer=tok,
                weight_sha256="w",
                template_sha256="t",
                monitor=mon,
            )
            pt = await run_t078_posttest_standard_with_samples(
                prob=prob,
                dialogue_messages=dlg["messages"],
                student_clients=[_ScriptedStudentClient(["ok"], posttest_answer="\\boxed{42}")],
                student_model="student-8b",
                grader=gr,
                arm_id="A3",
                student_posttest_k=16,
                student_posttest_chunk_n=8,
                max_sample_retries=0,
                monitor=mon,
            )
            return dlg, pt, mon

        # 1) All correct -> 48/48 correct, 0 tech_failed, 100% acc, ever_solved=True, correct_boxed=True
        dlg_c, pt_c, mon_c = asyncio.run(_eval_mode(_FixedGrader([_make_gr(True, source="rule")])))
        self.assertTrue(dlg_c["ever_solved"])
        self.assertTrue(dlg_c["post_request_correct_boxed"])
        self.assertFalse(dlg_c["dialogue_grader_tech_failed"])
        all_c = [x for items in pt_c["posttest_samples"].values() for x in items]
        self.assertEqual(sum(1 for x in all_c if x["correct"] is True), 48)
        self.assertEqual(sum(1 for x in all_c if x["tech_failed"]), 0)
        self.assertAlmostEqual(pt_c["tiered_post_acc"], 1.0, places=9)
        self.assertAlmostEqual(pt_c["eduardo_post_acc"], 1.0, places=9)
        self.assertEqual(mon_c.failures["A3"], 0)

        # 2) All wrong -> MUST be 0/48 correct (NOT 48/48!), 0 tech_failed, 0% acc, ever_solved=False
        dlg_w, pt_w, mon_w = asyncio.run(_eval_mode(_FixedGrader([_make_gr(False, source="llm")])))
        self.assertFalse(dlg_w["ever_solved"])
        self.assertFalse(dlg_w["post_request_correct_boxed"])
        self.assertFalse(dlg_w["dialogue_grader_tech_failed"])
        all_w = [x for items in pt_w["posttest_samples"].values() for x in items]
        self.assertEqual(sum(1 for x in all_w if x["correct"] is True), 0)
        self.assertEqual(sum(1 for x in all_w if x["correct"] is False), 48)
        self.assertEqual(sum(1 for x in all_w if x["tech_failed"]), 0)
        self.assertAlmostEqual(pt_w["tiered_post_acc"], 0.0, places=9)
        self.assertAlmostEqual(pt_w["eduardo_post_acc"], 0.0, places=9)
        self.assertEqual(mon_w.failures["A3"], 0)

        # 3) All technical_failure=True -> 0 correct, 0 wrong (all None), 48 tech_failed, scores None
        dlg_f, pt_f, mon_f = asyncio.run(
            _eval_mode(_FixedGrader([_make_gr(False, tech_fail=True, source="rule_then_llm_failed")]))
        )
        self.assertFalse(dlg_f["ever_solved"])
        self.assertFalse(dlg_f["post_request_correct_boxed"])
        self.assertTrue(dlg_f["dialogue_grader_tech_failed"])
        all_f = [x for items in pt_f["posttest_samples"].values() for x in items]
        self.assertEqual(sum(1 for x in all_f if x["correct"] is True), 0)
        self.assertEqual(sum(1 for x in all_f if x["correct"] is False), 0)
        self.assertEqual(sum(1 for x in all_f if x["correct"] is None and x["tech_failed"]), 48)
        self.assertIsNone(pt_f["tiered_gw"])
        self.assertIsNone(pt_f["eduardo_g"])
        self.assertEqual(pt_f["posttest_failures"], 48)
        # 3 classroom student turns + 48 posttest grader calls = 51 failures recorded on monitor
        self.assertEqual(mon_f.failures["A3"], 51)

        # 4) Mixed grading (classroom: wrong, unknown, rule-correct; posttest: 8 rule-correct + 4 llm-wrong + 4 unknown per item)
        mix_seq = [
            _make_gr(False, source="llm"),
            _make_gr(False, is_unk=True, source="llm"),
            _make_gr(True, source="rule"),
        ]
        for _item in range(3):
            mix_seq.extend([_make_gr(True, source="rule")] * 8)
            mix_seq.extend([_make_gr(False, source="llm")] * 4)
            mix_seq.extend([_make_gr(False, is_unk=True, source="llm")] * 4)
        dlg_m, pt_m, mon_m = asyncio.run(_eval_mode(_FixedGrader(mix_seq)))
        self.assertTrue(dlg_m["ever_solved"])
        self.assertEqual(dlg_m["solved_turn"], 4)
        self.assertTrue(dlg_m["post_request_correct_boxed"])
        all_m = [x for items in pt_m["posttest_samples"].values() for x in items]
        self.assertEqual(sum(1 for x in all_m if x["correct"] is True and x["grade_source"] == "rule"), 24)
        self.assertEqual(sum(1 for x in all_m if x["correct"] is False and x["is_unknown"]), 12)
        self.assertEqual(sum(1 for x in all_m if x["correct"] is False and not x["is_unknown"]), 12)
        self.assertAlmostEqual(pt_m["tiered_post_acc"], 0.5, places=9)
        self.assertAlmostEqual(pt_m["eduardo_post_acc"], 0.5, places=9)
        self.assertEqual(mon_m.failures["A3"], 0)

    def test_17_abort_over_1pct_not_swallowed_by_retries_or_exception_handlers(self) -> None:
        """Inbox #4 #2: >1% fail-rate abort MUST propagate immediately, never swallowed by retries/except."""
        prob = _make_synthetic_problem("P_AB")
        msgs = [
            {"role": "user", "content": "help"},
            {"role": "assistant", "content": "<think>\nx\n</think>\ntry"},
            {"role": "user", "content": "42"},
        ]

        # A) Grader tech_failure > 1% inside posttest with max_sample_retries=2 must abort immediately (0 retries!)
        class _AlwaysFailGrader:
            def __init__(self) -> None:
                self.calls = 0

            async def grade(self, problem: str, gold: str, pred: str) -> GradeResult:
                self.calls += 1
                return GradeResult(
                    correct=False,
                    status="technical_error",
                    source="rule_then_llm_failed",
                    rule_correct=False,
                    incorrect_format=0,
                    llm_called=True,
                    is_unknown=False,
                    technical_failure=True,
                    attempts=3,
                )

        mon1 = LiveArmMonitor(["A1"], max_fail_rate=0.01)
        fg = _AlwaysFailGrader()
        with self.assertRaises(AbortDueToFailRateError):
            asyncio.run(
                run_t078_posttest_standard_with_samples(
                    prob=prob,
                    dialogue_messages=msgs,
                    student_clients=[_ScriptedStudentClient(["ok"], posttest_answer="42")],
                    student_model="student-8b",
                    grader=fg,
                    arm_id="A1",
                    max_sample_retries=2,
                    monitor=mon1,
                )
            )
        # Aborted on the VERY FIRST failed grader call (1 / 9 = 11.1% > 1%), ZERO retries!
        self.assertEqual(fg.calls, 1)
        self.assertTrue(mon1.snapshot()["A1"]["aborted"])

        # B) Student transport failure > 1% inside batch_n_clients._call_openai_n_with_retries MUST NOT be swallowed!
        class _FailingStudentClient:
            def __init__(self) -> None:
                self.attempts = 0
                self.chat = type("_Chat", (), {"completions": self})()

            async def create(self, **kwargs):
                self.attempts += 1
                raise ConnectionError("simulated vllm down")

        mon2 = LiveArmMonitor(["A3"], max_fail_rate=0.01)
        fsc = _FailingStudentClient()
        with self.assertRaises(AbortDueToFailRateError):
            asyncio.run(
                run_t078_posttest_standard_with_samples(
                    prob=prob,
                    dialogue_messages=msgs,
                    student_clients=[fsc],
                    student_model="student-8b",
                    grader=_StubGrader("42"),
                    arm_id="A3",
                    max_sample_retries=2,
                    monitor=mon2,
                )
            )
        # Aborted on attempt 1 (NOT retried 3 times by _call_openai_n_with_retries!)
        self.assertEqual(fsc.attempts, 1)

        # C) End-to-end `execute_t078_run` reports ABORTED_FAIL_RATE, rc=2, comparable_results_valid=False
        with tempfile.TemporaryDirectory() as td:
            res = asyncio.run(
                execute_t078_run(
                    mode="smoke",
                    run_dir=Path(td) / "aborted_run",
                    problems=[prob],
                    rollouts_per_prob=1,
                    tokenizer=_FakeTokenizer(),
                    weight_sha256="w",
                    template_sha256="t",
                    tutor_clients=[_ScriptedTutorClient(["<think>\nx\n</think>\nhi"])],
                    student_clients=[_ScriptedStudentClient(["ok"], posttest_answer="42")],
                    student_model_name="student-8b",
                    grader=_AlwaysFailGrader(),
                    arms=("A1",),
                    concurrency=1,
                    student_concurrency=1,
                )
            )
            self.assertEqual(res["status"], "ABORTED_FAIL_RATE")
            self.assertEqual(res["rc"], 2)
            self.assertFalse(res["summary"]["comparable_results_valid"])

    def test_18_student_weight_tokenizer_and_pretest_provenance_lock(self) -> None:
        """Inbox #4 #3: student weights, tokenizer files, shard sizes & frozen pretest provenance checks."""
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "Meta-Llama-3.1-8B-Instruct"
            sdir.mkdir()
            (sdir / "config.json").write_text(
                json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "torch_dtype": "bfloat16"}),
                encoding="utf-8",
            )
            (sdir / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}', encoding="utf-8")
            (sdir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
            (sdir / "special_tokens_map.json").write_text('{"eos_token":"<|eot_id|>"}', encoding="utf-8")
            (sdir / "model-00001-of-00002.safetensors").write_bytes(b"SHARD1DATA")
            (sdir / "model-00002-of-00002.safetensors").write_bytes(b"SHARD2DATA!!")
            (sdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}),
                encoding="utf-8",
            )

            slock = verify_student_weight_lock(sdir, verify_shard_sha256=True)
            self.assertTrue(slock["ok"])
            self.assertEqual(slock["shard_count"], 2)
            self.assertEqual(slock["total_shard_bytes"], 22)
            self.assertIn("tokenizer.json", slock["meta_hashes"])
            self.assertIn("tokenizer_config.json", slock["meta_hashes"])
            self.assertEqual(len(slock["student_fingerprint_sha256"]), 64)

            # Negative: hash mismatch rejected
            with self.assertRaises(AssertionError):
                verify_student_weight_lock(sdir, expected_hashes={"tokenizer.json": "0" * 64})

            # Negative: missing tokenizer.json rejected
            (sdir / "tokenizer.json").unlink()
            with self.assertRaises(FileNotFoundError):
                verify_student_weight_lock(sdir)
            (sdir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")

            # Frozen pretest with matching sibling provenance -> verified_exact_hash
            pt_dir = Path(td) / "pretest"
            pt_dir.mkdir()
            pt_file = pt_dir / "pretest_ckpt.jsonl"
            rows = [
                {
                    "source_id": f"s{i // 2}",
                    "variant_id": f"v{i}",
                    "line": "selfbuilt",
                    "k_samples": 16,
                    "n_scored": 16,
                    "n_correct": 8,
                    "p_pre": 0.5,
                    "student_calls": 16,
                    "student_failed": 0,
                    "grader_tech_failed": 0,
                }
                for i in range(178)
            ] + [
                {
                    "source_id": f"s{i}",
                    "variant_id": "author_transfer",
                    "line": "author",
                    "k_samples": 16,
                    "n_scored": 16,
                    "n_correct": 4,
                    "p_pre": 0.25,
                    "student_calls": 16,
                    "student_failed": 0,
                    "grader_tech_failed": 0,
                }
                for i in range(100)
            ]
            pt_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            pt_sha = hashlib.sha256(pt_file.read_bytes()).hexdigest()

            # Without sibling metadata: CPU precheck collects missing_items; Stage 1/2 default hard-stops
            res_partial = verify_frozen_dev100_pretest(
                pt_file, expected_sha256=pt_sha, stage0_collect_evidence=True, student_lock=slock
            )
            self.assertEqual(
                res_partial["provenance_audit"]["same_source_status"],
                "unverified_missing_pretest_provenance",
            )
            self.assertTrue(len(res_partial["provenance_audit"]["missing_items"]) > 0)
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(
                    pt_file, expected_sha256=pt_sha, stage0_collect_evidence=False, student_lock=slock
                )

            # With matching sibling pretest_meta.json (including shard SHA-256) -> verified_exact_hash
            meta_doc = {
                "student_model": "Meta-Llama-3.1-8B-Instruct",
                "dtype": "bfloat16",
                "judge_model": "Qwen4-35B-A3B",
                "tokenizer": "Meta-Llama-3.1-8B-Instruct",
                "math_verify_version": "0.8.0",
                "latex2sympy2_extended_version": "1.10.2",
                "student_config_sha256": slock["meta_hashes"]["config.json"],
                "student_tokenizer_config_sha256": slock["meta_hashes"]["tokenizer_config.json"],
                "student_tokenizer_json_sha256": slock["meta_hashes"]["tokenizer.json"],
                "student_index_sha256": slock["meta_hashes"]["model.safetensors.index.json"],
                "student_shard_sha256": slock["shard_sha256"],
                "student_fingerprint_sha256": slock["student_fingerprint_sha256"],
            }
            (pt_dir / "pretest_meta.json").write_text(json.dumps(meta_doc), encoding="utf-8")
            res_exact = verify_frozen_dev100_pretest(pt_file, expected_sha256=pt_sha, student_lock=slock)
            self.assertEqual(res_exact["provenance_audit"]["same_source_status"], "verified_exact_hash")
            self.assertEqual(res_exact["provenance_audit"]["missing_items"], [])

            # Mismatched student tokenizer hash in pretest_meta.json -> hard-stop!
            meta_bad = dict(meta_doc, student_tokenizer_json_sha256="f" * 64)
            (pt_dir / "pretest_meta.json").write_text(json.dumps(meta_bad), encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(pt_file, expected_sha256=pt_sha, student_lock=slock)

            # p_pre != n_correct/n_scored -> hard-stop!
            (pt_dir / "pretest_meta.json").unlink()
            rows_bad_p = json.loads(json.dumps(rows))
            rows_bad_p[0]["p_pre"] = 0.75
            pt_bad_p = Path(td) / "pretest_bad_p.jsonl"
            pt_bad_p.write_text("\n".join(json.dumps(r) for r in rows_bad_p) + "\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(pt_bad_p, stage0_collect_evidence=True)

    def test_19_short_chunk_first_batch_7_of_8_aborts_and_persistent_short_returns(self) -> None:
        """Inbox #5 #1 (Fixtures 1 & 2): short-chunk 7/8 on first batch aborts immediately (rc=2, uncomparable);
        persistent 7/8 returns maintain exact monitor/summary/cache accounting parity with zero double counting."""
        tok = _FakeTokenizer()
        grader = _StubGrader("42")
        probs3 = [_make_synthetic_problem(f"PS{i}") for i in range(3)]

        async def _noop_sleep(_delay: float) -> None:
            return None

        t_outs = [
            "<think>\nT1\n[Spine] 2x=84 -> x=42\n[State] turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED\n[Phase] PHASE_1_ALIGN\n[Plan] Subtract 6\n</think>\nSubtract 6.",
            "<think>\nT2\n[State] turn=2/10 | step=2/2 | diag=SOLVED_RAW | conf=VERIFIED\n[Phase] PHASE_2_SYNTHESIZE\n[Plan] Close\n</think>\nWrite 3-part solution.",
            "<think>\nT3\n[State] turn=3/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n[Phase] PHASE_3_CLOSE\n[Plan] Close\n</think>\nGood.",
            "<think>\nT4\n[State] turn=4/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n[Phase] PHASE_3_CLOSE\n[Plan] Close\n</think>\nDone.\n" + END_OF_CONVERSATION,
        ]

        class _CyclicTutor:
            def __init__(self) -> None:
                self.completions = self
                self.calls = 0

            async def create(self, **kwargs):
                self.calls += 1
                prompt = str(kwargs.get("prompt", ""))
                n_asst = prompt.count("<|im_start|>assistant\n") - 1
                out = t_outs[min(max(0, n_asst), len(t_outs) - 1)]
                return _FakeResp([_FakeChoice(text=out, finish_reason="stop")])

        # Fixture 1: Single concurrency, first batched request of 8 returns 7, next returns 8 -> MUST abort rc=2!
        class _FirstShortStudent:
            def __init__(self) -> None:
                self.batched_calls = 0
                self.interaction_calls = 0
                self.chat = type("_Chat", (), {"completions": self})()

            async def create(self, **kwargs):
                n = int(kwargs.get("n", 1) or 1)
                if n > 1:
                    self.batched_calls += 1
                    ret_n = 7 if self.batched_calls == 1 else n
                    return _FakeResp([_FakeChoice(content="\\boxed{42}") for _ in range(ret_n)])
                self.interaction_calls += 1
                return _FakeResp([_FakeChoice(content="x = \\boxed{42}")])

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "short_first_abort"
            stu1 = _FirstShortStudent()
            tut1 = _CyclicTutor()
            res1 = asyncio.run(
                execute_t078_run(
                    mode="smoke",
                    run_dir=run_dir,
                    problems=probs3,
                    rollouts_per_prob=1,
                    tokenizer=tok,
                    weight_sha256="w",
                    template_sha256="t",
                    tutor_clients=[tut1],
                    student_clients=[stu1],
                    student_model_name="student-8b",
                    grader=grader,
                    concurrency=1,
                    student_concurrency=1,
                    n_bootstrap_draws=100,
                    max_fail_rate=0.01,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res1["status"], "ABORTED_FAIL_RATE")
            self.assertEqual(res1["rc"], 2)
            self.assertFalse(res1["summary"]["comparable_results_valid"])
            self.assertFalse(res1["summary"]["reconciliation"]["closed_ok"])
            # Aborted immediately on the 1st batched request (ZERO retries masking the 7/8 short return!)
            self.assertEqual(stu1.batched_calls, 1)
            mon_a1 = res1["summary"]["monitor_snapshot"]["A1"]
            rec_a1 = res1["summary"]["reconciliation"]["per_arm_tech_failure"]["A1"]
            self.assertTrue(mon_a1["aborted"])
            self.assertEqual(mon_a1["failures"], 8)
            self.assertEqual(mon_a1["retries"], 0)
            self.assertEqual(rec_a1["calls"], mon_a1["calls"])
            self.assertEqual(rec_a1["failures"], 8)
            self.assertTrue(rec_a1["exceeds_1pct"])

            # Restarting on the aborted run_dir must stay aborted with 0 new requests
            stu1_r = _FirstShortStudent()
            tut1_r = _CyclicTutor()
            res1_r = asyncio.run(
                execute_t078_run(
                    mode="smoke",
                    run_dir=run_dir,
                    problems=probs3,
                    rollouts_per_prob=1,
                    tokenizer=tok,
                    weight_sha256="w",
                    template_sha256="t",
                    tutor_clients=[tut1_r],
                    student_clients=[stu1_r],
                    student_model_name="student-8b",
                    grader=grader,
                    concurrency=1,
                    student_concurrency=1,
                    n_bootstrap_draws=100,
                    max_fail_rate=0.01,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res1_r["rc"], 2)
            self.assertEqual(res1_r["status"], "ABORTED_FAIL_RATE")
            self.assertFalse(res1_r["summary"]["comparable_results_valid"])
            self.assertEqual(stu1_r.batched_calls, 0)
            self.assertEqual(tut1_r.calls, 0)
            self.assertEqual(res1_r["summary"]["monitor_snapshot"]["A1"]["calls"], mon_a1["calls"])
            self.assertEqual(res1_r["summary"]["monitor_snapshot"]["A1"]["failures"], 8)

            # Fixture 2: Persistent short returns (always returns 7 for n=8) with max_fail_rate=1.0 to verify full exhaustion
            class _AlwaysShortStudent:
                def __init__(self) -> None:
                    self.batched_calls = 0
                    self.chat = type("_Chat", (), {"completions": self})()

                async def create(self, **kwargs):
                    n = int(kwargs.get("n", 1) or 1)
                    if n > 1:
                        self.batched_calls += 1
                        return _FakeResp([_FakeChoice(content="\\boxed{42}") for _ in range(n - 1)])
                    return _FakeResp([_FakeChoice(content="x = \\boxed{42}")])

            run_dir2 = Path(td) / "short_persistent"
            stu2 = _AlwaysShortStudent()
            res2 = asyncio.run(
                execute_t078_run(
                    mode="smoke",
                    run_dir=run_dir2,
                    problems=[probs3[0]],
                    rollouts_per_prob=1,
                    tokenizer=tok,
                    weight_sha256="w",
                    template_sha256="t",
                    tutor_clients=[_CyclicTutor()],
                    student_clients=[stu2],
                    student_model_name="student-8b",
                    grader=grader,
                    arms=("A1",),
                    concurrency=1,
                    student_concurrency=1,
                    n_bootstrap_draws=100,
                    max_fail_rate=1.0,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res2["rc"], 2)
            self.assertEqual(res2["status"], "INCOMPLETE_OR_FAILED")
            self.assertFalse(res2["summary"]["comparable_results_valid"])
            self.assertFalse(res2["summary"]["reconciliation"]["closed_ok"])

            rows2 = [
                json.loads(l)
                for l in (run_dir2 / "transcripts" / "t078_dialogues.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(rows2), 1)
            slot_rec = rows2[0]
            # 3 hw items * 3 outer attempts (0..2) * 2 chunks/item * 4 HTTP attempts/chunk = 72 HTTP calls -> 576 attempt-calls
            self.assertEqual(stu2.batched_calls, 72)
            self.assertEqual(slot_rec["posttest_calls"], 576)
            self.assertEqual(slot_rec["posttest_failures"], 576)
            self.assertEqual(slot_rec["posttest_retries"], 528)  # 576 - 48 initial attempts
            self.assertEqual(slot_rec["student_posttest_telemetry"]["n_requests"], 72)
            self.assertEqual(slot_rec["student_posttest_telemetry"]["n_failed"], 72)
            self.assertEqual(slot_rec["student_posttest_telemetry"]["n_ok"], 0)
            self.assertFalse(slot_rec["final_valid"])
            self.assertIsNone(slot_rec["tiered_gw"])
            self.assertIsNone(slot_rec["eduardo_g"])

            # Exact 3-way parity: monitor == summary reconciliation == cached slot
            mon2 = res2["summary"]["monitor_snapshot"]["A1"]
            rec2 = res2["summary"]["reconciliation"]["per_arm_tech_failure"]["A1"]
            self.assertEqual(mon2["calls"], slot_rec["history_calls"])
            self.assertEqual(mon2["failures"], slot_rec["history_failures"])
            self.assertEqual(mon2["retries"], slot_rec["history_retries"])
            self.assertEqual(rec2["calls"], mon2["calls"])
            self.assertEqual(rec2["failures"], mon2["failures"])
            self.assertEqual(rec2["retries"], mon2["retries"])
            self.assertEqual(res2["summary"]["calls"], mon2["calls"])
            self.assertEqual(res2["summary"]["failures"], mon2["failures"])

    def test_20_short_chunk_below_1pct_retry_succeeds_exact_parity_across_restart(self) -> None:
        """Inbox #5 #1 (Fixture 3): below-1%-threshold short-chunk retry succeeds cleanly with exact
        monitor/summary/cache parity and zero drift or new requests on restart."""
        tok = _FakeTokenizer()
        grader = _StubGrader("42")
        # 10 problems x 1 arm (A1): first 9 problems accumulate ~954 calls (0 failures), so on problem 10
        # one 7/8 short return is 8 / ~972 = 0.82% <= 1.0%, retries cleanly and succeeds!
        probs10 = [_make_synthetic_problem(f"PB{i:02d}") for i in range(10)]

        async def _noop_sleep(_delay: float) -> None:
            return None

        t_outs = [
            "<think>\nT1\n</think>\nTry step 1.",
            "<think>\nT2\n</think>\nWrite 3-part solution.",
            "<think>\nT3\n</think>\nGood.",
            "<think>\nT4\n</think>\nDone.\n" + END_OF_CONVERSATION,
        ]

        class _CountingTutor:
            def __init__(self) -> None:
                self.completions = self
                self.calls = 0

            async def create(self, **kwargs):
                self.calls += 1
                prompt = str(kwargs.get("prompt", ""))
                n_asst = prompt.count("<|im_start|>assistant\n") - 1
                out = t_outs[min(max(0, n_asst), len(t_outs) - 1)]
                return _FakeResp([_FakeChoice(text=out, finish_reason="stop")])

        class _SingleLateShortStudent:
            def __init__(self, fail_on_batched_call: int) -> None:
                self.fail_on = fail_on_batched_call
                self.batched_calls = 0
                self.interaction_calls = 0
                self.chat = type("_Chat", (), {"completions": self})()

            async def create(self, **kwargs):
                n = int(kwargs.get("n", 1) or 1)
                if n > 1:
                    self.batched_calls += 1
                    ret_n = (n - 1) if self.batched_calls == self.fail_on else n
                    return _FakeResp([_FakeChoice(content="\\boxed{42}") for _ in range(ret_n)])
                self.interaction_calls += 1
                return _FakeResp([_FakeChoice(content="x = \\boxed{42}")])

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "below_1pct_retry"
            # Each problem has 3 hw items * 2 chunks = 6 batched calls -> 9 problems = 54 batched calls.
            # Trigger 7/8 short return on batched call #55 (1st chunk of problem 10), retry #56 returns 8/8!
            stu = _SingleLateShortStudent(fail_on_batched_call=55)
            tut = _CountingTutor()
            res1 = asyncio.run(
                execute_t078_run(
                    mode="smoke",
                    run_dir=run_dir,
                    problems=probs10,
                    rollouts_per_prob=1,
                    tokenizer=tok,
                    weight_sha256="w",
                    template_sha256="t",
                    tutor_clients=[tut],
                    student_clients=[stu],
                    student_model_name="student-8b",
                    grader=grader,
                    arms=("A1",),
                    concurrency=1,
                    student_concurrency=1,
                    n_bootstrap_draws=100,
                    max_fail_rate=0.01,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res1["rc"], 0, res1["status"])
            self.assertEqual(res1["status"], "OK")
            self.assertTrue(res1["summary"]["reconciliation"]["closed_ok"])
            self.assertTrue(res1["summary"]["comparable_results_valid"])
            self.assertEqual(stu.batched_calls, 61)  # 60 normal + 1 retry

            rows1 = [
                json.loads(l)
                for l in (run_dir / "transcripts" / "t078_dialogues.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(rows1), 10)
            sum_hist_calls = sum(int(r["history_calls"]) for r in rows1)
            sum_hist_fails = sum(int(r["history_failures"]) for r in rows1)
            sum_hist_retries = sum(int(r["history_retries"]) for r in rows1)

            mon1 = res1["summary"]["monitor_snapshot"]["A1"]
            rec1 = res1["summary"]["reconciliation"]["per_arm_tech_failure"]["A1"]
            self.assertEqual(mon1["failures"], 8)
            self.assertEqual(mon1["retries"], 8)
            self.assertFalse(mon1["aborted"])
            self.assertLessEqual(mon1["fail_rate"], 0.01)
            # Zero double counting & exact 3-way parity across monitor, summary, and cached slots
            self.assertEqual(sum_hist_calls, mon1["calls"])
            self.assertEqual(sum_hist_fails, 8)
            self.assertEqual(sum_hist_retries, 8)
            self.assertEqual(rec1["calls"], mon1["calls"])
            self.assertEqual(rec1["failures"], 8)
            self.assertEqual(rec1["retries"], 8)
            self.assertEqual(res1["summary"]["calls"], mon1["calls"])
            self.assertEqual(res1["summary"]["failures"], 8)

            # Restart Run 2 on same run_dir: 0 new requests, 100% identical calls/failures/retries
            stu_r2 = _SingleLateShortStudent(fail_on_batched_call=9999)
            tut_r2 = _CountingTutor()
            res2 = asyncio.run(
                execute_t078_run(
                    mode="smoke",
                    run_dir=run_dir,
                    problems=probs10,
                    rollouts_per_prob=1,
                    tokenizer=tok,
                    weight_sha256="w",
                    template_sha256="t",
                    tutor_clients=[tut_r2],
                    student_clients=[stu_r2],
                    student_model_name="student-8b",
                    grader=grader,
                    arms=("A1",),
                    concurrency=1,
                    student_concurrency=1,
                    n_bootstrap_draws=100,
                    max_fail_rate=0.01,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res2["rc"], 0)
            self.assertEqual(stu_r2.batched_calls, 0)
            self.assertEqual(stu_r2.interaction_calls, 0)
            self.assertEqual(tut_r2.calls, 0)
            self.assertEqual(res2["summary"]["calls"], res1["summary"]["calls"])
            self.assertEqual(res2["summary"]["failures"], res1["summary"]["failures"])
            self.assertEqual(res2["summary"]["monitor_snapshot"]["A1"], mon1)
            self.assertEqual(res2["summary"]["reconciliation"]["per_arm_tech_failure"]["A1"], rec1)

            # Restart Run 3 even after removing monitor_history.json (relying solely on JSONL cache)
            (run_dir / "monitor_history.json").unlink()
            stu_r3 = _SingleLateShortStudent(fail_on_batched_call=9999)
            tut_r3 = _CountingTutor()
            res3 = asyncio.run(
                execute_t078_run(
                    mode="smoke",
                    run_dir=run_dir,
                    problems=probs10,
                    rollouts_per_prob=1,
                    tokenizer=tok,
                    weight_sha256="w",
                    template_sha256="t",
                    tutor_clients=[tut_r3],
                    student_clients=[stu_r3],
                    student_model_name="student-8b",
                    grader=grader,
                    arms=("A1",),
                    concurrency=1,
                    student_concurrency=1,
                    n_bootstrap_draws=100,
                    max_fail_rate=0.01,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res3["rc"], 0)
            self.assertEqual(stu_r3.batched_calls, 0)
            self.assertEqual(tut_r3.calls, 0)
            self.assertEqual(res3["summary"]["calls"], res1["summary"]["calls"])
            self.assertEqual(res3["summary"]["failures"], res1["summary"]["failures"])
            self.assertEqual(res3["summary"]["monitor_snapshot"]["A1"], mon1)

    def test_21_student_shard_1byte_tamper_sibling_conflict_missing_provenance_and_live_gate(self) -> None:
        """Inbox #5 #2: equal-length 1-byte shard flip, conflicting sibling provenance, missing provenance
        (precheck collects vs Stage 1/2 & direct `_run_live` hard-block), and complete exact match."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "Meta-Llama-3.1-8B-Instruct"
            sdir.mkdir()
            (sdir / "config.json").write_text(
                json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "torch_dtype": "bfloat16"}),
                encoding="utf-8",
            )
            (sdir / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}', encoding="utf-8")
            (sdir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
            (sdir / "special_tokens_map.json").write_text('{"eos_token":"<|eot_id|>"}', encoding="utf-8")
            shard1 = sdir / "model-00001-of-00002.safetensors"
            shard2 = sdir / "model-00002-of-00002.safetensors"
            shard1.write_bytes(b"SHARD1DATA")
            shard2.write_bytes(b"SHARD2DATA!!")
            (sdir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "w1": "model-00001-of-00002.safetensors",
                            "w2": "model-00002-of-00002.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )

            slock_orig = verify_student_weight_lock(sdir, verify_shard_sha256=True)
            self.assertTrue(slock_orig["shard_sha256_verified"])
            self.assertEqual(len(slock_orig["shard_sha256"]), 2)

            pt_dir = root / "runs" / "t051_cs_bsp_dev100_v1" / "pretest"
            pt_dir.mkdir(parents=True)
            pt_file = pt_dir / "pretest_ckpt.jsonl"
            rows = [
                {
                    "source_id": f"s{i // 2}",
                    "variant_id": f"v{i}",
                    "line": "selfbuilt",
                    "k_samples": 16,
                    "n_scored": 16,
                    "n_correct": 8,
                    "p_pre": 0.5,
                    "student_calls": 16,
                    "student_failed": 0,
                    "grader_tech_failed": 0,
                }
                for i in range(178)
            ] + [
                {
                    "source_id": f"s{i}",
                    "variant_id": "author_transfer",
                    "line": "author",
                    "k_samples": 16,
                    "n_scored": 16,
                    "n_correct": 4,
                    "p_pre": 0.25,
                    "student_calls": 16,
                    "student_failed": 0,
                    "grader_tech_failed": 0,
                }
                for i in range(100)
            ]
            pt_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            pt_sha = hashlib.sha256(pt_file.read_bytes()).hexdigest()

            full_meta = {
                "student_model": "Meta-Llama-3.1-8B-Instruct",
                "dtype": "bfloat16",
                "judge_model": "Qwen4-35B-A3B",
                "tokenizer": "Meta-Llama-3.1-8B-Instruct",
                "math_verify_version": "0.8.0",
                "latex2sympy2_extended_version": "1.10.2",
                "student_config_sha256": slock_orig["meta_hashes"]["config.json"],
                "student_tokenizer_config_sha256": slock_orig["meta_hashes"]["tokenizer_config.json"],
                "student_tokenizer_json_sha256": slock_orig["meta_hashes"]["tokenizer.json"],
                "student_index_sha256": slock_orig["meta_hashes"]["model.safetensors.index.json"],
                "student_shard_sha256": slock_orig["shard_sha256"],
                "student_fingerprint_sha256": slock_orig["student_fingerprint_sha256"],
            }

            # Fixture 4: Full exact match -> verified_exact_hash, zero missing items
            (pt_dir / "pretest_meta.json").write_text(json.dumps(full_meta), encoding="utf-8")
            res_match = verify_frozen_dev100_pretest(
                pt_file, expected_sha256=pt_sha, stage0_collect_evidence=False, student_lock=slock_orig
            )
            self.assertEqual(res_match["provenance_audit"]["same_source_status"], "verified_exact_hash")
            self.assertEqual(res_match["provenance_audit"]["missing_items"], [])

            # Fixture 1: Equal-length 1-byte flip in shard1 -> shard_sha256 AND fingerprint BOTH change -> HARD STOP!
            shard1.write_bytes(b"SHARD1DATB")
            self.assertEqual(shard1.stat().st_size, 10)  # Exact same byte length!
            slock_tampered = verify_student_weight_lock(sdir, verify_shard_sha256=True)
            self.assertEqual(slock_tampered["total_shard_bytes"], slock_orig["total_shard_bytes"])
            self.assertNotEqual(
                slock_tampered["shard_sha256"]["model-00001-of-00002.safetensors"],
                slock_orig["shard_sha256"]["model-00001-of-00002.safetensors"],
            )
            self.assertNotEqual(
                slock_tampered["student_fingerprint_sha256"],
                slock_orig["student_fingerprint_sha256"],
            )
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(
                    pt_file, expected_sha256=pt_sha, stage0_collect_evidence=False, student_lock=slock_tampered
                )
            # Even if only student_fingerprint_sha256 (without student_shard_sha256) was recorded, 1-byte flip MUST fail!
            meta_fp_only = {k: v for k, v in full_meta.items() if k != "student_shard_sha256"}
            (pt_dir / "pretest_meta.json").write_text(json.dumps(meta_fp_only), encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(
                    pt_file, expected_sha256=pt_sha, stage0_collect_evidence=False, student_lock=slock_tampered
                )
            # Restore original shard1 and full_meta
            shard1.write_bytes(b"SHARD1DATA")
            (pt_dir / "pretest_meta.json").write_text(json.dumps(full_meta), encoding="utf-8")

            # Fixture 2: Two sibling provenance files with conflicting same-name tokenizer hash -> HARD STOP (even in precheck!)
            conflict_meta = dict(full_meta, student_tokenizer_json_sha256="e" * 64)
            (pt_dir / "pretest_summary.json").write_text(json.dumps(conflict_meta), encoding="utf-8")
            with self.assertRaises(AssertionError) as cm_conf1:
                verify_frozen_dev100_pretest(
                    pt_file, expected_sha256=pt_sha, stage0_collect_evidence=False, student_lock=slock_orig
                )
            self.assertIn("Conflicting sibling provenance", str(cm_conf1.exception))
            with self.assertRaises(AssertionError) as cm_conf2:
                verify_frozen_dev100_pretest(
                    pt_file, expected_sha256=pt_sha, stage0_collect_evidence=True, student_lock=slock_orig
                )
            self.assertIn("Conflicting sibling provenance", str(cm_conf2.exception))
            (pt_dir / "pretest_summary.json").unlink()

            # Fixture 3: Missing sibling provenance -> precheck collects missing_items (no backfill);
            # Stage 1/2 weight_locks AND direct `_run_live` BOTH hard-stop BEFORE loading dataset or starting rollout!
            (pt_dir / "pretest_meta.json").unlink()
            res_precheck = verify_frozen_dev100_pretest(
                pt_file, expected_sha256=pt_sha, stage0_collect_evidence=True, student_lock=slock_orig
            )
            self.assertEqual(
                res_precheck["provenance_audit"]["same_source_status"],
                "unverified_missing_pretest_provenance",
            )
            self.assertIn("student_shard_sha256", res_precheck["provenance_audit"]["missing_items"])
            self.assertIn("student_tokenizer_json_sha256", res_precheck["provenance_audit"]["missing_items"])
            self.assertFalse((pt_dir / "pretest_meta.json").exists())  # Never back-filled!

            # Stage 1/2 pre-server gate blocks unverified pretest
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(
                    pt_file, expected_sha256=pt_sha, stage0_collect_evidence=False, student_lock=slock_orig
                )

            # Direct entry into `runner._run_live` MUST also hard-block before dataset loading or rollout!
            fake_openai = types.ModuleType("openai")
            fake_openai.AsyncOpenAI = object
            fake_tf = types.ModuleType("transformers")
            fake_tf.AutoTokenizer = object
            live_args = types.SimpleNamespace(
                mode="smoke",
                confirm_stage1_passed=False,
                base=str(root),
                run_dir=str(root / "live_blocked_run"),
                pretest_ckpt=str(pt_file),
                expected_pretest_sha256=pt_sha,
                qwen36_dir=str(root / "q36"),
                qwen4_dir=str(root / "q4"),
                student_dir=str(sdir),
                qwen36_api_bases="http://127.0.0.1:18001/v1",
                student_api_bases="http://127.0.0.1:18002/v1",
                qwen4_api_base="http://127.0.0.1:18003/v1",
                student_model_name="student-8b",
                qwen4_model_name="qwen4-35b-a3b",
                concurrency=1,
                student_concurrency=1,
            )
            with patch.dict(sys.modules, {"openai": fake_openai, "transformers": fake_tf}), \
                patch("training.cs_bsp_t051.dataset_and_pretest.load_t051_dev100_dataset") as mock_ds_load:
                with self.assertRaises(AssertionError) as cm_live:
                    asyncio.run(_run_live(live_args))
                self.assertIn("Cannot reuse frozen Dev-100 pretest", str(cm_live.exception))
                mock_ds_load.assert_not_called()

    def test_22_fresh_dev100_pretest_278_items_4448_attempts_and_handoff_to_run_live(self) -> None:
        """Inbox #6 #3: standalone Dev-100 fresh pretest (278 x 16 = 4,448) produces verified_exact_hash
        provenance, attaches strictly to Dev-100, and unlocks real `runner._run_live` without mocks on locks."""
        from training.cs_bsp_t051.dataset_and_pretest import build_t051_pretest_items
        from training.cs_bsp_t052.eval_dev100_4b import attach_t051_pretest_strict
        from training.t049_test_sw.pretest import load_pretest_ckpt

        async def _noop_sleep(_delay: float) -> None:
            return None

        # Build 100 synthetic Dev-100 problems with 178 selfbuilt variants (78 x 2 + 22 x 1) + 100 author = 278 items
        probs_100 = []
        for i in range(100):
            sid = f"D{i:03d}"
            n_sb = 2 if i < 78 else 1
            sb = [
                {
                    "variant_id": f"{sid}_sb{j}",
                    "problem": f"Solve {sid} sb{j}: x=42",
                    "answer": "42",
                    "old_p_pre": 0.25,
                    "old_n_correct": 4,
                    "generation_tier": "same_tier",
                    "tier": "same_tier",
                }
                for j in range(n_sb)
            ]
            probs_100.append(
                {
                    "row_idx": i,
                    "source_id": sid,
                    "is_hard46": i < 46,
                    "problem": f"Solve {sid}: 2x + 6 = 90.",
                    "answer": "42",
                    "selfbuilt_variants": sb,
                    "author_variant": {
                        "variant_id": "author_transfer",
                        "tier": "author",
                        "problem": f"Author {sid}: y=42",
                        "answer": "42",
                        "old_p_pre": 0.25,
                        "old_n_correct": 4,
                    },
                }
            )
        items_278 = build_t051_pretest_items(probs_100)
        self.assertEqual(len(items_278), 278)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "Meta-Llama-3.1-8B-Instruct"
            sdir.mkdir()
            (sdir / "config.json").write_text(
                json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "torch_dtype": "bfloat16"}),
                encoding="utf-8",
            )
            (sdir / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}', encoding="utf-8")
            (sdir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
            (sdir / "model-00001-of-00002.safetensors").write_bytes(b"STU_SHARD_1")
            (sdir / "model-00002-of-00002.safetensors").write_bytes(b"STU_SHARD_2!")
            (sdir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "w1": "model-00001-of-00002.safetensors",
                            "w2": "model-00002-of-00002.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            slock = verify_student_weight_lock(sdir, verify_shard_sha256=True)

            pretest_dir = root / "runs" / "t078_state_prompt_v1" / "pretest_dev100"

            class _PretestMockClient:
                created_instances = []

                def __init__(self, base_url: str = "", api_key: str = "") -> None:
                    self.base_url = base_url
                    self.batched_calls = 0
                    self.completions = self
                    self.chat = type("_Chat", (), {"completions": self})()
                    _PretestMockClient.created_instances.append(self)

                async def create(self, **kwargs):
                    n = int(kwargs.get("n", 1) or 1)
                    if "prompt" in kwargs:
                        prompt = str(kwargs["prompt"])
                        n_asst = prompt.count("<|im_start|>assistant\n") - 1
                        outs = [
                            "<think>\nT1\n[Spine] 2x=84 -> x=42\n[State] turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED\n[Phase] PHASE_1_ALIGN\n[Plan] Subtract 6\n</think>\nSubtract 6.",
                            "<think>\nT2\n[State] turn=2/10 | step=2/2 | diag=SOLVED_RAW | conf=VERIFIED\n[Phase] PHASE_2_SYNTHESIZE\n[Plan] Wrap up\n</think>\nWrite 3-part solution.",
                            "<think>\nT3\n[State] turn=3/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n[Phase] PHASE_3_CLOSE\n[Plan] Close\n</think>\nNice.",
                            "<think>\nT4\n[State] turn=4/10 | step=2/2 | diag=CONSOLIDATED | conf=VERIFIED\n[Phase] PHASE_3_CLOSE\n[Plan] Close\n</think>\nDone.\n" + END_OF_CONVERSATION,
                        ]
                        return _FakeResp([_FakeChoice(text=outs[min(max(0, n_asst), len(outs) - 1)], finish_reason="stop")])
                    if n > 1:
                        self.batched_calls += 1
                        # Half correct ("\\boxed{42}"), half wrong ("\\boxed{0}") -> p_pre = 0.5
                        choices = [
                            _FakeChoice(content="\\boxed{42}" if k % 2 == 0 else "\\boxed{0}")
                            for k in range(n)
                        ]
                        return _FakeResp(choices)
                    return _FakeResp([_FakeChoice(content="x = \\boxed{42}")])

            fake_openai = types.ModuleType("openai")
            fake_openai.AsyncOpenAI = _PretestMockClient
            fake_tf = types.ModuleType("transformers")
            fake_tf.AutoTokenizer = type(
                "_AT", (), {"from_pretrained": staticmethod(lambda *a, **kw: _FakeTokenizer())}
            )

            pre_args = types.SimpleNamespace(
                base=str(root),
                pretest_dir=str(pretest_dir),
                student_dir=str(sdir),
                qwen4_dir=str(root / "q4"),
                student_api_bases="http://127.0.0.1:19001/v1,http://127.0.0.1:19002/v1",
                qwen4_api_base="http://127.0.0.1:19003/v1",
                student_model_name="student-8b",
                qwen4_model_name="qwen4-35b-a3b",
                item_concurrency=16,
                student_concurrency=32,
            )

            with patch.dict(sys.modules, {"openai": fake_openai}), \
                patch("importlib.metadata.version", side_effect=lambda p: "0.8.0" if p == "math-verify" else "1.10.2"), \
                patch("training.t078_state_prompt.pretest_runner.check_storage_floor", return_value={"ok": True}), \
                patch("training.t078_state_prompt.pretest_runner.verify_dev100_source_manifests", return_value={"ok": True, "files": {}}), \
                patch("training.t078_state_prompt.pretest_runner.verify_qwen4_weight_lock", return_value={"qwen4_ok": True}), \
                patch("training.t078_state_prompt.pretest_runner.verify_served_model_identity", return_value={"ok": True}), \
                patch("training.cs_bsp_t052.eval_dev100_4b._seed_t051_author_lookup_cache"), \
                patch("training.cs_bsp_t051.dataset_and_pretest.load_t051_dev100_dataset", return_value={"problems": probs_100}), \
                patch("training.cs_bsp_t051.qwen4_judges.Qwen4HybridGrader", side_effect=lambda **kw: _StubGrader("42")):
                rc_pre = asyncio.run(_run_live_pretest(pre_args))

            self.assertEqual(rc_pre, 0)
            pt_summary = json.loads((pretest_dir / "pretest_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(pt_summary["status"], "PRETEST_OK")
            self.assertEqual(pt_summary["observed_keys"], 278)
            self.assertEqual(pt_summary["selfbuilt_keys"], 178)
            self.assertEqual(pt_summary["author_keys"], 100)
            self.assertEqual(pt_summary["total_attempts_ok"], 4448)
            self.assertEqual(pt_summary["failures"], 0)
            self.assertEqual(pt_summary["same_source_status"], "verified_exact_hash")
            ckpt_path = pretest_dir / "pretest_ckpt.jsonl"
            ckpt_sha = pt_summary["pretest_ckpt_sha256"]

            # Real v5 lock verification MUST pass with zero missing items
            v_lock = verify_frozen_dev100_pretest(
                ckpt_path, expected_sha256=ckpt_sha, stage0_collect_evidence=False, student_lock=slock
            )
            self.assertEqual(v_lock["provenance_audit"]["same_source_status"], "verified_exact_hash")
            self.assertEqual(v_lock["provenance_audit"]["missing_items"], [])

            # Strict attachment with frozen `load_pretest_ckpt` + `attach_t051_pretest_strict`
            pmap = load_pretest_ckpt(ckpt_path)
            self.assertEqual(len(pmap), 278)
            attached_probs, _ = attach_t051_pretest_strict(probs_100, pmap)
            self.assertEqual(len(attached_probs), 100)
            self.assertAlmostEqual(attached_probs[0]["selfbuilt_variants"][0]["p_pre"], 0.5, places=9)

            # Restarting pretest on same dir makes 0 new requests and preserves exact counts + SHA-256
            zero_stu = _PretestMockClient()
            res_restart = asyncio.run(
                execute_t078_dev100_pretest(
                    items=items_278,
                    pretest_dir=pretest_dir,
                    student_clients=[zero_stu],
                    student_model="student-8b",
                    grader=_StubGrader("42"),
                    student_lock=slock,
                    verify_full_278_lock=True,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res_restart["rc"], 0)
            self.assertEqual(zero_stu.batched_calls, 0)
            self.assertEqual(res_restart["calls"], pt_summary["calls"])
            self.assertEqual(res_restart["pretest_ckpt_sha256"], ckpt_sha)

            # End-to-end handoff into REAL `runner._run_live` (with REAL student_lock & REAL verify_frozen_dev100_pretest!)
            smoke_dir = root / "runs" / "t078_state_prompt_v1" / "stage1_smoke"
            live_args = types.SimpleNamespace(
                mode="smoke",
                confirm_stage1_passed=False,
                base=str(root),
                run_dir=str(smoke_dir),
                pretest_ckpt=str(ckpt_path),
                expected_pretest_sha256=ckpt_sha,
                qwen36_dir=str(root / "q36"),
                qwen4_dir=str(root / "q4"),
                student_dir=str(sdir),
                qwen36_api_bases="http://127.0.0.1:19101/v1",
                student_api_bases="http://127.0.0.1:19102/v1",
                qwen4_api_base="http://127.0.0.1:19103/v1",
                student_model_name="student-8b",
                qwen4_model_name="qwen4-35b-a3b",
                concurrency=6,
                student_concurrency=6,
            )
            with patch.dict(sys.modules, {"openai": fake_openai, "transformers": fake_tf}), \
                patch("training.t078_state_prompt.runner.verify_qwen36_weight_lock", return_value={"weight_lock_sha256": "wsha", "template_sha256": "tsha"}), \
                patch("training.t078_state_prompt.runner.verify_qwen4_weight_lock", return_value={"qwen4_ok": True}), \
                patch("training.t078_state_prompt.runner.probe_qwen36_template_serialization", return_value={"ok": True}), \
                patch("training.t078_state_prompt.runner.verify_served_model_identity", return_value={"ok": True}), \
                patch("training.cs_bsp_t052.eval_dev100_4b._seed_t051_author_lookup_cache"), \
                patch("training.cs_bsp_t051.dataset_and_pretest.load_t051_dev100_dataset", return_value={"problems": probs_100}), \
                patch("training.cs_bsp_t051.qwen4_judges.Qwen4HybridGrader", side_effect=lambda **kw: _StubGrader("42")):
                rc_smoke = asyncio.run(_run_live(live_args))

            self.assertEqual(rc_smoke, 0)
            smoke_sum = json.loads((smoke_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(smoke_sum["status"], "OK")
            self.assertEqual(smoke_sum["reconciliation"]["expected_slot_count"], 18)
            self.assertEqual(smoke_sum["reconciliation"]["observed_valid_total_posttest_attempts"], 9 * 6 * 16)

            # Equal-length 1-byte flip on student shard AFTER pretest generation MUST break lock!
            (sdir / "model-00001-of-00002.safetensors").write_bytes(b"STU_SHARD_9")
            slock_flipped = verify_student_weight_lock(sdir, verify_shard_sha256=True)
            with self.assertRaises(AssertionError):
                verify_frozen_dev100_pretest(
                    ckpt_path, expected_sha256=ckpt_sha, stage0_collect_evidence=False, student_lock=slock_flipped
                )

    def test_23_fresh_pretest_safety_guards_no_t051_overwrite_and_short_chunk_abort(self) -> None:
        """Inbox #6 #3: forbid overwriting T-051/prior runs, short-chunk 7/8 aborts immediately without writing
        pretest_meta.json, native GradeResult all-wrong is 0/16, and post-pretest 1-byte shard tamper fails lock."""
        for bad_dir in (
            "/data/users/zhujie/bzhang/a_group_pro5000/runs/t051_cs_bsp_dev100_v1/pretest",
            "/data/users/zhujie/bzhang/a_group_pro5000/runs/t070_csbsp_supplement_v1/pretest",
            "/data/users/zhujie/bzhang/a_group_pro5000/runs/t077_state_sft_v1/pretest",
            "/data/t056_test500/pretest",
        ):
            with self.assertRaises(PermissionError):
                assert_safe_t078_pretest_dir(bad_dir)

        async def _noop_sleep(_delay: float) -> None:
            return None

        items_2 = [
            {
                "source_id": "S01",
                "variant_id": "S01_sb0",
                "line": "selfbuilt",
                "tier": "same_tier",
                "problem": "Solve x=42",
                "answer": "42",
                "old_p_pre": 0.25,
                "old_n_correct": 4,
            },
            {
                "source_id": "S01",
                "variant_id": "author_transfer",
                "line": "author",
                "tier": "author",
                "problem": "Solve y=42",
                "answer": "42",
                "old_p_pre": 0.25,
                "old_n_correct": 4,
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "Meta-Llama-3.1-8B-Instruct"
            sdir.mkdir()
            (sdir / "config.json").write_text(
                json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "torch_dtype": "bfloat16"}),
                encoding="utf-8",
            )
            (sdir / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}', encoding="utf-8")
            (sdir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
            shard = sdir / "model-00001-of-00001.safetensors"
            shard.write_bytes(b"SHARD_ORIG")
            (sdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w1": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )
            slock = verify_student_weight_lock(sdir, verify_shard_sha256=True)

            # A) First batched chunk of 8 returns 7 -> immediate abort, rc=2, NO pretest_meta.json written!
            class _ShortFirstClient:
                def __init__(self) -> None:
                    self.batched_calls = 0
                    self.chat = type("_Chat", (), {"completions": self})()

                async def create(self, **kwargs):
                    n = int(kwargs.get("n", 1) or 1)
                    self.batched_calls += 1
                    ret_n = 7 if self.batched_calls == 1 else n
                    return _FakeResp([_FakeChoice(content="\\boxed{42}") for _ in range(ret_n)])

            pdir_ab = root / "runs" / "t078_state_prompt_v1" / "pretest_aborted"
            sc_ab = _ShortFirstClient()
            res_ab = asyncio.run(
                execute_t078_dev100_pretest(
                    items=items_2,
                    pretest_dir=pdir_ab,
                    student_clients=[sc_ab],
                    student_model="student-8b",
                    grader=_StubGrader("42"),
                    student_lock=slock,
                    item_concurrency=1,
                    student_concurrency=1,
                    max_fail_rate=0.01,
                    verify_full_278_lock=False,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res_ab["status"], "ABORTED_FAIL_RATE")
            self.assertEqual(res_ab["rc"], 2)
            self.assertEqual(sc_ab.batched_calls, 1)
            self.assertEqual(res_ab["failures"], 8)
            self.assertFalse(res_ab["pretest_meta_written"])
            self.assertFalse((pdir_ab / "pretest_meta.json").exists())

            # Restarting aborted pretest dir stays aborted with 0 new requests
            sc_ab2 = _ShortFirstClient()
            res_ab2 = asyncio.run(
                execute_t078_dev100_pretest(
                    items=items_2,
                    pretest_dir=pdir_ab,
                    student_clients=[sc_ab2],
                    student_model="student-8b",
                    grader=_StubGrader("42"),
                    student_lock=slock,
                    item_concurrency=1,
                    student_concurrency=1,
                    max_fail_rate=0.01,
                    verify_full_278_lock=False,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res_ab2["status"], "ABORTED_FAIL_RATE")
            self.assertEqual(res_ab2["rc"], 2)
            self.assertEqual(sc_ab2.batched_calls, 0)

            # B) Native GradeResult all-wrong -> 0/16 correct (NOT 16/16!)
            class _AllWrongGrader:
                async def grade(self, problem: str, gold: str, pred: str) -> GradeResult:
                    return GradeResult(
                        correct=False,
                        status="incorrect",
                        source="llm",
                        rule_correct=False,
                        incorrect_format=0,
                        llm_called=True,
                        is_unknown=False,
                        technical_failure=False,
                        attempts=1,
                    )

            pdir_w = root / "runs" / "t078_state_prompt_v1" / "pretest_wrong"
            res_w = asyncio.run(
                execute_t078_dev100_pretest(
                    items=items_2,
                    pretest_dir=pdir_w,
                    student_clients=[_ScriptedStudentClient(["ok"], posttest_answer="\\boxed{999}")],
                    student_model="student-8b",
                    grader=_AllWrongGrader(),
                    student_lock=slock,
                    item_concurrency=1,
                    verify_full_278_lock=False,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res_w["rc"], 0)
            rows_w = [
                json.loads(l)
                for l in (pdir_w / "pretest_ckpt.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(rows_w), 2)
            for r in rows_w:
                self.assertEqual(r["n_scored"], 16)
                self.assertEqual(r["n_correct"], 0)
                self.assertAlmostEqual(r["p_pre"], 0.0, places=9)

    def test_24_fresh_pretest_below_1pct_retry_and_dry_run_exact_parity(self) -> None:
        """Inbox #6 #3: below-1%-threshold short-chunk retry in fresh pretest preserves exact
        monitor/summary/cache/restart parity (0 new calls on restart), and dry-run returns rc=0."""
        self.assertEqual(pretest_runner_main(["--mode", "dry-run"]), 0)

        async def _noop_sleep(_delay: float) -> None:
            return None

        # 30 items x 32 calls/item = 960 calls; trigger 7/8 short return on chunk #59 (item 30, chunk 1):
        # 8 / (29*32 + 8) = 8 / 936 = 0.855% <= 1.0%, retries cleanly with 8/8!
        items_30 = [
            {
                "source_id": f"PR{i:02d}",
                "variant_id": f"PR{i:02d}_sb0",
                "line": "selfbuilt",
                "tier": "same_tier",
                "problem": f"Solve PR{i:02d}: x=42",
                "answer": "42",
                "old_p_pre": 0.25,
                "old_n_correct": 4,
            }
            for i in range(30)
        ]

        class _LateShortPretestClient:
            def __init__(self, fail_on: int) -> None:
                self.fail_on = fail_on
                self.batched_calls = 0
                self.chat = type("_Chat", (), {"completions": self})()

            async def create(self, **kwargs):
                n = int(kwargs.get("n", 1) or 1)
                self.batched_calls += 1
                ret_n = (n - 1) if self.batched_calls == self.fail_on else n
                return _FakeResp([_FakeChoice(content="\\boxed{42}") for _ in range(ret_n)])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "Meta-Llama-3.1-8B-Instruct"
            sdir.mkdir()
            (sdir / "config.json").write_text(
                json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "torch_dtype": "bfloat16"}),
                encoding="utf-8",
            )
            (sdir / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}', encoding="utf-8")
            (sdir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
            (sdir / "model-00001-of-00001.safetensors").write_bytes(b"SHARD_DATA")
            (sdir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w1": "model-00001-of-00001.safetensors"}}),
                encoding="utf-8",
            )
            slock = verify_student_weight_lock(sdir, verify_shard_sha256=True)

            pdir = root / "runs" / "t078_state_prompt_v1" / "pretest_retry"
            stu1 = _LateShortPretestClient(fail_on=59)
            res1 = asyncio.run(
                execute_t078_dev100_pretest(
                    items=items_30,
                    pretest_dir=pdir,
                    student_clients=[stu1],
                    student_model="student-8b",
                    grader=_StubGrader("42"),
                    student_lock=slock,
                    item_concurrency=1,
                    student_concurrency=1,
                    max_fail_rate=0.01,
                    verify_full_278_lock=False,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res1["rc"], 0, res1["status"])
            self.assertEqual(stu1.batched_calls, 61)  # 60 normal + 1 retry
            self.assertEqual(res1["calls"], 30 * 32 + 8)
            self.assertEqual(res1["failures"], 8)
            self.assertEqual(res1["retries"], 8)
            self.assertEqual(res1["monitor_snapshot"]["pretest"]["calls"], res1["calls"])
            self.assertEqual(res1["monitor_snapshot"]["pretest"]["failures"], 8)
            self.assertEqual(res1["monitor_snapshot"]["pretest"]["retries"], 8)

            rows1 = [
                json.loads(l)
                for l in (pdir / "pretest_ckpt.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(sum(int(r["history_calls"]) for r in rows1), res1["calls"])
            self.assertEqual(sum(int(r["history_failures"]) for r in rows1), 8)
            self.assertEqual(sum(int(r["history_retries"]) for r in rows1), 8)

            # Restart with 0 new requests -> exact parity
            stu2 = _LateShortPretestClient(fail_on=9999)
            res2 = asyncio.run(
                execute_t078_dev100_pretest(
                    items=items_30,
                    pretest_dir=pdir,
                    student_clients=[stu2],
                    student_model="student-8b",
                    grader=_StubGrader("42"),
                    student_lock=slock,
                    item_concurrency=1,
                    student_concurrency=1,
                    max_fail_rate=0.01,
                    verify_full_278_lock=False,
                    sleep_fn=_noop_sleep,
                )
            )
            self.assertEqual(res2["rc"], 0)
            self.assertEqual(stu2.batched_calls, 0)
            self.assertEqual(res2["calls"], res1["calls"])
            self.assertEqual(res2["failures"], 8)
            self.assertEqual(res2["retries"], 8)
            self.assertEqual(res2["pretest_ckpt_sha256"], res1["pretest_ckpt_sha256"])


if __name__ == "__main__":
    unittest.main()
