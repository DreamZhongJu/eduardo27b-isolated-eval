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
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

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
    replay_b2_vs_b2m_synthetic_history,
    run_t078_unified_dialogue_loop,
    update_t078_memory_turn,
    validate_t078_cached_slot,
)
from training.t078_state_prompt.recount import main as recount_main, recount_t078_artifacts
from training.t078_state_prompt.runner import (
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
from training.t078_state_prompt.weight_locks import verify_frozen_dev100_pretest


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
    def __init__(self, correct_answer_token: str = "42") -> None:
        self.token = correct_answer_token

    async def grade(self, problem: str, gold: str, pred: str) -> dict[str, object]:
        return {"correct": (gold in pred or self.token in pred), "tech_failed": False, "source": "stub"}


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

            res = verify_frozen_dev100_pretest(p, expected_sha256=sha)
            self.assertTrue(res["ok"])
            self.assertEqual(res["total_keys"], 278)
            self.assertEqual(res["selfbuilt_keys"], 178)
            self.assertEqual(res["author_keys"], 100)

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


if __name__ == "__main__":
    unittest.main()
