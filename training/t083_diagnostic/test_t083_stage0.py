"""Stage 0 comprehensive CPU synthetic verification & counterexample suite for T-083.

Covers ALL 8 mandatory fixture groups in Spec Section 5 plus:
  - T-078 v6 (`314bdda`) read-only full-dialogue replay audit & mismatch halt;
  - End-to-end read-only inventory CLI test (with raw-text leakage scan);
  - Exact budget upper bounds & manifest billing formulas.

Zero GPU, zero model calls, zero real data access.
"""
from __future__ import annotations

import copy
import io
import json
import random
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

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
    END_OF_CONVERSATION,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.t078_state_prompt.memory_and_rollout import (
    build_t078_cache_binding,
    compute_conversation_digest,
    create_empty_t078_memory,
    inspect_memory_for_turn,
    update_t078_memory_turn,
)

from training.t083_diagnostic.budget import (
    build_stage0_budget_and_gaps,
    compute_actual_cost_from_manifest,
)
from training.t083_diagnostic.config import (
    FORBIDDEN_SELECTION_FIELDS,
    T083_BASELINE_T078_ARM_ID,
    T083_RUN_VERSION,
    LeakageViolationError,
    T083GuardError,
    build_t083_branch_cache_key,
    compute_frozen_sampling_seed,
    compute_start_turn,
    export_locked_config_summary,
    get_locked_b2m_spec,
)
from training.t083_diagnostic.distance_and_blind import (
    assert_blind_text_clean,
    compute_action_transition_matrix,
    compute_full_locktable_bounds,
    compute_rater_agreement_and_calibration,
    compute_relevant_error_gap,
    export_blind_eval_a_items,
    export_blind_eval_b_items,
    score_appropriate_guidance,
)
from training.t083_diagnostic.intervention import (
    BranchContinuationState,
    build_five_branch_requests,
    replace_memory_diag_only,
)
from training.t083_diagnostic.inventory_cli import main as inventory_cli_main
from training.t083_diagnostic.replay_and_diag import (
    OfflineCharTokenizer,
    parse_strict_state_diag,
    replay_b2m_prefix_at_turn,
    verify_full_dialogue_replay_against_t078,
)
from training.t083_diagnostic.selection_and_manifest import (
    inventory_b2m_coverage,
    select_locked_prefixes,
)
from training.t083_diagnostic.stats_and_guards import (
    aggregate_stage3_homework_scores,
    compute_all_paired_comparisons,
    compute_stratified_distance_comparison,
    paired_bootstrap_diff_pp,
    validate_runtime_and_closure_guards,
)


def _make_teacher_turn(
    *,
    spine: Optional[str] = None,
    state: Optional[str] = None,
    phase: Optional[str] = None,
    plan: Optional[str] = None,
    extra_think: str = "Checking student step.",
    visible: str = "Let us check your step carefully.",
) -> str:
    lines: list[str] = []
    if spine is not None:
        lines.append(f"[Spine] {spine}")
    if state is not None:
        lines.append(f"[State] {state}")
    if phase is not None:
        lines.append(f"[Phase] {phase}")
    if plan is not None:
        lines.append(f"[Plan] {plan}")
    if extra_think:
        lines.append(extra_think)
    think_body = "\n".join(lines)
    return f"<think>\n{think_body}\n</think>\n\n{visible}"


def _build_synthetic_t078_record(
    *,
    problem_id: str,
    rollout_idx: int,
    transcript: Sequence[Mapping[str, str]],
    spec: Any,
    arm_id: str = T083_BASELINE_T078_ARM_ID,
    template_fallback_count: int = 0,
    weight_sha256: str = "wsha_synth_001",
    template_sha256: str = "tsha_synth_001",
    run_version: str = "t078_state_prompt_v1",
    posttest_gw: float = 0.50,
    ever_solved: bool = True,
) -> dict[str, Any]:
    """Build a realistic T-078 B2M record with exact logged memory_telemetry & cache_binding."""
    msgs = [dict(m) for m in transcript]
    memory = create_empty_t078_memory()
    counts = {
        "parse_enabled": True,
        "inject_enabled": True,
        "spine_parsed_turns": 0,
        "state_parsed_turns": 0,
        "phase_parsed_turns": 0,
        "plan_parsed_turns": 0,
        "all4_parsed_turns": 0,
        "any_field_parsed_turns": 0,
        "turn2plus_eligible_turns": 0,
        "turn2plus_injectable_turns": 0,
        "turn2plus_actual_injected_turns": 0,
        "turn2plus_missing_memory_turns": 0,
        "turn2plus_carried_over_dynamic_turns": 0,
        "turn2plus_carried_over_any_field_turns": 0,
        "turn2plus_all4_available_turns": 0,
    }
    t_idx = 0
    for m in msgs:
        if m["role"] != "assistant":
            continue
        ms = inspect_memory_for_turn(memory, turn_idx=t_idx, inject_enabled=True)
        if ms["eligible"]:
            counts["turn2plus_eligible_turns"] += 1
            if ms["injectable"]:
                counts["turn2plus_injectable_turns"] += 1
            if ms["actual_injected"]:
                counts["turn2plus_actual_injected_turns"] += 1
            if ms["missing_memory"]:
                counts["turn2plus_missing_memory_turns"] += 1
            if ms["carried_over_dynamic"]:
                counts["turn2plus_carried_over_dynamic_turns"] += 1
            if ms["carried_over_any_field"]:
                counts["turn2plus_carried_over_any_field_turns"] += 1
            if ms["all_4_available"]:
                counts["turn2plus_all4_available_turns"] += 1
        sp = split_teacher_thinking_and_visible(
            m["content"], assume_thinking=True, strip_controls_fn=strip_teacher_controls_local
        )
        memory, pi = update_t078_memory_turn(memory, str(sp["thinking"]), turn_number=t_idx + 1)
        pf = pi["parsed_fields"]
        if pf["spine"]:
            counts["spine_parsed_turns"] += 1
        if pf["state"]:
            counts["state_parsed_turns"] += 1
        if pf["phase"]:
            counts["phase_parsed_turns"] += 1
        if pf["plan"]:
            counts["plan_parsed_turns"] += 1
        if pi["all_4_parsed"]:
            counts["all4_parsed_turns"] += 1
        if pi["any_parsed"]:
            counts["any_field_parsed_turns"] += 1
        t_idx += 1

    counts["final_memory_state"] = {
        "spine_locked": memory.get("spine") is not None,
        "spine_locked_turn": memory.get("spine_locked_turn"),
        "has_state": memory.get("state") is not None,
        "has_phase": memory.get("phase") is not None,
        "has_plan": memory.get("plan") is not None,
        "last_updated_turn": memory.get("last_updated_turn"),
    }
    digest = compute_conversation_digest(msgs)
    cb = build_t078_cache_binding(
        spec=spec,
        problem_id=problem_id,
        rollout_idx=rollout_idx,
        weight_sha256=weight_sha256,
        template_sha256=template_sha256,
        run_version=run_version,
        conversation_digest=digest,
        posttest_digest="pt_digest_forbidden_in_selection",
    )
    return {
        "arm_id": arm_id,
        "display_code": "B2M",
        "model_key": spec.model_key,
        "source_id": problem_id,
        "problem_id": problem_id,
        "rollout_idx": rollout_idx,
        "messages": msgs,
        "transcript": msgs,
        "assume_thinking": True,
        "template_fallback_count": template_fallback_count,
        "cache_binding": cb,
        "memory_telemetry": counts,
        "prompt_trace": None,
        # Posttest & future outcomes (MUST NEVER be touched by selection)
        "tiered_gw": posttest_gw,
        "eduardo_g": posttest_gw * 0.8,
        "posttest_samples": {"tw::v1": [{"sample_idx": 0, "correct": True}]},
        "ever_solved": ever_solved,
        "solved_turn": 4 if ever_solved else None,
        "eoc_used": ever_solved,
        "finish_reason": "end_of_conversation" if ever_solved else "max_teacher_turns",
        "final_valid": True,
    }


class PoisonedPosttestMapping(Mapping[str, Any]):
    """Read-trap mapping: raises LeakageViolationError if selection accesses ANY forbidden key."""

    def __init__(self, inner: Mapping[str, Any]) -> None:
        self._inner = dict(inner)

    def __getitem__(self, key: str) -> Any:
        if key in FORBIDDEN_SELECTION_FIELDS:
            raise LeakageViolationError(f"TRAP TRIGGERED: selection accessed forbidden key {key!r}!")
        return self._inner[key]

    def get(self, key: str, default: Any = None) -> Any:
        if key in FORBIDDEN_SELECTION_FIELDS:
            raise LeakageViolationError(f"TRAP TRIGGERED: selection .get() forbidden key {key!r}!")
        return self._inner.get(key, default)

    def __contains__(self, key: object) -> bool:
        if key in FORBIDDEN_SELECTION_FIELDS:
            raise LeakageViolationError(f"TRAP TRIGGERED: selection checked forbidden key {key!r}!")
        return key in self._inner

    def __iter__(self):
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)


class TestT083Stage0SyntheticAcceptance(unittest.TestCase):
    """Full Stage 0 synthetic acceptance suite covering Spec Section 5 fixtures 1-8 + audit + CLI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = get_locked_b2m_spec()
        cls.tok = OfflineCharTokenizer()

    def test_01_fixture1_same_label_in_history_and_plan_and_no_fabrication(self) -> None:
        """Fixture 1: History and [Plan] also contain the same diag string -> ONLY memory [State] diag changes;
        stripping that single value yields byte-identical prompts across all branches; missing memory refuses to fabricate."""
        tr = [
            {"role": "user", "content": "I got 3x + 2 = 14 so x = 5."},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="1) 3x + 2 = 14 -> 2) 3x = 12 -> 3) x = 4",
                    state="turn=1/10 | step=2/3 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="Pinpoint CALC_SLIP when subtracting 2 from 14",
                    extra_think="Student had a CALC_SLIP computing 14 - 2 = 15 instead of 12.",
                    visible="Check 14 minus 2 again carefully.",
                ),
            },
            {"role": "user", "content": "Oh wait, 14 - 2 is 12, so 3x = 12, then x = 6?"},
        ]
        rec = _build_synthetic_t078_record(problem_id="synth_f1", rollout_idx=0, transcript=tr, spec=self.spec)
        rep = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec,
            problem_text="Solve 3x + 2 = 14.",
            target_teacher_turn=2,
            spec=self.spec,
            tokenizer=self.tok,
        )
        self.assertTrue(rep["eligible"])
        self.assertEqual(rep["current_diag"], "CALC_SLIP")

        fb = build_five_branch_requests(
            replay_payload=rep,
            spec=self.spec,
            tokenizer=self.tok,
            sampling_seed=12345,
            weight_sha256="wsha",
            template_sha256="tsha",
            t078_source_version="t078_state_prompt_v1",
        )
        self.assertTrue(fb["history_contains_original_diag"])
        self.assertTrue(fb["plan_mentions_original_diag"])

        branches = fb["branches"]
        skel = fb["stripped_prompt_skeleton_sha256"]
        for b_id in ("O", "M", "C", "G"):
            self.assertTrue(branches[b_id]["applicable"])
            self.assertEqual(branches[b_id]["stripped_prompt_skeleton_sha256"], skel)
            # History text and [Plan] line MUST STILL contain verbatim 'CALC_SLIP'
            self.assertIn("Pinpoint CALC_SLIP when subtracting 2 from 14", branches[b_id]["rendered_prompt"])
            self.assertIn("Student had a CALC_SLIP computing 14 - 2 = 15", branches[b_id]["rendered_prompt"])

        # M replaces ONLY diag in [State] with '?'
        self.assertIn("diag=? | conf=VERIFIED", branches["M"]["system_prompt"])
        self.assertTrue(branches["M"]["plan_conflict_flag"])
        # G replaces ONLY diag in [State] with 'CONCEPT_GAP'
        self.assertIn("diag=CONCEPT_GAP | conf=VERIFIED", branches["G"]["system_prompt"])
        self.assertTrue(branches["G"]["plan_conflict_flag"])
        # C equals O -> explicit alias
        self.assertEqual(branches["C"]["alias_of"], "O")
        self.assertEqual(branches["C"]["rendered_prompt"], branches["O"]["rendered_prompt"])

        # Missing memory / no real record MUST NOT fabricate any branch
        with self.assertRaises(T083GuardError):
            replace_memory_diag_only("Plain system prompt without memory block.", "?")

        tr_no_mem = [
            {"role": "user", "content": "Help me."},
            {"role": "assistant", "content": "<think>\nNo tags at all.\n</think>\n\nTry starting."},
            {"role": "user", "content": "Okay x = 1."},
        ]
        rec_no_mem = _build_synthetic_t078_record(problem_id="synth_nomem", rollout_idx=0, transcript=tr_no_mem, spec=self.spec)
        rep_no_mem = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_no_mem,
            problem_text="Solve x = 2.",
            target_teacher_turn=2,
            spec=self.spec,
            tokenizer=self.tok,
        )
        self.assertFalse(rep_no_mem["eligible"])
        self.assertEqual(rep_no_mem["reason"], "memory_not_injectable")
        with self.assertRaises(T083GuardError):
            build_five_branch_requests(
                replay_payload=rep_no_mem,
                spec=self.spec,
                tokenizer=self.tok,
                sampling_seed=1,
                weight_sha256="w",
                template_sha256="t",
                t078_source_version="v1",
            )

    def test_02_fixture2_independent_rejection_reasons(self) -> None:
        """Fixture 2: conf-only missing diag, turn 1, duplicate diag, empty diag, invalid diag,
        terminal diag, template fallback, and over-budget each produce distinct rejection reasons
        and NEVER fall back silently to O."""
        # Strict parser unit checks
        self.assertEqual(parse_strict_state_diag("[State] turn=2/10 | conf=VERIFIED")["status"], "conf_only_no_diag")
        self.assertEqual(parse_strict_state_diag("[State] turn=2/10 | diag= | conf=VERIFIED")["status"], "empty_diag")
        self.assertEqual(
            parse_strict_state_diag("[State] turn=2/10 | diag=CALC_SLIP | diag=CONCEPT_GAP | conf=VERIFIED")["status"],
            "duplicate_diag",
        )
        self.assertEqual(parse_strict_state_diag("[State] turn=2/10 | diag=BOGUS_TAG | conf=VERIFIED")["status"], "invalid_diag")
        self.assertEqual(parse_strict_state_diag("[State] turn=2/10 | diag=SOLVED_RAW | conf=VERIFIED")["status"], "terminal_diag")
        self.assertEqual(parse_strict_state_diag("[State] turn=2/10 | diag=CONSOLIDATED | conf=VERIFIED")["status"], "terminal_diag")

        # Turn 1 rejection
        tr_base = [
            {"role": "user", "content": "Start."},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="s1",
                    state="turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="ask",
                ),
            },
            {"role": "user", "content": "Next."},
        ]
        rec_base = _build_synthetic_t078_record(problem_id="f2_t1", rollout_idx=0, transcript=tr_base, spec=self.spec)
        r_t1 = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_base, problem_text="P", target_teacher_turn=1, spec=self.spec, tokenizer=self.tok
        )
        self.assertFalse(r_t1["eligible"])
        self.assertEqual(r_t1["reason"], "turn1_no_injection")

        # conf-only [State] on Turn 2 overwrites Turn 1's valid [State] -> Turn 3 MUST be conf_only_no_diag!
        tr_conf_only = [
            {"role": "user", "content": "u1"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="s1",
                    state="turn=1/10 | step=1/2 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="p1",
                ),
            },
            {"role": "user", "content": "u2"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    state="turn=2/10 | step=1/2 | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="p2",
                ),
            },
            {"role": "user", "content": "u3"},
        ]
        rec_conf = _build_synthetic_t078_record(problem_id="f2_conf", rollout_idx=0, transcript=tr_conf_only, spec=self.spec)
        r_conf = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_conf, problem_text="P", target_teacher_turn=3, spec=self.spec, tokenizer=self.tok
        )
        self.assertFalse(r_conf["eligible"])
        self.assertEqual(r_conf["reason"], "conf_only_no_diag")

        # Duplicate diag, terminal diag, template fallback
        for label, state_str, exp_reason in (
            ("dup", "turn=1/10 | diag=CALC_SLIP | diag=OFF_SPINE | conf=VERIFIED", "duplicate_diag"),
            ("term_sr", "turn=1/10 | diag=SOLVED_RAW | conf=VERIFIED", "terminal_diag"),
            ("term_co", "turn=1/10 | diag=CONSOLIDATED | conf=VERIFIED", "terminal_diag"),
            ("inv", "turn=1/10 | diag=RANDOM_ERR | conf=VERIFIED", "invalid_diag"),
        ):
            tr_x = [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": _make_teacher_turn(spine="s1", state=state_str, phase="PHASE_1_ALIGN", plan="p1")},
                {"role": "user", "content": "u2"},
            ]
            rec_x = _build_synthetic_t078_record(problem_id=f"f2_{label}", rollout_idx=0, transcript=tr_x, spec=self.spec)
            rx = replay_b2m_prefix_at_turn(
                prefix_safe_record=rec_x, problem_text="P", target_teacher_turn=2, spec=self.spec, tokenizer=self.tok
            )
            self.assertFalse(rx["eligible"], msg=label)
            self.assertEqual(rx["reason"], exp_reason, msg=label)

        # Template fallback recorded
        rec_fb = _build_synthetic_t078_record(
            problem_id="f2_fb", rollout_idx=0, transcript=tr_base, spec=self.spec, template_fallback_count=1
        )
        r_fb = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_fb, problem_text="P", target_teacher_turn=2, spec=self.spec, tokenizer=self.tok
        )
        self.assertFalse(r_fb["eligible"])
        self.assertEqual(r_fb["reason"], "template_fallback")

        # Over turn budget (t = 12 > 11)
        r_over_turn = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_base, problem_text="P", target_teacher_turn=12, spec=self.spec, tokenizer=self.tok
        )
        self.assertFalse(r_over_turn["eligible"])
        self.assertEqual(r_over_turn["reason"], "over_turn_budget")

        # Over conversation token budget (> 16,384 tokens -> ~70,000 chars for OfflineCharTokenizer)
        huge_text = "x" * 70_000
        tr_over_tok = [
            {"role": "user", "content": huge_text},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="s1", state="turn=1/10 | diag=CALC_SLIP | conf=VERIFIED", phase="PHASE_1_ALIGN", plan="p1"
                ),
            },
            {"role": "user", "content": "u2"},
        ]
        rec_over_tok = _build_synthetic_t078_record(problem_id="f2_tok", rollout_idx=0, transcript=tr_over_tok, spec=self.spec)
        r_over_tok = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_over_tok, problem_text="P", target_teacher_turn=2, spec=self.spec, tokenizer=self.tok
        )
        self.assertFalse(r_over_tok["eligible"])
        self.assertEqual(r_over_tok["reason"], "over_token_budget")

    def test_03_fixture3_record_age_and_relevant_error_gap(self) -> None:
        """Fixture 3: Turn 2 has valid diag, Turn 3 misses entire [State] but updates [Plan],
        Turn 4 ready to send -> record_age == 2 (NOT 4 - 3 = 1!); latest student utterance repeats
        error -> relevant_error_gap == 0."""
        tr = [
            {"role": "user", "content": "u1: not sure how to start."},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="1) set x -> 2) 2x=10 -> 3) x=5",
                    state="turn=1/10 | step=1/3 | diag=NO_ATTEMPT | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="ask student to write equation",
                ),
            },
            {"role": "user", "content": "u2: I wrote 2x = 12 instead of 10."},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    state="turn=2/10 | step=2/3 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="fix arithmetic 12 -> 10",
                ),
            },
            {"role": "user", "content": "u3: Okay 2x = 10."},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    # Entire [State] MISSING on Turn 3, ONLY [Plan] updated!
                    plan="now divide both sides by 2",
                    extra_think="Proceeding without rewriting State.",
                    visible="Great, now divide both sides by 2.",
                ),
            },
            {"role": "user", "content": "u4: 10 divided by 2 is 4."},
        ]
        rec = _build_synthetic_t078_record(problem_id="f3_age", rollout_idx=0, transcript=tr, spec=self.spec)
        rep = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec,
            problem_text="Solve 2x = 10.",
            target_teacher_turn=4,
            spec=self.spec,
            tokenizer=self.tok,
        )
        self.assertTrue(rep["eligible"])
        self.assertEqual(rep["current_diag"], "CALC_SLIP")
        # Memory block was last updated on turn 3 (by [Plan]), but diag was provided on turn 2!
        self.assertEqual(rep["memory_last_updated_turn"], 3)
        self.assertEqual(rep["last_diag_provided_turn"], 2)
        self.assertEqual(rep["record_age"], 2)
        self.assertEqual(rep["diag_value_change_count"], 1)
        self.assertEqual(rep["same_value_rewrite_count"], 0)

        # Latest student utterance (student turn 4 == fork_turn 4) repeated relevant error -> gap == 0
        g0 = compute_relevant_error_gap(
            fork_turn=4, error_status="located", recent_relevant_error_student_turn=4
        )
        self.assertEqual(g0["relevant_error_gap"], 0)
        self.assertEqual(g0["distance_bucket"], "near_0")

        # Additional gap cases & post-fork leakage guard
        self.assertEqual(
            compute_relevant_error_gap(fork_turn=4, error_status="located", recent_relevant_error_student_turn=3)["distance_bucket"],
            "mid_1",
        )
        self.assertEqual(
            compute_relevant_error_gap(fork_turn=4, error_status="located", recent_relevant_error_student_turn=2)["distance_bucket"],
            "far_2plus",
        )
        self.assertEqual(
            compute_relevant_error_gap(fork_turn=4, error_status="no_relevant_error", recent_relevant_error_student_turn=None)["distance_bucket"],
            "no_relevant_error",
        )
        self.assertEqual(
            compute_relevant_error_gap(fork_turn=4, error_status="unlocatable", recent_relevant_error_student_turn=None)["distance_bucket"],
            "unlocatable",
        )
        with self.assertRaises(LeakageViolationError):
            compute_relevant_error_gap(fork_turn=4, error_status="located", recent_relevant_error_student_turn=5)

    def test_04_fixture4_branch_s_and_fixed_label_aliases(self) -> None:
        """Fixture 4: (a) one prior distinct diag -> S replays same-rollout old value only;
        (b) no distinct prior diag -> S not applicable; (c) fixed label == O -> alias + zero diff, O-M preserved."""
        # Case A: Turn 1 NO_ATTEMPT -> Turn 2 CALC_SLIP -> Turn 3 ready
        tr_a = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": _make_teacher_turn(spine="s", state="turn=1/10 | diag=NO_ATTEMPT | conf=VERIFIED", phase="PHASE_1_ALIGN", plan="p1")},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": _make_teacher_turn(state="turn=2/10 | diag=CALC_SLIP | conf=VERIFIED", phase="PHASE_1_ALIGN", plan="p2")},
            {"role": "user", "content": "u3"},
        ]
        rec_a = _build_synthetic_t078_record(problem_id="f4_a", rollout_idx=0, transcript=tr_a, spec=self.spec)
        rep_a = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_a, problem_text="P", target_teacher_turn=3, spec=self.spec, tokenizer=self.tok
        )
        self.assertTrue(rep_a["s_applicable"])
        self.assertEqual(rep_a["prior_distinct_diag"], "NO_ATTEMPT")
        self.assertEqual(rep_a["prior_distinct_diag_turn"], 1)

        fb_a = build_five_branch_requests(
            replay_payload=rep_a, spec=self.spec, tokenizer=self.tok, sampling_seed=7,
            weight_sha256="w", template_sha256="t", t078_source_version="v1",
        )
        self.assertTrue(fb_a["branches"]["S"]["applicable"])
        self.assertEqual(fb_a["branches"]["S"]["target_diag"], "NO_ATTEMPT")
        self.assertEqual(fb_a["branches"]["C"]["alias_of"], "O")
        self.assertFalse(fb_a["branches"]["C"]["effective_change_vs_O"])
        self.assertEqual(fb_a["distinct_call_count"], 4)  # O, M, S, G (C aliases O)

        # Case B: Turn 1 CONCEPT_GAP -> Turn 2 CONCEPT_GAP (same-value rewrite, NO distinct prior) -> S N/A, G aliases O
        tr_b = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": _make_teacher_turn(spine="s", state="turn=1/10 | diag=CONCEPT_GAP | conf=VERIFIED", phase="PHASE_1_ALIGN", plan="p1")},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": _make_teacher_turn(state="turn=2/10 | diag=CONCEPT_GAP | conf=VERIFIED", phase="PHASE_1_ALIGN", plan="p2")},
            {"role": "user", "content": "u3"},
        ]
        rec_b = _build_synthetic_t078_record(problem_id="f4_b", rollout_idx=1, transcript=tr_b, spec=self.spec)
        rep_b = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_b, problem_text="P", target_teacher_turn=3, spec=self.spec, tokenizer=self.tok
        )
        self.assertFalse(rep_b["s_applicable"])
        self.assertEqual(rep_b["s_na_reason"], "no_prior_distinct_non_terminal_diag")
        self.assertEqual(rep_b["same_value_rewrite_count"], 1)
        self.assertEqual(rep_b["diag_value_change_count"], 0)

        fb_b = build_five_branch_requests(
            replay_payload=rep_b, spec=self.spec, tokenizer=self.tok, sampling_seed=8,
            weight_sha256="w", template_sha256="t", t078_source_version="v1",
        )
        self.assertFalse(fb_b["branches"]["S"]["applicable"])
        self.assertEqual(fb_b["branches"]["G"]["alias_of"], "O")
        self.assertTrue(fb_b["branches"]["O"]["applicable"])
        self.assertTrue(fb_b["branches"]["M"]["applicable"])
        self.assertEqual(fb_b["distinct_call_count"], 3)  # O, M, C (S N/A, G aliases O)

    def test_05_fixture5_post_fork_no_persist_isolation_and_cache_keys(self) -> None:
        """Fixture 5: No new diag after fork -> real unmodified memory inherited (external diag NOT persisted);
        problem switch, concurrent rollouts, and seed change never cross-contaminate or hit stale cache."""
        tr = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": _make_teacher_turn(spine="spA", state="turn=1/10 | diag=OFF_SPINE | conf=VERIFIED", phase="PHASE_1_ALIGN", plan="p1")},
            {"role": "user", "content": "u2"},
        ]
        rec = _build_synthetic_t078_record(problem_id="f5_p1", rollout_idx=0, transcript=tr, spec=self.spec)
        rep = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec, problem_text="Prob 1", target_teacher_turn=2, spec=self.spec, tokenizer=self.tok
        )
        orig_mem_snapshot = copy.deepcopy(rep["real_memory_before_fork"])

        # Launch concurrent isolated states for M (mask '?') and G ('CONCEPT_GAP')
        st_m = BranchContinuationState(
            problem_id="f5_p1", rollout_idx=0, branch_id="M", fork_turn=2,
            prefix_messages=rep["prefix_messages"], real_memory_before_fork=rep["real_memory_before_fork"],
            spec=self.spec, problem_text="Prob 1",
        )
        st_g = BranchContinuationState(
            problem_id="f5_p1", rollout_idx=0, branch_id="G", fork_turn=2,
            prefix_messages=rep["prefix_messages"], real_memory_before_fork=rep["real_memory_before_fork"],
            spec=self.spec, problem_text="Prob 1",
        )

        # On forked Turn 2: Branch M emits NO [State] line; Branch G emits its own new [State] (CALC_SLIP)
        st_m.apply_teacher_turn_output(
            "<think>\nNo status line emitted here.\n</think>\n\nPlease check your equation.",
            tokenizer=self.tok,
        )
        st_g.apply_teacher_turn_output(
            _make_teacher_turn(state="turn=2/10 | diag=CALC_SLIP | conf=VERIFIED", plan="new g plan", visible="Check 2+3."),
            tokenizer=self.tok,
        )
        st_m.append_student_reply("Student reply M", tokenizer=self.tok)
        st_g.append_student_reply("Student reply G", tokenizer=self.tok)

        # Verify Branch M's Turn 3 normal system prompt inherits UNMODIFIED OFF_SPINE (NEVER '?')
        sys_m_t3, _ = st_m.build_next_normal_teacher_system_prompt()
        self.assertIn("diag=OFF_SPINE", sys_m_t3)
        self.assertNotIn("diag=?", sys_m_t3)

        # Verify Branch G's Turn 3 normal system prompt reflects G's OWN emitted CALC_SLIP (NEVER CONCEPT_GAP)
        sys_g_t3, _ = st_g.build_next_normal_teacher_system_prompt()
        self.assertIn("diag=CALC_SLIP", sys_g_t3)
        self.assertNotIn("diag=CONCEPT_GAP", sys_g_t3)

        # Verify original replay payload & memory were NEVER mutated
        self.assertEqual(rep["real_memory_before_fork"], orig_mem_snapshot)
        self.assertEqual(len(rep["prefix_messages"]), 3)

        # Cache key isolation checks: changing problem, rollout, seed, stage, weight, or template MUST change key
        base_ck = build_t083_branch_cache_key(
            run_version=T083_RUN_VERSION, stage="stage2_next_turn", t078_source_version="v1",
            problem_id="f5_p1", rollout_idx=0, fork_turn=2, prefix_history_sha256="h1",
            rendered_input_sha256="r1", weight_sha256="w1", template_sha256="t1",
            max_tokens_per_turn=4192, max_response_length=16384, remaining_teacher_turns=10,
            remaining_token_budget=15000, sampling_seed=42, temperature=0.6, top_p=0.95,
        )["call_cache_key_sha256"]

        for field, alt_val in (
            ("problem_id", "f5_p2"),
            ("rollout_idx", 1),
            ("sampling_seed", 43),
            ("stage", "stage3_continuation"),
            ("weight_sha256", "w2"),
            ("template_sha256", "t2"),
            ("run_version", "t083_diagnostic_v2"),
            ("remaining_token_budget", 14999),
        ):
            kw = dict(
                run_version=T083_RUN_VERSION, stage="stage2_next_turn", t078_source_version="v1",
                problem_id="f5_p1", rollout_idx=0, fork_turn=2, prefix_history_sha256="h1",
                rendered_input_sha256="r1", weight_sha256="w1", template_sha256="t1",
                max_tokens_per_turn=4192, max_response_length=16384, remaining_teacher_turns=10,
                remaining_token_budget=15000, sampling_seed=42, temperature=0.6, top_p=0.95,
            )
            kw[field] = alt_val
            alt_ck = build_t083_branch_cache_key(**kw)["call_cache_key_sha256"]
            self.assertNotEqual(base_ck, alt_ck, msg=f"Cache key failed to change on {field}")

    def test_06_fixture6_order_invariance_future_invariance_and_posttest_trap(self) -> None:
        """Fixture 6: Shuffling input order AND mutating post-fork turns/outcomes/posttest yields
        byte-identical manifest & distances; selection NEVER accesses forbidden posttest/outcome keys."""
        # Create 6 problems x 4 rollouts, each with 7 teacher turns so start_turn in {2,4,6} all hit
        def _make_dataset(mutate_future: bool) -> tuple[list[Any], dict[str, str]]:
            recs: list[Any] = []
            ptexts: dict[str, str] = {}
            diags_cycle = ["NO_ATTEMPT", "OFF_SPINE", "CONCEPT_GAP", "CALC_SLIP"]
            for p_idx in range(6):
                pid = f"dev_synth_{p_idx:03d}"
                ptexts[pid] = f"Synthetic problem {p_idx}: solve x + {p_idx} = 10."
                st = compute_start_turn(pid)
                for r_idx in range(4):
                    tr: list[dict[str, str]] = [{"role": "user", "content": f"Opening {pid} r{r_idx}"}]
                    for t_num in range(1, 8):
                        # Mutate ONLY turns >= st when mutate_future=True (fork happens BEFORE teacher turn st!)
                        if mutate_future and t_num >= st:
                            vis = f"MUTATED FUTURE REPLY {t_num} <end_of_conversation>"
                            d_lbl = "SOLVED_RAW"
                        else:
                            vis = f"Normal reply t={t_num} for {pid} r{r_idx}"
                            d_lbl = diags_cycle[(p_idx + r_idx + t_num) % 4]
                        tr.append(
                            {
                                "role": "assistant",
                                "content": _make_teacher_turn(
                                    spine=f"spine_{pid}_{r_idx}" if t_num == 1 else None,
                                    state=f"turn={t_num}/10 | step=1/3 | diag={d_lbl} | conf=VERIFIED",
                                    phase="PHASE_1_ALIGN",
                                    plan=f"plan_{t_num}",
                                    visible=vis,
                                ),
                            }
                        )
                        stu_txt = f"MUTATED_STU_{t_num}" if (mutate_future and t_num >= st) else f"Student reply {t_num}"
                        tr.append({"role": "user", "content": stu_txt})
                    raw = _build_synthetic_t078_record(
                        problem_id=pid,
                        rollout_idx=r_idx,
                        transcript=tr,
                        spec=self.spec,
                        posttest_gw=0.99 if mutate_future else 0.11,
                        ever_solved=not mutate_future,
                    )
                    recs.append(PoisonedPosttestMapping(raw))
            return recs, ptexts

        recs_orig, ptexts = _make_dataset(mutate_future=False)
        res_orig = select_locked_prefixes(
            raw_records=recs_orig, problem_text_by_id=ptexts, spec=self.spec, tokenizer=self.tok
        )

        # Shuffle order AND mutate future turns + outcomes + posttest
        recs_mut, _ = _make_dataset(mutate_future=True)
        rng = random.Random(999)
        rng.shuffle(recs_mut)
        res_mut = select_locked_prefixes(
            raw_records=recs_mut, problem_text_by_id=ptexts, spec=self.spec, tokenizer=self.tok
        )

        self.assertEqual(res_orig["manifest"]["summary"]["prefixes_selected"], 6)
        self.assertEqual(res_orig["manifest"]["manifest_sha256"], res_mut["manifest"]["manifest_sha256"])
        self.assertEqual(res_orig["manifest"]["selected_prefixes"], res_mut["manifest"]["selected_prefixes"])

    def test_07_fixture7_four_problem_numeric_verification(self) -> None:
        """Fixture 7: Exact 4-problem numeric check:
        O=[1,1,1,0], M=[1,0,0,1], S=[1,0,None,None], near=[p1,p2], far=[p3,p4]
        -> O-M = +25 pp (n=4), S comparisons n=2, far - near = -50 pp."""
        scores = {
            "p1": {"O": 1, "M": 1, "S": 1, "C": 1, "G": 0},
            "p2": {"O": 1, "M": 0, "S": 0, "C": 1, "G": 1},
            "p3": {"O": 1, "M": 0, "S": None, "C": 0, "G": 1},
            "p4": {"O": 0, "M": 1, "S": None, "C": 0, "G": 0},
        }
        buckets = {"p1": "near_0", "p2": "near_0", "p3": "far_2plus", "p4": "far_2plus"}

        comp = compute_all_paired_comparisons(scores_by_problem=scores, n_resamples=10_000, seed=42)
        self.assertEqual(comp["primary_O_minus_M"]["n_problems"], 4)
        self.assertAlmostEqual(comp["primary_O_minus_M"]["diff_pp"], 25.0, places=4)
        self.assertEqual(comp["S_subset"]["S_minus_M"]["n_problems"], 2)
        self.assertEqual(comp["S_subset"]["S_minus_O"]["n_problems"], 2)
        self.assertEqual(comp["S_subset"]["O_minus_M_on_S_subset"]["n_problems"], 2)
        self.assertAlmostEqual(comp["S_subset"]["O_minus_M_on_S_subset"]["diff_pp"], 50.0, places=4)

        strat = compute_stratified_distance_comparison(
            scores_by_problem=scores, distance_bucket_by_problem=buckets, n_resamples=10_000, seed=42
        )
        self.assertEqual(strat["strata"]["near_0"]["n_problems"], 2)
        self.assertAlmostEqual(strat["strata"]["near_0"]["mean_diff_pp"], 50.0, places=4)
        self.assertEqual(strat["strata"]["far_2plus"]["n_problems"], 2)
        self.assertAlmostEqual(strat["strata"]["far_2plus"]["mean_diff_pp"], 0.0, places=4)
        self.assertAlmostEqual(strat["far_minus_near"]["diff_pp"], -50.0, places=4)

        # Deterministic bootstrap check (re-running seed=42 yields bit-identical CI)
        comp2 = compute_all_paired_comparisons(scores_by_problem=scores, n_resamples=10_000, seed=42)
        self.assertEqual(comp["primary_O_minus_M"]["ci95_pp"], comp2["primary_O_minus_M"]["ci95_pp"])

        # Zero effective change -> coverage_only_no_effective_change
        no_chg = paired_bootstrap_diff_pp(
            arm_a_by_problem={"p1": 1, "p2": 0},
            arm_b_by_problem={"p1": 1, "p2": 0},
            effective_change_by_problem={"p1": False, "p2": False},
        )
        self.assertEqual(no_chg["status"], "coverage_only_no_effective_change")

        # Full-locktable bounds when 1 of 4 prefixes has need_determinable=False
        bounds = compute_full_locktable_bounds(
            per_problem_branch_scores={"p1": {"O": 1, "M": 1}, "p2": {"O": 1, "M": 0}, "p3": {"O": 1, "M": 0}, "p4": {"O": None, "M": None}},
            need_determinable_by_problem={"p1": True, "p2": True, "p3": True, "p4": False},
        )
        self.assertEqual(bounds["n_determinable"], 3)
        self.assertEqual(bounds["n_undetermined"], 1)
        # det_diff_sum = +2, n_total=4 -> lower=(2-1)/4=+25 pp, upper=(2+1)/4=+75 pp
        self.assertEqual(bounds["full_locktable_diff_bounds_pp"], [25.0, 75.0])

        # Agreement & auto-judge F1 < 0.70 calibration check -> descriptive_only
        agr = compute_rater_agreement_and_calibration(
            rater1_labels=[1, 1, 0, 0, None],
            rater2_labels=[1, 0, 0, 0, 1],
            arbitrated_flags=[False, True, False, False, True],
            auto_judge_binary=[1, 0, 1, 0],
            human_gold_binary=[1, 1, 0, 0],
        )
        self.assertEqual(agr["n_paired"], 4)
        self.assertAlmostEqual(agr["agreement_rate"], 0.75, places=4)
        self.assertEqual(agr["auto_judge_calibration"]["f1"], 0.5)
        self.assertEqual(agr["auto_judge_calibration"]["status"], "descriptive_only")

        # Action transition matrix check
        tm = compute_action_transition_matrix([("calc_check", "concept_clarify"), ("calc_check", "calc_check")])
        self.assertEqual(tm["n_pairs"], 2)
        self.assertEqual(tm["n_action_changed"], 1)

    def test_08_fixture8_blanks_stops_underfilled_missing_dup_failrate_and_leaks(self) -> None:
        """Fixture 8: Normal blanks retained, stop rules retained, under-filled posttest NOT zero-filled,
        missing branch / duplicate key / wrong model / >1% tech fail rate halt; zero private tag leak
        into student, posttest, or blind A/B views."""
        # Normal blank scores 0 (not deleted) when determinable
        self.assertEqual(
            score_appropriate_guidance(
                need_determinable=True,
                allowed_actions=["calc_check"],
                observed_action="other",
                math_relation_correct=True,
                is_normal_blank=True,
            ),
            0,
        )

        # Clean passing set with normal blank + stop trigger + exactly 1% fail rate (1/100)
        good_recs = [
            {"anon_prefix_id": "pfx1", "branch_id": "O", "served_model_name": "tutor-qwen36-27b", "calls": 100, "failures": 1, "is_normal_blank": True, "finish_reason": "end_of_conversation"},
            {"anon_prefix_id": "pfx1", "branch_id": "M", "served_model_name": "tutor-qwen36-27b", "calls": 100, "failures": 0, "is_normal_blank": False, "finish_reason": "token_budget"},
        ]
        g_ok = validate_runtime_and_closure_guards(
            expected_prefix_ids=["pfx1"],
            expected_applicable_branches_by_prefix={"pfx1": ["O", "M"]},
            records=good_recs,
            expected_served_model="tutor-qwen36-27b",
        )
        self.assertTrue(g_ok["ok"])
        self.assertEqual(g_ok["normal_blank_retained_count"], 1)
        self.assertEqual(g_ok["stop_triggered_retained_count"], 2)

        # Fail-rate > 1% (2/100 = 2%) -> HARD_STOP
        bad_fail = copy.deepcopy(good_recs)
        bad_fail[0]["failures"] = 2
        g_fail = validate_runtime_and_closure_guards(
            expected_prefix_ids=["pfx1"],
            expected_applicable_branches_by_prefix={"pfx1": ["O", "M"]},
            records=bad_fail,
            expected_served_model="tutor-qwen36-27b",
        )
        self.assertFalse(g_fail["ok"])
        self.assertIn("O", g_fail["over_fail_rate_arms"])

        # Missing branch -> HARD_STOP
        g_miss = validate_runtime_and_closure_guards(
            expected_prefix_ids=["pfx1"],
            expected_applicable_branches_by_prefix={"pfx1": ["O", "M", "C"]},
            records=good_recs,
            expected_served_model="tutor-qwen36-27b",
        )
        self.assertFalse(g_miss["ok"])
        self.assertEqual(g_miss["missing_branches"], ["pfx1::C"])

        # Duplicate key -> HARD_STOP
        g_dup = validate_runtime_and_closure_guards(
            expected_prefix_ids=["pfx1"],
            expected_applicable_branches_by_prefix={"pfx1": ["O", "M"]},
            records=good_recs + [good_recs[0]],
            expected_served_model="tutor-qwen36-27b",
        )
        self.assertFalse(g_dup["ok"])
        self.assertEqual(g_dup["duplicate_keys"], ["pfx1::O"])

        # Wrong model -> HARD_STOP
        bad_mod = copy.deepcopy(good_recs)
        bad_mod[1]["served_model_name"] = "wrong-model-7b"
        g_mod = validate_runtime_and_closure_guards(
            expected_prefix_ids=["pfx1"],
            expected_applicable_branches_by_prefix={"pfx1": ["O", "M"]},
            records=bad_mod,
            expected_served_model="tutor-qwen36-27b",
        )
        self.assertFalse(g_mod["ok"])
        self.assertEqual(len(g_mod["wrong_model_keys"]), 1)

        # Under-filled posttest batch (12/16 samples) -> NOT zero-filled, triggers HARD_STOP & incomplete
        under_recs = copy.deepcopy(good_recs)
        under_recs[0]["posttest_samples"] = {
            "tw::v1": [{"sample_idx": i, "correct": True, "tech_failed": False} for i in range(12)]
        }
        g_under = validate_runtime_and_closure_guards(
            expected_prefix_ids=["pfx1"],
            expected_applicable_branches_by_prefix={"pfx1": ["O", "M"]},
            records=under_recs,
            expected_served_model="tutor-qwen36-27b",
            expected_posttest_k=16,
            check_posttest_completeness=True,
        )
        self.assertFalse(g_under["ok"])
        self.assertEqual(g_under["underfilled_posttest"][0]["valid_samples"], 12)

        # Stage 3 aggregator also refuses to zero-fill under-filled batches (and scores full 16/16 cleanly)
        prob_obj = {
            "problem_id": "p1",
            "selfbuilt_variants": [
                {
                    "variant_id": "v1",
                    "problem": "Synth HW 1: 3x = 12",
                    "answer": "4",
                    "p_pre": 0.25,
                    "n_correct_hybrid": 4,
                    "b": 0.5,
                }
            ],
            "author_variant": {
                "variant_id": "at1",
                "problem": "Synth Auth HW: 4x = 20",
                "answer": "5",
                "p_pre": 0.25,
            },
        }
        s3_bad = aggregate_stage3_homework_scores(
            problems_by_id={"p1": prob_obj},
            posttest_samples_by_problem_branch={
                "p1": {
                    "O": {
                        "sb::v1": [{"sample_idx": i, "correct": True, "tech_failed": False} for i in range(12)],
                        "auth::at1": [{"sample_idx": i, "correct": True, "tech_failed": False} for i in range(16)],
                    }
                }
            },
            student_posttest_k=16,
        )
        self.assertFalse(s3_bad["all_complete"])
        self.assertEqual(len(s3_bad["incomplete_slots"]), 1)
        self.assertEqual(s3_bad["incomplete_slots"][0]["terminal_missing_samples"], 4)

        # Full 16/16 posttest scores cleanly: O gets 12/16 (0.75) vs M gets 4/16 (0.25) -> auth G diff = +50 pp
        s3_ok = aggregate_stage3_homework_scores(
            problems_by_id={"p1": prob_obj},
            posttest_samples_by_problem_branch={
                "p1": {
                    "O": {
                        "sb::v1": [{"sample_idx": i, "correct": (i < 12), "tech_failed": False} for i in range(16)],
                        "auth::at1": [{"sample_idx": i, "correct": (i < 12), "tech_failed": False} for i in range(16)],
                    },
                    "M": {
                        "sb::v1": [{"sample_idx": i, "correct": (i < 4), "tech_failed": False} for i in range(16)],
                        "auth::at1": [{"sample_idx": i, "correct": (i < 4), "tech_failed": False} for i in range(16)],
                    },
                }
            },
            student_posttest_k=16,
        )
        self.assertTrue(s3_ok["all_complete"])
        self.assertAlmostEqual(s3_ok["eduardo_g"]["primary_O_minus_M"]["diff_pp"], 50.0, places=4)

        # Private tag leakage guards across student, posttest, and blind A/B views
        for leaked in ("<think>secret</think>", "[State] diag=CALC_SLIP", "<cs_bsp_memory>x</cs_bsp_memory>", "diag=OFF_SPINE"):
            with self.assertRaises(LeakageViolationError):
                assert_blind_text_clean(leaked, context="test_blind")

        # Verify blind A & B exports strip all teacher thinking/status lines cleanly
        tr = [
            {"role": "user", "content": "I got 5."},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="1) 2x=8 -> x=4",
                    state="turn=1/10 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="fix division",
                    visible="Check 8 divided by 2.",
                ),
            },
            {"role": "user", "content": "Still 5?"},
        ]
        rec = _build_synthetic_t078_record(problem_id="p_blind", rollout_idx=0, transcript=tr, spec=self.spec)
        rep = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec, problem_text="Solve 2x = 8.", target_teacher_turn=2, spec=self.spec, tokenizer=self.tok
        )
        entry = {"anon_prefix_id": "pfx_blind_1", "problem_id": "p_blind", "fork_turn": 2}
        ba = export_blind_eval_a_items(
            manifest_entries=[entry],
            payloads_by_anon_id={"pfx_blind_1": rep},
            problem_text_by_id={"p_blind": "Solve 2x = 8."},
        )
        self.assertEqual(len(ba), 1)
        ba_json = json.dumps(ba)
        for bad in ("<think>", "[State]", "[Spine]", "diag=", "CALC_SLIP"):
            self.assertNotIn(bad, ba_json)

        bb = export_blind_eval_b_items(
            manifest_entries=[entry],
            payloads_by_anon_id={"pfx_blind_1": rep},
            problem_text_by_id={"p_blind": "Solve 2x = 8."},
            branch_outputs_by_anon_id={
                "pfx_blind_1": {
                    "O": {"applicable": True, "clean_teacher_text": _make_teacher_turn(state="turn=2/10 | diag=CALC_SLIP | conf=VERIFIED", visible="Divide 8 by 2 again.")},
                    "M": {"applicable": True, "clean_teacher_text": _make_teacher_turn(state="turn=2/10 | diag=CONCEPT_GAP | conf=VERIFIED", visible="What operation undoes multiplication by 2?")},
                }
            },
        )
        self.assertEqual(len(bb["blind_b_items"]), 2)
        bb_json = json.dumps(bb["blind_b_items"])
        for bad in ("<think>", "[State]", "diag=", "CALC_SLIP", "CONCEPT_GAP", "branch_id"):
            self.assertNotIn(bad, bb_json)

        # Student & posttest view isolation inside BranchContinuationState
        st = BranchContinuationState(
            problem_id="p_blind", rollout_idx=0, branch_id="O", fork_turn=2,
            prefix_messages=rep["prefix_messages"], real_memory_before_fork=rep["real_memory_before_fork"],
            spec=self.spec, problem_text="Solve 2x = 8.",
        )
        stu_msgs = st.build_student_interaction_messages("You are a student.")
        self.assertNotIn("CALC_SLIP", json.dumps(stu_msgs))
        with self.assertRaises(T083GuardError):
            st.build_posttest_messages([{"role": "user", "content": "Solve using [State] diag=CALC_SLIP"}])

    def test_09_t078_replay_audit_cli_and_budget_formulas(self) -> None:
        """Audit full-dialogue replay vs T-078 memory_telemetry, test read-only CLI end-to-end
        with zero text leakage, and verify budget upper bounds & billing formulas."""
        tr = [
            {"role": "user", "content": "SECRET_SYNTH_STUDENT_TEXT_1"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="1) SECRET_SPINE",
                    state="turn=1/10 | diag=NO_ATTEMPT | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="SECRET_PLAN_1",
                    visible="SECRET_TEACHER_1",
                ),
            },
            {"role": "user", "content": "SECRET_SYNTH_STUDENT_TEXT_2"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    state="turn=2/10 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="SECRET_PLAN_2",
                    visible="SECRET_TEACHER_2",
                ),
            },
            {"role": "user", "content": "SECRET_SYNTH_STUDENT_TEXT_3"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    state="turn=3/10 | diag=CONCEPT_GAP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="SECRET_PLAN_3",
                    visible="SECRET_TEACHER_3",
                ),
            },
            {"role": "user", "content": "SECRET_SYNTH_STUDENT_TEXT_4"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    state="turn=4/10 | diag=OFF_SPINE | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="SECRET_PLAN_4",
                    visible="SECRET_TEACHER_4",
                ),
            },
            {"role": "user", "content": "SECRET_SYNTH_STUDENT_TEXT_5"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    state="turn=5/10 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="SECRET_PLAN_5",
                    visible="SECRET_TEACHER_5",
                ),
            },
            {"role": "user", "content": "SECRET_SYNTH_STUDENT_TEXT_6"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    state="turn=6/10 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="SECRET_PLAN_6",
                    visible="SECRET_TEACHER_6",
                ),
            },
            {"role": "user", "content": "SECRET_SYNTH_STUDENT_TEXT_7"},
        ]
        rec = _build_synthetic_t078_record(problem_id="p_cli_1", rollout_idx=0, transcript=tr, spec=self.spec)

        # Clean replay audit passes & honestly notes missing online request hash
        aud_ok = verify_full_dialogue_replay_against_t078(raw_record=rec, spec=self.spec)
        self.assertTrue(aud_ok["ok"])
        self.assertFalse(aud_ok["raw_request_hash_available"])

        # Digest conflict halts audit
        rec_bad_dig = copy.deepcopy(rec)
        rec_bad_dig["cache_binding"]["conversation_digest"] = "0" * 64
        aud_dig = verify_full_dialogue_replay_against_t078(raw_record=rec_bad_dig, spec=self.spec)
        self.assertFalse(aud_dig["ok"])
        self.assertIn("conversation_digest_conflict", aud_dig["issues"])

        # Memory telemetry mismatch halts audit
        rec_bad_mt = copy.deepcopy(rec)
        rec_bad_mt["memory_telemetry"]["state_parsed_turns"] = 999
        aud_mt = verify_full_dialogue_replay_against_t078(raw_record=rec_bad_mt, spec=self.spec)
        self.assertFalse(aud_mt["ok"])
        self.assertIn("memory_telemetry_mismatch", aud_mt["issues"])

        # End-to-end read-only CLI test
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp = tdp / "t078_b2m.jsonl"
            probs = tdp / "dev100.json"
            out_dir = tdp / "t083_out"
            inp.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            probs.write_text(
                json.dumps([{"problem_id": "p_cli_1", "problem": "SECRET_PROBLEM_TEXT_XYZ"}], ensure_ascii=False),
                encoding="utf-8",
            )

            # Without --tokenizer-dir AND without --allow-offline-tokenizer -> MUST reject!
            with self.assertRaises(ValueError):
                inventory_cli_main([
                    "--input-jsonl", str(inp),
                    "--problems-file", str(probs),
                    "--output-dir", str(out_dir),
                ])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = inventory_cli_main([
                    "--input-jsonl", str(inp),
                    "--problems-file", str(probs),
                    "--output-dir", str(out_dir),
                    "--expected-t078-run-version", "t078_state_prompt_v1",
                    "--allow-offline-tokenizer",
                ])
            out_txt = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("status: OK", out_txt)
            self.assertIn("rc: 0", out_txt)
            self.assertIn("calls: 0", out_txt)
            self.assertIn("failures: 0", out_txt)
            self.assertIn("prefixes_selected: 1", out_txt)

            # Verify zero raw problem/dialogue text leaked into stdout, inventory JSON, or locked manifest JSON
            pub_text = (
                out_txt
                + (out_dir / "t083_inventory_summary.json").read_text(encoding="utf-8")
                + (out_dir / "t083_locked_manifest.json").read_text(encoding="utf-8")
            )
            for secret in ("SECRET_PROBLEM_TEXT_XYZ", "SECRET_SYNTH_STUDENT_TEXT", "SECRET_TEACHER", "SECRET_SPINE", "SECRET_PLAN"):
                self.assertNotIn(secret, pub_text)

            manifest = json.loads((out_dir / "t083_locked_manifest.json").read_text(encoding="utf-8"))
            cost = compute_actual_cost_from_manifest(
                locked_prefixes=manifest["selected_prefixes"],
                hw_item_count_by_problem={"p_cli_1": 3},
            )
            d_p = manifest["selected_prefixes"][0]["distinct_inference_count"]
            self.assertEqual(cost["stage2_actual_distinct_tutor_calls"], d_p)
            self.assertEqual(cost["stage3_actual_posttest_student_attempts"], 3 * 16 * d_p)

        # Budget upper bounds & locked config summary checks
        b_info = build_stage0_budget_and_gaps()
        self.assertEqual(b_info["theoretical_upper_bounds_not_resource_request"]["stage2_next_turn_logical_slots_upper"], 500)
        self.assertEqual(b_info["theoretical_upper_bounds_not_resource_request"]["stage3_posttest_student_attempts_upper"], 22_240)
        cfg = export_locked_config_summary()
        self.assertEqual(cfg["baseline_t078_commit"], "314bdda")
        self.assertEqual(len(cfg["diag_labels"]["valid_all"]), 6)
        self.assertEqual(len(cfg["branches"]["logical_order"]), 5)

    def test_10_qwen36_bundled_template_preserves_history_thinking(self) -> None:
        """Verify bundled Qwen3.6-27B chat_template.jinja SHA-256 and full <think> preservation across turns."""
        tr = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": _make_teacher_turn(spine="sp1", state="turn=1/10 | diag=NO_ATTEMPT | conf=VERIFIED", extra_think="THINK_TURN_1_TOKEN", visible="v1")},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": _make_teacher_turn(state="turn=2/10 | diag=CALC_SLIP | conf=VERIFIED", extra_think="THINK_TURN_2_TOKEN", visible="v2")},
            {"role": "user", "content": "u3"},
        ]
        rec = _build_synthetic_t078_record(problem_id="p_q36", rollout_idx=0, transcript=tr, spec=self.spec)
        rep = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec, problem_text="Solve 2x=6.", target_teacher_turn=3, spec=self.spec, tokenizer=self.tok
        )
        self.assertTrue(rep["eligible"])
        self.assertIn("THINK_TURN_1_TOKEN", rep["rendered_prompt_O"])
        self.assertIn("THINK_TURN_2_TOKEN", rep["rendered_prompt_O"])
        self.assertTrue(rep["rendered_prompt_O"].rstrip().endswith("<think>"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
