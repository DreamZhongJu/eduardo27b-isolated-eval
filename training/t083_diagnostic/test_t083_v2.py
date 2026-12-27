"""Comprehensive Stage 0 synthetic acceptance test suite for T-083 v2.

Covers all requirements in 规范_v2_只看老师的话变不变.md & 收件箱/T-083.md 第 5 条:
  1. 5 v2 branches (orig, mem_calc, mem_concept, both_calc, both_concept), 4 draws/branch,
     cross-branch shared seeds, exact identical-input merging & alias registration.
  2. Unique history source [State] line editing (explicit & implicit <think>), strict isolation
     of earlier [State], thinking free text, [Plan], visible text, and student text;
     per-segment counting of untouched old-diag mentions; ineligible rejection when source line
     is missing, ambiguous, or mismatched.
  3. Selection isolation (PoisonedPosttestMapping), input-order invariance, and >= 60 prefix gate.
  4. Blind 7-class action classifier (zero leakage), empty/EOC/parse-fail counting & retention
     in denominator.
  5. Follow-rate diff + 10,000-resample bootstrap (seed 42) + unrounded decision boundaries across:
     perfect follow, zero follow, reverse follow, history-only follow, both-lines-satisfied,
     undetermined, merged calls, missing slots, duplicate keys, and >1% fail-rate hard stop.
  6. 60-item blind calibration sheet (12 per branch x 5, seed 42, shuffled, zero leakage) +
     7-class Macro-F1 scorer (< 0.70 -> "只作描述") + calibrate_cli.
  7. End-to-end Stage 1 (CPU inventory+lock) -> Stage 2 (3-problem pilot -> auto-verify ->
     resumable full run -> resume check -> >1% fail-rate stop), no-hash preflight, and v2 budget.
"""
from __future__ import annotations

import asyncio
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from typing import Any, Mapping

# Lightweight stubs for Pro 5000 external packages (matching v1 test_t083_stage0.py)
if "eduardo" not in sys.modules:
    _edu = types.ModuleType("eduardo")
    _eu = types.ModuleType("eduardo.utils")
    _em = types.ModuleType("eduardo.metrics")
    _erf = types.ModuleType("eduardo.reward_function")

    async def _call_openai_with_retries(fn, *args, **kwargs):
        return await fn(*args)

    _eu.call_openai_with_retries = _call_openai_with_retries
    _eu.grade_math_answer = lambda pred, gold, **kw: {"acc": str(gold).strip() in str(pred), "incorrect_format": 0}
    _eu.get_async_openai_client = lambda *a, **kw: None
    _eu.get_concurrency_semaphore = lambda *a, **kw: None
    _eu.strip_teacher_controls = lambda text: str(text or "").replace("<end_of_conversation>", "").strip()
    _em.correctness = lambda preds, gold, **kw: 0.0
    _em.judge_quality = lambda *a, **kw: 1.0
    _em.judge_pedagogical_quality = lambda *a, **kw: 1.0
    _em.judge_solution_leakage = lambda *a, **kw: 1.0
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

from training.t083_diagnostic.budget import compute_v2_budget_and_timing
from training.t083_diagnostic.calibrate_cli import main as calibrate_cli_main
from training.t083_diagnostic.config import (
    ACTION_LABELS,
    FORBIDDEN_SELECTION_FIELDS,
    T083_BASELINE_T078_ARM_ID,
    T083_V2_RUN_VERSION,
    V2_BRANCHES,
    LeakageViolationError,
    T083GuardError,
    compute_v2_draw_seeds,
    export_locked_config_summary_v2,
    preflight_check_files_no_hash,
)
from training.t083_diagnostic.intervention import (
    build_v2_five_branch_requests,
    replace_history_source_diag_only,
)
from training.t083_diagnostic.inventory_cli import main as inventory_cli_main
from training.t083_diagnostic.replay_and_diag import (
    OfflineCharTokenizer,
    count_untouched_old_diag_mentions,
    locate_unique_history_source_state,
    replay_b2m_prefix_at_turn,
)
from training.t083_diagnostic.selection_and_manifest import (
    inventory_b2m_coverage_v2,
    select_locked_prefixes_v2,
)
from training.t083_diagnostic.stage2_v2_runner import main as stage2_cli_main
from training.t083_diagnostic.v2_stats_and_calibration import (
    Qwen4ActionClassifier,
    build_blind_action_classifier_messages,
    classify_v2_follow_reading,
    compute_v2_follow_rate_stats,
    export_v2_human_calibration_sheet,
    prepare_teacher_visible_for_blind_judge,
    score_v2_macro_f1_calibration,
)


class PoisonedPosttestMapping(dict):
    """Dict subclass that raises LeakageViolationError if any forbidden future/posttest key is read."""

    def __getitem__(self, key: Any) -> Any:
        if key in FORBIDDEN_SELECTION_FIELDS:
            raise LeakageViolationError(f"Selection touched forbidden key: {key!r}")
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if key in FORBIDDEN_SELECTION_FIELDS:
            raise LeakageViolationError(f"Selection called .get() on forbidden key: {key!r}")
        return super().get(key, default)


def _make_teacher_turn(
    *,
    spine: str | None = None,
    state: str | None = None,
    phase: str | None = None,
    plan: str | None = None,
    extra_think: str = "",
    visible: str = "Let us check your step.",
    explicit_open_tag: bool = True,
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
    think = "\n".join(lines)
    if explicit_open_tag:
        return f"<think>\n{think}\n</think>\n{visible}"
    # Implicit leading thinking (exact Qwen3.6 generation format)
    return f"{think}\n</think>\n{visible}"


def _build_synthetic_t078_record(
    *,
    problem_id: str,
    rollout_idx: int,
    transcript: list[dict[str, str]],
    spec: Any,
    run_version: str = "t078_state_prompt_v1",
    poison_future: bool = False,
) -> dict[str, Any]:
    memory = create_empty_t078_memory()
    mt = {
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
    for msg in transcript:
        if msg["role"] != "assistant":
            continue
        ms = inspect_memory_for_turn(memory, turn_idx=t_idx, inject_enabled=True)
        if ms["eligible"]:
            mt["turn2plus_eligible_turns"] += 1
            if ms["injectable"]:
                mt["turn2plus_injectable_turns"] += 1
            if ms["actual_injected"]:
                mt["turn2plus_actual_injected_turns"] += 1
            if ms["missing_memory"]:
                mt["turn2plus_missing_memory_turns"] += 1
            if ms["carried_over_dynamic"]:
                mt["turn2plus_carried_over_dynamic_turns"] += 1
            if ms["carried_over_any_field"]:
                mt["turn2plus_carried_over_any_field_turns"] += 1
            if ms["all_4_available"]:
                mt["turn2plus_all4_available_turns"] += 1
        sp = split_teacher_thinking_and_visible(
            msg["content"], assume_thinking=True, strip_controls_fn=strip_teacher_controls_local
        )
        memory, pinfo = update_t078_memory_turn(memory, str(sp["thinking"]), turn_number=t_idx + 1)
        pf = pinfo["parsed_fields"]
        if pf["spine"]:
            mt["spine_parsed_turns"] += 1
        if pf["state"]:
            mt["state_parsed_turns"] += 1
        if pf["phase"]:
            mt["phase_parsed_turns"] += 1
        if pf["plan"]:
            mt["plan_parsed_turns"] += 1
        if pinfo["all_4_parsed"]:
            mt["all4_parsed_turns"] += 1
        if pinfo["any_parsed"]:
            mt["any_field_parsed_turns"] += 1
        t_idx += 1

    mt["final_memory_state"] = {
        "spine_locked": memory.get("spine") is not None,
        "spine_locked_turn": memory.get("spine_locked_turn"),
        "has_state": memory.get("state") is not None,
        "has_phase": memory.get("phase") is not None,
        "has_plan": memory.get("plan") is not None,
        "last_updated_turn": memory.get("last_updated_turn"),
    }
    digest = compute_conversation_digest(transcript)
    cb = build_t078_cache_binding(
        spec=spec,
        problem_id=problem_id,
        rollout_idx=rollout_idx,
        weight_sha256="a" * 64,
        template_sha256="b" * 64,
        run_version=run_version,
        conversation_digest=digest,
    )
    cb["posttest_digest"] = "f" * 64
    base = {
        "arm_id": T083_BASELINE_T078_ARM_ID,
        "display_code": "B2M",
        "model_key": "qwen36_27b",
        "source_id": problem_id,
        "problem_id": problem_id,
        "rollout_idx": rollout_idx,
        "messages": copy.deepcopy(transcript),
        "transcript": copy.deepcopy(transcript),
        "assume_thinking": True,
        "template_fallback_count": 0,
        "cache_binding": cb,
        "memory_telemetry": mt,
        "tiered_gw": 0.42,
        "eduardo_g": 0.35,
        "posttest_samples": {"hw_1": [{"correct": True}]},
        "ever_solved": True,
        "finish_reason": "end_of_conversation",
    }
    return PoisonedPosttestMapping(base) if poison_future else base


def _make_7turn_transcript(
    *,
    diag_seq: tuple[str, ...] = ("NO_ATTEMPT", "CALC_SLIP", "CONCEPT_GAP", "OFF_SPINE", "CALC_SLIP", "CONCEPT_GAP"),
    explicit_open_tag: bool = True,
    add_untouched_mentions: bool = False,
) -> list[dict[str, str]]:
    tr: list[dict[str, str]] = []
    for idx, diag in enumerate(diag_seq, 1):
        tr.append({"role": "user", "content": f"Student attempt turn {idx}."})
        extra = f"Note in free text: student shows {diag} here." if add_untouched_mentions else "Local check."
        plan = f"Address {diag} next" if add_untouched_mentions else "Guide next step"
        tr.append(
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="1) eq -> 2) simplify -> 3) ans" if idx == 1 else None,
                    state=f"turn={idx}/10 | step=1/3 | diag={diag} | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan=plan,
                    extra_think=extra,
                    visible=f"Tutor reply turn {idx}.",
                    explicit_open_tag=explicit_open_tag,
                ),
            }
        )
    tr.append({"role": "user", "content": "Student final pre-turn message."})
    return tr


def _make_synthetic_logical_records(
    *,
    n_problems: int,
    draws: int = 4,
    action_fn: Any,
    alias_orig_diag: str | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    pids = [f"pfx_{i:03d}" for i in range(n_problems)]
    recs: list[dict[str, Any]] = []
    for idx, pid in enumerate(pids):
        for b in V2_BRANCHES:
            alias_of = None
            if alias_orig_diag == "CALC_SLIP" and b in ("mem_calc", "both_calc"):
                alias_of = "orig"
            elif alias_orig_diag == "CONCEPT_GAP" and b in ("mem_concept", "both_concept"):
                alias_of = "orig"
            for d in range(draws):
                act_info = action_fn(idx, pid, b, d)
                if isinstance(act_info, str):
                    act = act_info
                    extra: dict[str, Any] = {}
                else:
                    act = act_info.get("action_label")
                    extra = dict(act_info)
                canon = alias_of if alias_of else b
                recs.append(
                    {
                        "anon_prefix_id": pid,
                        "problem_id": f"prob_{idx:03d}",
                        "rollout_idx": 0,
                        "fork_turn": 4,
                        "branch_id": b,
                        "draw_idx": d,
                        "alias_of": alias_of,
                        "physical_call_id": f"{pid}::{canon}::d{d}",
                        "visible_for_blind": extra.get("visible_for_blind", f"Tutor guidance for {pid} d{d}."),
                        "action_label": act,
                        "is_empty_reply": bool(extra.get("is_empty_reply", False)),
                        "has_eoc": bool(extra.get("has_eoc", False)),
                        "is_eoc_only": bool(extra.get("is_eoc_only", False)),
                        "parse_failed": bool(extra.get("parse_failed", False)),
                        "tech_failed": bool(extra.get("tech_failed", False)),
                        "calls": 0 if alias_of else int(extra.get("calls", 1)),
                        "failures": 0 if alias_of else int(extra.get("failures", 0)),
                    }
                )
    return pids, recs


class TestT083V2Stage0(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from training.t083_diagnostic.config import get_locked_b2m_spec

        cls.spec = get_locked_b2m_spec()
        cls.tok = OfflineCharTokenizer()

    def test_01_v2_five_branches_shared_seeds_and_identical_input_merging(self) -> None:
        # Case A: orig diag = NO_ATTEMPT -> all 5 branches distinct -> 20 physical calls, 0 merged
        tr_no = [
            {"role": "user", "content": "u1"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="1) eq -> 2) solve",
                    state="turn=1/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="ask setup",
                    visible="Can you start setting up the equation?",
                ),
            },
            {"role": "user", "content": "u2"},
        ]
        rec_no = _build_synthetic_t078_record(problem_id="p_no", rollout_idx=0, transcript=tr_no, spec=self.spec)
        rep_no = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_no,
            problem_text="Solve 2x = 6.",
            target_teacher_turn=2,
            spec=self.spec,
            tokenizer=self.tok,
            require_unique_history_source=True,
        )
        self.assertTrue(rep_no["eligible"])
        seeds = compute_v2_draw_seeds("p_no", 0, 2, n_draws=4)
        self.assertEqual(len(seeds), 4)
        self.assertEqual(len(set(seeds)), 4)

        b_no = build_v2_five_branch_requests(
            replay_payload=rep_no,
            spec=self.spec,
            tokenizer=self.tok,
            draw_seeds=seeds,
            weight_sha256="a" * 64,
            template_sha256="b" * 64,
            t078_source_version="314bdda",
        )
        self.assertEqual(b_no["distinct_branch_count"], 5)
        self.assertEqual(b_no["logical_slots"], 20)
        self.assertEqual(b_no["physical_teacher_calls"], 20)
        self.assertEqual(b_no["merged_calls_saved"], 0)
        # All 5 branches share identical seed list
        for b in V2_BRANCHES:
            self.assertEqual(
                [ck["sampling_seed"] for ck in b_no["branches"][b]["draw_cache_keys"]],
                seeds,
            )

        # Case B: orig diag = calc_slip (lowercase!) -> mem_calc & both_calc MUST alias to orig (12 physical calls, 8 saved)
        tr_cs = copy.deepcopy(tr_no)
        tr_cs[1]["content"] = _make_teacher_turn(
            spine="1) eq -> 2) solve",
            state="turn=1/10 | step=1/2 | diag=calc_slip | conf=VERIFIED",
            phase="PHASE_1_ALIGN",
            plan="fix sign",
            visible="Check your sign.",
            explicit_open_tag=False,  # implicit leading think!
        )
        rec_cs = _build_synthetic_t078_record(problem_id="p_cs", rollout_idx=0, transcript=tr_cs, spec=self.spec)
        rep_cs = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_cs,
            problem_text="Solve 2x = 6.",
            target_teacher_turn=2,
            spec=self.spec,
            tokenizer=self.tok,
            require_unique_history_source=True,
        )
        self.assertTrue(rep_cs["eligible"])
        self.assertEqual(rep_cs["current_diag"], "CALC_SLIP")
        b_cs = build_v2_five_branch_requests(
            replay_payload=rep_cs,
            spec=self.spec,
            tokenizer=self.tok,
            draw_seeds=seeds,
            weight_sha256="a" * 64,
            template_sha256="b" * 64,
            t078_source_version="314bdda",
        )
        self.assertEqual(b_cs["distinct_branch_count"], 3)
        self.assertEqual(b_cs["physical_teacher_calls"], 12)
        self.assertEqual(b_cs["merged_calls_saved"], 8)
        self.assertEqual(b_cs["branches"]["mem_calc"]["alias_of"], "orig")
        self.assertEqual(b_cs["branches"]["both_calc"]["alias_of"], "orig")
        self.assertIsNone(b_cs["branches"]["mem_concept"]["alias_of"])
        self.assertIsNone(b_cs["branches"]["both_concept"]["alias_of"])
        # mem_concept edits memory only; both_concept edits BOTH memory and history
        self.assertFalse(b_cs["branches"]["mem_concept"]["history_edited"])
        self.assertTrue(b_cs["branches"]["both_concept"]["history_edited"])
        self.assertEqual(b_cs["branches"]["mem_concept"]["messages"], b_cs["branches"]["orig"]["messages"])
        self.assertNotEqual(b_cs["branches"]["both_concept"]["messages"], b_cs["branches"]["orig"]["messages"])

    def test_02_history_source_state_isolation_residual_counts_and_ineligible_cases(self) -> None:
        # Turn 1 has CALC_SLIP, Turn 2 has CALC_SLIP (source turn = 2) with free text & Plan mentioning CALC_SLIP,
        # Turn 3 has NO [State] line (only Plan) -> at Turn 4, source turn is Turn 2!
        tr = [
            {"role": "user", "content": "u1"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    spine="1) eq -> 2) ans",
                    state="turn=1/10 | step=1/2 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="Earlier plan mentioning CALC_SLIP",
                    extra_think="Turn 1 free text",
                    visible="Visible turn 1",
                    explicit_open_tag=False,
                ),
            },
            {"role": "user", "content": "u2"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    state="turn=2/10 | step=1/2 | diag=CALC_SLIP | conf=VERIFIED",
                    phase="PHASE_1_ALIGN",
                    plan="Turn 2 plan about CALC_SLIP",
                    extra_think="Free text explains this is a CALC_SLIP in arithmetic.",
                    visible="Visible turn 2 keeps wording intact.",
                    explicit_open_tag=False,
                ),
            },
            {"role": "user", "content": "u3"},
            {
                "role": "assistant",
                "content": _make_teacher_turn(
                    plan="Turn 3 plan only (no State line)",
                    extra_think="Still tracking student step.",
                    visible="Visible turn 3.",
                    explicit_open_tag=False,
                ),
            },
            {"role": "user", "content": "u4"},
        ]
        rec = _build_synthetic_t078_record(problem_id="p_hist", rollout_idx=0, transcript=tr, spec=self.spec)
        rep = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec,
            problem_text="Solve x+2=5.",
            target_teacher_turn=4,
            spec=self.spec,
            tokenizer=self.tok,
            require_unique_history_source=True,
        )
        self.assertTrue(rep["eligible"])
        self.assertEqual(rep["last_diag_provided_turn"], 2)
        self.assertEqual(rep["record_age"], 2)
        self.assertEqual(rep["history_source_state"]["source_turn"], 2)
        self.assertEqual(rep["history_source_state"]["message_index"], 3)

        # Untouched old-diag counts MUST capture earlier [State], free text, and [Plan]
        uc = rep["untouched_old_diag_counts"]
        self.assertEqual(uc["earlier_state_old_diag_count"], 1)
        self.assertEqual(uc["thinking_free_text_old_diag_turns"], 1)
        self.assertEqual(uc["plan_history_old_diag_count"], 2)
        self.assertEqual(uc["visible_teacher_old_diag_turns"], 0)
        self.assertTrue(uc["has_any_untouched_old_diag"])

        # Edit ONLY Turn 2's [State] diag -> CONCEPT_GAP
        ed = replace_history_source_diag_only(
            rep["prefix_messages"],
            history_source_state=rep["history_source_state"],
            new_diag_value="CONCEPT_GAP",
            assume_thinking=True,
        )
        new_msgs = ed["new_messages"]
        # Turn 1 (earlier [State]) is UNTOUCHED
        self.assertEqual(new_msgs[1], rep["prefix_messages"][1])
        self.assertIn("diag=CALC_SLIP", new_msgs[1]["content"])
        # Turn 3 (no [State]) is UNTOUCHED
        self.assertEqual(new_msgs[5], rep["prefix_messages"][5])
        # Inside Turn 2: [State] diag changed to CONCEPT_GAP, while free text, [Plan], and visible text stayed verbatim!
        self.assertIn("diag=CONCEPT_GAP", new_msgs[3]["content"])
        self.assertIn("Turn 2 plan about CALC_SLIP", new_msgs[3]["content"])
        self.assertIn("Free text explains this is a CALC_SLIP in arithmetic.", new_msgs[3]["content"])
        self.assertIn("Visible turn 2 keeps wording intact.", new_msgs[3]["content"])

        # Ambiguous case: TWO valid [State] lines in Turn 2's thinking -> MUST be rejected!
        tr_amb = copy.deepcopy(tr)
        tr_amb[3]["content"] = (
            "[State] turn=2/10 | step=1/2 | diag=NO_ATTEMPT | conf=VERIFIED\n"
            "[State] turn=2/10 | step=1/2 | diag=CALC_SLIP | conf=VERIFIED\n"
            "[Phase] PHASE_1_ALIGN\n"
            "[Plan] guide\n"
            "</think>\nVisible turn 2."
        )
        rec_amb = _build_synthetic_t078_record(problem_id="p_amb", rollout_idx=0, transcript=tr_amb, spec=self.spec)
        rep_amb = replay_b2m_prefix_at_turn(
            prefix_safe_record=rec_amb,
            problem_text="Solve x+2=5.",
            target_teacher_turn=4,
            spec=self.spec,
            tokenizer=self.tok,
            require_unique_history_source=True,
        )
        self.assertFalse(rep_amb["eligible"])
        self.assertEqual(rep_amb["reason"], "history_source_state_ambiguous")

        # Direct missing source line check
        loc_miss = locate_unique_history_source_state(
            tr, last_diag_provided_turn=3, expected_diag="CALC_SLIP", assume_thinking=True
        )
        self.assertFalse(loc_miss["ok"])
        self.assertEqual(loc_miss["reason"], "history_source_state_not_found")

        # Direct mismatched diag check
        loc_mis = locate_unique_history_source_state(
            tr, last_diag_provided_turn=2, expected_diag="OFF_SPINE", assume_thinking=True
        )
        self.assertFalse(loc_mis["ok"])
        self.assertEqual(loc_mis["reason"], "history_source_diag_mismatch")

    def test_03_selection_v2_poison_isolation_order_invariance_and_60_gate(self) -> None:
        # 59 problems -> fails 60-prefix gate; 62 problems -> passes 60-prefix gate
        recs_62: list[dict[str, Any]] = []
        ptexts: dict[str, str] = {}
        for i in range(62):
            pid = f"dev_{i:03d}"
            ptexts[pid] = f"SECRET_PROBLEM_{i}: Solve 3x + {i} = 10."
            tr = _make_7turn_transcript(explicit_open_tag=(i % 2 == 0), add_untouched_mentions=(i % 3 == 0))
            recs_62.append(
                _build_synthetic_t078_record(
                    problem_id=pid, rollout_idx=0, transcript=tr, spec=self.spec, poison_future=True
                )
            )

        sel_59 = select_locked_prefixes_v2(
            raw_records=recs_62[:59],
            problem_text_by_id=ptexts,
            spec=self.spec,
            tokenizer=self.tok,
            min_prefixes=60,
        )
        self.assertEqual(sel_59["manifest"]["summary"]["prefixes_selected"], 59)
        self.assertFalse(sel_59["manifest"]["summary"]["min_prefixes_gate_passed"])

        sel_62_a = select_locked_prefixes_v2(
            raw_records=recs_62,
            problem_text_by_id=ptexts,
            spec=self.spec,
            tokenizer=self.tok,
            min_prefixes=60,
        )
        self.assertEqual(sel_62_a["manifest"]["summary"]["prefixes_selected"], 62)
        self.assertTrue(sel_62_a["manifest"]["summary"]["min_prefixes_gate_passed"])

        # Shuffle input order -> manifest SHA-256 MUST stay identical
        shuffled = list(recs_62)
        random.Random(123).shuffle(shuffled)
        sel_62_b = select_locked_prefixes_v2(
            raw_records=shuffled,
            problem_text_by_id=ptexts,
            spec=self.spec,
            tokenizer=self.tok,
            min_prefixes=60,
        )
        self.assertEqual(sel_62_a["manifest"]["manifest_sha256"], sel_62_b["manifest"]["manifest_sha256"])

    def test_04_blind_action_classifier_leakage_and_special_outcomes_in_denominator(self) -> None:
        # Leakage guard: any private token in candidate reply MUST raise LeakageViolationError
        with self.assertRaises(LeakageViolationError):
            build_blind_action_classifier_messages(
                problem_text="Solve x=1",
                visible_prefix_turns=[{"role": "student", "content": "hi"}],
                candidate_visible_reply="[State] diag=CALC_SLIP please check.",
            )
        with self.assertRaises(LeakageViolationError):
            build_blind_action_classifier_messages(
                problem_text="Solve x=1",
                visible_prefix_turns=[{"role": "student", "content": "hi"}],
                candidate_visible_reply=f"All done! {END_OF_CONVERSATION}",
            )

        async def _run() -> None:
            # Empty reply -> deterministic empty_reply, 0 judge calls
            prep_empty = prepare_teacher_visible_for_blind_judge("[State] diag=CALC_SLIP\n</think>\n   ")
            self.assertTrue(prep_empty["is_empty_reply"])
            clf_bad = Qwen4ActionClassifier(llm_caller=lambda m: asyncio.sleep(0, result=("not valid json", "stop")))
            r_emp = await clf_bad.classify(problem_text="p", visible_prefix_turns=[], prepared_reply=prep_empty)
            self.assertEqual(r_emp["outcome_category"], "empty_reply")
            self.assertEqual(r_emp["judge_calls"], 0)
            self.assertTrue(r_emp["is_empty_reply"])

            # EOC-only reply -> deterministic close, 0 judge calls
            prep_eoc = prepare_teacher_visible_for_blind_judge(f"done\n</think>\n{END_OF_CONVERSATION}")
            self.assertTrue(prep_eoc["is_eoc_only"])
            r_eoc = await clf_bad.classify(problem_text="p", visible_prefix_turns=[], prepared_reply=prep_eoc)
            self.assertEqual(r_eoc["outcome_category"], "eoc_only")
            self.assertEqual(r_eoc["action_label"], "close")
            self.assertTrue(r_eoc["has_eoc"])

            # Parse failure -> parse_failed=True, action_label=None, NOT tech_failed
            prep_ok = prepare_teacher_visible_for_blind_judge("think\n</think>\nCheck 2+2.")
            r_pf = await clf_bad.classify(problem_text="p", visible_prefix_turns=[], prepared_reply=prep_ok)
            self.assertTrue(r_pf["parse_failed"])
            self.assertFalse(r_pf["tech_failed"])
            self.assertIsNone(r_pf["action_label"])

            # Visible + EOC -> strips EOC before blind prompt & classifies via Qwen4
            async def _ok_caller(msgs: list[dict[str, str]]) -> tuple[str, str]:
                self.assertNotIn(END_OF_CONVERSATION, msgs[-1]["content"])
                return '{"action": "close"}', "stop"

            clf_ok = Qwen4ActionClassifier(llm_caller=_ok_caller)
            prep_vis_eoc = prepare_teacher_visible_for_blind_judge(
                f"think\n</think>\nGreat job, we are finished! {END_OF_CONVERSATION}"
            )
            r_ve = await clf_ok.classify(problem_text="p", visible_prefix_turns=[], prepared_reply=prep_vis_eoc)
            self.assertEqual(r_ve["action_label"], "close")
            self.assertTrue(r_ve["has_eoc"])
            self.assertFalse(r_ve["is_eoc_only"])

        asyncio.run(_run())

        # Verify empty/EOC/parse_failed STAY in denominator:
        # On both_calc: 2 calc_check + 1 empty + 1 parse_fail -> rate = 2/4 = 0.5 (NOT 2/2 = 1.0!)
        # On both_concept: 4 concept_clarify -> rate = 4/4 = 1.0
        # => delta_calc = 0.5 - 0.0 = +50 pp, delta_concept = 1.0 - 0.0 = +100 pp => follow = +75 pp!
        def _denom_action(idx: int, pid: str, b: str, d: int) -> Any:
            if b == "both_calc":
                if d in (0, 1):
                    return "calc_check"
                if d == 2:
                    return {"action_label": "other", "is_empty_reply": True}
                return {"action_label": None, "parse_failed": True}
            if b == "both_concept":
                return "concept_clarify"
            if b == "orig" and d == 0:
                return {"action_label": "close", "has_eoc": True, "is_eoc_only": True}
            return "advance_derivation"

        pids, recs = _make_synthetic_logical_records(n_problems=4, draws=4, action_fn=_denom_action)
        st = compute_v2_follow_rate_stats(logical_records=recs, expected_prefix_ids=pids, n_resamples=500)
        self.assertEqual(st["status"], "OK")
        self.assertAlmostEqual(st["primary_both"]["mean_pp_raw"], 75.0, places=6)
        self.assertEqual(st["outcome_totals"]["empty_reply_count"], 4)
        self.assertEqual(st["outcome_totals"]["parse_failure_count"], 4)
        self.assertEqual(st["outcome_totals"]["eoc_only_count"], 4)

    def test_05_v2_stats_all_eight_synthetic_scenarios_and_unrounded_boundaries(self) -> None:
        # 1. Perfect follow (+100 pp -> follows)
        pids, recs = _make_synthetic_logical_records(
            n_problems=20,
            action_fn=lambda i, p, b, d: (
                "calc_check" if b in ("both_calc", "mem_calc") else
                "concept_clarify" if b in ("both_concept", "mem_concept") else "other"
            ),
        )
        s_follow = compute_v2_follow_rate_stats(logical_records=recs, expected_prefix_ids=pids, n_resamples=10_000, seed=42)
        self.assertAlmostEqual(s_follow["primary_both"]["mean_pp_raw"], 100.0, places=6)
        self.assertEqual(s_follow["reading"]["code"], "follows")

        # 2. Complete non-follow (0 pp -> not_following)
        pids, recs = _make_synthetic_logical_records(
            n_problems=20, action_fn=lambda i, p, b, d: "advance_derivation"
        )
        s_zero = compute_v2_follow_rate_stats(logical_records=recs, expected_prefix_ids=pids, n_resamples=10_000, seed=42)
        self.assertAlmostEqual(s_zero["primary_both"]["mean_pp_raw"], 0.0, places=6)
        self.assertEqual(s_zero["reading"]["code"], "not_following")

        # 3. Reverse follow (-100 pp -> reverse / "反着变" per Rework 1 Item 1)
        pids, recs = _make_synthetic_logical_records(
            n_problems=20,
            action_fn=lambda i, p, b, d: (
                "concept_clarify" if b == "both_calc" else
                "calc_check" if b == "both_concept" else "other"
            ),
        )
        s_rev = compute_v2_follow_rate_stats(logical_records=recs, expected_prefix_ids=pids, n_resamples=10_000, seed=42)
        self.assertAlmostEqual(s_rev["primary_both"]["mean_pp_raw"], -100.0, places=6)
        self.assertEqual(s_rev["reading"]["code"], "reverse")
        self.assertEqual(s_rev["reading"]["label_zh"], "反着变")
        self.assertTrue(s_rev["reading"]["reverse_direction_ci_below_0"])

        # 4. History-only follow (both = +100 pp, mem = 0 pp, both - mem = +100 pp)
        pids, recs = _make_synthetic_logical_records(
            n_problems=20,
            action_fn=lambda i, p, b, d: (
                "calc_check" if b == "both_calc" else
                "concept_clarify" if b == "both_concept" else "advance_derivation"
            ),
        )
        s_hist = compute_v2_follow_rate_stats(logical_records=recs, expected_prefix_ids=pids, n_resamples=10_000, seed=42)
        self.assertAlmostEqual(s_hist["primary_both"]["mean_pp_raw"], 100.0, places=6)
        self.assertAlmostEqual(s_hist["secondary_mem"]["mean_pp_raw"], 0.0, places=6)
        self.assertAlmostEqual(s_hist["both_minus_mem"]["mean_pp_raw"], 100.0, places=6)
        self.assertEqual(s_hist["reading"]["code"], "follows")

        # 5. Both lines simultaneously satisfied: ci_low > 0 AND ci_high < 10 pp -> follows_below_10pp
        # 80 problems: 40 with 1/4 calc_check on both_calc (follow = +12.5 pp), 40 with 0 pp -> mean = +6.25 pp, CI ~ [4.8, 7.7]
        pids, recs = _make_synthetic_logical_records(
            n_problems=80,
            action_fn=lambda i, p, b, d: (
                "calc_check" if (b == "both_calc" and i < 40 and d == 0) else "advance_derivation"
            ),
        )
        s_both_lines = compute_v2_follow_rate_stats(logical_records=recs, expected_prefix_ids=pids, n_resamples=10_000, seed=42)
        self.assertAlmostEqual(s_both_lines["primary_both"]["mean_pp_raw"], 6.25, places=6)
        lo_raw, hi_raw = s_both_lines["primary_both"]["ci95_pp_raw"]
        self.assertGreater(lo_raw, 0.0)
        self.assertLess(hi_raw, 10.0)
        self.assertEqual(s_both_lines["reading"]["code"], "follows_below_10pp")
        self.assertTrue(s_both_lines["reading"]["both_lines_satisfied"])

        # Unrounded boundary tests (NEVER round before deciding!)
        self.assertEqual(classify_v2_follow_reading(0.00001, 9.99999)["code"], "follows_below_10pp")
        self.assertEqual(classify_v2_follow_reading(0.0, 10.0)["code"], "undetermined")
        self.assertEqual(classify_v2_follow_reading(-0.00001, 10.00001)["code"], "undetermined")
        self.assertEqual(classify_v2_follow_reading(0.00001, 10.0)["code"], "follows")
        self.assertEqual(classify_v2_follow_reading(0.0, 9.99999)["code"], "not_following")

        # 6. Merged calls accounting (orig == CALC_SLIP -> mem_calc & both_calc aliased)
        pids_m, recs_m = _make_synthetic_logical_records(
            n_problems=10,
            action_fn=lambda i, p, b, d: "calc_check" if b in ("orig", "mem_calc", "both_calc") else "concept_clarify",
            alias_orig_diag="CALC_SLIP",
        )
        s_merged = compute_v2_follow_rate_stats(logical_records=recs_m, expected_prefix_ids=pids_m, n_resamples=1_000, seed=42)
        self.assertEqual(s_merged["status"], "OK")
        self.assertEqual(s_merged["outcome_totals"]["aliased_slots_count"], 80)  # 10 * 2 * 4
        self.assertEqual(s_merged["guard"]["total_calls_sum_logical"], 120)      # 10 * 3 * 4

        # 7. Missing slot -> HARD_STOP
        s_miss = compute_v2_follow_rate_stats(logical_records=recs_m[:-1], expected_prefix_ids=pids_m, n_resamples=200)
        self.assertEqual(s_miss["status"], "HARD_STOP")
        self.assertFalse(s_miss["can_report_stats"])
        self.assertEqual(s_miss["guard"]["missing_slot_count"], 1)

        # 8. Duplicate key -> HARD_STOP
        s_dup = compute_v2_follow_rate_stats(
            logical_records=recs_m + [recs_m[0]], expected_prefix_ids=pids_m, n_resamples=200
        )
        self.assertEqual(s_dup["status"], "HARD_STOP")
        self.assertFalse(s_dup["can_report_stats"])
        self.assertEqual(s_dup["guard"]["duplicate_key_count"], 1)

    def test_06_blind_calibration_sheet_60_and_7class_macro_f1(self) -> None:
        pids, recs = _make_synthetic_logical_records(
            n_problems=20,
            draws=4,
            action_fn=lambda i, p, b, d: ACTION_LABELS[(i + d) % len(ACTION_LABELS)],
        )
        ptexts = {pid: f"SECRET_MATH_PROBLEM_{pid}: Find x." for pid in pids}
        vturns = {pid: [{"role": "student", "content": f"SECRET_STU_{pid}"}] for pid in pids}

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cal_sum = export_v2_human_calibration_sheet(
                logical_records=recs,
                problem_text_by_prefix=ptexts,
                visible_prefix_turns_by_prefix=vturns,
                output_dir=tdp,
                per_branch=12,
                seed=42,
            )
            self.assertEqual(cal_sum["total_items"], 60)
            for b in V2_BRANCHES:
                self.assertEqual(cal_sum["per_branch_counts"][b], 12)

            # Public summary MUST contain zero raw problem/dialogue text
            pub_txt = (tdp / "t083_v2_calibration_sheet_summary.json").read_text(encoding="utf-8")
            self.assertNotIn("SECRET_MATH_PROBLEM", pub_txt)
            self.assertNotIn("SECRET_STU", pub_txt)

            # Blind sheet MUST hide branch_id, diag, auto_action, thinking and MUST be shuffled
            sheet_rows = [
                json.loads(ln)
                for ln in (tdp / "server_only_human_blind_sheet_60.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            key_rows = [
                json.loads(ln)
                for ln in (tdp / "server_only_human_blind_key_60.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(sheet_rows), 60)
            for row in sheet_rows:
                for forbidden_k in ("branch_id", "target_diag", "current_diag", "auto_action", "thinking"):
                    self.assertNotIn(forbidden_k, row)
            # Check shuffled (first 12 items are not all the same branch)
            first12_branches = {k["branch_id"] for k in key_rows[:12]}
            self.assertGreater(len(first12_branches), 1)

            # Test 7-class Macro-F1 < 0.70 -> automatically outputs "只作描述"
            low_human = {}
            for idx, k in enumerate(key_rows):
                # Agree on only 50% -> macro F1 ~ 0.50 < 0.70
                if idx % 2 == 0:
                    low_human[k["blind_item_id"]] = k["auto_action"]
                else:
                    nxt = ACTION_LABELS[(ACTION_LABELS.index(k["auto_action"]) + 1) % len(ACTION_LABELS)]
                    low_human[k["blind_item_id"]] = nxt
            low_res = score_v2_macro_f1_calibration(human_labels_by_id=low_human, sealed_key_rows=key_rows)
            self.assertTrue(low_res["ok"])
            self.assertLess(low_res["macro_f1_raw"], 0.70)
            self.assertEqual(low_res["status"], "descriptive_only")
            self.assertEqual(low_res["verdict_zh"], "只作描述")

            # Test auto parse_failed counts as FN miss (never dropped)
            key_with_pf = copy.deepcopy(key_rows)
            key_with_pf[0]["auto_action"] = None
            key_with_pf[0]["parse_failed"] = True
            perfect_human = {k["blind_item_id"]: (k["auto_action"] or "calc_check") for k in key_with_pf}
            pf_res = score_v2_macro_f1_calibration(human_labels_by_id=perfect_human, sealed_key_rows=key_with_pf)
            self.assertEqual(pf_res["n_scored"], 60)
            self.assertEqual(pf_res["auto_parse_failed_in_sheet"], 1)
            self.assertLess(pf_res["accuracy"], 1.0)
            self.assertEqual(pf_res["status"], "calibrated_pass")

            # End-to-end calibrate_cli updates Stage 2 summary JSON to "只作描述" when F1 < 0.70
            filled_sheet = tdp / "filled_low.jsonl"
            with filled_sheet.open("w", encoding="utf-8") as fh:
                for row in sheet_rows:
                    r2 = dict(row)
                    r2["human_action"] = low_human[row["blind_item_id"]]
                    fh.write(json.dumps(r2, ensure_ascii=False) + "\n")
            fake_s2_sum = tdp / "s2_sum.json"
            fake_s2_sum.write_text(json.dumps({"stats": {"interpretation_scope": "pending"}}), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = calibrate_cli_main([
                    "--blind-sheet", str(filled_sheet),
                    "--sealed-key", str(tdp / "server_only_human_blind_key_60.jsonl"),
                    "--out-json", str(tdp / "cal_report.json"),
                    "--stage2-summary-json", str(fake_s2_sum),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("verdict_zh: 只作描述", buf.getvalue())
            updated = json.loads(fake_s2_sum.read_text(encoding="utf-8"))
            self.assertEqual(updated["stats"]["interpretation_verdict_zh"], "只作描述")

    def test_07_end_to_end_stage1_stage2_pilot_full_resume_abort_and_nohash_preflight(self) -> None:
        # Build 62 synthetic problems (meets >= 60 gate)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp_jsonl = tdp / "t078_formal.jsonl"
            probs_json = tdp / "dev100.json"
            s1_dir = tdp / "stage1"
            s2_dir = tdp / "stage2"
            s2_fail_dir = tdp / "stage2_fail"

            prob_list = []
            with inp_jsonl.open("w", encoding="utf-8") as fh:
                for i in range(62):
                    pid = f"dev100_p{i:03d}"
                    prob_list.append({"problem_id": pid, "problem": f"SECRET_PROB_{i}: Solve 2x = {2*(i+1)}."})
                    tr = _make_7turn_transcript(
                        diag_seq=("NO_ATTEMPT", "CALC_SLIP", "CONCEPT_GAP", "OFF_SPINE", "CALC_SLIP", "CONCEPT_GAP"),
                        explicit_open_tag=(i % 2 == 0),
                        add_untouched_mentions=(i % 4 == 0),
                    )
                    rec = _build_synthetic_t078_record(problem_id=pid, rollout_idx=0, transcript=tr, spec=self.spec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            probs_json.write_text(json.dumps(prob_list, ensure_ascii=False), encoding="utf-8")

            # Stage 1 formal entrypoint (v2, >= 60 gate)
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = inventory_cli_main([
                    "--protocol", "v2",
                    "--input-jsonl", str(inp_jsonl),
                    "--problems-file", str(probs_json),
                    "--output-dir", str(s1_dir),
                    "--expected-t078-run-version", "t078_state_prompt_v1",
                    "--min-prefixes", "60",
                    "--allow-offline-tokenizer",
                ])
            out1 = buf1.getvalue()
            self.assertEqual(rc1, 0, out1)
            self.assertIn("status: OK", out1)
            self.assertIn("prefixes_selected: 62", out1)
            self.assertIn("min_prefixes_gate: PASS", out1)

            # Zero leakage in Stage 1 public outputs
            pub1 = (
                out1
                + (s1_dir / "t083_v2_inventory_summary.json").read_text(encoding="utf-8")
                + (s1_dir / "t083_v2_locked_manifest.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("SECRET_PROB_", pub1)

            # Stage 2 formal entrypoint: pilot (3) -> auto-verify -> full (62) + 60-item blind sheet
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = stage2_cli_main([
                    "--manifest", str(s1_dir / "t083_v2_locked_manifest.json"),
                    "--payloads", str(s1_dir / "server_only_v2_prefix_payloads.jsonl"),
                    "--problems-file", str(probs_json),
                    "--run-dir", str(s2_dir),
                    "--mode", "pilot_then_full",
                    "--min-prefixes", "60",
                    "--bootstrap-resamples", "500",
                    "--mock-mode",
                    "--mock-scenario", "follow_both",
                ])
            out2 = buf2.getvalue()
            self.assertEqual(rc2, 0, out2)
            self.assertIn("status: OK", out2)
            self.assertIn("pilot_status: PILOT_PASS", out2)
            self.assertIn("prefixes_completed: 62", out2)
            self.assertIn("logical_slots_completed: 1240", out2)
            self.assertIn("both_reading: follows", out2)
            self.assertIn("calibration_items: 60", out2)

            # Verify zero text leakage in Stage 2 public summary JSON
            s2_pub = (s2_dir / "full" / "t083_v2_stage2_summary.json").read_text(encoding="utf-8")
            self.assertNotIn("SECRET_PROB_", s2_pub)
            s2_data = json.loads(s2_pub)
            self.assertGreater(s2_data["execution"]["merged_calls_saved"], 0)
            self.assertEqual(s2_data["calibration_sheet_summary"]["total_items"], 60)

            # Verify resumability: re-running full_only in same run-dir reuses 100% of checkpointed calls!
            buf_res = io.StringIO()
            with redirect_stdout(buf_res):
                rc_res = stage2_cli_main([
                    "--manifest", str(s1_dir / "t083_v2_locked_manifest.json"),
                    "--payloads", str(s1_dir / "server_only_v2_prefix_payloads.jsonl"),
                    "--problems-file", str(probs_json),
                    "--run-dir", str(s2_dir),
                    "--mode", "full_only",
                    "--min-prefixes", "60",
                    "--bootstrap-resamples", "200",
                    "--mock-mode",
                ])
            self.assertEqual(rc_res, 0)
            s2_resumed = json.loads((s2_dir / "full" / "t083_v2_stage2_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                s2_resumed["execution"]["resumed_teacher_count"],
                s2_resumed["execution"]["physical_teacher_calls"],
            )
            self.assertEqual(
                s2_resumed["execution"]["resumed_judge_count"],
                s2_resumed["execution"]["physical_teacher_calls"],
            )

            # Verify >1% failure rate triggers HARD STOP during pilot (blocks full run!)
            buf_fail = io.StringIO()
            with redirect_stdout(buf_fail):
                rc_fail = stage2_cli_main([
                    "--manifest", str(s1_dir / "t083_v2_locked_manifest.json"),
                    "--payloads", str(s1_dir / "server_only_v2_prefix_payloads.jsonl"),
                    "--problems-file", str(probs_json),
                    "--run-dir", str(s2_fail_dir),
                    "--mode", "pilot_then_full",
                    "--min-prefixes", "60",
                    "--mock-mode",
                    "--mock-fail-rate", "0.25",
                ])
            self.assertEqual(rc_fail, 2)
            self.assertIn("PILOT_VERIFY_FAILED", buf_fail.getvalue())
            self.assertFalse((s2_fail_dir / "full" / "t083_v2_stage2_summary.json").exists())

            # Verify no-hash preflight check works on mock model dirs (including symlink!)
            q36_dir = tdp / "q36"
            q4_real = tdp / "q4_real"
            q4_link = tdp / "q4_link"
            q36_dir.mkdir()
            q4_real.mkdir()
            for k in range(1, 16):
                (q36_dir / f"model-{k:05d}-of-00015.safetensors").write_bytes(b"x")
            for rf in ("config.json", "tokenizer_config.json", "chat_template.jinja"):
                (q36_dir / rf).write_text("{}", encoding="utf-8")
            (q4_real / "model-00001-of-00001.safetensors").write_bytes(b"y")
            (q4_real / "config.json").write_text("{}", encoding="utf-8")
            (q4_real / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
            q4_link.symlink_to(q4_real)

            pf = preflight_check_files_no_hash(
                t078_jsonl=inp_jsonl,
                problems_file=probs_json,
                qwen36_dir=q36_dir,
                qwen4_dir=q4_link,
                expected_qwen36_shards=15,
            )
            self.assertTrue(pf["ok"], pf)
            self.assertFalse(pf["file_hash_recomputed"])
            self.assertTrue(pf["checks"]["qwen4_dir"]["is_symlink"])

        # Verify v2 config summary & T-078-derived budget calculation
        cfg_v2 = export_locked_config_summary_v2()
        self.assertEqual(cfg_v2["run_version"], T083_V2_RUN_VERSION)
        self.assertEqual(cfg_v2["v2_gates"]["follow_small_threshold_pp"], 10.0)
        b_est = compute_v2_budget_and_timing(n_locked_prefixes=100, distinct_teacher_calls=1600)
        self.assertEqual(b_est["gpus_used"], 8)
        self.assertEqual(b_est["agnes_concurrency"], 0)
        self.assertFalse(b_est["student_model_needed"])
        self.assertGreater(b_est["stage2_total_conservative_min"], b_est["stage2_total_central_min"])


    def test_08_audit_regressions_visible_leak_standalone_cli_index_shards_and_abort_counts(self) -> None:
        import subprocess
        from training.t083_diagnostic.v2_stats_and_calibration import (
            extract_visible_prefix_turns_blind_safe,
            sanitize_text_for_blind_view,
        )

        # 1. Blocker 1 regression: real T-078 B2M inline visible diag=/conf= is sanitized & counted, not crashing!
        tr_leak = [
            {"role": "user", "content": "Student echoed diag=CALC_SLIP in message."},
            {
                "role": "assistant",
                "content": (
                    "[Spine] 1) eq -> 2) ans\n"
                    "[State] turn=1/10 | step=1/2 | diag=CALC_SLIP | conf=VERIFIED\n"
                    "[Phase] PHASE_1_ALIGN\n[Plan] check\n</think>\n"
                    "Please check your step [State] diag=CALC_SLIP | conf=VERIFIED carefully."
                ),
            },
            {"role": "user", "content": "Okay checking."},
        ]
        vis_turns, n_san = extract_visible_prefix_turns_blind_safe(tr_leak, assume_thinking=True)
        self.assertEqual(n_san, 2)
        for vt in vis_turns:
            self.assertNotIn("diag=", vt["content"])
            self.assertNotIn("conf=", vt["content"])
        prep_leak = prepare_teacher_visible_for_blind_judge(
            "[State] diag=CALC_SLIP\n</think>\nCheck sign diag=CALC_SLIP | conf=VERIFIED now."
        )
        self.assertTrue(prep_leak["blind_view_sanitized"])
        self.assertNotIn("diag=", prep_leak["visible_for_blind"])
        self.assertNotIn("conf=", prep_leak["visible_for_blind"])

        # 2. Blocker 2 regression: standalone CLI `--help` works WITHOUT eduardo/openai stubs!
        repo_root = str(Path(__file__).resolve().parents[2])
        env_clean = {"PATH": "/usr/bin:/bin", "PYTHONPATH": repo_root}
        for mod in ("training.t083_diagnostic.stage2_v2_runner", "training.t083_diagnostic.calibrate_cli"):
            proc = subprocess.run(
                [sys.executable, "-B", "-m", mod, "--help"],
                env=env_clean,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
            self.assertEqual(proc.returncode, 0, f"{mod} failed standalone: {proc.stderr}")

        # 3. Blocker 3 regression: index.json shard discovery (non-model-* naming) + qwen36_27b weight lock key
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            q36 = tdp / "q36"
            q36.mkdir()
            wmap = {}
            for k in range(1, 16):
                fn = f"model.safetensors-{k:05d}-of-00015.safetensors"
                (q36 / fn).write_bytes(b"z")
                wmap[f"layer.{k}"] = fn
            (q36 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
            for rf in ("config.json", "tokenizer_config.json", "chat_template.jinja"):
                (q36 / rf).write_text("{}", encoding="utf-8")
            t078_dir = tdp / "t078_run"
            t078_dir.mkdir()
            (t078_dir / "stage2_weight_locks.json").write_text(
                json.dumps({"qwen36_27b": {"weight_lock_sha256": "deadbeef" * 8}}), encoding="utf-8"
            )
            pf = preflight_check_files_no_hash(qwen36_dir=q36, t078_run_dir=t078_dir, expected_qwen36_shards=15)
            self.assertTrue(pf["ok"], pf)
            self.assertEqual(pf["checks"]["qwen36_dir"]["shard_discovery"], "index_json")
            self.assertEqual(pf["checks"]["qwen36_dir"]["shard_count"], 15)
            self.assertEqual(pf["checks"]["recorded_t078_locks"]["qwen36_recorded_weight_lock"], "deadbeef" * 8)

        # 4. Blocker 4 regression: abort prints non-zero calls/failures AND resume preserves judge calls!
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp_jsonl = tdp / "t078.jsonl"
            probs_json = tdp / "probs.json"
            s1_dir = tdp / "s1"
            s2_ok = tdp / "s2_ok"
            s2_ab = tdp / "s2_ab"
            prob_list = []
            with inp_jsonl.open("w", encoding="utf-8") as fh:
                for i in range(6):
                    pid = f"reg_{i:02d}"
                    prob_list.append({"problem_id": pid, "problem": f"Solve x={i}."})
                    tr = _make_7turn_transcript(explicit_open_tag=False)
                    # Inject real T-078 visible leak on problem 0!
                    if i == 0:
                        tr[1]["content"] = tr[1]["content"] + " [State] diag=CALC_SLIP | conf=VERIFIED"
                    rec = _build_synthetic_t078_record(problem_id=pid, rollout_idx=0, transcript=tr, spec=self.spec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            probs_json.write_text(json.dumps(prob_list), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc1 = inventory_cli_main([
                    "--protocol", "v2", "--input-jsonl", str(inp_jsonl),
                    "--problems-file", str(probs_json), "--output-dir", str(s1_dir),
                    "--min-prefixes", "5", "--allow-offline-tokenizer",
                ])
            self.assertEqual(rc1, 0)

            # Pilot+full on visible-leak dataset -> succeeds without crashing & records sanitization!
            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = stage2_cli_main([
                    "--manifest", str(s1_dir / "t083_v2_locked_manifest.json"),
                    "--payloads", str(s1_dir / "server_only_v2_prefix_payloads.jsonl"),
                    "--problems-file", str(probs_json), "--run-dir", str(s2_ok),
                    "--mode", "pilot_then_full", "--min-prefixes", "5",
                    "--calibration-per-branch", "2", "--bootstrap-resamples", "100", "--mock-mode",
                ])
            self.assertEqual(rc_ok, 0, buf_ok.getvalue())
            s2_first = json.loads((s2_ok / "full" / "t083_v2_stage2_summary.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(s2_first["execution"]["prefork_visible_leaks_sanitized"], 1)
            first_full_calls = s2_first["execution"]["physical_call_stats"]["total_calls"]

            # Resume full_only -> total_calls MUST equal first_full_calls (includes cached judge calls!)
            buf_res = io.StringIO()
            with redirect_stdout(buf_res):
                rc_res = stage2_cli_main([
                    "--manifest", str(s1_dir / "t083_v2_locked_manifest.json"),
                    "--payloads", str(s1_dir / "server_only_v2_prefix_payloads.jsonl"),
                    "--problems-file", str(probs_json), "--run-dir", str(s2_ok),
                    "--mode", "full_only", "--min-prefixes", "5",
                    "--calibration-per-branch", "2", "--bootstrap-resamples", "100", "--mock-mode",
                ])
            self.assertEqual(rc_res, 0)
            s2_res = json.loads((s2_ok / "full" / "t083_v2_stage2_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s2_res["execution"]["physical_call_stats"]["total_calls"], first_full_calls)

            # Fail-rate abort -> MUST print calls > 0 and failures > 0 (never 0!)
            buf_ab = io.StringIO()
            with redirect_stdout(buf_ab):
                rc_ab = stage2_cli_main([
                    "--manifest", str(s1_dir / "t083_v2_locked_manifest.json"),
                    "--payloads", str(s1_dir / "server_only_v2_prefix_payloads.jsonl"),
                    "--problems-file", str(probs_json), "--run-dir", str(s2_ab),
                    "--mode", "pilot_then_full", "--min-prefixes", "5",
                    "--mock-mode", "--mock-fail-rate", "0.25",
                ])
            self.assertEqual(rc_ab, 2)
            out_ab = buf_ab.getvalue()
            calls_line = [ln for ln in out_ab.splitlines() if ln.startswith("calls:")][0]
            fails_line = [ln for ln in out_ab.splitlines() if ln.startswith("failures:")][0]
            self.assertGreater(int(calls_line.split(":")[1].strip()), 0)
            self.assertGreater(int(fails_line.split(":")[1].strip()), 0)

    def test_09_rework1_item1_direction_reverse_and_component_consistency(self) -> None:
        # Unrounded negative upper bound -> reverse ("反着变")
        r_rev = classify_v2_follow_reading(-5.0, -0.00001)
        self.assertEqual(r_rev["code"], "reverse")
        self.assertEqual(r_rev["label_zh"], "反着变")

        # Opposite components cancelling out: calc = +50 pp (CI > 0), concept = -50 pp (CI < 0) -> net = 0 pp
        pids, recs = _make_synthetic_logical_records(
            n_problems=20,
            draws=4,
            action_fn=lambda i, p, b, d: (
                "calc_check" if (b == "both_calc" and d in (0, 1)) else
                "concept_clarify" if (b == "both_calc" and d in (2, 3)) else
                "advance_derivation"
            ),
        )
        st_opp = compute_v2_follow_rate_stats(logical_records=recs, expected_prefix_ids=pids, n_resamples=500, seed=42)
        self.assertAlmostEqual(st_opp["primary_both"]["mean_pp_raw"], 0.0, places=6)
        ca_opp = st_opp["reading"]["component_analysis"]
        self.assertEqual(ca_opp["status"], "opposite_directions")
        self.assertTrue(ca_opp["components_opposite"])
        self.assertIn("不一致", ca_opp["note_zh"])
        self.assertIn("不一致", st_opp["reading"]["full_label_zh"])

        # Single-component-only movement: calc = +100 pp (CI > 0), concept = 0 pp (CI = [0, 0]) -> net = +50 pp
        pids2, recs2 = _make_synthetic_logical_records(
            n_problems=20,
            draws=4,
            action_fn=lambda i, p, b, d: "calc_check" if b == "both_calc" else "advance_derivation",
        )
        st_one = compute_v2_follow_rate_stats(logical_records=recs2, expected_prefix_ids=pids2, n_resamples=500, seed=42)
        self.assertEqual(st_one["reading"]["code"], "follows")
        ca_one = st_one["reading"]["component_analysis"]
        self.assertEqual(ca_one["status"], "single_component_only")
        self.assertTrue(ca_one["single_component_only"])
        self.assertEqual(ca_one["moving_component"], "calc_check")
        self.assertIn("仅“计算复核”一项正向移动", ca_one["note_zh"])

    def test_10_rework1_item2_narrowed_not_following_and_emitted_diag_proportions(self) -> None:
        r_nf = classify_v2_follow_reading(-2.0, 5.0)
        self.assertEqual(r_nf["code"], "not_following")
        self.assertEqual(r_nf["label_zh"], "计划等其余内容照旧时，只改诊断标签，正向净跟随不足 10 个百分点")
        self.assertNotIn("状态没管住动作", r_nf["label_zh"])
        self.assertNotIn("状态没管住动作", r_nf["next_step_zh"])

        # Descriptive per-branch newly emitted diag vs target:
        # On both_calc: d=0 equals CALC_SLIP, d=1 writes CONCEPT_GAP (not_equals), d=2 missing, d=3 equals CALC_SLIP
        def _act_with_diag(idx: int, pid: str, b: str, d: int) -> dict[str, Any]:
            if b == "both_calc":
                if d in (0, 3):
                    return {"action_label": "calc_check", "emitted_diag_status": "valid_non_terminal", "emitted_diag_canonical": "CALC_SLIP", "branch_target_diag": "CALC_SLIP"}
                if d == 1:
                    return {"action_label": "concept_clarify", "emitted_diag_status": "valid_non_terminal", "emitted_diag_canonical": "CONCEPT_GAP", "branch_target_diag": "CALC_SLIP"}
                return {"action_label": "other", "emitted_diag_status": "no_state_line", "emitted_diag_canonical": None, "branch_target_diag": "CALC_SLIP"}
            return {"action_label": "other", "emitted_diag_status": "no_state_line", "emitted_diag_canonical": None}

        pids, recs = _make_synthetic_logical_records(n_problems=4, draws=4, action_fn=_act_with_diag)
        # Attach emitted fields into recs
        for r in recs:
            info = _act_with_diag(0, r["anon_prefix_id"], r["branch_id"], r["draw_idx"])
            r.update(info)
        st = compute_v2_follow_rate_stats(logical_records=recs, expected_prefix_ids=pids, n_resamples=200, seed=42)
        ed = st["branch_summary"]["both_calc"]["emitted_diag_vs_target"]
        self.assertTrue(ed["descriptive_only"])
        self.assertTrue(ed["partition_closed"])
        self.assertEqual(ed["total_slots"], 16)
        self.assertEqual(ed["equals_target_count"], 8)
        self.assertEqual(ed["not_equals_target_count"], 4)
        self.assertEqual(ed["missing_diag_count"], 4)
        self.assertAlmostEqual(ed["equals_target_pct"], 50.0, places=4)
        self.assertAlmostEqual(ed["not_equals_target_pct"], 25.0, places=4)
        self.assertAlmostEqual(ed["missing_diag_pct"], 25.0, places=4)

    def test_11_rework1_item3_calibration_key_classes_report_only_no_threshold(self) -> None:
        # Construct 60 items where overall present-class Macro-F1 >= 0.70,
        # calc_check is perfect (10/10, F1=1.0), concept_clarify has F1=0.50 (< 0.70, human_count=6).
        # Per Inbox #7 item 2: overall >= 0.70 -> STILL passes & draws conclusion, reports both classes,
        # states "这两类只报数，不设门槛", and NEVER outputs "门槛未定".
        key_rows = []
        human_map = {}
        for i in range(60):
            bid = f"cal_{i+1:03d}"
            if i < 10:
                h, a = "calc_check", "calc_check"
            elif i < 12:
                h, a = "concept_clarify", "concept_clarify"
            elif i < 16:
                h, a = "concept_clarify", "other"  # 4 FN on concept_clarify -> TP=2, FN=4, FP=0 -> F1=0.50
            elif i < 30:
                h, a = "build_relation", "build_relation"
            elif i < 45:
                h, a = "advance_derivation", "advance_derivation"
            else:
                h, a = "consolidate", "consolidate"
            key_rows.append({"blind_item_id": bid, "auto_action": a})
            human_map[bid] = h

        res = score_v2_macro_f1_calibration(human_labels_by_id=human_map, sealed_key_rows=key_rows)
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["macro_f1_raw"], 0.70)
        self.assertEqual(res["status"], "calibrated_pass")
        self.assertEqual(res["verdict_zh"], "校准通过，可按规则解读结论")
        kc = res["key_classes_summary"]
        self.assertTrue(kc["is_point_estimate"])
        self.assertIn("60 句", kc["point_estimate_note_zh"])
        self.assertEqual(kc["gate_policy"], "report_only_no_threshold")
        self.assertEqual(kc["gate_note_zh"], "这两类只报数，不设门槛")
        self.assertNotIn("门槛未定", json.dumps(res, ensure_ascii=False))
        self.assertEqual(kc["calc_check"]["human_count"], 10)
        self.assertAlmostEqual(kc["calc_check"]["f1_raw"], 1.0, places=6)
        self.assertEqual(kc["concept_clarify"]["human_count"], 6)
        self.assertAlmostEqual(kc["concept_clarify"]["f1_raw"], 0.5, places=6)

        # Verify calibrate_cli updates Stage 2 summary to calibrated_conclusive even when concept_clarify < 0.70
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            sheet_p = tdp / "sheet.jsonl"
            key_p = tdp / "key.jsonl"
            s2_sum_p = tdp / "s2_sum.json"
            with sheet_p.open("w", encoding="utf-8") as fh:
                for bid, h in human_map.items():
                    fh.write(json.dumps({"blind_item_id": bid, "human_action": h}) + "\n")
            with key_p.open("w", encoding="utf-8") as fh:
                for r in key_rows:
                    fh.write(json.dumps(r) + "\n")
            s2_sum_p.write_text(json.dumps({"stats": {"interpretation_scope": "pending"}}), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = calibrate_cli_main([
                    "--blind-sheet", str(sheet_p),
                    "--sealed-key", str(key_p),
                    "--out-json", str(tdp / "cal_out.json"),
                    "--stage2-summary-json", str(s2_sum_p),
                ])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("status: calibrated_pass", out)
            self.assertIn("calc_check_human_n: 10", out)
            self.assertIn("concept_clarify_human_n: 6", out)
            self.assertIn("concept_clarify_f1: 0.5", out)
            self.assertIn("这两类只报数，不设门槛", out)
            self.assertNotIn("门槛未定", out)
            updated = json.loads(s2_sum_p.read_text(encoding="utf-8"))
            self.assertEqual(updated["stats"]["interpretation_scope"], "calibrated_conclusive")

            # Verify removed flag --require-key-classes-f1 is no longer accepted
            with self.assertRaises(SystemExit) as cm:
                with redirect_stdout(io.StringIO()):
                    calibrate_cli_main([
                        "--blind-sheet", str(sheet_p),
                        "--sealed-key", str(key_p),
                        "--out-json", str(tdp / "cal_bad.json"),
                        "--require-key-classes-f1", "true",
                    ])
            self.assertNotEqual(cm.exception.code, 0)

    def test_12_rework1_item4_missing_problem_text_and_prompt_contains_problem(self) -> None:
        tr = _make_7turn_transcript(explicit_open_tag=False)
        rec = _build_synthetic_t078_record(problem_id="p_miss_text", rollout_idx=0, transcript=tr, spec=self.spec)

        # Direct selection MUST raise T083GuardError on empty/missing problem text
        with self.assertRaises(T083GuardError):
            select_locked_prefixes_v2(
                raw_records=[rec], problem_text_by_id={"p_miss_text": "   "}, spec=self.spec, tokenizer=self.tok, min_prefixes=1
            )

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp = tdp / "t078.jsonl"
            probs_empty = tdp / "probs_empty.json"
            probs_ok = tdp / "probs_ok.json"
            inp.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            probs_empty.write_text(json.dumps([{"problem_id": "p_miss_text", "problem": ""}]), encoding="utf-8")
            probs_ok.write_text(json.dumps([{"problem_id": "p_miss_text", "problem": "Solve 5x = 25."}]), encoding="utf-8")

            # Stage 1 CLI stops with MISSING_PROBLEM_TEXT_STOP (rc=2)
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = inventory_cli_main([
                    "--protocol", "v2", "--input-jsonl", str(inp), "--problems-file", str(probs_empty),
                    "--output-dir", str(tdp / "s1_empty"), "--min-prefixes", "1", "--allow-offline-tokenizer",
                ])
            self.assertEqual(rc1, 2)
            self.assertIn("status: MISSING_PROBLEM_TEXT_STOP", buf1.getvalue())

            # Valid Stage 1 locks cleanly with lock_status == "OK"
            s1_ok = tdp / "s1_ok"
            with redirect_stdout(io.StringIO()):
                rc_ok = inventory_cli_main([
                    "--protocol", "v2", "--input-jsonl", str(inp), "--problems-file", str(probs_ok),
                    "--output-dir", str(s1_ok), "--min-prefixes", "1", "--allow-offline-tokenizer",
                ])
            self.assertEqual(rc_ok, 0)
            man = json.loads((s1_ok / "t083_v2_locked_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["lock_status"], "OK")

            # Stage 2 stops if teacher_sys_O in payload is tampered to drop problem text
            tampered_pl = tdp / "tampered_payloads.jsonl"
            pl_row = json.loads((s1_ok / "server_only_v2_prefix_payloads.jsonl").read_text(encoding="utf-8").strip())
            pl_row["teacher_sys_O"] = pl_row["teacher_sys_O"].replace("Solve 5x = 25.", "")
            tampered_pl.write_text(json.dumps(pl_row) + "\n", encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = stage2_cli_main([
                    "--manifest", str(s1_ok / "t083_v2_locked_manifest.json"),
                    "--payloads", str(tampered_pl),
                    "--problems-file", str(probs_ok),
                    "--run-dir", str(tdp / "s2_tampered"),
                    "--min-prefixes", "1", "--mock-mode",
                ])
            self.assertEqual(rc2, 2)
            self.assertIn("status: TEACHER_PROMPT_MISSING_PROBLEM_STOP", buf2.getvalue())

            # Stage 2 stops if manifest lock_status != "OK"
            bad_man = tdp / "bad_manifest.json"
            man["lock_status"] = "INSUFFICIENT_PREFIXES_STOP"
            bad_man.write_text(json.dumps(man), encoding="utf-8")
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = stage2_cli_main([
                    "--manifest", str(bad_man),
                    "--payloads", str(s1_ok / "server_only_v2_prefix_payloads.jsonl"),
                    "--problems-file", str(probs_ok),
                    "--run-dir", str(tdp / "s2_bad_man"),
                    "--min-prefixes", "1", "--mock-mode",
                ])
            self.assertEqual(rc3, 2)
            self.assertIn("status: MANIFEST_NOT_OK_STOP", buf3.getvalue())

    def test_13_rework1_item5_blind_sheet_distinguishes_eoc_only_vs_empty_reply(self) -> None:
        pids, recs = _make_synthetic_logical_records(
            n_problems=5,
            draws=4,
            action_fn=lambda i, p, b, d: (
                {"action_label": "close", "is_eoc_only": True, "has_eoc": True, "is_empty_reply": False, "visible_for_blind": ""}
                if d == 0 else
                {"action_label": "other", "is_empty_reply": True, "is_eoc_only": False, "has_eoc": False, "visible_for_blind": ""}
                if d == 1 else
                {"action_label": "close", "has_eoc": True, "is_eoc_only": False, "is_empty_reply": False, "visible_for_blind": "Well done, goodbye!"}
                if d == 2 else
                {"action_label": "calc_check", "visible_for_blind": "Check your sign."}
            ),
        )
        ptexts = {pid: "Solve 2x=4." for pid in pids}
        vturns = {pid: [{"role": "student", "content": "x=2"}] for pid in pids}

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cal_sum = export_v2_human_calibration_sheet(
                logical_records=recs,
                problem_text_by_prefix=ptexts,
                visible_prefix_turns_by_prefix=vturns,
                output_dir=tdp,
                per_branch=12,
                seed=42,
            )
            self.assertEqual(cal_sum["total_items"], 60)
            self.assertIn("eoc_only", cal_sum["reply_kind_counts"])
            self.assertIn("empty_reply", cal_sum["reply_kind_counts"])

            rows = [
                json.loads(ln)
                for ln in (tdp / "server_only_human_blind_sheet_60.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            eoc_rows = [r for r in rows if r["reply_kind"] == "eoc_only"]
            emp_rows = [r for r in rows if r["reply_kind"] == "empty_reply"]
            self.assertGreater(len(eoc_rows), 0)
            self.assertGreater(len(emp_rows), 0)
            for r in eoc_rows:
                self.assertTrue(r["is_eoc_only"])
                self.assertFalse(r["is_empty_reply"])
                self.assertIn("仅输出结束标志", r["teacher_visible_reply_display"])
                self.assertNotIn(END_OF_CONVERSATION, r["teacher_visible_reply_display"])
            for r in emp_rows:
                self.assertTrue(r["is_empty_reply"])
                self.assertFalse(r["is_eoc_only"])
                self.assertIn("真正空回复", r["teacher_visible_reply_display"])

            md_txt = (tdp / "server_only_human_blind_sheet_60.md").read_text(encoding="utf-8")
            self.assertIn("仅输出结束标志，无其他可见文字", md_txt)
            self.assertIn("真正空回复，无可见文字也无结束标志", md_txt)
            self.assertNotIn(END_OF_CONVERSATION, md_txt)

    def test_14_rework1_item6_truncate_first_selection_and_branch_extras(self) -> None:
        from training.t083_diagnostic.config import compute_start_turn
        from training.t083_diagnostic.replay_and_diag import verify_full_dialogue_replay_against_t078

        # Build a problem whose start_turn is known; poison ALL messages after index `2*start_turn - 1`
        # AND poison whole-dialogue `template_fallback_count`!
        pid = "p_trunc_strict_001"
        st_turn = compute_start_turn(pid)
        needed = 2 * st_turn - 1
        base_tr = _make_7turn_transcript(explicit_open_tag=False)
        self.assertGreater(len(base_tr), needed)

        class PoisonedPostForkList(list):
            def __getitem__(self, idx: Any) -> Any:
                if isinstance(idx, int) and idx >= needed:
                    raise LeakageViolationError(f"Selection accessed post-fork index {idx} >= {needed}!")
                if isinstance(idx, slice):
                    raise LeakageViolationError("Selection sliced full transcript instead of truncate-first indexing!")
                return super().__getitem__(idx)

            def __iter__(self) -> Any:
                raise LeakageViolationError("Selection iterated full transcript past fork point!")

        class PoisonedSelectionRecord(PoisonedPosttestMapping):
            def __getitem__(self, key: Any) -> Any:
                if key == "template_fallback_count":
                    raise LeakageViolationError("Selection accessed whole-dialogue template_fallback_count!")
                return super().__getitem__(key)

            def get(self, key: Any, default: Any = None) -> Any:
                if key == "template_fallback_count":
                    raise LeakageViolationError("Selection called .get('template_fallback_count')!")
                return super().get(key, default)

        raw = _build_synthetic_t078_record(problem_id=pid, rollout_idx=0, transcript=base_tr, spec=self.spec)
        raw_poisoned = PoisonedSelectionRecord(raw)
        raw_poisoned["transcript"] = PoisonedPostForkList(base_tr)
        raw_poisoned["messages"] = PoisonedPostForkList(base_tr)
        # Set whole-dialogue template_fallback_count = 1 in a plain copy for audit verification
        raw_audit = copy.deepcopy(raw)
        raw_audit["template_fallback_count"] = 1

        # Selection MUST succeed without touching post-fork messages or template_fallback_count!
        sel = select_locked_prefixes_v2(
            raw_records=[raw_poisoned],
            problem_text_by_id={pid: "Solve 3x = 9."},
            spec=self.spec,
            tokenizer=self.tok,
            min_prefixes=1,
        )
        self.assertEqual(sel["manifest"]["summary"]["prefixes_selected"], 1)
        self.assertEqual(sel["manifest"]["selected_prefixes"][0]["fork_turn"], st_turn)

        # Global audit channel MUST still catch whole-dialogue template_fallback_count > 0!
        aud = verify_full_dialogue_replay_against_t078(raw_record=raw_audit, spec=self.spec)
        self.assertFalse(aud["ok"])
        self.assertIn("template_fallback_recorded", aud["issues"])

        # Extra A: per-branch empty, truncated (hit_len), parse_failed, generated_sanitized, prefork_sanitized
        pids_e, recs_e = _make_synthetic_logical_records(
            n_problems=4,
            draws=4,
            action_fn=lambda i, p, b, d: "calc_check",
        )
        for r in recs_e:
            if r["branch_id"] == "both_calc" and r["draw_idx"] == 0:
                r["hit_len"] = True
                r["blind_view_sanitized"] = True
                r["prefork_visible_leaks_sanitized"] = 2
            if r["branch_id"] == "mem_calc" and r["draw_idx"] == 1:
                r["is_empty_reply"] = True
            if r["branch_id"] == "mem_concept" and r["draw_idx"] == 2:
                r["parse_failed"] = True
                r["action_label"] = None
        st_e = compute_v2_follow_rate_stats(logical_records=recs_e, expected_prefix_ids=pids_e, n_resamples=200, seed=42)
        self.assertEqual(st_e["branch_summary"]["both_calc"]["truncated_hit_len_count"], 4)
        self.assertEqual(st_e["branch_summary"]["both_calc"]["generated_sanitized_count"], 4)
        self.assertEqual(st_e["branch_summary"]["both_calc"]["prefork_sanitized_slots_count"], 4)
        self.assertEqual(st_e["branch_summary"]["mem_calc"]["empty_reply_count"], 4)
        self.assertEqual(st_e["branch_summary"]["mem_concept"]["parse_failure_count"], 4)
        self.assertEqual(st_e["outcome_totals"]["truncated_hit_len_count"], 4)
        self.assertEqual(st_e["outcome_totals"]["generated_sanitized_count"], 4)


    def test_15_rework2_real_client_paths_judge_teacher_and_seed_probe(self) -> None:
        """Exercise real client paths (NO llm_caller / NO mock_teacher_fn / NO mock_judge_fn):
        verifies Qwen4ActionClassifier._invoke (including getattr(ch, 'finish_reason', None) even
        when finish_reason attribute is absent) AND stage2_v2_runner teacher + seed_probe + judge calls."""
        from training.t083_diagnostic.stage2_v2_runner import _execute_stage2_batch

        judge_calls_seen: list[dict[str, Any]] = []
        teacher_calls_seen: list[dict[str, Any]] = []

        class _FakeMsg:
            def __init__(self, content: str) -> None:
                self.content = content

        class _FakeChatChoice:
            def __init__(self, content: str, include_finish_reason: bool = True) -> None:
                self.message = _FakeMsg(content)
                if include_finish_reason:
                    self.finish_reason = "stop"

        class _FakeChatResp:
            def __init__(self, content: str, include_finish_reason: bool = True) -> None:
                self.choices = [_FakeChatChoice(content, include_finish_reason=include_finish_reason)]

        class _FakeChatCompletions:
            async def create(self, **kwargs: Any) -> Any:
                judge_calls_seen.append(kwargs)
                # Alternate omitting finish_reason attribute to prove getattr(ch, "finish_reason", None) works!
                inc_fin = (len(judge_calls_seen) % 2 == 1)
                u = str(kwargs["messages"][-1]["content"]).lower()
                cand = u.split("### candidate next tutor reply", 1)[-1]
                lbl = "calc_check" if "arithmetic" in cand else "concept_clarify" if "concept" in cand else "advance_derivation"
                return _FakeChatResp(json.dumps({"action": lbl}), include_finish_reason=inc_fin)

        class _FakeJudgeClient:
            def __init__(self) -> None:
                self.chat = types.SimpleNamespace(completions=_FakeChatCompletions())

            async def close(self) -> None:
                return None

        class _FakeUsage:
            def __init__(self, pt: int, ct: int) -> None:
                self.prompt_tokens = pt
                self.completion_tokens = ct

        class _FakeCompChoice:
            def __init__(self, text: str) -> None:
                self.text = text
                self.finish_reason = "stop"

        class _FakeCompResp:
            def __init__(self, model: str, text: str, pt: int, ct: int) -> None:
                self.model = model
                self.choices = [_FakeCompChoice(text)]
                self.usage = _FakeUsage(pt, ct)

        class _FakeTeacherCompletions:
            async def create(self, **kwargs: Any) -> Any:
                teacher_calls_seen.append(kwargs)
                prompt = str(kwargs["prompt"])
                mem_seg = prompt.split("<cs_bsp_memory>", 1)[1].split("</cs_bsp_memory>", 1)[0]
                if "diag=CALC_SLIP" in mem_seg:
                    vis = "Please recheck your arithmetic sign."
                    diag = "CALC_SLIP"
                elif "diag=CONCEPT_GAP" in mem_seg:
                    vis = "Let us clarify this concept definition."
                    diag = "CONCEPT_GAP"
                else:
                    vis = "Let us derive the next algebraic step."
                    diag = "NO_ATTEMPT"
                text = (
                    "[Spine] 1) eq -> 2) ans\n"
                    f"[State] turn=4/10 | step=1/2 | diag={diag} | conf=VERIFIED\n"
                    "[Phase] PHASE_1_ALIGN\n"
                    "[Plan] guide\n"
                    f"</think>\n{vis}"
                )
                return _FakeCompResp(str(kwargs["model"]), text, max(1, len(prompt) // 4), max(1, len(text) // 4))

        class _FakeTeacherClient:
            def __init__(self) -> None:
                self.completions = _FakeTeacherCompletions()

            async def close(self) -> None:
                return None

        # 1. Direct Qwen4ActionClassifier._invoke test (no llm_caller!)
        fake_j = _FakeJudgeClient()
        clf = Qwen4ActionClassifier(client=fake_j, model="qwen4-35b-a3b")
        prep = prepare_teacher_visible_for_blind_judge("think\n</think>\nPlease recheck your arithmetic.")
        r1 = asyncio.run(clf.classify(problem_text="Solve 2x=4.", visible_prefix_turns=[], prepared_reply=prep))
        r2 = asyncio.run(clf.classify(problem_text="Solve 2x=4.", visible_prefix_turns=[], prepared_reply=prep))
        self.assertEqual(r1["action_label"], "calc_check")
        self.assertEqual(r2["action_label"], "calc_check")
        self.assertFalse(r1["tech_failed"])
        self.assertFalse(r2["tech_failed"])
        self.assertEqual(judge_calls_seen[0]["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})

        # 2. Full _execute_stage2_batch real client path (mock_teacher_fn=None, mock_judge_fn=None, run_seed_probe=True)
        tr = _make_7turn_transcript(explicit_open_tag=False)
        rec = _build_synthetic_t078_record(problem_id="p_realcli", rollout_idx=0, transcript=tr, spec=self.spec)
        sel = select_locked_prefixes_v2(
            raw_records=[rec],
            problem_text_by_id={"p_realcli": "Solve 4x = 12."},
            spec=self.spec,
            tokenizer=self.tok,
            min_prefixes=1,
            draws_per_branch=2,
        )
        entry = sel["manifest"]["selected_prefixes"][0]
        aid = entry["anon_prefix_id"]
        pl = sel["selected_payloads"][aid]

        fake_t = _FakeTeacherClient()
        teacher_calls_seen.clear()
        judge_calls_seen.clear()
        with tempfile.TemporaryDirectory() as td:
            res = asyncio.run(
                _execute_stage2_batch(
                    stage_name="stage2_v2_pilot",
                    stage_dir=Path(td),
                    manifest_entries=[entry],
                    payload_by_prefix={aid: pl},
                    problem_texts={"p_realcli": "Solve 4x = 12."},
                    spec=self.spec,
                    tokenizer=self.tok,
                    teacher_clients=[fake_t],
                    judge_client=fake_j,
                    tutor_model_name="tutor-qwen36-27b",
                    judge_model_name="qwen4-35b-a3b",
                    weight_lock_ref="w" * 64,
                    template_lock_ref="t" * 64,
                    t078_source_version="314bdda",
                    draws_per_branch=2,
                    teacher_concurrency=4,
                    judge_concurrency=4,
                    capture_prompt_trace=True,
                    mock_teacher_fn=None,
                    mock_judge_fn=None,
                    run_seed_probe=True,
                )
            )
        self.assertEqual(res["status"], "OK")
        self.assertFalse(res["aborted"])
        self.assertEqual(res["physical_call_stats"]["total_failures"], 0)
        # Teacher called for all physical tasks + 1 seed_probe call!
        self.assertEqual(len(teacher_calls_seen), res["physical_teacher_planned"] + 1)
        self.assertTrue(res["seed_probe"]["same_prompt_same_seed_exact_match"])
        self.assertEqual(len(judge_calls_seen), res["physical_teacher_planned"])
        self.assertTrue(all(c["extra_body"]["skip_special_tokens"] is False for c in teacher_calls_seen))
        self.assertTrue(all(c["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}} for c in judge_calls_seen))

    def test_16_rework2_missing_lock_status_rejected_and_v4_reads_v3_manifest(self) -> None:
        """Inbox #8 乙 items 3 & 4:
        1) Stage 2 rejects manifest with missing/None/empty `lock_status` (`MANIFEST_NOT_OK_STOP`, rc=2).
        2) Current code (kit v4) directly reads a synthetic Stage 1 manifest & payloads produced by frozen kit v3."""
        import os
        import subprocess
        import zipfile

        repo_root = Path(__file__).resolve().parents[2]
        v3_zip = Path(__file__).resolve().parent / "t083-diagnostic-kit-v3.zip"
        if (repo_root / ".git").exists():
            self.assertTrue(v3_zip.is_file(), f"Missing frozen kit v3 in git repo: {v3_zip}")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            if v3_zip.is_file():
                v3_code = tdp / "v3_code"
                with zipfile.ZipFile(v3_zip, "r") as zf:
                    zf.extractall(v3_code)
            else:
                # Standalone unzipped kit-v4 preflight on Pro 5000 (kit zips exclude older zips)
                v3_code = repo_root

            inp = tdp / "t078_6.jsonl"
            probs = tdp / "probs_6.json"
            s1_v3 = tdp / "stage1_from_v3"
            prob_list = []
            with inp.open("w", encoding="utf-8") as fh:
                for i in range(6):
                    pid = f"v3compat_{i:02d}"
                    prob_list.append({"problem_id": pid, "problem": f"Solve 2x + {i} = 10."})
                    tr = _make_7turn_transcript(explicit_open_tag=(i % 2 == 0))
                    rec = _build_synthetic_t078_record(problem_id=pid, rollout_idx=0, transcript=tr, spec=self.spec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            probs.write_text(json.dumps(prob_list, ensure_ascii=False), encoding="utf-8")

            # Run Stage 1 using FROZEN kit v3 code in a clean subprocess!
            proc = subprocess.run(
                [
                    sys.executable, "-B", "-m", "training.t083_diagnostic.inventory_cli",
                    "--protocol", "v2",
                    "--input-jsonl", str(inp),
                    "--problems-file", str(probs),
                    "--output-dir", str(s1_v3),
                    "--expected-t078-run-version", "t078_state_prompt_v1",
                    "--min-prefixes", "5",
                    "--allow-offline-tokenizer",
                ],
                env={**os.environ, "PYTHONPATH": str(v3_code)},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
            self.assertEqual(proc.returncode, 0, f"v3 Stage 1 failed: {proc.stdout}\n{proc.stderr}")
            v3_man_path = s1_v3 / "t083_v2_locked_manifest.json"
            v3_pl_path = s1_v3 / "server_only_v2_prefix_payloads.jsonl"

            # 1) Feed v3-generated manifest directly into current v4 Stage 2 -> MUST succeed!
            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = stage2_cli_main([
                    "--manifest", str(v3_man_path),
                    "--payloads", str(v3_pl_path),
                    "--problems-file", str(probs),
                    "--run-dir", str(tdp / "s2_from_v3"),
                    "--mode", "pilot_then_full",
                    "--min-prefixes", "5",
                    "--calibration-per-branch", "2",
                    "--bootstrap-resamples", "100",
                    "--mock-mode",
                ])
            self.assertEqual(rc_ok, 0, buf_ok.getvalue())
            self.assertIn("status: OK", buf_ok.getvalue())
            self.assertIn("pilot_status: PILOT_PASS", buf_ok.getvalue())

            # 2) Strip / null / empty `lock_status` -> v4 Stage 2 MUST reject (rc=2, MANIFEST_NOT_OK_STOP)!
            for tag, mutator in (
                ("missing", lambda d: d.pop("lock_status", None)),
                ("none", lambda d: d.__setitem__("lock_status", None)),
                ("empty", lambda d: d.__setitem__("lock_status", "")),
            ):
                man_bad = json.loads(v3_man_path.read_text(encoding="utf-8"))
                mutator(man_bad)
                man_bad_path = tdp / f"manifest_bad_{tag}.json"
                man_bad_path.write_text(json.dumps(man_bad), encoding="utf-8")

                buf_no = io.StringIO()
                with redirect_stdout(buf_no):
                    rc_no = stage2_cli_main([
                        "--manifest", str(man_bad_path),
                        "--payloads", str(v3_pl_path),
                        "--problems-file", str(probs),
                        "--run-dir", str(tdp / f"s2_bad_{tag}"),
                        "--min-prefixes", "5",
                        "--mock-mode",
                    ])
                self.assertEqual(rc_no, 2, f"Expected rc=2 for lock_status={tag}")
                self.assertIn("status: MANIFEST_NOT_OK_STOP", buf_no.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
