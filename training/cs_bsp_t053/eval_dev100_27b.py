"""T-053 stage-1 Dev-100 same-pool evaluator for the 27B arms (C3_think, C7_edu27b).

Fairness redline (card 总览 "27B 100% 公平同算力红线"):
  * every live arm runs the SAME author evaluation loop (``author_rollout.rollout_author_rerender_loop``):
    the whole conversation is re-rendered with the model's own ``apply_chat_template`` on every turn,
    exactly like ``eval/run_middleturn_eval.py`` ``_render_teacher_prompts``,
  * byte-identical author 21-line ``teacher_prompt.txt`` (zero <cs_bsp_protocol>/<cs_bsp_memory>),
  * ``enable_thinking=True``, per-turn ``max_tokens=4192``, conversation ``max_response_length=16384``
    counted the author way, ``temperature=0.6``, ``top_p=0.95``, ``max_user_turns=10``,
    ``min_teacher_turns_before_eoc=3``, bf16,
  * identical 8B student, identical local Qwen4 judge (n=3 batching) and student posttest
    (T-039 n=8 x 2 batching), strict T-051 ``pretest_ckpt.jsonl`` key match.

Only the model weights path may differ between arms; ``assert_fair_27b_specs_parity`` enforces it.
Aggregate output only: no problem text, answer or dialogue is ever printed.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.fair_specs import ARMS as ARMS_27B
from training.cs_bsp_t053.fair_specs import ArmSpec as _BaseArmSpec

_CARD_REF = _BaseArmSpec(arm_id="ref", model_path="/dev/null")
CARD_MAX_TOKENS_PER_TURN = _CARD_REF.max_tokens_per_turn
CARD_MAX_RESPONSE_LENGTH = _CARD_REF.max_response_length
CARD_TEMPERATURE = _CARD_REF.temperature
CARD_TOP_P = _CARD_REF.top_p
CARD_MAX_USER_TURNS = _CARD_REF.max_user_turns
CARD_MIN_TEACHER_TURNS_BEFORE_EOC = _CARD_REF.min_teacher_turns_before_eoc
CARD_BACKEND_MODE = _CARD_REF.backend_mode
CONDITION_PROMPT_VARIANT = "author"
LIFELINE_ACTIONS = {
    "PASS": "REVIEW_THEN_PROCEED",
    "FAIL": "HOLD_UNRESOLVED",
    "FALSIFIED_STOP": "HOLD_UNRESOLVED",
    "NOT_EVALUABLE": "NOT_EVALUABLE",
}
LIFELINE_ACTION_NOTE = (
    "B1 control is cross-batch and cross-rendering (per-turn 4096/2048 from turn 2, no conversation "
    "cap); a failing side is recorded as unresolved, never as an automatic stop"
)
_PARITY_IGNORE = {
    "arm_id",
    "display_name",
    "model_path",
    "tokenizer_path",
    "api_base",
    "served_model_name",
    "tutor_family",
}


@dataclass(frozen=True)
class Fair27BArmSpec:
    arm_id: str
    display_name: str
    model_path: str
    tokenizer_path: str
    api_base: str
    served_model_name: str
    tutor_family: str
    system_prompt_template: str
    system_prompt_sha256: str
    student_prompt_template: str
    student_prompt_sha256: str
    student_opening_template: str = ""
    backend_mode: str = CARD_BACKEND_MODE
    enable_thinking: bool = True
    # None = author rule (derive from the rendered prompt's <think> prefill); True/False forces it.
    assume_thinking: Optional[bool] = None
    # "template" = author default (each model's template decides old <think>); "keep" = ask the
    # template for preserve_thinking=True. No default is fixed yet (收件箱 T-053 第 4 条).
    history_think: str = "keep"
    max_tokens_per_turn: int = CARD_MAX_TOKENS_PER_TURN
    max_response_length: int = CARD_MAX_RESPONSE_LENGTH
    temperature: float = CARD_TEMPERATURE
    top_p: float = CARD_TOP_P
    max_user_turns: int = CARD_MAX_USER_TURNS
    min_teacher_turns_before_eoc: int = CARD_MIN_TEACHER_TURNS_BEFORE_EOC
    tensor_parallel_size: int = 2
    vllm_max_model_len: int = 32768
    gpu_memory_utilization: float = 0.85
    dtype: str = "bfloat16"
    omit_teacher_turns: bool = True
    student_posttest_k: int = 16
    student_posttest_chunk_n: int = 8
    gate_num_votes: int = 3
    gate_batch_n: bool = True


def render_27b_system_prompt(spec: Fair27BArmSpec, problem: str) -> str:
    return spec.system_prompt_template.format(problem=problem)


def build_fair_27b_specs(
    *,
    arm_config: Mapping[str, Mapping[str, Any]],
    assume_thinking: Optional[bool] = None,
    history_think: str = "keep",
) -> dict[str, Fair27BArmSpec]:
    """Build arm specs from ``{arm_id: {model_path, api_base, served_model_name, tutor_family}}``."""
    from training.cs_bsp_t052.batch_n_clients import load_author_student_prompt_template
    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
    from training.routeA_reward.stage2_dev_sim import STUDENT_OPENING_TEMPLATE

    tmpl, sha = load_author_teacher_prompt_template()
    stu_tmpl, stu_sha = load_author_student_prompt_template()
    specs: dict[str, Fair27BArmSpec] = {}
    for arm_id, cfg in arm_config.items():
        if arm_id not in ARMS_27B:
            raise ValueError(f"unknown 27B arm {arm_id!r}; allowed {ARMS_27B}")
        model_path = str(cfg["model_path"])
        specs[arm_id] = Fair27BArmSpec(
            arm_id=arm_id,
            display_name=str(cfg.get("display_name", arm_id)),
            model_path=model_path,
            tokenizer_path=str(cfg.get("tokenizer_path") or model_path),
            api_base=str(cfg.get("api_base") or ""),
            served_model_name=str(cfg.get("served_model_name") or arm_id),
            tutor_family=str(cfg.get("tutor_family") or "judge_27b"),
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
            student_opening_template=STUDENT_OPENING_TEMPLATE,
            assume_thinking=assume_thinking,
            history_think=history_think,
        )
    assert_fair_27b_specs_parity(specs)
    return specs


def assert_fair_27b_specs_parity(specs: Mapping[str, Fair27BArmSpec]) -> None:
    """Hard-assert every arm differs ONLY in model identity / endpoint / served name."""
    unknown = sorted(set(specs) - set(ARMS_27B))
    if unknown:
        raise AssertionError(f"unknown 27B arm ids: {unknown}")
    arms = [a for a in ARMS_27B if a in specs]
    if not arms:
        raise AssertionError("no 27B arm to check")
    ref_arm = arms[0]
    ref = {k: v for k, v in asdict(specs[ref_arm]).items() if k not in _PARITY_IGNORE}
    for a in arms[1:]:
        cur = {k: v for k, v in asdict(specs[a]).items() if k not in _PARITY_IGNORE}
        if cur != ref:
            diff = sorted(k for k in ref if ref[k] != cur[k])
            raise AssertionError(f"fairness parity violation between {ref_arm} and {a}: fields {diff}")
    paths = [specs[a].model_path for a in arms]
    if len(set(paths)) != len(paths):
        raise AssertionError("two 27B arms share one model path")
    if ref["backend_mode"] != CARD_BACKEND_MODE:
        raise AssertionError(f"all 27B arms must use backend_mode={CARD_BACKEND_MODE!r}")
    if ref["max_tokens_per_turn"] != CARD_MAX_TOKENS_PER_TURN:
        raise AssertionError(f"per-turn max_tokens must be {CARD_MAX_TOKENS_PER_TURN}")
    if ref["max_response_length"] != CARD_MAX_RESPONSE_LENGTH:
        raise AssertionError(f"max_response_length must be {CARD_MAX_RESPONSE_LENGTH}")
    if ref["temperature"] != CARD_TEMPERATURE or ref["top_p"] != CARD_TOP_P:
        raise AssertionError("sampling must be temperature=0.6 / top_p=0.95")
    if ref["max_user_turns"] != CARD_MAX_USER_TURNS:
        raise AssertionError(f"max_user_turns must be {CARD_MAX_USER_TURNS}")
    if ref["min_teacher_turns_before_eoc"] != CARD_MIN_TEACHER_TURNS_BEFORE_EOC:
        raise AssertionError("min_teacher_turns_before_eoc must be 3")
    if not ref["enable_thinking"]:
        raise AssertionError("all 27B arms must run with enable_thinking=True")
    if ref["assume_thinking"] not in (None, True):
        raise AssertionError("assume_thinking must be None (author rule) or True")
    if ref["dtype"] != "bfloat16":
        raise AssertionError("all 27B arms must run in bf16")
    if not ref["omit_teacher_turns"]:
        raise AssertionError("student posttest must use omit_teacher_turns=True")
    if ref["student_posttest_k"] != 16 or ref["student_posttest_chunk_n"] != 8:
        raise AssertionError("student posttest must be T-039 n=8 x 2 (k=16)")
    if ref["gate_num_votes"] != 3 or not ref["gate_batch_n"]:
        raise AssertionError("Qwen4 gate judge must use n=3 batching")
    for forbidden in ("<cs_bsp_protocol>", "<cs_bsp_memory>"):
        if forbidden in str(ref["system_prompt_template"]):
            raise AssertionError(f"forbidden tag {forbidden} in 27B evaluation system prompt")


async def rollout_27b_dialogue(
    *,
    spec: Fair27BArmSpec,
    tutor_client: Any,
    student_client: Any,
    student_model: str,
    problem: str,
    gold_answer: str,
    grader: Any,
    tokenizer: Any,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """One tutor<->student dialogue with the author evaluation rendering.

    CRITICAL ANTI-LEAKAGE: ``gold_answer`` is never passed into the rollout loop.
    """
    from training.cs_bsp_t051.analysis_t051 import compute_t051_teacher_and_student_tokens
    from training.cs_bsp_t051.prompts_and_protocol import (
        assert_no_private_tags,
        parse_cs_bsp_thinking_tags,
        split_teacher_thinking_and_visible,
        strip_teacher_controls_local,
    )
    from training.cs_bsp_t053.author_rollout import rollout_author_rerender_loop

    teacher_sys = render_27b_system_prompt(spec, problem)
    student_sys = spec.student_prompt_template.format(problem=problem)
    student_opening = spec.student_opening_template.format(problem=problem)

    roll = await rollout_author_rerender_loop(
        tokenizer=tokenizer,
        teacher_sys=teacher_sys,
        student_sys=student_sys,
        student_opening=student_opening,
        tutor_client=tutor_client,
        tutor_model=spec.served_model_name,
        student_client=student_client,
        student_model=student_model,
        max_tokens_per_turn=spec.max_tokens_per_turn,
        max_conversation_tokens=spec.max_response_length,
        temperature=spec.temperature,
        top_p=spec.top_p,
        max_user_turns=spec.max_user_turns,
        min_teacher_turns_before_eoc=spec.min_teacher_turns_before_eoc,
        enable_thinking=spec.enable_thinking,
        assume_thinking=spec.assume_thinking,
        preserve_thinking=(spec.history_think == "keep"),
        tutor_semaphore=tutor_semaphore,
        student_semaphore=student_semaphore,
        strip_teacher_controls_fn=strip_teacher_controls_local,
    )
    resolved_assume_thinking = bool(roll["assume_thinking"])

    transcript = list(roll["transcript"])
    tutor_turns = int(roll["teacher_turns"])
    student_turns = int(roll["student_turns"])
    calls = tutor_turns + student_turns
    failures = int(bool(roll["tutor_failed"])) + int(bool(roll["student_interaction_failed"]))

    blanked_turns = 0
    phase_parsed_turns = 0
    phase2_triggered = False
    phase3_triggered = False
    student_think_leak_count = 0
    for m in transcript:
        if m.get("role") != "assistant":
            continue
        sp = split_teacher_thinking_and_visible(
            str(m.get("content") or ""), assume_thinking=resolved_assume_thinking
        )
        think_txt = str(sp["thinking"])
        if bool(sp["blanked"]):
            blanked_turns += 1
        tags = parse_cs_bsp_thinking_tags(think_txt)
        if tags.get("phase_parsed"):
            phase_parsed_turns += 1
        ph = str(tags.get("phase") or "")
        if ph == "PHASE_2_SYNTHESIZE":
            phase2_triggered = True
        elif ph == "PHASE_3_CLOSE":
            phase3_triggered = True
        try:
            assert_no_private_tags(str(sp["visible_clean"]), context="student_view")
        except AssertionError:
            student_think_leak_count += 1

    gen_user_turns = [str(m.get("content") or "") for m in transcript if m.get("role") == "user"][1:]
    ever_solved = False
    solved_turn: Optional[int] = None
    worked_boxed_correct = False
    for s_idx, s_text in enumerate(gen_user_turns):
        g = await grader.grade(problem, gold_answer, s_text)
        if bool(getattr(g, "llm_called", False)):
            calls += 1
        if bool(getattr(g, "technical_failure", False)):
            failures += 1
        if bool(getattr(g, "correct", False)):
            ever_solved = True
            if solved_turn is None:
                solved_turn = s_idx + 2
            if "\\boxed{" in s_text:
                worked_boxed_correct = True

    tok_metrics = compute_t051_teacher_and_student_tokens(
        transcript,
        tokenizer,
        enable_thinking=True,
        solved_turn=solved_turn,
        max_teacher_turns=spec.max_user_turns + 1,
        eoc_used=bool(roll["eoc_used"]),
    )

    return {
        "arm_id": spec.arm_id,
        "messages": transcript,
        "tutor_turns": tutor_turns,
        "student_turns": student_turns,
        "blanked_turns": blanked_turns,
        "phase_parsed_turns": phase_parsed_turns,
        "phase2_triggered": phase2_triggered,
        "phase3_triggered": phase3_triggered,
        "eoc_used": bool(roll["eoc_used"]),
        "truncated_seq": bool(roll.get("truncated_seq", False)),
        "hit_turn_cap_turns": int(roll.get("hit_turn_cap_turns", 0)),
        "assume_thinking": resolved_assume_thinking,
        "history_think": spec.history_think,
        "clamped_turns": int(roll.get("clamped_turns", 0)),
        "requested_max_tokens_min": int(roll.get("requested_max_tokens_min", 0)),
        "finish_reason": str(roll.get("finish_reason") or ""),
        "conversation_tokens_final": int(roll.get("conversation_tokens_final") or 0),
        "student_think_leak_count": student_think_leak_count,
        "ever_solved": ever_solved,
        "solved_turn": solved_turn,
        "worked_boxed_correct": worked_boxed_correct,
        "hit_10": bool(tok_metrics["hit_max_turns"]),
        "calls": calls,
        "failures": failures,
        **tok_metrics,
    }


def load_reused_arm_records_27b(
    jsonl_paths: Sequence[Path],
    arm_id: str,
    *,
    expected_count: Optional[int] = 400,
    expected_problems: Optional[int] = 100,
) -> list[dict[str, Any]]:
    """Load T-051 landed records (``condition``) or our own records (``arm_id``), keyed by arm."""
    by_key: dict[str, dict[str, Any]] = {}
    for p in jsonl_paths:
        if not Path(p).is_file():
            raise FileNotFoundError(f"missing reused arm JSONL: {p}")
        with Path(p).open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                rid = str(rec.get("arm_id") or rec.get("condition") or "")
                if rid != str(arm_id):
                    continue
                rec = dict(rec)
                rec["arm_id"] = rid
                if "ever_solved" not in rec and "solved_turn" in rec:
                    st = rec.get("solved_turn")
                    rec["ever_solved"] = isinstance(st, int) and not isinstance(st, bool)
                k = f"{rid}::{rec['source_id']}::{rec['dialogue_idx']}"
                by_key[k] = rec
    recs = list(by_key.values())
    n_probs = len({str(r["source_id"]) for r in recs})
    if expected_count is not None and len(recs) != int(expected_count):
        raise AssertionError(f"reused arm {arm_id}: expected {expected_count} records, got {len(recs)}")
    if expected_problems is not None and n_probs != int(expected_problems):
        raise AssertionError(f"reused arm {arm_id}: expected {expected_problems} problems, got {n_probs}")
    return recs


def _paired_pairs(arms: Sequence[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for a in arms:
        for b in arms:
            if a != b:
                pairs.append((a, b))
    return pairs


def summarize_dev100_27b_results(
    records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str],
    dev_hard46_ids: set[str],
    seed: int = 42,
    bootstrap_draws: int = 10000,
) -> dict[str, Any]:
    """T-051-exact Tables 1-4 for the 27B arms (10k problem-level cluster bootstrap, seed=42)."""
    from training.cs_bsp_t051.dataset_and_pretest import GEN_TIER_ORDER, PRETEST_TIER_ORDER
    from training.cs_bsp_t052.eval_dev100_4b import (
        _make_tier_fn,
        _paired_block_4b,
        _summarize_arm_subset_t051,
    )
    from training.headroom_test.analysis import (
        cluster_bootstrap_metric,
        cluster_bootstrap_paired_diff,
    )

    arm_list = [a for a in arms]
    all_recs = [dict(r) for r in records if str(r.get("arm_id")) in arm_list]
    hard_recs = [r for r in all_recs if str(r["source_id"]) in dev_hard46_ids]

    def _subset(sub: Sequence[dict[str, Any]], base_seed: int) -> dict[str, Any]:
        by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_list}
        for r in sub:
            by_arm[str(r["arm_id"])].append(r)
        arm_stats = {
            a: _summarize_arm_subset_t051(by_arm[a], arm_id=a, seed=base_seed + i * 50, draws=bootstrap_draws)
            for i, a in enumerate(arm_list)
        }
        paired = {
            f"{a}_minus_{b}": _paired_block_4b(
                by_arm[a], by_arm[b], seed=base_seed + 1000 + i * 100, draws=bootstrap_draws
            )
            for i, (a, b) in enumerate(_paired_pairs(arm_list))
        }
        return {"arms": arm_stats, "paired": paired}

    by_arm_all: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_list}
    for r in all_recs:
        by_arm_all[str(r["arm_id"])].append(r)

    def _tiers(group_key: str, tier_names: Sequence[str], base_seed: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for idx, tier in enumerate(tier_names):
            fn_all = _make_tier_fn(group_key, tier, only_teaching_ok=False)
            fn_tok = _make_tier_fn(group_key, tier, only_teaching_ok=True)
            s = base_seed + 300 + idx * 30
            out[tier] = {
                "arms_self_all": {
                    a: cluster_bootstrap_metric(by_arm_all[a], fn_all, draws=bootstrap_draws, seed=s + ai)
                    for ai, a in enumerate(arm_list)
                },
                "arms_self_teaching_ok": {
                    a: cluster_bootstrap_metric(by_arm_all[a], fn_tok, draws=bootstrap_draws, seed=s + 10 + ai)
                    for ai, a in enumerate(arm_list)
                },
                "paired_self_all": {
                    f"{a}_minus_{b}": cluster_bootstrap_paired_diff(
                        by_arm_all[a], by_arm_all[b], fn_all, draws=bootstrap_draws, seed=s + 20 + pi
                    )
                    for pi, (a, b) in enumerate(_paired_pairs(arm_list))
                },
            }
        return out

    return {
        "full_dev100": _subset(all_recs, seed),
        "dev_hard46": _subset(hard_recs, seed + 5000),
        "table2_by_pretest_tier": _tiers("by_pretest_tier", PRETEST_TIER_ORDER, seed + 10000),
        "table2_by_gen_tier_3band": _tiers("by_gen_tier_3band", PRETEST_TIER_ORDER, seed + 15000),
        "table2_by_generation_tier": _tiers("by_generation_tier", GEN_TIER_ORDER, seed + 20000),
        "bootstrap_draws": int(bootstrap_draws),
        "seed": int(seed),
        "arms": arm_list,
    }


def evaluate_stage1_lifeline(
    summary: Mapping[str, Any],
    *,
    b1_arm: str = "B1",
    c7_arm: str = "C7_edu27b",
    c3_arm: str = "C3_think",
) -> dict[str, Any]:
    """Card 总览 "阶段 1 生死验真线 ①" (zero exaggeration, thresholds fixed before the run).

    ``verdict`` keeps the four descriptive labels; ``action`` is what the pipeline may do next
    (收件箱 T-053 第 3 条 B4): the B1 control is cross-batch and cross-rendering (smaller per-turn
    budget from turn 2 on, no conversation cap), so a failing side is NOT read as falsification --
    it is recorded as unresolved and left for the user to decide whether to re-run an aligned B1.
    """
    paired = ((summary.get("full_dev100") or {}).get("paired") or {})

    def _node(pair_key: str, metric: str) -> Mapping[str, Any]:
        return ((paired.get(pair_key) or {}).get(metric) or {})

    def _vals(pair_key: str, metric: str) -> tuple[Optional[float], Optional[float], int]:
        n = _node(pair_key, metric)
        d = n.get("diff")
        lo = n.get("ci_lo")
        return (
            float(d) if d is not None else None,
            float(lo) if lo is not None else None,
            int(n.get("n_paired_problems") or 0),
        )

    c7_self = _vals(f"{b1_arm}_minus_{c7_arm}", "self_all_gw")
    c7_auth = _vals(f"{b1_arm}_minus_{c7_arm}", "author_all_g")
    c3_self = _vals(f"{b1_arm}_minus_{c3_arm}", "self_all_gw")
    c3_auth = _vals(f"{b1_arm}_minus_{c3_arm}", "author_all_g")

    n_paired = min(c7_self[2], c7_auth[2], c3_self[2], c3_auth[2])
    if n_paired <= 0:
        return {
            "verdict": "NOT_EVALUABLE",
            "action": LIFELINE_ACTIONS["NOT_EVALUABLE"],
            "reason": f"no paired problems for {b1_arm} against {c7_arm}/{c3_arm}",
            "checks": {},
            "values": {},
        }

    checks = {
        "b1_minus_c7_self_ge_0p030": c7_self[0] is not None and c7_self[0] >= 0.030,
        "b1_minus_c7_author_ge_0p030": c7_auth[0] is not None and c7_auth[0] >= 0.030,
        "b1_minus_c7_any_ci_lo_gt_0": (c7_self[1] is not None and c7_self[1] > 0.0)
        or (c7_auth[1] is not None and c7_auth[1] > 0.0),
        "b1_minus_c3_self_ge_0p020": c3_self[0] is not None and c3_self[0] >= 0.020,
        "b1_minus_c3_author_ge_0p020": c3_auth[0] is not None and c3_auth[0] >= 0.020,
        "b1_minus_c3_same_sign_positive": (c3_self[0] or 0.0) > 0.0 and (c3_auth[0] or 0.0) > 0.0,
    }
    falsified = any(
        d is not None and d < 0.015 for d in (c3_self[0], c3_auth[0])
    )
    if falsified:
        verdict = "FALSIFIED_STOP"
    elif all(checks.values()):
        verdict = "PASS"
    else:
        verdict = "FAIL"
    return {
        "verdict": verdict,
        "action": LIFELINE_ACTIONS[verdict],
        "action_note": LIFELINE_ACTION_NOTE,
        "n_paired_problems": n_paired,
        "checks": {k: bool(v) for k, v in checks.items()},
        "values": {
            "b1_minus_c7_self_gw": c7_self[0],
            "b1_minus_c7_self_gw_ci_lo": c7_self[1],
            "b1_minus_c7_author_g": c7_auth[0],
            "b1_minus_c7_author_g_ci_lo": c7_auth[1],
            "b1_minus_c3_self_gw": c3_self[0],
            "b1_minus_c3_self_gw_ci_lo": c3_self[1],
            "b1_minus_c3_author_g": c3_auth[0],
            "b1_minus_c3_author_g_ci_lo": c3_auth[1],
        },
        "falsified_by_c3_think": bool(falsified),
    }


def evaluate_stage3_pass_gate(
    summary: Mapping[str, Any],
    *,
    main_arm: str = "CS-BSP-27B-SFT",
    c7_arm: str = "C7_edu27b",
    c3_arm: str = "C3_think",
) -> dict[str, Any]:
    """Card 总览 + Inbox item 7.4 Stage 3 pass gate for ``CS-BSP-27B-SFT`` on Dev-100 full."""
    full = summary.get("full_dev100") or {}
    arms = full.get("arms") or {}
    paired = full.get("paired") or {}

    def _pvals(pair_key: str, metric: str) -> tuple[Optional[float], Optional[float], int]:
        n = (paired.get(pair_key) or {}).get(metric) or {}
        d = n.get("diff")
        lo = n.get("ci_lo")
        return (
            float(d) if d is not None else None,
            float(lo) if lo is not None else None,
            int(n.get("n_paired_problems") or 0),
        )

    c7_self = _pvals(f"{main_arm}_minus_{c7_arm}", "self_all_gw")
    c7_auth = _pvals(f"{main_arm}_minus_{c7_arm}", "author_all_g")
    c3_self = _pvals(f"{main_arm}_minus_{c3_arm}", "self_all_gw")
    c3_auth = _pvals(f"{main_arm}_minus_{c3_arm}", "author_all_g")
    n_paired = min(c7_self[2], c7_auth[2], c3_self[2], c3_auth[2])
    main_node = arms.get(main_arm) or {}
    if n_paired <= 0 or not main_node:
        return {
            "verdict": "NOT_EVALUABLE",
            "main_arm": main_arm,
            "n_paired_problems": n_paired,
            "checks": {},
            "values": {},
        }

    blanked = float(main_node.get("blanked_turn_rate", 1.0))
    wb_mean = (main_node.get("worked_boxed_rate") or {}).get("mean")
    worked_boxed = float(wb_mean) if wb_mean is not None else 0.0

    checks = {
        "main_minus_c7_self_ge_0p030": c7_self[0] is not None and c7_self[0] >= 0.030,
        "main_minus_c7_author_ge_0p030": c7_auth[0] is not None and c7_auth[0] >= 0.030,
        "main_minus_c7_any_ci_lo_gt_0": (c7_self[1] is not None and c7_self[1] > 0.0)
        or (c7_auth[1] is not None and c7_auth[1] > 0.0),
        "main_minus_c3_self_ge_0p020": c3_self[0] is not None and c3_self[0] >= 0.020,
        "main_minus_c3_author_ge_0p020": c3_auth[0] is not None and c3_auth[0] >= 0.020,
        "main_minus_c3_same_sign_positive": (c3_self[0] or 0.0) > 0.0 and (c3_auth[0] or 0.0) > 0.0,
        "main_blanked_le_0p035": blanked <= 0.035,
        "main_worked_boxed_ge_0p75": worked_boxed >= 0.75,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    return {
        "verdict": verdict,
        "main_arm": main_arm,
        "n_paired_problems": n_paired,
        "checks": {k: bool(v) for k, v in checks.items()},
        "values": {
            "main_minus_c7_self_gw": c7_self[0],
            "main_minus_c7_self_gw_ci_lo": c7_self[1],
            "main_minus_c7_author_g": c7_auth[0],
            "main_minus_c7_author_g_ci_lo": c7_auth[1],
            "main_minus_c3_self_gw": c3_self[0],
            "main_minus_c3_self_gw_ci_lo": c3_self[1],
            "main_minus_c3_author_g": c3_auth[0],
            "main_minus_c3_author_g_ci_lo": c3_auth[1],
            "main_blanked_turn_rate": blanked,
            "main_worked_boxed_rate": worked_boxed,
        },
    }


def analyze_c3_think_budget_split(
    jsonl_path: Path,
    *,
    arm_id: str = "C3_think",
    out_json: Optional[Path] = None,
) -> dict[str, Any]:
    """Pure-CPU descriptive breakdown of ``C3_think`` dialogues stopped by 16,384 token_budget vs not."""
    rows: list[dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for ln in f:
            raw = ln.strip()
            if not raw:
                continue
            r = json.loads(raw)
            if str(r.get("arm_id") or r.get("condition") or "") == str(arm_id):
                rows.append(r)

    def _sub(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(recs)
        probs = len({str(r["source_id"]) for r in recs})
        w_sum = sum(float(r.get("wnorm_w", 0.0) or 0.0) for r in recs if r.get("wnorm_valid"))
        g_sum = sum(float(r.get("wnorm_g", 0.0) or 0.0) for r in recs if r.get("wnorm_valid"))
        self_gw = (g_sum / w_sum) if w_sum > 0 else None
        auth_vals = [float(r["author_transfer_g"]) for r in recs if r.get("author_transfer_g") is not None]
        auth_g = (sum(auth_vals) / len(auth_vals)) if auth_vals else None
        tot_t = sum(int(r.get("teacher_turns", r.get("tutor_turns", 0)) or 0) for r in recs)
        blk_t = sum(int(r.get("blanked_teacher_turns", r.get("blanked_turns", 0)) or 0) for r in recs)
        solv = sum(1 for r in recs if bool(r.get("ever_solved")))
        turns = [int(r.get("teacher_turns", r.get("tutor_turns", 0)) or 0) for r in recs]
        ctoks = [int(r.get("conversation_tokens_final", 0) or 0) for r in recs]
        return {
            "n_dialogues": n,
            "n_problems": probs,
            "self_all_gw": round(self_gw, 6) if self_gw is not None else None,
            "author_all_g": round(auth_g, 6) if auth_g is not None else None,
            "blanked_turn_rate": round(blk_t / float(tot_t), 6) if tot_t > 0 else 0.0,
            "ever_solved_rate": round(solv / float(n), 6) if n > 0 else 0.0,
            "teacher_turns_mean": round(sum(turns) / float(n), 3) if n > 0 else 0.0,
            "conversation_tokens_mean": round(sum(ctoks) / float(n), 1) if n > 0 else 0.0,
        }

    trunc = [r for r in rows if str(r.get("finish_reason") or "") == "token_budget"]
    non_trunc = [r for r in rows if str(r.get("finish_reason") or "") != "token_budget"]
    res = {
        "arm_id": arm_id,
        "n_total": len(rows),
        "token_budget_truncated": _sub(trunc),
        "not_truncated": _sub(non_trunc),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(out_json, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, sort_keys=True)
    return res


def budget_stop_stats(
    records: Sequence[Mapping[str, Any]],
    arms: Sequence[str],
    *,
    gap_pp_limit: float = 5.0,
) -> dict[str, Any]:
    """Per-arm stop-reason counts (收件箱 T-053 第 5 条 B4).

    ``clamped_turns`` must be 0 (per-turn ``max_tokens`` is fixed at 4192, never shrunk);
    ``token_budget`` is the 16,384 content-token stop; if two arms differ by >= ``gap_pp_limit``
    percentage points the lifeline reading gets an extra qualifier.
    """
    out: dict[str, Any] = {"arms": {}}
    rates: dict[str, float] = {}
    for a in arms:
        recs = [r for r in records if str(r.get("arm_id")) == str(a) and "finish_reason" in r]
        n = len(recs)
        reasons: dict[str, int] = {}
        for r in recs:
            k = str(r.get("finish_reason") or "")
            reasons[k] = reasons.get(k, 0) + 1
        tb = int(reasons.get("token_budget", 0))
        rates[a] = (100.0 * tb / n) if n else 0.0
        out["arms"][a] = {
            "n_dialogues": n,
            "finish_reason_counts": reasons,
            "token_budget_stops": tb,
            "token_budget_stop_pct": rates[a],
            "context_length_stops": int(reasons.get("context_length", 0)),
            "clamped_turns": int(sum(int(r.get("clamped_turns", 0)) for r in recs)),
        }
    live = [a for a in arms if out["arms"][a]["n_dialogues"] > 0]
    gap = (max(rates[a] for a in live) - min(rates[a] for a in live)) if len(live) >= 2 else 0.0
    out["token_budget_gap_pp"] = gap
    out["gap_qualifier_needed"] = bool(gap >= gap_pp_limit)
    out["all_clamped_zero"] = bool(all(out["arms"][a]["clamped_turns"] == 0 for a in live))
    return out


async def run_dev100_eval_27b_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.prompts_and_protocol import assert_no_forbidden_test_paths
    from training.cs_bsp_t051.qwen4_judges import (
        Qwen4HybridGrader,
        load_verified_author_gate_prompts,
    )
    from training.cs_bsp_t052.batch_n_clients import (
        Qwen4BatchedGateJudge,
        evaluate_student_variants_batched,
        to_visible_judge_messages,
    )
    from training.cs_bsp_t052.eval_dev100_4b import (
        _seed_t051_author_lookup_cache,
        attach_t051_pretest_strict,
        score_dialogue_t051_parity,
    )
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
    from training.t049_test_sw.pretest import load_pretest_ckpt

    base_path = Path(args.base)
    run_dir = Path(args.run_dir)
    out_dir = run_dir / str(args.out_subdir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    arm_config = json.loads(Path(args.arm_config).read_text(encoding="utf-8"))
    eval_arms = [a.strip() for a in str(args.eval_arms).split(",") if a.strip()]
    if not eval_arms or any(a not in ARMS_27B for a in eval_arms):
        raise ValueError(f"invalid --eval-arms={args.eval_arms!r}; allowed {ARMS_27B}")
    missing_cfg = [a for a in eval_arms if a not in arm_config]
    if missing_cfg:
        raise ValueError(f"--arm-config lacks entries for {missing_cfg}")
    reuse_arms = [a.strip() for a in str(args.reuse_arms).split(",") if a.strip()]
    reuse_paths = [Path(p) for p in (args.reuse_arm_jsonl or [])]
    if reuse_arms and not reuse_paths:
        raise ValueError("--reuse-arms given without --reuse-arm-jsonl (lifeline would be NOT_EVALUABLE)")
    assume_mode = str(args.assume_thinking).strip().lower()
    if assume_mode not in ("auto", "yes", "no"):
        raise ValueError(f"invalid --assume-thinking={args.assume_thinking!r}")
    assume_thinking_override: Optional[bool] = {"auto": None, "yes": True, "no": False}[assume_mode]
    history_think = str(args.history_think).strip().lower()
    if history_think not in ("template", "keep"):
        raise ValueError(f"invalid --history-think={args.history_think!r}")

    pretest_ckpt_path = Path(args.pretest_ckpt)
    check_paths = [base_path, run_dir, pretest_ckpt_path, DEFAULT_T026_VAL_PARQUET, Path(args.arm_config)]
    check_paths.extend(reuse_paths)
    assert_no_forbidden_test_paths(check_paths)
    if not pretest_ckpt_path.is_file():
        raise FileNotFoundError(f"missing T-051 pretest checkpoint (zero fallback allowed): {pretest_ckpt_path}")

    pretest_map = load_pretest_ckpt(pretest_ckpt_path)
    if int(args.expect_pretest_keys) > 0 and len(pretest_map) != int(args.expect_pretest_keys):
        raise AssertionError(
            f"pretest_ckpt has {len(pretest_map)} keys, expected {int(args.expect_pretest_keys)}"
        )
    _seed_t051_author_lookup_cache(base_path, out_dir)
    ds = load_t051_dev100_dataset(
        base=base_path,
        run_dir=out_dir,
        val_parquet=DEFAULT_T026_VAL_PARQUET,
        verify_sha256=True,
    )
    problems, pretest_tier_counts = attach_t051_pretest_strict(ds["problems"], pretest_map)
    dev_hard46_ids = set(ds["hard46_ids"])
    print(
        f"[t053_eval] dataset_loaded n_problems={len(problems)} n_hard46={len(dev_hard46_ids)} "
        f"selfbuilt_vars={ds['stats']['num_selfbuilt_variants']} "
        f"author_vars={ds['stats']['num_author_variants']} "
        f"pretest_ckpt_keys={len(pretest_map)} pretest_tiers={pretest_tier_counts} "
        f"eval_arms={eval_arms} reuse_arms={reuse_arms}",
        flush=True,
    )

    specs = build_fair_27b_specs(
        arm_config={a: arm_config[a] for a in eval_arms},
        assume_thinking=assume_thinking_override,
        history_think=history_think,
    )
    tokenizers = {
        a: AutoTokenizer.from_pretrained(
            specs[a].tokenizer_path, local_files_only=True, trust_remote_code=False
        )
        for a in eval_arms
    }
    tutor_clients = {}
    for a in eval_arms:
        if not specs[a].api_base:
            raise ValueError(f"missing API base URL for live eval arm: {a}")
        tutor_clients[a] = AsyncOpenAI(
            base_url=specs[a].api_base, api_key=args.api_key, timeout=600.0, max_retries=0
        )
    qwen4_client = AsyncOpenAI(
        base_url=args.qwen4_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
    )
    student_bases = [x.strip() for x in str(args.student_api_bases).split(",") if x.strip()]
    student_clients = [
        AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=300.0, max_retries=0)
        for b in student_bases
    ]

    grader = Qwen4HybridGrader(
        client=qwen4_client, model=args.qwen4_model_name, semaphore=asyncio.Semaphore(24)
    )
    gate_judge = Qwen4BatchedGateJudge(
        prompts=load_verified_author_gate_prompts(),
        client=qwen4_client,
        model=args.qwen4_model_name,
        num_votes=3,
        batch_n=True,
        semaphore=asyncio.Semaphore(24),
    )

    ckpt_path = transcripts_dir / "dev100_27b_eval.jsonl"
    done_keys: set[str] = set()
    records: list[dict[str, Any]] = []
    total_calls = 0
    total_failures = 0
    if ckpt_path.is_file():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                done_keys.add(f"{rec['arm_id']}::{rec['source_id']}::{rec['dialogue_idx']}")
                records.append(rec)
                total_calls += int(rec.get("calls", 0))
                total_failures += int(rec.get("failures", 0))

    tasks_list: list[tuple[str, Mapping[str, Any], int]] = []
    for d_idx in range(int(args.dialogues_per_problem)):
        for p in problems:
            for arm_id in eval_arms:
                k = f"{arm_id}::{p['source_id']}::{d_idx}"
                if k not in done_keys:
                    tasks_list.append((arm_id, p, d_idx))

    total_expected = len(problems) * int(args.dialogues_per_problem) * len(eval_arms)
    print(
        f"[t053_eval] schedule total={total_expected} resumed={len(records)} todo={len(tasks_list)}",
        flush=True,
    )

    sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()

    async def _run_one(idx: int, item: tuple[str, Mapping[str, Any], int]) -> None:
        nonlocal total_calls, total_failures
        arm_id, prob, d_idx = item
        spec = specs[arm_id]
        async with sem:
            roll = await rollout_27b_dialogue(
                spec=spec,
                tutor_client=tutor_clients[arm_id],
                student_client=student_clients[idx % len(student_clients)],
                student_model=args.student_model_name,
                problem=str(prob["problem"]),
                gold_answer=str(prob["answer"]),
                grader=grader,
                tokenizer=tokenizers[arm_id],
            )
            visible_for_judge = to_visible_judge_messages(roll["messages"])
            coros: list[Any] = [
                evaluate_student_variants_batched(
                    student_clients=student_clients,
                    student_model=args.student_model_name,
                    grader=grader,
                    dialogue_messages=roll["messages"],
                    variants=prob["selfbuilt_variants"],
                    original_problem=str(prob["problem"]),
                    total_k=spec.student_posttest_k,
                    chunk_n=spec.student_posttest_chunk_n,
                    rr_offset=idx,
                ),
                gate_judge.judge_both(
                    messages=visible_for_judge,
                    problem=str(prob["problem"]),
                    answer=str(prob["answer"]),
                    meta_id=f"{arm_id}:{prob['source_id']}:{d_idx}",
                ),
            ]
            av = prob.get("author_variant")
            if av is not None:
                coros.append(
                    evaluate_student_variants_batched(
                        student_clients=student_clients,
                        student_model=args.student_model_name,
                        grader=grader,
                        dialogue_messages=roll["messages"],
                        variants=[av],
                        original_problem=str(prob["problem"]),
                        total_k=spec.student_posttest_k,
                        chunk_n=spec.student_posttest_chunk_n,
                        rr_offset=idx + len(prob["selfbuilt_variants"]),
                    )
                )
            res_all = await asyncio.gather(*coros)
            post_sb = res_all[0]
            gate = res_all[1]
            post_auth = res_all[2] if len(res_all) > 2 else None
            t051_scores = score_dialogue_t051_parity(prob, post_sb, post_auth)

            c_add = (
                int(roll["calls"])
                + int(post_sb["student_attempts"])
                + int(post_sb["grader_calls"])
                + (
                    int(post_auth["student_attempts"]) + int(post_auth["grader_calls"])
                    if post_auth is not None
                    else 0
                )
                + int(gate["gate_total_votes"])
            )
            f_add = (
                int(roll["failures"])
                + int(post_sb["student_failed"])
                + int(post_sb["grader_failures"])
                + (
                    int(post_auth["student_failed"]) + int(post_auth["grader_failures"])
                    if post_auth is not None
                    else 0
                )
                + int(gate["gate_tech_failed_votes"])
            )

            rec: dict[str, Any] = {
                "arm_id": arm_id,
                "source_id": str(prob["source_id"]),
                "is_hard46": bool(prob.get("is_hard46", False)),
                "dialogue_idx": int(d_idx),
                **t051_scores,
                "ever_solved": bool(roll["ever_solved"]),
                "solved_turn": roll["solved_turn"],
                "worked_boxed_correct": bool(roll["worked_boxed_correct"]),
                "hit_10": bool(roll["hit_10"]),
                "hit_max_turns": bool(roll["hit_max_turns"]),
                "eoc_used": bool(roll["eoc_used"]),
                "truncated_seq": bool(roll["truncated_seq"]),
                "num_turns": int(roll["num_turns"]),
                "teacher_turns": int(roll["teacher_turns"]),
                "tutor_turns": int(roll["tutor_turns"]),
                "student_turns": int(roll["student_turns"]),
                "blanked_turns": int(roll["blanked_turns"]),
                "blanked_teacher_turns": int(roll["blanked_teacher_turns"]),
                "blanked_teacher_turn_rate": float(roll["blanked_teacher_turn_rate"]),
                "unterminated_think_turns": int(roll["unterminated_think_turns"]),
                "phase_parsed_turns": int(roll["phase_parsed_turns"]),
                "phase2_triggered": bool(roll["phase2_triggered"]),
                "phase3_triggered": bool(roll["phase3_triggered"]),
                "visible_tokens_total": int(roll["visible_tokens_total"]),
                "visible_tokens_per_turn": float(roll["visible_tokens_per_turn"]),
                "thinking_tokens_total": int(roll["thinking_tokens_total"]),
                "thinking_tokens_turn1": int(roll["thinking_tokens_turn1"]),
                "thinking_tokens_turn2plus_list": list(roll["thinking_tokens_turn2plus_list"]),
                "thinking_tokens_turn2plus_mean": roll["thinking_tokens_turn2plus_mean"],
                "student_tokens_total": int(roll["student_tokens_total"]),
                "student_tokens_before_correct": roll["student_tokens_before_correct"],
                "student_tokens_after_correct": roll["student_tokens_after_correct"],
                "student_think_leak_count": int(roll["student_think_leak_count"]),
                "hit_turn_cap_turns": int(roll["hit_turn_cap_turns"]),
                "assume_thinking": bool(roll["assume_thinking"]),
                "finish_reason": str(roll["finish_reason"]),
                "clamped_turns": int(roll.get("clamped_turns", 0)),
                "requested_max_tokens_min": int(roll.get("requested_max_tokens_min", 0)),
                "history_think": spec.history_think,
                "conversation_tokens_final": int(roll["conversation_tokens_final"]),
                "no_leak": str(gate["no_leak"]),
                "teaching": str(gate["teaching"]),
                "gate_total_votes": int(gate["gate_total_votes"]),
                "gate_tech_failed_votes": int(gate["gate_tech_failed_votes"]),
                "calls": c_add,
                "failures": f_add,
                "messages": roll["messages"],
            }
            async with write_lock:
                total_calls += c_add
                total_failures += f_add
                records.append(rec)
                fd = os.open(ckpt_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_done = len(records)
                if n_done % 40 == 0 or n_done == total_expected:
                    fr = (total_failures / total_calls) if total_calls else 0.0
                    print(
                        f"[t053_eval] done={n_done}/{total_expected} calls={total_calls} "
                        f"failures={total_failures} fail_rate={fr:.5f}",
                        flush=True,
                    )

    await asyncio.gather(*[_run_one(i, it) for i, it in enumerate(tasks_list)])

    all_summary_records = list(records)
    reused_counts: dict[str, int] = {}
    if reuse_arms and reuse_paths:
        exp_cnt = len(problems) * int(args.dialogues_per_problem)
        for r_arm in reuse_arms:
            r_recs = load_reused_arm_records_27b(
                reuse_paths,
                r_arm,
                expected_count=exp_cnt,
                expected_problems=len(problems),
            )
            all_summary_records.extend(r_recs)
            reused_counts[r_arm] = len(r_recs)

    arms_for_summary = list(eval_arms) + [a for a in reuse_arms if a in reused_counts]
    summary = summarize_dev100_27b_results(
        all_summary_records,
        arms=arms_for_summary,
        dev_hard46_ids=dev_hard46_ids,
        seed=int(args.seed),
        bootstrap_draws=int(args.bootstrap_draws),
    )
    lifeline = evaluate_stage1_lifeline(summary)
    budget = budget_stop_stats(records, eval_arms)
    lifeline["limitations"] = [
        "cross-batch: B1 comes from T-051",
        "cross-rendering: T-051 B1/C3'/SW' strip history think, new arms keep it",
        "unequal budget: B1 has 4096/2048 per turn and no conversation cap",
    ] + (["token_budget stop rate differs by >=5pp between live arms"] if budget["gap_qualifier_needed"] else [])
    summary["budget_stop_stats"] = budget
    summary["stage1_lifeline"] = lifeline
    stage3_gate: Optional[dict[str, Any]] = None
    for cand_main in ("CS-BSP-27B-DPO", "CS-BSP-27B-SFT"):
        if cand_main in eval_arms:
            stage3_gate = evaluate_stage3_pass_gate(summary, main_arm=cand_main)
            summary["stage3_pass_gate"] = stage3_gate
            break
    summary["eval_arms_live"] = eval_arms
    summary["reused_arms"] = reused_counts
    summary["calls"] = total_calls
    summary["failures"] = total_failures
    summary["fail_rate"] = (total_failures / total_calls) if total_calls else 0.0
    summary["n_live_records"] = len(records)
    summary["n_records"] = len(all_summary_records)
    summary["dataset_stats"] = ds["stats"]
    summary["pretest_tier_counts"] = pretest_tier_counts
    summary["pretest_ckpt_path"] = str(pretest_ckpt_path)
    summary["backend_mode"] = CARD_BACKEND_MODE

    sum_name = (
        "stage1_dev100_27b_summary.json"
        if str(args.out_subdir) == "stage1_eval"
        else f"{args.out_subdir}_dev100_27b_summary.json"
    )
    sum_path = out_dir / sum_name
    fd = os.open(sum_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    def _m(node: Mapping[str, Any], key: str) -> float:
        v = (node.get(key) or {}).get("mean")
        return float(v) if v is not None else 0.0

    full_arms = summary["full_dev100"]["arms"]
    hard_arms = summary["dev_hard46"]["arms"]
    print("status: T053_STAGE3_EVAL_DONE" if stage3_gate is not None else "status: T053_STAGE1_EVAL_DONE")
    print("rc: 0")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    for a in arms_for_summary:
        print(f"dev100_self_gw_{a}: {_m(full_arms[a], 'self_all_gw'):.6f}")
        print(f"dev100_author_g_{a}: {_m(full_arms[a], 'author_all_g'):.6f}")
        print(f"hard46_self_gw_{a}: {_m(hard_arms[a], 'self_all_gw'):.6f}")
        print(f"dev100_blanked_{a}: {float(full_arms[a].get('blanked_turn_rate', 0.0)):.6f}")
        print(f"dev100_worked_boxed_{a}: {_m(full_arms[a], 'worked_boxed_rate'):.6f}")
    for k, v in lifeline.get("values", {}).items():
        print(f"lifeline_{k}: {v}")
    print(f"lifeline_verdict: {lifeline['verdict']}")
    print(f"lifeline_action: {lifeline['action']}")
    if stage3_gate is not None:
        print(f"stage3_pass_verdict: {stage3_gate['verdict']}")
        for k, v in stage3_gate.get("checks", {}).items():
            print(f"stage3_check_{k}: {v}")
        for k, v in stage3_gate.get("values", {}).items():
            print(f"stage3_val_{k}: {v}")
    for a in eval_arms:
        node = budget["arms"][a]
        print(f"token_budget_stops_{a}: {node['token_budget_stops']}/{node['n_dialogues']}")
        print(f"context_length_stops_{a}: {node['context_length_stops']}")
        print(f"clamped_turns_{a}: {node['clamped_turns']}")
    print(f"token_budget_gap_pp: {budget['token_budget_gap_pp']:.2f}")
    print(f"gap_qualifier_needed: {budget['gap_qualifier_needed']}")
    print(f"all_clamped_zero: {budget['all_clamped_zero']}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-053 stage-1 Dev-100 same-pool 27B evaluator")
    ap.add_argument("--base", type=str, default="/data/users/zhujie/bzhang/a_group_pro5000")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--pretest-ckpt", type=str, required=True)
    ap.add_argument("--expect-pretest-keys", type=int, default=278)
    ap.add_argument("--arm-config", type=str, required=True)
    ap.add_argument("--eval-arms", type=str, default="C3_think,C7_edu27b")
    ap.add_argument("--reuse-arms", type=str, default="B1,SWp,C3p")
    ap.add_argument("--reuse-arm-jsonl", action="append", default=[])
    ap.add_argument(
        "--assume-thinking",
        choices=("auto", "yes", "no"),
        default="auto",
        help="auto = author rule (derive from the rendered <think> prefill)",
    )
    ap.add_argument(
        "--history-think",
        choices=("template", "keep"),
        default="keep",
        help="keep (default, 收件箱 T-053 第 5 条) = pass preserve_thinking=True; template = author default",
    )
    ap.add_argument("--out-subdir", type=str, default="stage1_eval")
    ap.add_argument("--qwen4-api-base", type=str, required=True)
    ap.add_argument("--qwen4-model-name", type=str, default="qwen4-35b-a3b")
    ap.add_argument("--student-api-bases", type=str, required=True)
    ap.add_argument("--student-model-name", type=str, default="student-8b")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    args = ap.parse_args(argv)
    return asyncio.run(run_dev100_eval_27b_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
