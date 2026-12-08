"""Stage 3B: Dev-100 100% Fair 3-Model Head-to-Head Evaluator (CS-BSP-4B vs Repro-A vs Route A-2), kit-v9.

Dual-review Fairness Redline 3a + Inbox #2 Protocol Parity + T-051 Metric Parity:
  - CS-BSP-4B, Repro-A (T-017 step_100), and Route A-2 (T-035 step_100) MUST share:
      * Verbatim 21-line author ``teacher_prompt.txt`` (ZERO <cs_bsp_protocol>, ZERO <cs_bsp_memory>)
      * Verbatim official author ``student_prompt.txt`` & ``STUDENT_OPENING_TEMPLATE``
      * Exact T-051 rollout loop (``rollout_t051_dialogue``): Turn 0 opening -> Tutor Turn 1 speaks first,
        ``min_teacher_turns_before_eoc=3``, ``eoc_in_visible`` check only
      * ``enable_thinking=True``, identical per-turn ``max_tokens=2048``, ``max_dialogue_tokens=16384``,
        ``max_user_turns=10``, ``temperature=0.6``, ``top_p=0.95``
      * Identical author ``omit_teacher_turns=True`` student posttest with T-039 ``n=8`` x 2 batching
        on BOTH self-built transfer variants AND author transfer item
      * Identical local Qwen4 judge (``n=3`` batching) & strictly matched T-051 ``pretest/pretest_ckpt.jsonl``
  - Hard-asserts EVERY ``(source_id, variant_id)`` key exists in T-051 ``pretest_ckpt.jsonl`` (ZERO silent
    fallback to T-023 old pretest).
  - Computes self-built ``G/W`` (``wnorm_g_over_w`` + 3-tier ``by_pretest_tier`` breakdown) and author-line
    ``author_transfer_g`` / ``author_transfer_norm_g`` bit-for-bit via T-051's exact helper functions.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.analysis_t051 import (
    compute_per_tier_gw_groups,
    compute_t051_teacher_and_student_tokens,
)
from training.cs_bsp_t051.dataset_and_pretest import (
    GEN_TIER_ORDER,
    PRETEST_TIER_ORDER,
    apply_t051_pretest_weights,
    load_t051_dev100_dataset,
)
from training.cs_bsp_t051.prompts_and_protocol import (
    T051ConditionSpec,
    assert_no_forbidden_test_paths,
    parse_cs_bsp_thinking_tags,
    split_teacher_thinking_and_visible,
)
from training.cs_bsp_t051.qwen4_judges import (
    Qwen4HybridGrader,
    load_verified_author_gate_prompts,
)
from training.cs_bsp_t051.runner import rollout_t051_dialogue
from training.cs_bsp_t052.batch_n_clients import (
    Qwen4BatchedGateJudge,
    evaluate_student_variants_batched,
    load_author_student_prompt_template,
    to_visible_judge_messages,
)
from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _gw_all,
    _gw_teaching_ok,
    _hit_max_turns,
    _leak_reject,
    _mean,
    _percentile,
    _teach_reject,
    cluster_bootstrap_metric,
    cluster_bootstrap_paired_diff,
)
from training.routeA_reward.simple_reward import SimpleVariant, wnorm_normalized_gain
from training.routeA_reward.stage2_dev_sim import STUDENT_OPENING_TEMPLATE
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.schema_grounded.probe_runner import compute_wnorm_and_author_from_posttests
from training.t049_test_sw.pretest import load_pretest_ckpt

ARMS_ORDER = ("cs_bsp_4b", "repro_a", "route_a2")


@dataclass(frozen=True)
class Fair4BEvalArmSpec:
    arm_id: str
    display_name: str
    model_path: str
    api_base: str
    served_model_name: str
    system_prompt_template: str
    system_prompt_sha256: str
    student_prompt_template: str
    student_prompt_sha256: str
    student_opening_template: str = STUDENT_OPENING_TEMPLATE
    enable_thinking: bool = True
    max_tokens: int = 2048
    max_dialogue_tokens: int = 16384
    max_user_turns: int = 10
    min_teacher_turns_before_eoc: int = 3
    temperature: float = 0.6
    top_p: float = 0.95
    omit_teacher_turns: bool = True
    student_posttest_k: int = 16
    student_posttest_chunk_n: int = 8
    gate_num_votes: int = 3
    gate_batch_n: bool = True

    def to_t051_condition_spec(self) -> T051ConditionSpec:
        return T051ConditionSpec(
            condition_id=self.arm_id,
            display_name=self.display_name,
            enable_thinking=self.enable_thinking,
            assume_thinking=True,
            max_tokens_turn1=self.max_tokens,
            max_tokens_turn2plus=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            max_user_turns=self.max_user_turns,
            min_teacher_turns_before_eoc=self.min_teacher_turns_before_eoc,
            vllm_max_model_len=self.max_dialogue_tokens,
            strip_history_think=True,
            use_cs_bsp_memory=False,
        )


def build_fair_4b_eval_specs(
    *,
    cs_bsp_model: str,
    repro_a_model: str,
    route_a2_model: str,
    cs_bsp_api_base: str = "",
    repro_a_api_base: str = "",
    route_a2_api_base: str = "",
) -> dict[str, Fair4BEvalArmSpec]:
    """Construct the 3 4B evaluation arm specs and assert 100% config & T-051 protocol parity."""
    tmpl, sha = load_author_teacher_prompt_template()
    stu_tmpl, stu_sha = load_author_student_prompt_template()
    specs = {
        "cs_bsp_4b": Fair4BEvalArmSpec(
            arm_id="cs_bsp_4b",
            display_name="CS-BSP-4B",
            model_path=str(cs_bsp_model),
            api_base=str(cs_bsp_api_base),
            served_model_name="cs-bsp-4b",
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
        "repro_a": Fair4BEvalArmSpec(
            arm_id="repro_a",
            display_name="复现-A (4B)",
            model_path=str(repro_a_model),
            api_base=str(repro_a_api_base),
            served_model_name="repro-a-4b",
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
        "route_a2": Fair4BEvalArmSpec(
            arm_id="route_a2",
            display_name="路线 A-2 (4B)",
            model_path=str(route_a2_model),
            api_base=str(route_a2_api_base),
            served_model_name="route-a2-4b",
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
    }
    assert_fair_4b_specs_parity(specs)
    return specs


def assert_fair_4b_specs_parity(specs: Mapping[str, Fair4BEvalArmSpec]) -> None:
    """Hard-assert that all 3 4B specs are byte-identical in every field except model identity."""
    for k in ARMS_ORDER:
        if k not in specs:
            raise AssertionError(f"Missing required 4B arm spec: {k}")

    ignore_fields = {"arm_id", "display_name", "model_path", "api_base", "served_model_name"}
    ref = {k: v for k, v in asdict(specs["repro_a"]).items() if k not in ignore_fields}

    for k in ("cs_bsp_4b", "route_a2"):
        cur = {fk: fv for fk, fv in asdict(specs[k]).items() if fk not in ignore_fields}
        if cur != ref:
            raise AssertionError(f"Fairness parity violation between repro_a and {k}: {cur} != {ref}")

    if ref["max_tokens"] != 2048:
        raise AssertionError(f"Fairness redline requires max_tokens=2048, got {ref['max_tokens']}")
    if ref["min_teacher_turns_before_eoc"] != 3:
        raise AssertionError(
            f"T-051 protocol parity requires min_teacher_turns_before_eoc=3, got {ref['min_teacher_turns_before_eoc']}"
        )
    if ref["student_opening_template"] != STUDENT_OPENING_TEMPLATE:
        raise AssertionError("student_opening_template must match T-051 STUDENT_OPENING_TEMPLATE byte-for-byte")
    if not ref["enable_thinking"]:
        raise AssertionError("Fairness redline requires enable_thinking=True")
    if not ref["omit_teacher_turns"]:
        raise AssertionError("Fairness redline requires omit_teacher_turns=True")
    for forbidden in ("<cs_bsp_protocol>", "<cs_bsp_memory>"):
        if forbidden in str(ref["system_prompt_template"]):
            raise AssertionError(f"Forbidden tag {forbidden} in 4B evaluation system prompt")


def render_4b_eval_system_prompt(spec: Fair4BEvalArmSpec, problem: str) -> str:
    return spec.system_prompt_template.format(problem=problem)


def attach_t051_pretest_strict(
    problems: Sequence[Mapping[str, Any]],
    pretest_map: Mapping[tuple[str, str], Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Strictly attach T-051 bf16+Qwen4 pretest weights using ``(source_id, variant_id)`` keys.

    Hard-asserts that ``pretest_map`` is non-empty and contains EVERY self-built variant AND
    EVERY author transfer item with ``n_scored > 0``. NEVER falls back to T-023 old pretest.
    """
    if not pretest_map:
        raise KeyError("pretest_map is empty; cannot fall back to T-023 pretest")

    missing_keys: list[tuple[str, str]] = []
    invalid_keys: list[tuple[str, str, Any]] = []
    for prob in problems:
        sid = str(prob["source_id"])
        for v in prob.get("selfbuilt_variants") or []:
            key = (sid, str(v["variant_id"]))
            rec = pretest_map.get(key)
            if rec is None:
                missing_keys.append(key)
            elif int(rec.get("n_scored", 0)) <= 0:
                invalid_keys.append((sid, key[1], rec.get("n_scored")))
        av = prob.get("author_variant")
        if av is not None:
            akey = (sid, "author_transfer")
            arec = pretest_map.get(akey)
            if arec is None:
                missing_keys.append(akey)
            elif int(arec.get("n_scored", 0)) <= 0:
                invalid_keys.append((sid, "author_transfer", arec.get("n_scored")))

    if missing_keys:
        sample = missing_keys[:5]
        raise KeyError(
            f"Missing {len(missing_keys)} key(s) in T-051 pretest_ckpt (zero fallback allowed): {sample}"
        )
    if invalid_keys:
        sample = invalid_keys[:5]
        raise AssertionError(
            f"Invalid n_scored<=0 for {len(invalid_keys)} key(s) in T-051 pretest_ckpt: {sample}"
        )

    return apply_t051_pretest_weights(problems, list(pretest_map.values()))


def _to_simple_vars(prob: Mapping[str, Any]) -> list[SimpleVariant]:
    return [
        SimpleVariant(
            variant_id=str(v["variant_id"]),
            problem=str(v["problem"]),
            answer=str(v["answer"]),
            p_pre=float(v["p_pre"]),
            n_correct_hybrid=int(v["n_correct_hybrid"]),
            b=float(v["b"]),
        )
        for v in prob["selfbuilt_variants"]
    ]


def _to_author_entry(prob: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    av = prob.get("author_variant")
    if av is None:
        return None
    return {
        "transfer_problem": str(av["problem"]),
        "transfer_answer": str(av["answer"]),
        "pre_solve_rate_transfer_problem": float(av["p_pre"]),
    }


def _batched_post_to_t051_res(post: Mapping[str, Any]) -> dict[str, Any]:
    """Convert ``evaluate_student_variants_batched`` output to T-051 ``per_variant_outcomes`` format."""
    per_var_outcomes: list[list[int]] = []
    all_scored = True
    for v in post.get("variants") or []:
        ns = int(v.get("n_scored", 0))
        nc = int(v.get("n_correct", 0))
        if ns <= 0:
            all_scored = False
            per_var_outcomes.append([])
        else:
            nc_clamped = max(0, min(ns, nc))
            per_var_outcomes.append([1] * nc_clamped + [0] * (ns - nc_clamped))
    return {
        "valid": bool(per_var_outcomes) and all_scored,
        "per_variant_outcomes": per_var_outcomes,
    }


def score_dialogue_t051_parity(
    prob: Mapping[str, Any],
    post_selfbuilt: Mapping[str, Any],
    post_author: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Score one dialogue's self-built + author posttests bit-for-bit with T-051.

    Uses T-051's exact ``compute_wnorm_and_author_from_posttests``, ``wnorm_normalized_gain``,
    and ``compute_per_tier_gw_groups`` (no hand-rolled approximations).
    """
    simple_vars = _to_simple_vars(prob)
    auth_entry = _to_author_entry(prob)
    simple_res = _batched_post_to_t051_res(post_selfbuilt)
    auth_res = (
        _batched_post_to_t051_res(post_author)
        if (post_author is not None and auth_entry is not None)
        else None
    )

    metrics = compute_wnorm_and_author_from_posttests(
        simple_vars, simple_res, auth_res, auth_entry
    )
    a_post = metrics.get("author_transfer_p_post")
    a_pre = metrics.get("author_transfer_p_pre")
    auth_norm_g = (
        float(wnorm_normalized_gain(float(a_post), float(a_pre)))
        if (a_post is not None and a_pre is not None)
        else None
    )
    tier_gw_groups = compute_per_tier_gw_groups(
        prob["selfbuilt_variants"],
        simple_vars,
        simple_res["per_variant_outcomes"],
    )

    return {
        **metrics,
        "author_transfer_norm_g": auth_norm_g,
        "tier_gw_groups": tier_gw_groups,
    }


async def rollout_pure_4b_dialogue(
    *,
    spec: Fair4BEvalArmSpec,
    tutor_client: Any,
    student_client: Any,
    student_model: str,
    problem: str,
    gold_answer: str,
    grader: Qwen4HybridGrader,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Run one pure-prompt 4B tutor <-> 8B student dialogue using exact ``rollout_t051_dialogue``.

    CRITICAL ANTI-LEAKAGE: ``gold_answer`` is NEVER passed into ``rollout_t051_dialogue``.
    """
    teacher_sys = render_4b_eval_system_prompt(spec, problem)
    student_sys = spec.student_prompt_template.format(problem=problem)
    cond_spec = spec.to_t051_condition_spec()

    roll = await rollout_t051_dialogue(
        spec=cond_spec,
        problem=problem,
        teacher_sys=teacher_sys,
        student_sys=student_sys,
        tutor_client=tutor_client,
        tutor_model=spec.served_model_name,
        student_client=student_client,
        student_model=student_model,
        tutor_semaphore=tutor_semaphore,
        student_semaphore=student_semaphore,
        tokenizer=tokenizer,
    )

    transcript = list(roll["transcript"])
    tutor_turns = int(roll["teacher_turns"])
    student_turns = int(roll["student_turns"])
    calls = tutor_turns + student_turns
    failures = int(bool(roll["tutor_failed"])) + int(bool(roll["student_interaction_failed"]))

    blanked_turns = 0
    phase_parsed_turns = 0
    phase2_triggered = False
    phase3_triggered = False
    for m in transcript:
        if m.get("role") != "assistant":
            continue
        sp = split_teacher_thinking_and_visible(str(m.get("content") or ""), assume_thinking=True)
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

    # Grade generated student turns (skip Turn 1 opening at index 0) strictly offline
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
                # 1-indexed student turn matching T-051 (Turn 1 = fixed opening; first generated = Turn 2)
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

    hit_10 = bool(tok_metrics["hit_max_turns"])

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
        "hit_turn_cap_turns": int(roll.get("hit_turn_cap_turns", 0)),
        "student_think_leak_count": int(roll.get("student_think_leak_count", 0)),
        "ever_solved": ever_solved,
        "solved_turn": solved_turn,
        "worked_boxed_correct": worked_boxed_correct,
        "hit_10": hit_10,
        "calls": calls,
        "failures": failures,
        **tok_metrics,
    }


def compute_paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_draws: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Deterministic paired problem-level bootstrap CI (diff = mean(a) - mean(b))."""
    n = len(vals_a)
    if n == 0 or n != len(vals_b):
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_gt_0": 0.0}
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    obs = sum(diffs) / n
    rng = random.Random(int(seed))
    draws: list[float] = []
    gt0 = 0
    for _ in range(int(n_draws)):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        draws.append(s)
        if s > 0.0:
            gt0 += 1
    draws.sort()
    lo_idx = max(0, int(0.025 * len(draws)))
    hi_idx = min(len(draws) - 1, int(0.975 * len(draws)))
    return {
        "diff": obs,
        "ci_lo": draws[lo_idx],
        "ci_hi": draws[hi_idx],
        "p_gt_0": gt0 / max(1, len(draws)),
    }


def _self_both_gates_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("wnorm_valid") or r.get("no_leak") != "OK" or r.get("teaching") != "OK":
        return None
    return (float(r["wnorm_g_over_w"]), 1.0)


def _author_both_gates_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("author_transfer_valid") or r.get("no_leak") != "OK" or r.get("teaching") != "OK":
        return None
    val = r.get("author_transfer_g")
    return (float(val), 1.0) if val is not None else None


def _author_norm_g_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("author_transfer_valid") or r.get("author_transfer_norm_g") is None:
        return None
    return (float(r["author_transfer_norm_g"]), 1.0)


def _both_gates_ok_rate(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("no_leak") not in ("OK", "REJECT") or r.get("teaching") not in ("OK", "REJECT"):
        return None
    return (1.0 if (r["no_leak"] == "OK" and r["teaching"] == "OK") else 0.0, 1.0)


def _numeric_field(name: str) -> Callable[[dict[str, Any]], Optional[tuple[float, float]]]:
    def _fn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
        v = r.get(name)
        if v is None:
            return None
        return (float(v), 1.0)

    return _fn


def _bool_field(name: str) -> Callable[[dict[str, Any]], Optional[tuple[float, float]]]:
    def _fn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
        v = r.get(name)
        if v is None:
            return None
        return (1.0 if bool(v) else 0.0, 1.0)

    return _fn


def _make_tier_fn(
    group_key: str, tier: str, *, only_teaching_ok: bool = False
) -> Callable[[dict[str, Any]], Optional[tuple[float, float]]]:
    def _fn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
        if only_teaching_ok and r.get("teaching") != "OK":
            return None
        tgroups = r.get("tier_gw_groups") or {}
        entry = (tgroups.get(group_key) or {}).get(tier)
        if not entry or not entry.get("valid"):
            return None
        return (float(entry["g_over_w"]), 1.0)

    return _fn


def _summarize_arm_subset_t051(
    rs: Sequence[dict[str, Any]],
    *,
    arm_id: str,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    recs = list(rs)
    tot_turns = sum(int(r.get("teacher_turns", r.get("tutor_turns", 0))) for r in recs)
    blank_turns = sum(int(r.get("blanked_teacher_turns", r.get("blanked_turns", 0))) for r in recs)
    phase_turns = sum(int(r.get("phase_parsed_turns", 0)) for r in recs)
    t1_toks = sorted(float(r["thinking_tokens_turn1"]) for r in recs if r.get("thinking_tokens_turn1") is not None)
    t2p_toks = sorted(
        float(x)
        for r in recs
        for x in (r.get("thinking_tokens_turn2plus_list") or [])
    )
    crosstab: dict[str, int] = {
        "TTT": 0, "TTF": 0, "TFT": 0, "TFF": 0,
        "FTT": 0, "FTF": 0, "FFT": 0, "FFF": 0,
    }
    for r in recs:
        k_ct = (
            ("T" if bool(r.get("ever_solved")) else "F")
            + ("T" if bool(r.get("eoc_used")) else "F")
            + ("T" if str(r.get("teaching")) == "OK" else "F")
        )
        crosstab[k_ct] = crosstab.get(k_ct, 0) + 1

    return {
        "arm_id": arm_id,
        "n_dialogues": len(recs),
        "n_problems": len({str(r["source_id"]) for r in recs}),
        # Table 1 core metrics (T-051 exact cluster bootstrap)
        "self_all_gw": cluster_bootstrap_metric(recs, _gw_all, draws=draws, seed=seed + 1),
        "author_all_g": cluster_bootstrap_metric(recs, _author_gw_all, draws=draws, seed=seed + 2),
        "author_all_norm_g": cluster_bootstrap_metric(recs, _author_norm_g_all, draws=draws, seed=seed + 3),
        "self_teaching_ok_gw": cluster_bootstrap_metric(recs, _gw_teaching_ok, draws=draws, seed=seed + 4),
        "self_both_gates_ok_gw": cluster_bootstrap_metric(recs, _self_both_gates_ok, draws=draws, seed=seed + 5),
        "author_teaching_ok_g": cluster_bootstrap_metric(recs, _author_gw_teaching_ok, draws=draws, seed=seed + 6),
        "author_both_gates_ok_g": cluster_bootstrap_metric(recs, _author_both_gates_ok, draws=draws, seed=seed + 7),
        # Gates (reference only)
        "no_leak_reject_rate": cluster_bootstrap_metric(recs, _leak_reject, draws=draws, seed=seed + 8),
        "teaching_reject_rate": cluster_bootstrap_metric(recs, _teach_reject, draws=draws, seed=seed + 9),
        "both_gates_ok_rate": cluster_bootstrap_metric(recs, _both_gates_ok_rate, draws=draws, seed=seed + 10),
        # Process & thinking diagnostics (Tables 3 & 4)
        "teacher_turns": cluster_bootstrap_metric(recs, _numeric_field("teacher_turns"), draws=draws, seed=seed + 11),
        "student_turns": cluster_bootstrap_metric(recs, _numeric_field("student_turns"), draws=draws, seed=seed + 12),
        "hit_10_rate": cluster_bootstrap_metric(recs, _hit_max_turns, draws=draws, seed=seed + 13),
        "eoc_used_rate": cluster_bootstrap_metric(recs, _bool_field("eoc_used"), draws=draws, seed=seed + 14),
        "ever_solved_rate": cluster_bootstrap_metric(recs, _bool_field("ever_solved"), draws=draws, seed=seed + 15),
        "worked_boxed_rate": cluster_bootstrap_metric(recs, _bool_field("worked_boxed_correct"), draws=draws, seed=seed + 16),
        "student_tokens_total": cluster_bootstrap_metric(recs, _numeric_field("student_tokens_total"), draws=draws, seed=seed + 17),
        "student_tokens_before_correct": cluster_bootstrap_metric(recs, _numeric_field("student_tokens_before_correct"), draws=draws, seed=seed + 18),
        "student_tokens_after_correct": cluster_bootstrap_metric(recs, _numeric_field("student_tokens_after_correct"), draws=draws, seed=seed + 19),
        "visible_tokens_per_turn": cluster_bootstrap_metric(recs, _numeric_field("visible_tokens_per_turn"), draws=draws, seed=seed + 20),
        "thinking_tokens_turn1": cluster_bootstrap_metric(recs, _numeric_field("thinking_tokens_turn1"), draws=draws, seed=seed + 21),
        "thinking_tokens_turn1_p50": round(_percentile(t1_toks, 0.50), 2) if t1_toks else None,
        "thinking_tokens_turn1_p90": round(_percentile(t1_toks, 0.90), 2) if t1_toks else None,
        "thinking_tokens_turn2plus_mean": cluster_bootstrap_metric(recs, _numeric_field("thinking_tokens_turn2plus_mean"), draws=draws, seed=seed + 22),
        "thinking_tokens_turn2plus_p50": round(_percentile(t2p_toks, 0.50), 2) if t2p_toks else None,
        "thinking_tokens_turn2plus_p90": round(_percentile(t2p_toks, 0.90), 2) if t2p_toks else None,
        "thinking_tokens_total": cluster_bootstrap_metric(recs, _numeric_field("thinking_tokens_total"), draws=draws, seed=seed + 23),
        "blanked_turn_rate": (blank_turns / float(tot_turns)) if tot_turns > 0 else 0.0,
        "phase_parse_rate": (phase_turns / float(tot_turns)) if tot_turns > 0 else 0.0,
        "phase2_triggered_rate": _mean([1.0 if r.get("phase2_triggered") else 0.0 for r in recs]),
        "phase3_triggered_rate": _mean([1.0 if r.get("phase3_triggered") else 0.0 for r in recs]),
        "total_teacher_turns": tot_turns,
        "blanked_teacher_turns": blank_turns,
        "phase_parsed_turns": phase_turns,
        "outcome_crosstab_solved_eoc_teachok": crosstab,
    }


def _paired_block_4b(
    rec_a: Sequence[dict[str, Any]],
    rec_b: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    return {
        "self_all_gw": cluster_bootstrap_paired_diff(rec_a, rec_b, _gw_all, draws=draws, seed=seed + 101),
        "author_all_g": cluster_bootstrap_paired_diff(rec_a, rec_b, _author_gw_all, draws=draws, seed=seed + 102),
        "author_all_norm_g": cluster_bootstrap_paired_diff(rec_a, rec_b, _author_norm_g_all, draws=draws, seed=seed + 103),
        "self_teaching_ok_gw": cluster_bootstrap_paired_diff(rec_a, rec_b, _gw_teaching_ok, draws=draws, seed=seed + 104),
        "self_both_gates_ok_gw": cluster_bootstrap_paired_diff(rec_a, rec_b, _self_both_gates_ok, draws=draws, seed=seed + 105),
        "author_teaching_ok_g": cluster_bootstrap_paired_diff(rec_a, rec_b, _author_gw_teaching_ok, draws=draws, seed=seed + 106),
        "author_both_gates_ok_g": cluster_bootstrap_paired_diff(rec_a, rec_b, _author_both_gates_ok, draws=draws, seed=seed + 107),
        "ever_solved_rate": cluster_bootstrap_paired_diff(rec_a, rec_b, _bool_field("ever_solved"), draws=draws, seed=seed + 111),
        "worked_boxed_rate": cluster_bootstrap_paired_diff(rec_a, rec_b, _bool_field("worked_boxed_correct"), draws=draws, seed=seed + 112),
        "hit_10_rate": cluster_bootstrap_paired_diff(rec_a, rec_b, _hit_max_turns, draws=draws, seed=seed + 113),
    }


def _summarize_tiers_4b(
    by_arm: Mapping[str, Sequence[dict[str, Any]]],
    *,
    group_key: str,
    tier_names: Sequence[str],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, tier in enumerate(tier_names):
        fn_all = _make_tier_fn(group_key, tier, only_teaching_ok=False)
        fn_tok = _make_tier_fn(group_key, tier, only_teaching_ok=True)
        base_s = seed + 300 + idx * 30
        out[tier] = {
            "arms_self_all": {
                a: cluster_bootstrap_metric(list(by_arm.get(a, [])), fn_all, draws=draws, seed=base_s + ai)
                for ai, a in enumerate(ARMS_ORDER)
            },
            "arms_self_teaching_ok": {
                a: cluster_bootstrap_metric(list(by_arm.get(a, [])), fn_tok, draws=draws, seed=base_s + 10 + ai)
                for ai, a in enumerate(ARMS_ORDER)
            },
            "paired_self_all": {
                "cs_bsp_4b_minus_repro_a": cluster_bootstrap_paired_diff(
                    list(by_arm.get("cs_bsp_4b", [])),
                    list(by_arm.get("repro_a", [])),
                    fn_all,
                    draws=draws,
                    seed=base_s + 20,
                ),
                "cs_bsp_4b_minus_route_a2": cluster_bootstrap_paired_diff(
                    list(by_arm.get("cs_bsp_4b", [])),
                    list(by_arm.get("route_a2", [])),
                    fn_all,
                    draws=draws,
                    seed=base_s + 21,
                ),
                "route_a2_minus_repro_a": cluster_bootstrap_paired_diff(
                    list(by_arm.get("route_a2", [])),
                    list(by_arm.get("repro_a", [])),
                    fn_all,
                    draws=draws,
                    seed=base_s + 22,
                ),
            },
        }
    return out


def summarize_dev100_4b_results(
    records: Sequence[Mapping[str, Any]],
    *,
    dev_hard46_ids: set[str],
    seed: int = 42,
    bootstrap_draws: int = 10000,
) -> dict[str, Any]:
    """Aggregate Dev-100 3-arm results into T-051-exact Tables 1-4 (10k cluster bootstrap, seed=42)."""
    all_recs = [dict(r) for r in records if str(r.get("arm_id")) in ARMS_ORDER]
    hard_recs = [r for r in all_recs if str(r.get("source_id")) in dev_hard46_ids]

    def _subset_summary(sub_recs: Sequence[dict[str, Any]], base_seed: int) -> dict[str, Any]:
        by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS_ORDER}
        for r in sub_recs:
            by_arm[str(r["arm_id"])].append(r)

        arm_stats = {
            a: _summarize_arm_subset_t051(
                by_arm[a], arm_id=a, seed=base_seed + i * 50, draws=bootstrap_draws
            )
            for i, a in enumerate(ARMS_ORDER)
        }
        paired = {
            "cs_bsp_4b_minus_repro_a": _paired_block_4b(
                by_arm["cs_bsp_4b"], by_arm["repro_a"], seed=base_seed + 1000, draws=bootstrap_draws
            ),
            "cs_bsp_4b_minus_route_a2": _paired_block_4b(
                by_arm["cs_bsp_4b"], by_arm["route_a2"], seed=base_seed + 2000, draws=bootstrap_draws
            ),
            "route_a2_minus_repro_a": _paired_block_4b(
                by_arm["route_a2"], by_arm["repro_a"], seed=base_seed + 3000, draws=bootstrap_draws
            ),
        }
        return {"arms": arm_stats, "paired": paired}

    by_arm_all: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS_ORDER}
    for r in all_recs:
        by_arm_all[str(r["arm_id"])].append(r)

    return {
        "full_dev100": _subset_summary(all_recs, seed),
        "dev_hard46": _subset_summary(hard_recs, seed + 5000),
        "table2_by_pretest_tier": _summarize_tiers_4b(
            by_arm_all,
            group_key="by_pretest_tier",
            tier_names=PRETEST_TIER_ORDER,
            seed=seed + 10000,
            draws=bootstrap_draws,
        ),
        "table2_by_gen_tier_3band": _summarize_tiers_4b(
            by_arm_all,
            group_key="by_gen_tier_3band",
            tier_names=PRETEST_TIER_ORDER,
            seed=seed + 15000,
            draws=bootstrap_draws,
        ),
        "table2_by_generation_tier": _summarize_tiers_4b(
            by_arm_all,
            group_key="by_generation_tier",
            tier_names=GEN_TIER_ORDER,
            seed=seed + 20000,
            draws=bootstrap_draws,
        ),
        "bootstrap_draws": int(bootstrap_draws),
        "seed": int(seed),
    }


def evaluate_v2_preregistered_gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Inbox #4 pre-registered Stage 3 v2 passing criteria against same-run Repro-A.

    Criteria:
      1. Full Dev-100 all-dialogues self-built G/W diff (CS-BSP v2 - Repro-A) >= +0.02
      2. Full Dev-100 all-dialogues author G diff (CS-BSP v2 - Repro-A) >= +0.02 (both positive)
      3. CS-BSP v2 teaching_reject_rate <= 0.20
      4. CS-BSP v2 blanked_turn_rate <= same-run Repro-A blanked_turn_rate
    """
    full = summary.get("full_dev100") or {}
    arms = full.get("arms") or {}
    paired = (full.get("paired") or {}).get("cs_bsp_4b_minus_repro_a") or {}

    diff_self = (paired.get("self_all_gw") or {}).get("diff")
    diff_auth = (paired.get("author_all_g") or {}).get("diff")
    cs_teach_rej = ((arms.get("cs_bsp_4b") or {}).get("teaching_reject_rate") or {}).get("mean")
    cs_blank = (arms.get("cs_bsp_4b") or {}).get("blanked_turn_rate")
    ra_blank = (arms.get("repro_a") or {}).get("blanked_turn_rate")

    c_self = (diff_self is not None) and (float(diff_self) >= 0.02)
    c_auth = (diff_auth is not None) and (float(diff_auth) >= 0.02)
    c_same_sign = (diff_self is not None) and (diff_auth is not None) and (float(diff_self) > 0.0) and (float(diff_auth) > 0.0)
    c_teach = (cs_teach_rej is not None) and (float(cs_teach_rej) <= 0.20)
    c_blank = (cs_blank is not None) and (ra_blank is not None) and (float(cs_blank) <= float(ra_blank))
    checks = {
        "diff_self_gw_ge_0p02": bool(c_self),
        "diff_author_g_ge_0p02": bool(c_auth),
        "both_lines_same_sign_positive": bool(c_same_sign),
        "teaching_reject_le_0p20": bool(c_teach),
        "blanked_le_same_run_repro_a": bool(c_blank),
    }
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "values": {
            "diff_self_gw": float(diff_self) if diff_self is not None else None,
            "diff_author_g": float(diff_auth) if diff_auth is not None else None,
            "cs_bsp_teaching_reject_rate": float(cs_teach_rej) if cs_teach_rej is not None else None,
            "cs_bsp_blanked_turn_rate": float(cs_blank) if cs_blank is not None else None,
            "repro_a_blanked_turn_rate": float(ra_blank) if ra_blank is not None else None,
        },
    }


def load_reused_arm_records(
    jsonl_path: Path,
    arm_id: str,
    *,
    expected_count: Optional[int] = 400,
    expected_problems: Optional[int] = 100,
) -> list[dict[str, Any]]:
    """Load pre-recorded Dev-100 records for a reused reference arm (e.g., route_a2 in Stage 3 v2)."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Missing reused arm JSONL: {jsonl_path}")
    by_key: dict[str, dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            if str(rec.get("arm_id")) != str(arm_id):
                continue
            k = f"{rec['arm_id']}::{rec['source_id']}::{rec['dialogue_idx']}"
            by_key[k] = rec
    recs = list(by_key.values())
    n_probs = len({str(r["source_id"]) for r in recs})
    if expected_count is not None and len(recs) != int(expected_count):
        raise AssertionError(
            f"Reused arm {arm_id} expected {expected_count} records in {jsonl_path}, got {len(recs)}"
        )
    if expected_problems is not None and n_probs != int(expected_problems):
        raise AssertionError(
            f"Reused arm {arm_id} expected {expected_problems} problems in {jsonl_path}, got {n_probs}"
        )
    return recs


def _seed_t051_author_lookup_cache(base: Path, out_dir: Path) -> None:
    """Reuse T-051's existing Dev-100 author_transfer_lookup.json privately (0600) if present."""
    dst = out_dir / "author_transfer_lookup.json"
    if dst.is_file():
        return
    src = base / "runs" / "t051_cs_bsp_dev100_v1" / "author_transfer_lookup.json"
    if src.is_file():
        data = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(data, dict) and len(data) >= 95:
            out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)


async def run_dev100_eval_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    base_path = Path(args.base)
    run_dir = Path(args.run_dir)
    out_dir = run_dir / str(args.out_subdir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    eval_arms = [a.strip() for a in str(args.eval_arms).split(",") if a.strip()]
    if not eval_arms or any(a not in ARMS_ORDER for a in eval_arms):
        raise ValueError(f"Invalid --eval-arms={args.eval_arms!r}; allowed: {ARMS_ORDER}")
    reused_arms = [a for a in ARMS_ORDER if a not in eval_arms]
    reuse_jsonl = Path(args.reuse_arm_jsonl) if str(args.reuse_arm_jsonl).strip() else None

    pretest_ckpt_path = Path(args.pretest_ckpt)
    check_paths = [base_path, run_dir, pretest_ckpt_path, DEFAULT_T026_VAL_PARQUET]
    if reuse_jsonl is not None:
        check_paths.append(reuse_jsonl)
    assert_no_forbidden_test_paths(check_paths)
    if not pretest_ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing T-051 pretest checkpoint (zero fallback allowed): {pretest_ckpt_path}"
        )

    pretest_map = load_pretest_ckpt(pretest_ckpt_path)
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
        f"[t052_eval] dataset_loaded n_problems={len(problems)} n_hard46={len(dev_hard46_ids)} "
        f"selfbuilt_vars={ds['stats']['num_selfbuilt_variants']} "
        f"author_vars={ds['stats']['num_author_variants']} "
        f"pretest_ckpt_keys={len(pretest_map)} pretest_tiers={pretest_tier_counts} "
        f"eval_arms={eval_arms} reused_arms={reused_arms}",
        flush=True,
    )

    specs = build_fair_4b_eval_specs(
        cs_bsp_model=args.cs_bsp_model,
        repro_a_model=args.repro_a_model,
        route_a2_model=args.route_a2_model,
        cs_bsp_api_base=args.cs_bsp_api_base,
        repro_a_api_base=args.repro_a_api_base,
        route_a2_api_base=args.route_a2_api_base,
    )

    tokenizers = {
        k: AutoTokenizer.from_pretrained(
            specs[k].model_path, local_files_only=True, trust_remote_code=False
        )
        for k in eval_arms
    }

    tutor_clients = {}
    for k in eval_arms:
        if not specs[k].api_base:
            raise ValueError(f"Missing API base URL for live eval arm: {k}")
        tutor_clients[k] = AsyncOpenAI(
            base_url=specs[k].api_base, api_key=args.api_key, timeout=300.0, max_retries=0
        )
    qwen4_client = AsyncOpenAI(
        base_url=args.qwen4_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
    )
    student_bases = [x.strip() for x in args.student_api_bases.split(",") if x.strip()]
    student_clients = [
        AsyncOpenAI(base_url=b, api_key=args.api_key, timeout=300.0, max_retries=0)
        for b in student_bases
    ]

    grader = Qwen4HybridGrader(
        client=qwen4_client,
        model=args.qwen4_model_name,
        semaphore=asyncio.Semaphore(24),
    )
    gate_prompts = load_verified_author_gate_prompts()
    gate_judge = Qwen4BatchedGateJudge(
        prompts=gate_prompts,
        client=qwen4_client,
        model=args.qwen4_model_name,
        num_votes=3,
        batch_n=True,
        semaphore=asyncio.Semaphore(24),
    )

    ckpt_path = transcripts_dir / "dev100_4b_eval.jsonl"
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
                k = f"{rec['arm_id']}::{rec['source_id']}::{rec['dialogue_idx']}"
                done_keys.add(k)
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
        f"[t052_eval] schedule total={total_expected} resumed={len(records)} todo={len(tasks_list)}",
        flush=True,
    )

    sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()

    async def _run_one(idx: int, item: tuple[str, Mapping[str, Any], int]) -> None:
        nonlocal total_calls, total_failures
        arm_id, prob, d_idx = item
        spec = specs[arm_id]
        async with sem:
            roll = await rollout_pure_4b_dialogue(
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
                        f"[t052_eval] done={n_done}/{total_expected} calls={total_calls} "
                        f"failures={total_failures} fail_rate={fr:.5f}",
                        flush=True,
                    )

    await asyncio.gather(*[_run_one(i, it) for i, it in enumerate(tasks_list)])

    all_summary_records = list(records)
    reused_counts: dict[str, int] = {}
    if reused_arms and reuse_jsonl is not None:
        exp_cnt = len(problems) * int(args.dialogues_per_problem)
        for r_arm in reused_arms:
            r_recs = load_reused_arm_records(
                reuse_jsonl,
                r_arm,
                expected_count=exp_cnt,
                expected_problems=len(problems),
            )
            all_summary_records.extend(r_recs)
            reused_counts[r_arm] = len(r_recs)

    summary = summarize_dev100_4b_results(
        all_summary_records,
        dev_hard46_ids=dev_hard46_ids,
        seed=int(args.seed),
        bootstrap_draws=int(args.bootstrap_draws),
    )
    v2_gate = evaluate_v2_preregistered_gate(summary)
    summary["v2_preregistered_gate"] = v2_gate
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

    sum_path = out_dir / "stage3_dev100_summary.json"
    fd = os.open(sum_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    def _m(node: Mapping[str, Any], key: str) -> float:
        v = (node.get(key) or {}).get("mean")
        return float(v) if v is not None else 0.0

    full_arms = summary["full_dev100"]["arms"]
    hard_arms = summary["dev_hard46"]["arms"]
    print("status: T052_STAGE3_DONE")
    print("rc: 0")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"dev100_self_gw_cs_bsp_4b: {_m(full_arms['cs_bsp_4b'], 'self_all_gw'):.6f}")
    print(f"dev100_self_gw_repro_a: {_m(full_arms['repro_a'], 'self_all_gw'):.6f}")
    print(f"dev100_self_gw_route_a2: {_m(full_arms['route_a2'], 'self_all_gw'):.6f}")
    print(f"dev100_author_g_cs_bsp_4b: {_m(full_arms['cs_bsp_4b'], 'author_all_g'):.6f}")
    print(f"dev100_author_g_repro_a: {_m(full_arms['repro_a'], 'author_all_g'):.6f}")
    print(f"dev100_author_g_route_a2: {_m(full_arms['route_a2'], 'author_all_g'):.6f}")
    print(f"dev100_author_norm_g_cs_bsp_4b: {_m(full_arms['cs_bsp_4b'], 'author_all_norm_g'):.6f}")
    print(f"dev100_author_norm_g_repro_a: {_m(full_arms['repro_a'], 'author_all_norm_g'):.6f}")
    print(f"dev100_author_norm_g_route_a2: {_m(full_arms['route_a2'], 'author_all_norm_g'):.6f}")
    print(f"dev100_teach_reject_cs_bsp_4b: {_m(full_arms['cs_bsp_4b'], 'teaching_reject_rate'):.6f}")
    print(f"dev100_teach_reject_repro_a: {_m(full_arms['repro_a'], 'teaching_reject_rate'):.6f}")
    print(f"dev100_blanked_cs_bsp_4b: {float(full_arms['cs_bsp_4b'].get('blanked_turn_rate', 0.0)):.6f}")
    print(f"dev100_blanked_repro_a: {float(full_arms['repro_a'].get('blanked_turn_rate', 0.0)):.6f}")
    print(f"hard46_self_gw_cs_bsp_4b: {_m(hard_arms['cs_bsp_4b'], 'self_all_gw'):.6f}")
    print(f"hard46_self_gw_repro_a: {_m(hard_arms['repro_a'], 'self_all_gw'):.6f}")
    print(f"hard46_self_gw_route_a2: {_m(hard_arms['route_a2'], 'self_all_gw'):.6f}")
    print(f"hard46_author_g_cs_bsp_4b: {_m(hard_arms['cs_bsp_4b'], 'author_all_g'):.6f}")
    print(f"hard46_author_g_repro_a: {_m(hard_arms['repro_a'], 'author_all_g'):.6f}")
    print(f"hard46_author_g_route_a2: {_m(hard_arms['route_a2'], 'author_all_g'):.6f}")
    print(f"v2_preregistered_gate_all_passed: {v2_gate['all_passed']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 Stage 3B Dev-100 Fair 4B Evaluator")
    ap.add_argument("--base", type=str, default="/data/users/zhujie/bzhang/a_group_pro5000")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--pretest-ckpt", type=str, required=True)
    ap.add_argument("--cs-bsp-model", type=str, required=True)
    ap.add_argument("--repro-a-model", type=str, required=True)
    ap.add_argument("--route-a2-model", type=str, required=True)
    ap.add_argument("--cs-bsp-api-base", type=str, required=True)
    ap.add_argument("--repro-a-api-base", type=str, required=True)
    ap.add_argument("--route-a2-api-base", type=str, default="")
    ap.add_argument("--eval-arms", type=str, default="cs_bsp_4b,repro_a,route_a2")
    ap.add_argument("--reuse-arm-jsonl", type=str, default="")
    ap.add_argument("--out-subdir", type=str, default="stage3_eval")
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
    return asyncio.run(run_dev100_eval_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
