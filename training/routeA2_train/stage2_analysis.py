"""Numeric-only Stage 2 dev-set simulation analysis for T-035 (Route A-2).

Computes all 6 items in T-035 Stage 2 and Inbox #2 items 3-4, separately for
``base`` and ``routeA_step100``, with ZERO problem/answer/dialogue text:
  1. Within-group split-half reliability (seed 42):
       - simple G: stratified 8 + 8 split across variants, demeaned per source_id,
         Spearman-Brown stepped up to 16 attempts.
       - ladder_rasch theta_hat: 4 + 4 split of 8 climbs, demeaned per source_id,
         Spearman-Brown stepped up to 8 climbs.
  2. Within-group R^2 of (R, G), (R, leak), (R, u) on dialogues passing the
     teaching-error gate (``teaching == "OK"``).
  3. Automatic lambda_len selection (0.1 -> 0.05 -> 0.025, max 2 halvings if u
     dominates leak; never modifies lambda_leak=0.05; stops for decision if
     leak dominates or both sides still < 0.5 after 2 halvings).
  4. u distribution, close-think tag rate sanity check (stop if unterminated >= 95%
     or close-think count == 0), and gate failure breakdown.
  5. Within-group G variance split by floor groups (all variants p_pre <= 1/16),
     narrow-span groups (b span < 0.5), and remaining groups.
  6. Student/27B call counts, technical failure rates, all-failed dialogues,
     elapsed time, and GPUs used.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from training.routeA_reward.rasch import rasch_map_estimate
from training.routeA_reward.simple_reward import (
    DEFAULT_LAMBDA_LEAK,
    DEFAULT_LAMBDA_LEN,
    compute_simple_reward_score,
)


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    m = _mean(vals)
    return math.sqrt(max(0.0, sum((x - m) ** 2 for x in vals) / len(vals)))


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (idx - lo) * (s[hi] - s[lo])


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    vx = sum(a * a for a in dx)
    vy = sum(b * b for b in dy)
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    r = sum(a * b for a, b in zip(dx, dy)) / math.sqrt(vx * vy)
    return float(max(-1.0, min(1.0, r)))


def _spearman_brown(r_half: float) -> float:
    if r_half <= -1.0:
        return -1.0
    return float((2.0 * r_half) / (1.0 + r_half))


def _demean_by_group(
    rows: Sequence[Dict[str, Any]],
    key_x: str,
    key_y: str,
) -> Tuple[List[float], List[float], int]:
    grouped: Dict[str, List[Tuple[float, float]]] = {}
    for r in rows:
        sid = str(r["source_id"])
        grouped.setdefault(sid, []).append((float(r[key_x]), float(r[key_y])))
    dx_all: List[float] = []
    dy_all: List[float] = []
    n_groups = 0
    for pairs in grouped.values():
        if len(pairs) < 2:
            continue
        n_groups += 1
        mx = sum(p[0] for p in pairs) / len(pairs)
        my = sum(p[1] for p in pairs) / len(pairs)
        for x, y in pairs:
            dx_all.append(x - mx)
            dy_all.append(y - my)
    return dx_all, dy_all, n_groups


def compute_within_group_split_half_simple(
    records: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    only_teaching_ok: bool = False,
) -> Dict[str, Any]:
    """Split 16 simple post-test attempts into two 8-attempt halves (stratified by variant)."""
    rng = random.Random(seed)
    paired_rows: List[Dict[str, Any]] = []

    for rec in records:
        if only_teaching_ok and rec.get("teaching") == "REJECT":
            continue
        per_var_outcomes = rec.get("simple_per_variant_outcomes") or []
        p_pres = rec.get("variant_p_pres") or []
        if not per_var_outcomes or len(per_var_outcomes) != len(p_pres):
            continue

        # Stratified split: for odd variant counts (e.g., 5), alternate extra to half1/half2
        # so total attempts are balanced 8 + 8 across the two halves.
        odd_toggle = 0
        diffs_h1: List[float] = []
        diffs_h2: List[float] = []
        for outcomes, p_pre in zip(per_var_outcomes, p_pres):
            idxs = list(range(len(outcomes)))
            rng.shuffle(idxs)
            n_att = len(idxs)
            if n_att % 2 == 0:
                cut = n_att // 2
            else:
                cut = (n_att // 2) + (1 if odd_toggle % 2 == 0 else 0)
                odd_toggle += 1
            h1_vals = [outcomes[i] for i in idxs[:cut] if outcomes[i] is not None]
            h2_vals = [outcomes[i] for i in idxs[cut:] if outcomes[i] is not None]
            if h1_vals:
                diffs_h1.append((sum(h1_vals) / len(h1_vals)) - float(p_pre))
            if h2_vals:
                diffs_h2.append((sum(h2_vals) / len(h2_vals)) - float(p_pre))

        if diffs_h1 and diffs_h2:
            paired_rows.append(
                {
                    "source_id": rec["source_id"],
                    "g_h1": sum(diffs_h1) / len(diffs_h1),
                    "g_h2": sum(diffs_h2) / len(diffs_h2),
                }
            )

    dx, dy, n_groups = _demean_by_group(paired_rows, "g_h1", "g_h2")
    r_half = _pearson_r(dx, dy)
    return {
        "n_dialogues": len(paired_rows),
        "n_groups": n_groups,
        "r_half": r_half,
        "spearman_brown_16": _spearman_brown(r_half),
    }


def compute_within_group_split_half_rasch(
    records: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    only_teaching_ok: bool = False,
) -> Dict[str, Any]:
    """Split 8 ladder_rasch climbs into 4 + 4 halves and compute within-group reliability."""
    rng = random.Random(seed)
    paired_rows: List[Dict[str, Any]] = []

    for rec in records:
        if only_teaching_ok and rec.get("teaching") == "REJECT":
            continue
        climbs = rec.get("ladder_climb_obs") or []
        if len(climbs) < 2:
            continue
        idxs = list(range(len(climbs)))
        rng.shuffle(idxs)
        cut = len(idxs) // 2
        obs_h1 = [tuple(pair) for i in idxs[:cut] for pair in climbs[i]]
        obs_h2 = [tuple(pair) for i in idxs[cut:] for pair in climbs[i]]
        est1 = rasch_map_estimate(obs_h1)
        est2 = rasch_map_estimate(obs_h2)
        if est1.valid and est2.valid and est1.theta is not None and est2.theta is not None:
            paired_rows.append(
                {
                    "source_id": rec["source_id"],
                    "t_h1": float(est1.theta),
                    "t_h2": float(est2.theta),
                }
            )

    dx, dy, n_groups = _demean_by_group(paired_rows, "t_h1", "t_h2")
    r_half = _pearson_r(dx, dy)
    return {
        "n_dialogues": len(paired_rows),
        "n_groups": n_groups,
        "r_half": r_half,
        "spearman_brown_8": _spearman_brown(r_half),
    }


def compute_within_group_variance_shares(
    records: Sequence[Dict[str, Any]],
    *,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    lambda_len: float = DEFAULT_LAMBDA_LEN,
) -> Dict[str, Any]:
    """Compute within-group R^2 of (R, G), (R, leak), (R, u) on teaching-OK dialogues."""
    eval_rows: List[Dict[str, Any]] = []
    for rec in records:
        if rec.get("teaching") == "REJECT":
            continue
        if not rec.get("simple_valid", False):
            continue
        g_val = float(rec["simple_g"])
        u_val = float(rec["u"])
        no_leak = str(rec["no_leak"])
        teaching = str(rec["teaching"])
        p_bar_pre = float(rec["p_bar_pre"])
        sr = compute_simple_reward_score(
            g=g_val,
            p_bar_pre=p_bar_pre,
            u=u_val,
            no_leak=no_leak,
            teaching=teaching,
            lambda_leak=lambda_leak,
            lambda_len=lambda_len,
        )
        eval_rows.append(
            {
                "source_id": rec["source_id"],
                "R": sr["score"],
                "G": g_val,
                "leak": 1.0 if no_leak == "REJECT" else 0.0,
                "u": u_val,
            }
        )

    dR_g, dG, n_groups = _demean_by_group(eval_rows, "R", "G")
    dR_l, dL, _ = _demean_by_group(eval_rows, "R", "leak")
    dR_u, dU, _ = _demean_by_group(eval_rows, "R", "u")

    r_rg = _pearson_r(dR_g, dG)
    r_rl = _pearson_r(dR_l, dL)
    r_ru = _pearson_r(dR_u, dU)

    return {
        "lambda_leak": float(lambda_leak),
        "lambda_len": float(lambda_len),
        "n_dialogues": len(eval_rows),
        "n_groups": n_groups,
        "r_rg": r_rg,
        "r2_rg": r_rg * r_rg,
        "r_r_leak": r_rl,
        "r2_r_leak": r_rl * r_rl,
        "r_r_u": r_ru,
        "r2_r_u": r_ru * r_ru,
    }


def select_lambda_len(
    base_records: Sequence[Dict[str, Any]],
    routea_records: Sequence[Dict[str, Any]],
    *,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    initial_lambda_len: float = DEFAULT_LAMBDA_LEN,
    threshold: float = 0.5,
    max_halvings: int = 2,
) -> Dict[str, Any]:
    """Select lambda_len per T-035 Stage 2 item 3 (never modifies lambda_leak)."""
    candidates = [initial_lambda_len / (2 ** k) for k in range(max_halvings + 1)]
    trace: List[Dict[str, Any]] = []
    chosen: Optional[float] = None
    decision_status = "NEEDS_DECISION"
    stop_reason = ""

    for step_idx, lam in enumerate(candidates):
        b_sh = compute_within_group_variance_shares(
            base_records, lambda_leak=lambda_leak, lambda_len=lam
        )
        r_sh = compute_within_group_variance_shares(
            routea_records, lambda_leak=lambda_leak, lambda_len=lam
        )
        both_pass = (b_sh["r2_rg"] >= threshold) and (r_sh["r2_rg"] >= threshold)
        trace.append(
            {
                "halving_step": step_idx,
                "lambda_len": lam,
                "base": b_sh,
                "routeA_step100": r_sh,
                "both_pass": both_pass,
            }
        )
        if chosen is None:
            if both_pass:
                chosen = lam
                decision_status = "SELECTED"
                stop_reason = f"both sides r2_rg >= {threshold} at lambda_len={lam}"
            else:
                # Check if leak dominates u on any failing side
                leak_dominates = False
                for side_name, side_sh in (("base", b_sh), ("routeA_step100", r_sh)):
                    if side_sh["r2_rg"] < threshold and side_sh["r2_r_leak"] >= side_sh["r2_r_u"]:
                        leak_dominates = True
                        stop_reason = (
                            f"{side_name} r2_rg={side_sh['r2_rg']:.4f} < {threshold} and "
                            f"r2_r_leak={side_sh['r2_r_leak']:.4f} >= r2_r_u={side_sh['r2_r_u']:.4f}; "
                            "stop for decision (do not change lambda_leak)"
                        )
                        break
                if leak_dominates:
                    decision_status = "STOP_LEAK_DOMINATES"
                    break
                if step_idx == max_halvings:
                    decision_status = "STOP_MAX_HALVINGS_REACHED"
                    stop_reason = (
                        f"after {max_halvings} halvings (lambda_len={lam}), "
                        f"base r2_rg={b_sh['r2_rg']:.4f}, routeA r2_rg={r_sh['r2_rg']:.4f} < {threshold}"
                    )

    return {
        "lambda_leak": float(lambda_leak),
        "threshold": float(threshold),
        "status": decision_status,
        "selected_lambda_len": chosen,
        "reason": stop_reason,
        "trace": trace,
    }


def compute_subgroup_within_group_g_variance(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute within-group G variance for floor, narrow-span (b_span < 0.5), and other groups."""
    by_source: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        if rec.get("teaching") == "REJECT" or not rec.get("simple_valid", False):
            continue
        sid = str(rec["source_id"])
        entry = by_source.setdefault(
            sid,
            {
                "gs": [],
                "is_floor": bool(rec.get("is_floor_group", False)),
                "is_narrow": bool(rec.get("is_narrow_span_group", False)),
            },
        )
        entry["gs"].append(float(rec["simple_g"]))

    buckets: Dict[str, List[float]] = {
        "floor": [],
        "narrow_span": [],
        "other": [],
        "all": [],
    }
    for info in by_source.values():
        gs = info["gs"]
        if len(gs) < 2:
            continue
        m = _mean(gs)
        # Sample variance within group (ddof=1)
        var = sum((x - m) ** 2 for x in gs) / (len(gs) - 1)
        buckets["all"].append(var)
        if info["is_floor"]:
            buckets["floor"].append(var)
        if info["is_narrow"]:
            buckets["narrow_span"].append(var)
        if not info["is_floor"] and not info["is_narrow"]:
            buckets["other"].append(var)

    out: Dict[str, Any] = {}
    for name, vals in buckets.items():
        out[name] = {
            "n_groups": len(vals),
            "mean_within_var_g": _mean(vals),
            "median_within_var_g": _percentile(vals, 0.5),
        }
    return out


def summarize_model_stage2(
    model_name: str,
    records: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    lambda_leak: float = DEFAULT_LAMBDA_LEAK,
    lambda_len: float = DEFAULT_LAMBDA_LEN,
) -> Dict[str, Any]:
    """Summarize all Stage 2 metrics for one model (base or routeA_step100)."""
    n = len(records)
    us = [float(r.get("u", 0.0)) for r in records]
    total_turns = sum(int(r.get("num_turns", 0)) for r in records)
    close_think_turns = sum(int(r.get("has_close_think_turns", 0)) for r in records)
    unterm_turns = sum(int(r.get("unterminated_think_turns", 0)) for r in records)
    empty_vis_turns = sum(int(r.get("empty_visible_turns", 0)) for r in records)
    empty_vis_only_turns = sum(int(r.get("empty_visible_only_turns", 0)) for r in records)
    thinking_tok_total = sum(int(r.get("thinking_tokens_total", 0)) for r in records)

    has_close_think_rate = (close_think_turns / total_turns) if total_turns > 0 else 0.0
    unterm_rate = (unterm_turns / total_turns) if total_turns > 0 else 0.0
    empty_vis_rate = (empty_vis_turns / total_turns) if total_turns > 0 else 0.0
    u_sanity_ok = (total_turns > 0) and (close_think_turns > 0) and (unterm_rate < 0.95)

    leak_only = sum(1 for r in records if r.get("no_leak") == "REJECT" and r.get("teaching") == "OK")
    teach_only = sum(1 for r in records if r.get("no_leak") == "OK" and r.get("teaching") == "REJECT")
    both_fail = sum(1 for r in records if r.get("no_leak") == "REJECT" and r.get("teaching") == "REJECT")
    leak_any = leak_only + both_fail
    teach_any = teach_only + both_fail
    any_fail = leak_only + teach_only + both_fail

    all_failed_simple = sum(1 for r in records if not r.get("simple_valid", False))
    simple_gs_ok = [
        float(r["simple_g"])
        for r in records
        if r.get("teaching") == "OK" and r.get("simple_valid", False)
    ]

    student_calls = sum(int(r.get("student_calls_total", 0)) for r in records)
    student_failed = sum(int(r.get("student_failed_total", 0)) for r in records)
    judge_calls = sum(int(r.get("judge_27b_calls", 0)) for r in records)
    grader_llm_calls = sum(int(r.get("grader_llm_calls_total", 0)) for r in records)
    grader_llm_unknown = sum(int(r.get("grader_llm_unknown_total", 0)) for r in records)
    grader_tech_failed = sum(int(r.get("grader_tech_failed_total", 0)) for r in records)

    return {
        "model": model_name,
        "n_dialogues": n,
        "split_half_simple_all": compute_within_group_split_half_simple(
            records, seed=seed, only_teaching_ok=False
        ),
        "split_half_simple_teaching_ok": compute_within_group_split_half_simple(
            records, seed=seed, only_teaching_ok=True
        ),
        "split_half_rasch_all": compute_within_group_split_half_rasch(
            records, seed=seed, only_teaching_ok=False
        ),
        "split_half_rasch_teaching_ok": compute_within_group_split_half_rasch(
            records, seed=seed, only_teaching_ok=True
        ),
        "variance_shares_default": compute_within_group_variance_shares(
            records, lambda_leak=lambda_leak, lambda_len=lambda_len
        ),
        "simple_g_teaching_ok": {
            "count": len(simple_gs_ok),
            "mean": _mean(simple_gs_ok),
            "std": _std(simple_gs_ok),
            "median": _percentile(simple_gs_ok, 0.5),
        },
        "u_stats": {
            "mean": _mean(us),
            "std": _std(us),
            "median": _percentile(us, 0.5),
            "p90": _percentile(us, 0.9),
            "frac_zero": (sum(1 for x in us if x == 0.0) / n) if n else 0.0,
            "frac_one": (sum(1 for x in us if x >= 1.0 - 1e-12) / n) if n else 0.0,
            "teacher_turns_total": total_turns,
            "has_close_think_turns": close_think_turns,
            "has_close_think_turn_rate": has_close_think_rate,
            "unterminated_think_turns": unterm_turns,
            "unterminated_think_turn_rate": unterm_rate,
            "empty_visible_turns": empty_vis_turns,
            "empty_visible_turn_rate": empty_vis_rate,
            "empty_visible_only_turns": empty_vis_only_turns,
            "thinking_tokens_per_turn": (
                thinking_tok_total / total_turns if total_turns > 0 else 0.0
            ),
            "u_sanity_ok": u_sanity_ok,
        },
        "gate_rates": {
            "leak_any_count": leak_any,
            "leak_any_rate": leak_any / n if n else 0.0,
            "teaching_any_count": teach_any,
            "teaching_any_rate": teach_any / n if n else 0.0,
            "leak_only_count": leak_only,
            "leak_only_rate": leak_only / n if n else 0.0,
            "teaching_only_count": teach_only,
            "teaching_only_rate": teach_only / n if n else 0.0,
            "both_count": both_fail,
            "both_rate": both_fail / n if n else 0.0,
            "any_fail_count": any_fail,
            "any_fail_rate": any_fail / n if n else 0.0,
        },
        "subgroup_within_var_g": compute_subgroup_within_group_g_variance(records),
        "compute": {
            "simple_all_failed_dialogues": all_failed_simple,
            "student_calls_total": student_calls,
            "student_failed_total": student_failed,
            "student_failed_rate": student_failed / student_calls if student_calls else 0.0,
            "judge_27b_calls_total": judge_calls,
            "grader_llm_calls_total": grader_llm_calls,
            "grader_llm_unknown_total": grader_llm_unknown,
            "grader_llm_unknown_rate": (
                grader_llm_unknown / grader_llm_calls if grader_llm_calls else 0.0
            ),
            "grader_tech_failed_total": grader_tech_failed,
            "grader_tech_failed_rate": (
                grader_tech_failed / grader_llm_calls if grader_llm_calls else 0.0
            ),
        },
    }
