"""Numeric-only analysis, G/W parity, cluster bootstrap, R1-R4 rules, and Stage 2 gates for T-038.

Privacy guarantee: never reads, prints, or returns problem text, answers, or transcripts.
"""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Optional, Sequence

from training.routeA_reward.simple_reward import (
    SimpleVariant,
    compute_teacher_length_u,
    compute_weighted_norm_reward,
)


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def compute_dialogue_wnorm_gw(
    variants: Sequence[SimpleVariant],
    per_variant_p_post: Sequence[Optional[float]],
) -> dict[str, Any]:
    """Compute per-dialogue weighted_norm G, W, G/W directly via T-035's function.

    Passes ``teaching="OK"`` so actual post-test outcomes are always evaluated
    (gate filtering is done at aggregation time).
    """
    res = compute_weighted_norm_reward(
        variants=variants,
        per_variant_p_post=per_variant_p_post,
        u=0.0,
        no_leak="OK",
        teaching="OK",
    )
    return {
        "valid": bool(res["valid"]),
        "g": float(res["g"]),
        "w": float(res["w"]),
        "g_over_w": float(res["g_over_w"]),
    }


def compute_teacher_turn_metrics(
    transcript: Sequence[dict[str, str]],
    tokenizer: Any,
    *,
    enable_thinking: bool,
) -> dict[str, Any]:
    """Compute teacher turn counts, visible/thinking tokens, and u via T-035/author helpers."""
    from eduardo import reward_function as author_rf

    u_stats = compute_teacher_length_u(list(transcript), enable_thinking=enable_thinking)
    teacher_contents = [
        (m.get("content") or "") for m in transcript if m.get("role") == "assistant"
    ]
    analyses = [author_rf._analyze_teacher_turn(c, enable_thinking) for c in teacher_contents]
    thinking_toks = sum(
        author_rf._count_tokens_per_turn([th for th, _, _ in analyses], tokenizer)
    )
    visible_toks = sum(
        author_rf._count_tokens_per_turn([vis for _, vis, _ in analyses], tokenizer)
    )
    return {
        "num_turns": int(u_stats["num_turns"]),
        "has_close_think_turns": int(u_stats["has_close_think_turns"]),
        "unterminated_think_turns": int(u_stats["unterminated_think_turns"]),
        "empty_visible_turns": int(u_stats["empty_visible_turns"]),
        "empty_visible_only_turns": int(u_stats["empty_visible_only_turns"]),
        "bad_len_turns": int(u_stats["bad_len_turns"]),
        "u": float(u_stats["u"]),
        "thinking_tokens_total": int(thinking_toks),
        "visible_tokens_total": int(visible_toks),
    }


def _group_by_problem(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault(str(r["source_id"]), []).append(r)
    return grouped


def _eval_ratio_over_problems(
    grouped: dict[str, list[dict[str, Any]]],
    problem_ids: Sequence[str],
    ratio_fn: Callable[[dict[str, Any]], Optional[tuple[float, float]]],
) -> tuple[Optional[float], int]:
    num = 0.0
    den = 0.0
    used = 0
    for pid in problem_ids:
        for rec in grouped.get(pid, ()):
            pair = ratio_fn(rec)
            if pair is None:
                continue
            num += pair[0]
            den += pair[1]
            used += 1
    if den <= 0.0 or used == 0:
        return None, 0
    return num / den, used


def cluster_bootstrap_metric(
    records: Sequence[dict[str, Any]],
    ratio_fn: Callable[[dict[str, Any]], Optional[tuple[float, float]]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Problem-level cluster bootstrap mean and [2.5%, 97.5%] percentile CI."""
    grouped = _group_by_problem(records)
    problem_ids = sorted(grouped.keys())
    point, n_used = _eval_ratio_over_problems(grouped, problem_ids, ratio_fn)
    n_probs_used = sum(
        1 for pid in problem_ids if any(ratio_fn(r) is not None for r in grouped[pid])
    )
    if point is None or not problem_ids:
        return {
            "mean": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_dialogues": n_used,
            "n_problems": n_probs_used,
            "valid_draws": 0,
        }

    rng = random.Random(seed)
    k = len(problem_ids)
    boot_vals: list[float] = []
    for _ in range(draws):
        sampled_ids = rng.choices(problem_ids, k=k)
        val, _ = _eval_ratio_over_problems(grouped, sampled_ids, ratio_fn)
        if val is not None:
            boot_vals.append(val)
    boot_vals.sort()
    return {
        "mean": float(point),
        "ci_lo": _percentile(boot_vals, 0.025) if boot_vals else None,
        "ci_hi": _percentile(boot_vals, 0.975) if boot_vals else None,
        "n_dialogues": n_used,
        "n_problems": n_probs_used,
        "valid_draws": len(boot_vals),
    }


def cluster_bootstrap_paired_diff(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    ratio_fn: Callable[[dict[str, Any]], Optional[tuple[float, float]]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Problem-level paired cluster bootstrap difference (A - B)."""
    ga = _group_by_problem(records_a)
    gb = _group_by_problem(records_b)
    shared_ids = sorted(set(ga.keys()) & set(gb.keys()))
    mean_a, na = _eval_ratio_over_problems(ga, shared_ids, ratio_fn)
    mean_b, nb = _eval_ratio_over_problems(gb, shared_ids, ratio_fn)
    if mean_a is None or mean_b is None or not shared_ids:
        return {
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "n_a": na,
            "n_b": nb,
            "n_paired_problems": len(shared_ids),
            "valid_draws": 0,
        }

    rng = random.Random(seed)
    k = len(shared_ids)
    diffs: list[float] = []
    for _ in range(draws):
        sampled_ids = rng.choices(shared_ids, k=k)
        va, _ = _eval_ratio_over_problems(ga, sampled_ids, ratio_fn)
        vb, _ = _eval_ratio_over_problems(gb, sampled_ids, ratio_fn)
        if va is not None and vb is not None:
            diffs.append(va - vb)
    diffs.sort()
    return {
        "diff": float(mean_a - mean_b),
        "ci_lo": _percentile(diffs, 0.025) if diffs else None,
        "ci_hi": _percentile(diffs, 0.975) if diffs else None,
        "mean_a": float(mean_a),
        "mean_b": float(mean_b),
        "n_a": na,
        "n_b": nb,
        "n_paired_problems": len(shared_ids),
        "valid_draws": len(diffs),
    }


def _gw_teaching_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("wnorm_valid") or r.get("teaching") == "REJECT":
        return None
    return (float(r["wnorm_g_over_w"]), 1.0)


def _gw_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("wnorm_valid"):
        return None
    return (float(r["wnorm_g_over_w"]), 1.0)


def _gsimple_teaching_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("simple_valid") or r.get("teaching") == "REJECT":
        return None
    return (float(r["simple_g"]), 1.0)


def _gsimple_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("simple_valid"):
        return None
    return (float(r["simple_g"]), 1.0)


def _teach_reject(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if r.get("teaching") == "REJECT" else 0.0, 1.0)


def _leak_reject(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if r.get("no_leak") == "REJECT" else 0.0, 1.0)


def _both_reject(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    both = r.get("teaching") == "REJECT" and r.get("no_leak") == "REJECT"
    return (1.0 if both else 0.0, 1.0)


def _turns(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    return (float(r.get("num_turns", 0)), 1.0)


def _vis_tok_per_turn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    nt = int(r.get("num_turns", 0))
    if nt <= 0:
        return None
    return (float(r.get("visible_tokens_total", 0)), float(nt))


def _think_tok_per_turn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    nt = int(r.get("num_turns", 0))
    if nt <= 0:
        return None
    return (float(r.get("thinking_tokens_total", 0)), float(nt))


def _followup_yes(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    dec = r.get("followup_decision")
    if dec not in ("YES", "NO"):
        return None
    return (1.0 if dec == "YES" else 0.0, 1.0)


def _gw_followup_yes_teach_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("followup_decision") != "YES":
        return None
    return _gw_teaching_ok(r)


def _gw_followup_no_teach_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("followup_decision") != "NO":
        return None
    return _gw_teaching_ok(r)


def _gw_followup_yes_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("followup_decision") != "YES":
        return None
    return _gw_all(r)


def _gw_followup_no_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("followup_decision") != "NO":
        return None
    return _gw_all(r)


def summarize_condition(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize one condition with 10k-rep cluster bootstrap CIs."""
    n = len(records)
    return {
        "n_dialogues": n,
        "n_problems": len({str(r["source_id"]) for r in records}),
        "teaching_ok_g_over_w": cluster_bootstrap_metric(records, _gw_teaching_ok, seed=seed, draws=draws),
        "all_g_over_w": cluster_bootstrap_metric(records, _gw_all, seed=seed, draws=draws),
        "teaching_ok_g_simple": cluster_bootstrap_metric(records, _gsimple_teaching_ok, seed=seed, draws=draws),
        "all_g_simple": cluster_bootstrap_metric(records, _gsimple_all, seed=seed, draws=draws),
        "teaching_reject_rate": cluster_bootstrap_metric(records, _teach_reject, seed=seed, draws=draws),
        "no_leak_reject_rate": cluster_bootstrap_metric(records, _leak_reject, seed=seed, draws=draws),
        "both_reject_rate": cluster_bootstrap_metric(records, _both_reject, seed=seed, draws=draws),
        "turns_per_dialogue": cluster_bootstrap_metric(records, _turns, seed=seed, draws=draws),
        "visible_tokens_per_turn": cluster_bootstrap_metric(records, _vis_tok_per_turn, seed=seed, draws=draws),
        "thinking_tokens_per_turn": cluster_bootstrap_metric(records, _think_tok_per_turn, seed=seed, draws=draws),
        "followup_rate": cluster_bootstrap_metric(records, _followup_yes, seed=seed, draws=draws),
        "followup_yes_teaching_ok_g_over_w": cluster_bootstrap_metric(
            records, _gw_followup_yes_teach_ok, seed=seed, draws=draws
        ),
        "followup_no_teaching_ok_g_over_w": cluster_bootstrap_metric(
            records, _gw_followup_no_teach_ok, seed=seed, draws=draws
        ),
        "followup_yes_all_g_over_w": cluster_bootstrap_metric(
            records, _gw_followup_yes_all, seed=seed, draws=draws
        ),
        "followup_no_all_g_over_w": cluster_bootstrap_metric(
            records, _gw_followup_no_all, seed=seed, draws=draws
        ),
        "compute": {
            "tutor_calls_total": sum(int(r.get("num_turns", 0)) for r in records),
            "student_calls_total": sum(int(r.get("student_calls_total", 0)) for r in records),
            "student_failed_total": sum(int(r.get("student_failed_total", 0)) for r in records),
            "grader_llm_calls_total": sum(int(r.get("grader_llm_calls_total", 0)) for r in records),
            "grader_tech_failed_total": sum(int(r.get("grader_tech_failed_total", 0)) for r in records),
            "gate_votes_total": sum(int(r.get("gate_votes_total", 0)) for r in records),
            "followup_votes_total": sum(int(r.get("followup_votes_total", 0)) for r in records),
            "followup_tech_failed_votes_total": sum(
                int(r.get("followup_tech_failed_votes", 0)) for r in records
            ),
        },
    }


PAIRED_SPEC = (
    ("C7_minus_C2", "C7", "C2"),
    ("C4_minus_C3", "C4", "C3"),
    ("C6_minus_C2", "C6", "C2"),
    ("C5_minus_C3", "C5", "C3"),
    ("C4_minus_C8", "C4", "C8"),
)


def evaluate_decision_rules(
    cond_summaries: dict[str, dict[str, Any]],
    paired: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate R1-R5 pre-registered decision lines."""
    rules: dict[str, Any] = {}

    p_r1 = paired.get("C7_minus_C2", {}).get("teaching_ok_g_over_w", {})
    r1_diff = p_r1.get("diff")
    r1_lo = p_r1.get("ci_lo")
    r1_positive = r1_diff is not None and r1_diff > 0.0
    r1_ci_pos = r1_lo is not None and r1_lo > 0.0
    r1_pass = bool(r1_positive and r1_ci_pos)
    rules["R1"] = {
        "available": r1_diff is not None,
        "diff": r1_diff,
        "ci_lo": r1_lo,
        "ci_hi": p_r1.get("ci_hi"),
        "diff_gt_0": r1_positive,
        "ci_lo_gt_0": r1_ci_pos,
        "passed": r1_pass,
        "verdict": "PASS" if r1_pass else ("MISSING" if r1_diff is None else "FAIL_STOP_CHECK_MEASUREMENT"),
    }

    if not r1_pass:
        for rk in ("R2", "R3", "R4", "R5"):
            rules[rk] = {"verdict": "DEFERRED_R1_NOT_MET", "passed": None}
        return rules

    p_r2 = paired.get("C4_minus_C3", {}).get("teaching_ok_g_over_w", {})
    r2_diff = p_r2.get("diff")
    r2_lo = p_r2.get("ci_lo")
    c4_leak = (cond_summaries.get("C4", {}).get("no_leak_reject_rate") or {}).get("mean")
    c3_leak = (cond_summaries.get("C3", {}).get("no_leak_reject_rate") or {}).get("mean")
    leak_diff = (c4_leak - c3_leak) if (c4_leak is not None and c3_leak is not None) else None
    r2_pass = bool(
        r2_diff is not None
        and r2_lo is not None
        and r2_diff >= 0.05
        and r2_lo > 0.0
        and leak_diff is not None
        and leak_diff <= 0.05
    )
    rules["R2"] = {
        "diff": r2_diff,
        "ci_lo": r2_lo,
        "ci_hi": p_r2.get("ci_hi"),
        "leak_diff": leak_diff,
        "passed": r2_pass,
        "verdict": "PASS_ROUTE_D_HAS_HEADROOM" if r2_pass else "NOT_MET",
    }

    p_r3 = paired.get("C6_minus_C2", {}).get("teaching_ok_g_over_w", {})
    r3_diff = p_r3.get("diff")
    r3_lo = p_r3.get("ci_lo")
    r3_pass = bool(r3_diff is not None and r3_lo is not None and r3_diff > 0.0 and r3_lo > 0.0)
    rules["R3"] = {
        "diff": r3_diff,
        "ci_lo": r3_lo,
        "ci_hi": p_r3.get("ci_hi"),
        "passed": r3_pass,
        "verdict": "PASS_PROMPT_COLD_START_WORKS" if r3_pass else "NEED_SMALL_SFT_COLD_START",
    }

    p_r4 = paired.get("C5_minus_C3", {}).get("teaching_ok_g_over_w", {})
    r4_diff = p_r4.get("diff")
    r4_capped = bool(r4_diff is not None and r4_diff < 0.10)
    rules["R4"] = {
        "diff": r4_diff,
        "ci_lo": p_r4.get("ci_lo"),
        "ci_hi": p_r4.get("ci_hi"),
        "ceiling_hit": r4_capped,
        "verdict": "CEILING_LIMITED_RETHINK_SETUP" if r4_capped else "HEADROOM_EXISTS",
    }

    if not r2_pass:
        rules["R5"] = {"verdict": "DEFERRED_R2_NOT_MET", "passed": None}
    else:
        p_r5 = paired.get("C4_minus_C8", {}).get("teaching_ok_g_over_w", {})
        r5_diff = p_r5.get("diff")
        r5_lo = p_r5.get("ci_lo")
        r5_pass = bool(r5_diff is not None and r5_lo is not None and r5_diff > 0.0 and r5_lo > 0.0)
        rules["R5"] = {
            "diff": r5_diff,
            "ci_lo": r5_lo,
            "ci_hi": p_r5.get("ci_hi"),
            "passed": r5_pass,
            "verdict": "PASS_PERTURBATION_MATTERS" if r5_pass else "NOT_MET_RETHINK_SELLING_POINT",
        }
    return rules


def summarize_headroom_records(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize all conditions, 4 paired differences, and R1-R4 rules."""
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    cond_summaries = {
        cid: summarize_condition(rs, seed=seed, draws=draws)
        for cid, rs in sorted(by_cond.items())
    }
    paired: dict[str, dict[str, Any]] = {}
    for name, ca, cb in PAIRED_SPEC:
        if ca in by_cond and cb in by_cond:
            paired[name] = {
                "teaching_ok_g_over_w": cluster_bootstrap_paired_diff(
                    by_cond[ca], by_cond[cb], _gw_teaching_ok, seed=seed, draws=draws
                ),
                "all_g_over_w": cluster_bootstrap_paired_diff(
                    by_cond[ca], by_cond[cb], _gw_all, seed=seed, draws=draws
                ),
            }
    rules = evaluate_decision_rules(cond_summaries, paired)
    return {
        "bootstrap_seed": seed,
        "bootstrap_draws": draws,
        "conditions": cond_summaries,
        "paired": paired,
        "rules": rules,
    }


def evaluate_stage2_smoke_gates(
    records: Sequence[dict[str, Any]],
    condition_elapsed_s: dict[str, float],
    *,
    full_problems: int = 100,
    full_dialogues_per_problem: int = 4,
    tech_fail_limit: float = 0.01,
    c4_followup_min: float = 0.50,
    max_full_hours: float = 12.0,
) -> dict[str, Any]:
    """Check Stage 2 smoke gates and project full-run duration."""
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    n_dlgs = len(records)
    student_calls = sum(int(r.get("student_calls_total", 0)) for r in records)
    student_failed = sum(int(r.get("student_failed_total", 0)) for r in records)
    tutor_failed = sum(1 for r in records if r.get("tutor_failed"))
    grader_calls = sum(int(r.get("grader_llm_calls_total", 0)) for r in records)
    grader_failed = sum(int(r.get("grader_tech_failed_total", 0)) for r in records)
    gate_votes = sum(int(r.get("gate_votes_total", 0)) for r in records)
    followup_votes = sum(int(r.get("followup_votes_total", 0)) for r in records)
    followup_failed = sum(int(r.get("followup_tech_failed_votes", 0)) for r in records)

    rates = {
        "tutor_fail_rate": (tutor_failed / n_dlgs) if n_dlgs else 1.0,
        "student_fail_rate": (student_failed / student_calls) if student_calls else 0.0,
        "grader_fail_rate": (grader_failed / grader_calls) if grader_calls else 0.0,
        "followup_fail_rate": (followup_failed / followup_votes) if followup_votes else 0.0,
    }
    tech_ok = all(v <= tech_fail_limit for v in rates.values())
    expected_gate_votes = 6 * n_dlgs
    expected_followup_votes = 3 * n_dlgs
    votes_ok = (gate_votes == expected_gate_votes) and (followup_votes == expected_followup_votes)

    def _fup_rate(cid: str) -> Optional[float]:
        rs = by_cond.get(cid, [])
        valid = [r for r in rs if r.get("followup_decision") in ("YES", "NO")]
        if not valid:
            return None
        return sum(1 for r in valid if r["followup_decision"] == "YES") / len(valid)

    c4_fup = _fup_rate("C4")
    c6_fup = _fup_rate("C6")
    c4_ok = c4_fup is not None and c4_fup >= c4_followup_min

    per_cond_avg_s: dict[str, float] = {}
    proj_full_s = 0.0
    proj_reduced_s = 0.0
    proj_reuse_c2_s = 0.0
    for cid, rs in sorted(by_cond.items()):
        el = float(condition_elapsed_s.get(cid, 0.0))
        avg_s = el / len(rs) if rs else 0.0
        per_cond_avg_s[cid] = avg_s
        proj_full_s += avg_s * full_problems * full_dialogues_per_problem
        d_red = 2 if cid in ("C1", "C3", "C5") else full_dialogues_per_problem
        proj_reduced_s += avg_s * full_problems * d_red
        if cid != "C2":
            proj_reuse_c2_s += avg_s * full_problems * full_dialogues_per_problem

    total_elapsed_s = sum(float(v) for v in condition_elapsed_s.values())
    overall_avg_s = (total_elapsed_s / n_dlgs) if n_dlgs else 0.0
    proj_full_hours = proj_full_s / 3600.0
    proj_reduced_hours = proj_reduced_s / 3600.0
    proj_reuse_c2_hours = proj_reuse_c2_s / 3600.0
    exceeds_12h = proj_full_hours > max_full_hours

    passed = bool(tech_ok and votes_ok and c4_ok)
    stop_reason = None
    if not tech_ok:
        stop_reason = "SMOKE_GATE_TECH_FAIL_OVER_1PCT"
    elif not votes_ok:
        stop_reason = "SMOKE_GATE_VOTE_COUNT_MISMATCH"
    elif not c4_ok:
        stop_reason = "SMOKE_GATE_C4_FOLLOWUP_LOW"

    return {
        "passed": passed,
        "stop_reason": stop_reason,
        "n_dialogues": n_dlgs,
        "rates": rates,
        "tech_ok": tech_ok,
        "gate_votes": gate_votes,
        "expected_gate_votes": expected_gate_votes,
        "followup_votes": followup_votes,
        "expected_followup_votes": expected_followup_votes,
        "votes_ok": votes_ok,
        "c4_followup_rate": c4_fup,
        "c6_followup_rate": c6_fup,
        "c8_followup_rate": _fup_rate("C8"),
        "c4_followup_ok": c4_ok,
        "total_elapsed_s": total_elapsed_s,
        "avg_s_per_dialogue": overall_avg_s,
        "per_condition_avg_s": per_cond_avg_s,
        "projected_full_hours": proj_full_hours,
        "exceeds_12h": exceeds_12h,
        "projected_reduced_hours": proj_reduced_hours,
        "projected_reuse_c2_hours": proj_reuse_c2_hours,
    }
