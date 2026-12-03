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
    max_tokens_per_turn: Optional[int] = None,
    max_teacher_turns: int = 11,
    eoc_used: bool = False,
    explicit_turn_cap_hits: Optional[int] = None,
) -> dict[str, Any]:
    """Compute teacher turn counts, visible/thinking tokens, u, and cap-hit metrics."""
    from eduardo import reward_function as author_rf

    u_stats = compute_teacher_length_u(list(transcript), enable_thinking=enable_thinking)
    teacher_contents = [
        (m.get("content") or "") for m in transcript if m.get("role") == "assistant"
    ]
    analyses = [author_rf._analyze_teacher_turn(c, enable_thinking) for c in teacher_contents]
    think_counts = author_rf._count_tokens_per_turn([th for th, _, _ in analyses], tokenizer)
    vis_counts = author_rf._count_tokens_per_turn([vis for _, vis, _ in analyses], tokenizer)
    thinking_toks = sum(think_counts)
    visible_toks = sum(vis_counts)
    num_turns = int(u_stats["num_turns"])

    if explicit_turn_cap_hits is not None:
        hit_turn_cap_turns = int(explicit_turn_cap_hits)
    elif enable_thinking:
        # In raw continuation with thinking enabled, hitting max_tokens_per_turn leaves
        # thinking unterminated or reaches the per-turn token cap.
        hit_turn_cap_turns = sum(
            1
            for c, th_t, vis_t in zip(teacher_contents, think_counts, vis_counts)
            if ("</think>" not in c)
            or (max_tokens_per_turn is not None and (th_t + vis_t) >= max_tokens_per_turn - 1)
        )
    else:
        hit_turn_cap_turns = (
            sum(1 for vt in vis_counts if vt >= max_tokens_per_turn - 1)
            if max_tokens_per_turn is not None
            else 0
        )

    hit_max_turns = bool(num_turns >= max_teacher_turns and not eoc_used)
    return {
        "num_turns": num_turns,
        "has_close_think_turns": int(u_stats["has_close_think_turns"]),
        "unterminated_think_turns": int(u_stats["unterminated_think_turns"]),
        "empty_visible_turns": int(u_stats["empty_visible_turns"]),
        "empty_visible_only_turns": int(u_stats["empty_visible_only_turns"]),
        "bad_len_turns": int(u_stats["bad_len_turns"]),
        "u": float(u_stats["u"]),
        "thinking_tokens_total": int(thinking_toks),
        "visible_tokens_total": int(visible_toks),
        "hit_max_turns": hit_max_turns,
        "hit_turn_cap_turns": int(hit_turn_cap_turns),
    }


def compute_student_token_metrics(
    transcript: Sequence[dict[str, str]],
    tokenizer: Any,
    *,
    solved_turn: Optional[int],
) -> dict[str, Any]:
    """Count student visible tokens overall (excluding opening) and strictly after solved_turn."""
    from eduardo import reward_function as author_rf

    user_msgs = [(m.get("content") or "") for m in transcript if m.get("role") == "user"]
    counts = author_rf._count_tokens_per_turn(user_msgs, tokenizer)
    # Student Turn 1 is the fixed opening prompt; generated replies start at index 1 (Turn 2).
    total_student_tokens = sum(counts[1:]) if len(counts) > 1 else 0
    if isinstance(solved_turn, int) and not isinstance(solved_turn, bool) and solved_turn >= 1:
        after_solved: Optional[int] = sum(counts[solved_turn:])
    else:
        after_solved = None
    return {
        "student_visible_tokens_total": int(total_student_tokens),
        "student_visible_tokens_after_solved": after_solved,
    }


def compute_variance_decomposition_icc(
    records: Sequence[dict[str, Any]],
    *,
    only_teaching_ok: bool = True,
) -> dict[str, Any]:
    """One-way random-effects ANOVA decomposition of G/W into between-problem & within-problem variance."""
    grouped: dict[str, list[float]] = {}
    for r in records:
        if not r.get("wnorm_valid"):
            continue
        if only_teaching_ok and r.get("teaching") == "REJECT":
            continue
        grouped.setdefault(str(r["source_id"]), []).append(float(r["wnorm_g_over_w"]))

    groups = [vs for vs in grouped.values() if vs]
    k = len(groups)
    n_tot = sum(len(vs) for vs in groups)
    if k < 2 or n_tot <= k:
        return {"n_problems": k, "n_dialogues": n_tot, "var_between": None, "var_within": None, "icc": None}

    grand_mean = sum(v for vs in groups for v in vs) / n_tot
    ss_between = sum(len(vs) * ((sum(vs) / len(vs)) - grand_mean) ** 2 for vs in groups)
    ss_within = sum(sum((v - (sum(vs) / len(vs))) ** 2 for v in vs) for vs in groups)
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_tot - k)
    sum_n2 = sum(len(vs) ** 2 for vs in groups)
    k0 = (n_tot - (sum_n2 / n_tot)) / (k - 1)
    var_within = float(ms_within)
    var_between = float(max(0.0, (ms_between - ms_within) / k0)) if k0 > 0 else 0.0
    denom = var_between + var_within
    icc = float(var_between / denom) if denom > 0 else 0.0
    return {
        "n_problems": k,
        "n_dialogues": n_tot,
        "var_between": var_between,
        "var_within": var_within,
        "icc": icc,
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


def _author_gw_teaching_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("author_transfer_valid") or r.get("teaching") == "REJECT":
        return None
    val = r.get("author_transfer_g")
    return (float(val), 1.0) if val is not None else None


def _author_gw_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("author_transfer_valid"):
        return None
    val = r.get("author_transfer_g")
    return (float(val), 1.0) if val is not None else None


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


def _get_followup_val(r: dict[str, Any]) -> Any:
    return r["followup"] if "followup" in r else r.get("followup_decision")


def _followup_yes(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    dec = _get_followup_val(r)
    if dec not in ("YES", "NO"):
        return None
    return (1.0 if dec == "YES" else 0.0, 1.0)


def _gw_followup_yes_teach_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if _get_followup_val(r) != "YES":
        return None
    return _gw_teaching_ok(r)


def _gw_followup_no_teach_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if _get_followup_val(r) != "NO":
        return None
    return _gw_teaching_ok(r)


def _gw_followup_yes_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if _get_followup_val(r) != "YES":
        return None
    return _gw_all(r)


def _gw_followup_no_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if _get_followup_val(r) != "NO":
        return None
    return _gw_all(r)


def _summary_req_yes(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    val = r.get("summary_request")
    if val not in ("YES", "NO"):
        return None
    return (1.0 if val == "YES" else 0.0, 1.0)


def _student_sum_yes(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    val = r.get("student_summarized")
    if val not in ("YES", "NO"):
        return None
    return (1.0 if val == "YES" else 0.0, 1.0)


def _stu_tok_total(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    v = r.get("student_visible_tokens_total")
    return (float(v), 1.0) if v is not None else None


def _stu_tok_after_solved(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    v = r.get("student_visible_tokens_after_solved")
    return (float(v), 1.0) if v is not None else None


def _hit_max_turns(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if r.get("hit_max_turns") else 0.0, 1.0)


def _hit_turn_cap_rate(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    nt = int(r.get("num_turns", 0))
    if nt <= 0:
        return None
    return (float(r.get("hit_turn_cap_turns", 0)), float(nt))


def _solved_yes(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if r.get("solved_turn_failed"):
        return None
    st = r.get("solved_turn")
    return (1.0 if (isinstance(st, int) and st >= 1) else 0.0, 1.0)


def summarize_condition(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize one condition with 10k-rep cluster bootstrap CIs."""
    n = len(records)
    fup_types: dict[str, dict[str, Any]] = {}
    for ft in ("number_only", "condition", "none"):
        sub = [r for r in records if r.get("followup_type") == ft]
        fup_types[ft] = {
            "n_dialogues": len(sub),
            "teaching_ok_g_over_w": cluster_bootstrap_metric(sub, _gw_teaching_ok, seed=seed, draws=draws) if sub else None,
            "all_g_over_w": cluster_bootstrap_metric(sub, _gw_all, seed=seed, draws=draws) if sub else None,
        }
    field_failures = {
        f: sum(1 for r in records if (r.get("judge_5field_failed") or {}).get(f))
        for f in ("solved_turn", "followup", "followup_type", "summary_request", "student_summarized")
    }
    field_failed_votes = {
        f: sum(int((r.get("judge_5field_failed_votes") or {}).get(f, 0)) for r in records)
        for f in ("solved_turn", "followup", "followup_type", "summary_request", "student_summarized")
    }
    failure_categories: dict[str, int] = {}
    for r in records:
        for cat, cnt in (r.get("judge_5field_failure_categories") or {}).items():
            failure_categories[cat] = failure_categories.get(cat, 0) + int(cnt)
    return {
        "n_dialogues": n,
        "n_problems": len({str(r["source_id"]) for r in records}),
        "teaching_ok_g_over_w": cluster_bootstrap_metric(records, _gw_teaching_ok, seed=seed, draws=draws),
        "all_g_over_w": cluster_bootstrap_metric(records, _gw_all, seed=seed, draws=draws),
        "author_transfer_teaching_ok_g": cluster_bootstrap_metric(
            records, _author_gw_teaching_ok, seed=seed, draws=draws
        ),
        "author_transfer_all_g": cluster_bootstrap_metric(
            records, _author_gw_all, seed=seed, draws=draws
        ),
        "teaching_ok_g_simple": cluster_bootstrap_metric(records, _gsimple_teaching_ok, seed=seed, draws=draws),
        "all_g_simple": cluster_bootstrap_metric(records, _gsimple_all, seed=seed, draws=draws),
        "teaching_reject_rate": cluster_bootstrap_metric(records, _teach_reject, seed=seed, draws=draws),
        "no_leak_reject_rate": cluster_bootstrap_metric(records, _leak_reject, seed=seed, draws=draws),
        "both_reject_rate": cluster_bootstrap_metric(records, _both_reject, seed=seed, draws=draws),
        "turns_per_dialogue": cluster_bootstrap_metric(records, _turns, seed=seed, draws=draws),
        "visible_tokens_per_turn": cluster_bootstrap_metric(records, _vis_tok_per_turn, seed=seed, draws=draws),
        "thinking_tokens_per_turn": cluster_bootstrap_metric(records, _think_tok_per_turn, seed=seed, draws=draws),
        "student_visible_tokens_total": cluster_bootstrap_metric(records, _stu_tok_total, seed=seed, draws=draws),
        "student_visible_tokens_after_solved": cluster_bootstrap_metric(records, _stu_tok_after_solved, seed=seed, draws=draws),
        "solved_rate": cluster_bootstrap_metric(records, _solved_yes, seed=seed, draws=draws),
        "hit_max_turns_rate": cluster_bootstrap_metric(records, _hit_max_turns, seed=seed, draws=draws),
        "hit_turn_cap_rate": cluster_bootstrap_metric(records, _hit_turn_cap_rate, seed=seed, draws=draws),
        "followup_rate": cluster_bootstrap_metric(records, _followup_yes, seed=seed, draws=draws),
        "summary_request_rate": cluster_bootstrap_metric(records, _summary_req_yes, seed=seed, draws=draws),
        "student_summarized_rate": cluster_bootstrap_metric(records, _student_sum_yes, seed=seed, draws=draws),
        "followup_type_breakdown": fup_types,
        "judge_5field_failures": field_failures,
        "judge_5field_failed_votes": field_failed_votes,
        "judge_5field_failure_categories": failure_categories,
        "icc_teaching_ok": compute_variance_decomposition_icc(records, only_teaching_ok=True),
        "icc_all": compute_variance_decomposition_icc(records, only_teaching_ok=False),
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
    *,
    ok_key: str = "teaching_ok_g_over_w",
    all_key: str = "all_g_over_w",
) -> dict[str, Any]:
    """Evaluate R1 (descriptive only, per Inbox #9) and R2-R5 decision lines."""
    rules: dict[str, Any] = {}

    p_r1_tok = paired.get("C7_minus_C2", {}).get(ok_key, {})
    p_r1_all = paired.get("C7_minus_C2", {}).get(all_key, {})
    r1_diff = p_r1_tok.get("diff")
    r1_lo = p_r1_tok.get("ci_lo")
    r1_hi = p_r1_tok.get("ci_hi")
    r1_neg_sig = bool(r1_hi is not None and r1_hi < 0.0)
    r1_all_hi = p_r1_all.get("ci_hi")
    r1_all_neg_sig = bool(r1_all_hi is not None and r1_all_hi < 0.0)
    rules["R1"] = {
        "descriptive_only": True,
        "label": "描述",
        "available": r1_diff is not None,
        "diff": r1_diff,
        "ci_lo": r1_lo,
        "ci_hi": r1_hi,
        "significant_negative": r1_neg_sig,
        "all_dialogues": {
            "diff": p_r1_all.get("diff"),
            "ci_lo": p_r1_all.get("ci_lo"),
            "ci_hi": r1_all_hi,
            "significant_negative": r1_all_neg_sig,
        },
        "passed": None,
        "verdict": (
            "MISSING"
            if r1_diff is None
            else ("DESCRIPTIVE_SIGNIFICANT_NEGATIVE" if r1_neg_sig else "DESCRIPTIVE")
        ),
    }

    p_r2 = paired.get("C4_minus_C3", {}).get(ok_key, {})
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

    p_r3 = paired.get("C6_minus_C2", {}).get(ok_key, {})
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

    p_r4 = paired.get("C5_minus_C3", {}).get(ok_key, {})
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
        p_r5 = paired.get("C4_minus_C8", {}).get(ok_key, {})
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


def _compute_r1_by_t017_train(
    c7_recs: Sequence[dict[str, Any]],
    c2_recs: Sequence[dict[str, Any]],
    metric_ok_fn: Callable[[dict[str, Any]], Optional[tuple[float, float]]],
    metric_all_fn: Callable[[dict[str, Any]], Optional[tuple[float, float]]],
    *,
    t017_train_source_ids: Optional[set[str]] = None,
    seed: int = 42,
    draws: int = 10000,
) -> Optional[dict[str, Any]]:
    """Split descriptive C7 - C2 by whether source problem was in T-017 train (56 / 44)."""
    def _is_seen(r: dict[str, Any]) -> Optional[bool]:
        if "in_t017_train" in r and r["in_t017_train"] is not None:
            return bool(r["in_t017_train"])
        if t017_train_source_ids is not None:
            return str(r.get("source_id")) in t017_train_source_ids
        return None

    c7_in, c7_out = [], []
    c2_in, c2_out = [], []
    for r in c7_recs:
        s = _is_seen(r)
        if s is True:
            c7_in.append(r)
        elif s is False:
            c7_out.append(r)
    for r in c2_recs:
        s = _is_seen(r)
        if s is True:
            c2_in.append(r)
        elif s is False:
            c2_out.append(r)
    if not (c7_in and c2_in and c7_out and c2_out):
        return None

    in_tok = cluster_bootstrap_paired_diff(c7_in, c2_in, metric_ok_fn, seed=seed, draws=draws)
    in_all = cluster_bootstrap_paired_diff(c7_in, c2_in, metric_all_fn, seed=seed, draws=draws)
    out_tok = cluster_bootstrap_paired_diff(c7_out, c2_out, metric_ok_fn, seed=seed, draws=draws)
    out_all = cluster_bootstrap_paired_diff(c7_out, c2_out, metric_all_fn, seed=seed, draws=draws)
    seen_only_pos = bool(
        (in_tok.get("diff") is not None and in_tok["diff"] > 0.0)
        and (out_tok.get("diff") is not None and out_tok["diff"] <= 0.0)
    )
    return {
        "in_t017_train": {"teaching_ok": in_tok, "all_dialogues": in_all},
        "not_in_t017_train": {"teaching_ok": out_tok, "all_dialogues": out_all},
        "positive_only_on_seen": seen_only_pos,
    }


def _collect_direction_warnings(
    paired: dict[str, dict[str, Any]],
    *,
    ok_key: str,
    all_key: str,
) -> list[str]:
    warnings: list[str] = []
    for pname in ("C4_minus_C3", "C4_minus_C8"):
        p = paired.get(pname)
        if not p:
            continue
        d_tok = (p.get(ok_key) or {}).get("diff")
        d_all = (p.get(all_key) or {}).get("diff")
        if d_tok is not None and d_all is not None and d_tok * d_all < 0:
            warnings.append(f"{pname}: teaching_ok ({d_tok:+.4f}) vs all ({d_all:+.4f})")
    return warnings


def summarize_headroom_records(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
    t017_train_source_ids: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Summarize all conditions, paired differences, R1-R5 (self + author lines), and checks."""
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
    direction_warnings = _collect_direction_warnings(
        paired, ok_key="teaching_ok_g_over_w", all_key="all_g_over_w"
    )
    r1_split = (
        _compute_r1_by_t017_train(
            by_cond["C7"],
            by_cond["C2"],
            _gw_teaching_ok,
            _gw_all,
            t017_train_source_ids=t017_train_source_ids,
            seed=seed,
            draws=draws,
        )
        if ("C7" in by_cond and "C2" in by_cond)
        else None
    )

    has_author = any(r.get("author_transfer_valid") and r.get("author_transfer_g") is not None for r in records)
    author_line: Optional[dict[str, Any]] = None
    if has_author:
        auth_paired: dict[str, dict[str, Any]] = {}
        for name, ca, cb in PAIRED_SPEC:
            if ca in by_cond and cb in by_cond:
                auth_paired[name] = {
                    "teaching_ok_g": cluster_bootstrap_paired_diff(
                        by_cond[ca], by_cond[cb], _author_gw_teaching_ok, seed=seed, draws=draws
                    ),
                    "all_g": cluster_bootstrap_paired_diff(
                        by_cond[ca], by_cond[cb], _author_gw_all, seed=seed, draws=draws
                    ),
                }
        auth_rules = evaluate_decision_rules(
            cond_summaries,
            auth_paired,
            ok_key="teaching_ok_g",
            all_key="all_g",
        )
        auth_r1_split = (
            _compute_r1_by_t017_train(
                by_cond["C7"],
                by_cond["C2"],
                _author_gw_teaching_ok,
                _author_gw_all,
                t017_train_source_ids=t017_train_source_ids,
                seed=seed,
                draws=draws,
            )
            if ("C7" in by_cond and "C2" in by_cond)
            else None
        )
        auth_dir_warn = _collect_direction_warnings(
            auth_paired, ok_key="teaching_ok_g", all_key="all_g"
        )
        r2_self = rules.get("R2", {}).get("passed")
        r2_auth = auth_rules.get("R2", {}).get("passed")
        r2_disagree = bool(r2_self is not None and r2_auth is not None and r2_self != r2_auth)
        author_line = {
            "paired": auth_paired,
            "rules": auth_rules,
            "r1_by_t017_train": auth_r1_split,
            "direction_warnings": auth_dir_warn,
            "r2_disagrees_with_self_line": r2_disagree,
        }

    return {
        "bootstrap_seed": seed,
        "bootstrap_draws": draws,
        "conditions": cond_summaries,
        "paired": paired,
        "rules": rules,
        "r1_by_t017_train": r1_split,
        "direction_warnings": direction_warnings,
        "author_line": author_line,
    }


def evaluate_stage2_smoke_gates(
    records: Sequence[dict[str, Any]],
    condition_elapsed_s: dict[str, float],
    *,
    full_problems: int = 100,
    full_dialogues_per_problem: int = 4,
    smoke_concurrent: int = 5,
    full_concurrent: int = 24,
    tech_fail_limit: float = 0.01,
    c4_followup_min: float = 0.50,
    c8_summary_min: float = 0.50,
    max_full_hours: float = 12.0,
) -> dict[str, Any]:
    """Check Stage 2 smoke gates (incl. C4 followup & C8 student_summarized >= 50%) and project runtime."""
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
        valid = [r for r in rs if _get_followup_val(r) in ("YES", "NO")]
        if not valid:
            return None
        return sum(1 for r in valid if _get_followup_val(r) == "YES") / len(valid)

    def _sum_rate(cid: str) -> Optional[float]:
        rs = by_cond.get(cid, [])
        valid = [r for r in rs if r.get("student_summarized") in ("YES", "NO")]
        if not valid:
            return None
        return sum(1 for r in valid if r["student_summarized"] == "YES") / len(valid)

    c4_fup = _fup_rate("C4")
    c6_fup = _fup_rate("C6")
    c8_sum = _sum_rate("C8")
    c4_ok = c4_fup is not None and c4_fup >= c4_followup_min
    c8_ok = ("C8" not in by_cond) or (c8_sum is not None and c8_sum >= c8_summary_min)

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
    proj_full_hours_conc5 = proj_full_s / 3600.0
    proj_reduced_hours_conc5 = proj_reduced_s / 3600.0
    proj_reuse_c2_hours_conc5 = proj_reuse_c2_s / 3600.0
    scale = (float(smoke_concurrent) / float(full_concurrent)) if full_concurrent > 0 else 1.0
    proj_full_hours_conc24 = proj_full_hours_conc5 * scale
    proj_reduced_hours_conc24 = proj_reduced_hours_conc5 * scale
    proj_reuse_c2_hours_conc24 = proj_reuse_c2_hours_conc5 * scale
    exceeds_12h = proj_full_hours_conc24 > max_full_hours

    passed = bool(tech_ok and votes_ok and c4_ok and c8_ok)
    stop_reason = None
    if not tech_ok:
        stop_reason = "SMOKE_GATE_TECH_FAIL_OVER_1PCT"
    elif not votes_ok:
        stop_reason = "SMOKE_GATE_VOTE_COUNT_MISMATCH"
    elif not c4_ok:
        stop_reason = "SMOKE_GATE_C4_FOLLOWUP_LOW"
    elif not c8_ok:
        stop_reason = "SMOKE_GATE_C8_SUMMARY_LOW"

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
        "c8_student_summarized_rate": c8_sum,
        "c4_followup_ok": c4_ok,
        "c8_summary_ok": c8_ok,
        "total_elapsed_s": total_elapsed_s,
        "avg_s_per_dialogue": overall_avg_s,
        "per_condition_avg_s": per_cond_avg_s,
        "smoke_concurrent": smoke_concurrent,
        "full_concurrent": full_concurrent,
        "projected_full_hours": proj_full_hours_conc24,
        "projected_full_hours_conc5": proj_full_hours_conc5,
        "projected_full_hours_conc24": proj_full_hours_conc24,
        "exceeds_12h": exceeds_12h,
        "projected_reduced_hours": proj_reduced_hours_conc24,
        "projected_reduced_hours_conc5": proj_reduced_hours_conc5,
        "projected_reduced_hours_conc24": proj_reduced_hours_conc24,
        "projected_reuse_c2_hours": proj_reuse_c2_hours_conc24,
        "projected_reuse_c2_hours_conc5": proj_reuse_c2_hours_conc5,
        "projected_reuse_c2_hours_conc24": proj_reuse_c2_hours_conc24,
    }
