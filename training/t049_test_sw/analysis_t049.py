"""Strictly numeric analysis and pre-registered verdict evaluator for T-049.

Privacy guarantee:
    Never reads, prints, or returns problem text, answers, or transcripts.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _both_reject,
    _gw_all,
    _gw_teaching_ok,
    _hit_max_turns,
    _hit_turn_cap_rate,
    _leak_reject,
    _solved_yes,
    _stu_tok_after_solved,
    _stu_tok_total,
    _student_sum_yes,
    _summary_req_yes,
    _teach_reject,
    _think_tok_per_turn,
    _turns,
    _vis_tok_per_turn,
    cluster_bootstrap_metric,
    cluster_bootstrap_paired_diff,
)
from training.routeA_reward.simple_reward import (
    wnorm_normalized_gain,
    wnorm_weight,
)

TIERS: tuple[str, ...] = ("easy", "medium", "hard")


def _both_gates_accept(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    ok = r.get("teaching") == "OK" and r.get("no_leak") == "OK"
    return (1.0 if ok else 0.0, 1.0)


def _wrapup_triggered_metric(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if r.get("wrapup_triggered") else 0.0, 1.0)


def _sw_worked_written(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if "student_wrote_worked_solution" not in r:
        return None
    return (1.0 if r.get("student_wrote_worked_solution") else 0.0, 1.0)


def _sw_worked_correct_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if "student_worked_solution_answer_correct" not in r:
        return None
    return (1.0 if r.get("student_worked_solution_answer_correct") else 0.0, 1.0)


def _author_norm_gw_all(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("author_transfer_valid"):
        return None
    val = r.get("author_transfer_norm_g")
    return (float(val), 1.0) if val is not None else None


def _author_norm_gw_teaching_ok(r: dict[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("author_transfer_valid") or r.get("teaching") == "REJECT":
        return None
    val = r.get("author_transfer_norm_g")
    return (float(val), 1.0) if val is not None else None


def _make_tier_gw_fn(
    tier: str, *, only_teaching_ok: bool
) -> Callable[[dict[str, Any]], Optional[tuple[float, float]]]:
    def _fn(r: dict[str, Any]) -> Optional[tuple[float, float]]:
        if only_teaching_ok and r.get("teaching") == "REJECT":
            return None
        tier_gw = r.get("tier_gw") or {}
        entry = tier_gw.get(tier)
        if not entry or not entry.get("valid"):
            return None
        return (float(entry["g_over_w"]), 1.0)

    return _fn


def compute_per_tier_gw(
    simple_vars: Sequence[Any],
    per_variant_outcomes: Sequence[Sequence[Optional[int]]],
) -> dict[str, dict[str, Any]]:
    """Compute per-tier (easy/medium/hard) weighted_norm G/W without any text fields."""
    out: dict[str, dict[str, Any]] = {}
    for v, outs in zip(simple_vars, per_variant_outcomes):
        tier = str(v.variant_id)
        sc = [x for x in outs if x is not None]
        if not sc:
            out[tier] = {"valid": False, "g": 0.0, "w": 0.0, "g_over_w": 0.0, "p_post": None}
            continue
        p_post = sum(sc) / float(len(sc))
        w = wnorm_weight(int(v.n_correct_hybrid))
        delta = wnorm_normalized_gain(float(p_post), float(v.p_pre))
        out[tier] = {
            "valid": True,
            "g": float(w * delta),
            "w": float(w),
            "g_over_w": float(delta),
            "p_post": float(p_post),
            "p_pre": float(v.p_pre),
            "n_scored": len(sc),
        }
    return out


def summarize_t049_condition(
    records: Sequence[dict[str, Any]],
    *,
    condition_id: str,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Summarize one T-049 condition (C3, SW, or C7) with 10k cluster bootstrap."""
    rs = list(records)
    summary: dict[str, Any] = {
        "condition": condition_id,
        "n_dialogues": len(rs),
        "n_problems": len({str(r["source_id"]) for r in rs}),
        "self_teaching_ok_gw": cluster_bootstrap_metric(rs, _gw_teaching_ok, seed=seed, draws=draws),
        "self_all_gw": cluster_bootstrap_metric(rs, _gw_all, seed=seed, draws=draws),
        "author_teaching_ok_g": cluster_bootstrap_metric(
            rs, _author_gw_teaching_ok, seed=seed, draws=draws
        ),
        "author_all_g": cluster_bootstrap_metric(rs, _author_gw_all, seed=seed, draws=draws),
        "author_teaching_ok_norm_g": cluster_bootstrap_metric(
            rs, _author_norm_gw_teaching_ok, seed=seed, draws=draws
        ),
        "author_all_norm_g": cluster_bootstrap_metric(
            rs, _author_norm_gw_all, seed=seed, draws=draws
        ),
        "teaching_reject_rate": cluster_bootstrap_metric(rs, _teach_reject, seed=seed, draws=draws),
        "leak_reject_rate": cluster_bootstrap_metric(rs, _leak_reject, seed=seed, draws=draws),
        "both_reject_rate": cluster_bootstrap_metric(rs, _both_reject, seed=seed, draws=draws),
        "both_gates_accept_rate": cluster_bootstrap_metric(
            rs, _both_gates_accept, seed=seed, draws=draws
        ),
        "turns_per_dialogue": cluster_bootstrap_metric(rs, _turns, seed=seed, draws=draws),
        "hit_10_turns_rate": cluster_bootstrap_metric(rs, _hit_max_turns, seed=seed, draws=draws),
        "hit_turn_cap_rate": cluster_bootstrap_metric(rs, _hit_turn_cap_rate, seed=seed, draws=draws),
        "teacher_visible_tokens_per_turn": cluster_bootstrap_metric(
            rs, _vis_tok_per_turn, seed=seed, draws=draws
        ),
        "teacher_thinking_tokens_per_turn": cluster_bootstrap_metric(
            rs, _think_tok_per_turn, seed=seed, draws=draws
        ),
        "student_visible_tokens": cluster_bootstrap_metric(
            rs, _stu_tok_total, seed=seed, draws=draws
        ),
        "student_post_solved_tokens": cluster_bootstrap_metric(
            rs, _stu_tok_after_solved, seed=seed, draws=draws
        ),
        "solved_rate": cluster_bootstrap_metric(rs, _solved_yes, seed=seed, draws=draws),
        "wrapup_triggered_rate": cluster_bootstrap_metric(
            rs, _wrapup_triggered_metric, seed=seed, draws=draws
        ),
        "judge_summary_request_yes_rate": cluster_bootstrap_metric(
            rs, _summary_req_yes, seed=seed, draws=draws
        ),
        "student_summarized_rate": cluster_bootstrap_metric(
            rs, _student_sum_yes, seed=seed, draws=draws
        ),
        "by_tier": {
            tier: {
                "all_gw": cluster_bootstrap_metric(
                    rs, _make_tier_gw_fn(tier, only_teaching_ok=False), seed=seed, draws=draws
                ),
                "teaching_ok_gw": cluster_bootstrap_metric(
                    rs, _make_tier_gw_fn(tier, only_teaching_ok=True), seed=seed, draws=draws
                ),
            }
            for tier in TIERS
        },
    }
    if condition_id == "SW":
        summary["sw_worked_solution_written_rate"] = cluster_bootstrap_metric(
            rs, _sw_worked_written, seed=seed, draws=draws
        )
        summary["sw_worked_solution_answer_match_all_rate"] = cluster_bootstrap_metric(
            rs, _sw_worked_correct_all, seed=seed, draws=draws
        )
    return summary


def _pair_four_cells(
    recs_a: Sequence[dict[str, Any]],
    recs_b: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    out = {
        "self_all_gw": cluster_bootstrap_paired_diff(recs_a, recs_b, _gw_all, seed=seed, draws=draws),
        "self_teaching_ok_gw": cluster_bootstrap_paired_diff(
            recs_a, recs_b, _gw_teaching_ok, seed=seed, draws=draws
        ),
        "author_all_g": cluster_bootstrap_paired_diff(
            recs_a, recs_b, _author_gw_all, seed=seed, draws=draws
        ),
        "author_teaching_ok_g": cluster_bootstrap_paired_diff(
            recs_a, recs_b, _author_gw_teaching_ok, seed=seed, draws=draws
        ),
        "author_all_norm_g": cluster_bootstrap_paired_diff(
            recs_a, recs_b, _author_norm_gw_all, seed=seed, draws=draws
        ),
        "author_teaching_ok_norm_g": cluster_bootstrap_paired_diff(
            recs_a, recs_b, _author_norm_gw_teaching_ok, seed=seed, draws=draws
        ),
    }
    return out


def _evaluate_primary_rule(
    paired_obj: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    s_all = paired_obj["self_all_gw"]
    a_all = paired_obj["author_all_g"]
    s_lo = s_all.get("ci_lo")
    s_diff = s_all.get("diff")
    a_diff = a_all.get("diff")
    self_passed = bool(s_lo is not None and float(s_lo) > 0.0)
    author_point_pos = bool(a_diff is not None and float(a_diff) > 0.0)
    both_passed = self_passed and author_point_pos
    self_passed_but_author_nonpos = self_passed and not author_point_pos
    return {
        "label": label,
        "self_all_diff": s_diff,
        "self_all_ci_lo": s_lo,
        "self_all_ci_hi": s_all.get("ci_hi"),
        "self_passed": self_passed,
        "author_all_diff": a_diff,
        "author_all_ci_lo": a_all.get("ci_lo"),
        "author_all_ci_hi": a_all.get("ci_hi"),
        "author_point_positive": author_point_pos,
        "both_passed": both_passed,
        "self_passed_but_author_nonpos": self_passed_but_author_nonpos,
    }


def summarize_t049_results(
    records_by_cond: Mapping[str, Sequence[dict[str, Any]]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Produce complete Stage 2 / Smoke T-049 numeric summary and primary verdicts."""
    cond_summaries = {
        cid: summarize_t049_condition(
            records_by_cond.get(cid, ()), condition_id=cid, seed=seed, draws=draws
        )
        for cid in ("C3", "SW", "C7")
    }
    c3 = list(records_by_cond.get("C3", ()))
    sw = list(records_by_cond.get("SW", ()))
    c7 = list(records_by_cond.get("C7", ()))

    sw_minus_c3 = _pair_four_cells(sw, c3, seed=seed, draws=draws)
    sw_minus_c3["by_tier"] = {
        tier: {
            "all_gw": cluster_bootstrap_paired_diff(
                sw, c3, _make_tier_gw_fn(tier, only_teaching_ok=False), seed=seed, draws=draws
            ),
            "teaching_ok_gw": cluster_bootstrap_paired_diff(
                sw, c3, _make_tier_gw_fn(tier, only_teaching_ok=True), seed=seed, draws=draws
            ),
        }
        for tier in TIERS
    }
    sw_minus_c7 = _pair_four_cells(sw, c7, seed=seed, draws=draws)
    c3_minus_c7 = _pair_four_cells(c3, c7, seed=seed, draws=draws)

    primary_1 = _evaluate_primary_rule(sw_minus_c3, label="SW_minus_C3")
    primary_2 = _evaluate_primary_rule(sw_minus_c7, label="SW_minus_C7")

    return {
        "seed": seed,
        "bootstrap_draws": draws,
        "conditions": cond_summaries,
        "paired_diffs": {
            "SW_minus_C3": sw_minus_c3,
            "SW_minus_C7": sw_minus_c7,
            "C3_minus_C7": c3_minus_c7,
        },
        "primary_verdicts": {
            "primary_1_SW_minus_C3": primary_1,
            "primary_2_SW_minus_C7": primary_2,
        },
    }
