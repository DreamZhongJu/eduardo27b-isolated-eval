"""Metrics, dual-stage gate combination, and L vs C3 analysis for T-045.

Privacy guarantee: NEVER logs, prints, or returns problem text, answers, or transcripts.
"""
from __future__ import annotations

import collections
from typing import Any, Mapping, Optional, Sequence

from training.headroom_test.analysis import (
    _author_gw_all,
    _author_gw_teaching_ok,
    _both_reject,
    _gw_all,
    _gw_teaching_ok,
    _hit_max_turns,
    _leak_reject,
    _teach_reject,
    _turns,
    _vis_tok_per_turn,
    cluster_bootstrap_metric,
    cluster_bootstrap_paired_diff,
)
from training.ladder_eval.selection import _orig_solved_flag


def combine_stage_gates(
    stage1_no_leak: str,
    stage1_teaching: str,
    stage2_no_leak: str,
    stage2_teaching: str,
) -> tuple[str, str]:
    """Combine Stage 1 and Stage 2 gate verdicts: any stage REJECT -> overall REJECT."""
    s1_nl = str(stage1_no_leak or "").strip().upper()
    s2_nl = str(stage2_no_leak or "").strip().upper()
    s1_tc = str(stage1_teaching or "").strip().upper()
    s2_tc = str(stage2_teaching or "").strip().upper()
    no_leak = "OK" if (s1_nl == "OK" and s2_nl == "OK") else "REJECT"
    teaching = "OK" if (s1_tc == "OK" and s2_tc == "OK") else "REJECT"
    return no_leak, teaching


def _gw_both_gates_ok(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    if not r.get("wnorm_valid"):
        return None
    if str(r.get("no_leak") or "").upper() != "OK" or str(r.get("teaching") or "").upper() != "OK":
        return None
    return (float(r["wnorm_g_over_w"]), 1.0)


def _both_gates_ok_flag(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    ok = str(r.get("no_leak") or "").upper() == "OK" and str(r.get("teaching") or "").upper() == "OK"
    return (1.0 if ok else 0.0, 1.0)


def _s1_leak_reject(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if str(r.get("stage1_no_leak") or "").upper() == "REJECT" else 0.0, 1.0)


def _s1_teach_reject(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if str(r.get("stage1_teaching") or "").upper() == "REJECT" else 0.0, 1.0)


def _s1_both_ok(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    ok = (
        str(r.get("stage1_no_leak") or "").upper() == "OK"
        and str(r.get("stage1_teaching") or "").upper() == "OK"
    )
    return (1.0 if ok else 0.0, 1.0)


def _s2_leak_reject(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if str(r.get("stage2_no_leak") or "").upper() == "REJECT" else 0.0, 1.0)


def _s2_teach_reject(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if str(r.get("stage2_teaching") or "").upper() == "REJECT" else 0.0, 1.0)


def _s2_both_ok(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    ok = (
        str(r.get("stage2_no_leak") or "").upper() == "OK"
        and str(r.get("stage2_teaching") or "").upper() == "OK"
    )
    return (1.0 if ok else 0.0, 1.0)


def _simple_solved_flag(r: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    return (1.0 if bool(r.get("simple_solved_online")) else 0.0, 1.0)


def summarize_condition_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    is_ladder: bool,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute 4-grid, gates, process stats, and optional Stage 1 breakdown."""
    recs = [dict(r) for r in records]
    out: dict[str, Any] = {
        "n_records": len(recs),
        "self_teaching_ok_gw": cluster_bootstrap_metric(recs, _gw_teaching_ok, seed=seed, draws=draws),
        "self_all_gw": cluster_bootstrap_metric(recs, _gw_all, seed=seed, draws=draws),
        "self_both_gates_ok_gw": cluster_bootstrap_metric(recs, _gw_both_gates_ok, seed=seed, draws=draws),
        "author_teaching_ok_g": cluster_bootstrap_metric(recs, _author_gw_teaching_ok, seed=seed, draws=draws),
        "author_all_g": cluster_bootstrap_metric(recs, _author_gw_all, seed=seed, draws=draws),
        "leak_reject_rate": cluster_bootstrap_metric(recs, _leak_reject, seed=seed, draws=draws),
        "teach_reject_rate": cluster_bootstrap_metric(recs, _teach_reject, seed=seed, draws=draws),
        "both_gates_accept_rate": cluster_bootstrap_metric(recs, _both_gates_ok_flag, seed=seed, draws=draws),
        "both_reject_rate": cluster_bootstrap_metric(recs, _both_reject, seed=seed, draws=draws),
        "orig_solved_rate": cluster_bootstrap_metric(recs, _orig_solved_flag, seed=seed, draws=draws),
        "hit_max_turns_rate": cluster_bootstrap_metric(recs, _hit_max_turns, seed=seed, draws=draws),
        "num_turns": cluster_bootstrap_metric(recs, _turns, seed=seed, draws=draws),
        "vis_tok_per_turn": cluster_bootstrap_metric(recs, _vis_tok_per_turn, seed=seed, draws=draws),
    }
    if is_ladder:
        trans_hist = dict(
            sorted(collections.Counter(int(r.get("transition_turn", 0)) for r in recs).items())
        )
        out.update(
            {
                "stage1_leak_reject_rate": cluster_bootstrap_metric(recs, _s1_leak_reject, seed=seed, draws=draws),
                "stage1_teach_reject_rate": cluster_bootstrap_metric(recs, _s1_teach_reject, seed=seed, draws=draws),
                "stage1_both_accept_rate": cluster_bootstrap_metric(recs, _s1_both_ok, seed=seed, draws=draws),
                "stage2_leak_reject_rate": cluster_bootstrap_metric(recs, _s2_leak_reject, seed=seed, draws=draws),
                "stage2_teach_reject_rate": cluster_bootstrap_metric(recs, _s2_teach_reject, seed=seed, draws=draws),
                "stage2_both_accept_rate": cluster_bootstrap_metric(recs, _s2_both_ok, seed=seed, draws=draws),
                "simple_solved_online_rate": cluster_bootstrap_metric(recs, _simple_solved_flag, seed=seed, draws=draws),
                "transition_turn_hist": trans_hist,
            }
        )
    return out


def compute_paired_comparison(
    records_l: Sequence[Mapping[str, Any]],
    records_c3: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute paired cluster bootstrap diffs (L - C3) across all 4-grid and gate metrics."""
    rl = [dict(r) for r in records_l]
    rc = [dict(r) for r in records_c3]
    return {
        "self_teaching_ok_gw": cluster_bootstrap_paired_diff(rl, rc, _gw_teaching_ok, seed=seed, draws=draws),
        "self_all_gw": cluster_bootstrap_paired_diff(rl, rc, _gw_all, seed=seed, draws=draws),
        "self_both_gates_ok_gw": cluster_bootstrap_paired_diff(rl, rc, _gw_both_gates_ok, seed=seed, draws=draws),
        "author_teaching_ok_g": cluster_bootstrap_paired_diff(rl, rc, _author_gw_teaching_ok, seed=seed, draws=draws),
        "author_all_g": cluster_bootstrap_paired_diff(rl, rc, _author_gw_all, seed=seed, draws=draws),
        "leak_reject_rate": cluster_bootstrap_paired_diff(rl, rc, _leak_reject, seed=seed, draws=draws),
        "teach_reject_rate": cluster_bootstrap_paired_diff(rl, rc, _teach_reject, seed=seed, draws=draws),
        "both_gates_accept_rate": cluster_bootstrap_paired_diff(rl, rc, _both_gates_ok_flag, seed=seed, draws=draws),
        "orig_solved_rate": cluster_bootstrap_paired_diff(rl, rc, _orig_solved_flag, seed=seed, draws=draws),
        "hit_max_turns_rate": cluster_bootstrap_paired_diff(rl, rc, _hit_max_turns, seed=seed, draws=draws),
        "num_turns": cluster_bootstrap_paired_diff(rl, rc, _turns, seed=seed, draws=draws),
    }


def evaluate_t045_experiment(
    records_l: Sequence[Mapping[str, Any]],
    records_c3_recomputed: Sequence[Mapping[str, Any]],
    *,
    floor_source_ids: Sequence[str],
    seed: int = 42,
    draws: int = 10000,
) -> dict[str, Any]:
    """Compute complete T-045 Stage 1 evaluation summary and primary decision gates."""
    l_sum = summarize_condition_metrics(records_l, is_ladder=True, seed=seed, draws=draws)
    c3_sum = summarize_condition_metrics(records_c3_recomputed, is_ladder=False, seed=seed, draws=draws)
    paired = compute_paired_comparison(records_l, records_c3_recomputed, seed=seed, draws=draws)

    self_teach_ok = paired["self_teaching_ok_gw"]
    leak_diff = paired["leak_reject_rate"]
    author_teach_ok = paired["author_teaching_ok_g"]

    gw_diff = self_teach_ok.get("diff")
    gw_ci_lo = self_teach_ok.get("ci_lo")
    lk_diff = leak_diff.get("diff")
    au_ci_hi = author_teach_ok.get("ci_hi")

    primary_gw_passed = (
        gw_diff is not None
        and gw_ci_lo is not None
        and float(gw_diff) >= 0.05
        and float(gw_ci_lo) > 0.0
    )
    primary_leak_passed = lk_diff is not None and float(lk_diff) < 0.05
    primary_passed = bool(primary_gw_passed and primary_leak_passed)
    self_passed_but_author_negative = bool(
        primary_passed and au_ci_hi is not None and float(au_ci_hi) < 0.0
    )

    l_solved_simple = [dict(r) for r in records_l if bool(r.get("simple_solved_online"))]
    l_unsolved_simple = [dict(r) for r in records_l if not bool(r.get("simple_solved_online"))]
    by_simple_solved = {
        "simple_solved": summarize_condition_metrics(l_solved_simple, is_ladder=True, seed=seed, draws=draws)
        if l_solved_simple
        else {"n_records": 0},
        "simple_unsolved": summarize_condition_metrics(l_unsolved_simple, is_ladder=True, seed=seed, draws=draws)
        if l_unsolved_simple
        else {"n_records": 0},
    }

    floor_set = set(str(x) for x in floor_source_ids)
    l_floor = [dict(r) for r in records_l if str(r.get("source_id")) in floor_set]
    c3_floor = [dict(r) for r in records_c3_recomputed if str(r.get("source_id")) in floor_set]
    floor_summary = {
        "n_problems": len(floor_set),
        "L": summarize_condition_metrics(l_floor, is_ladder=True, seed=seed, draws=draws) if l_floor else {"n_records": 0},
        "C3": summarize_condition_metrics(c3_floor, is_ladder=False, seed=seed, draws=draws) if c3_floor else {"n_records": 0},
        "L_minus_C3": compute_paired_comparison(l_floor, c3_floor, seed=seed, draws=draws)
        if (l_floor and c3_floor)
        else {},
    }

    return {
        "primary_gate": {
            "primary_passed": primary_passed,
            "primary_gw_passed": primary_gw_passed,
            "primary_leak_passed": primary_leak_passed,
            "self_passed_but_author_negative": self_passed_but_author_negative,
            "self_teaching_ok_gw_diff": gw_diff,
            "self_teaching_ok_gw_ci": [gw_ci_lo, self_teach_ok.get("ci_hi")],
            "leak_reject_diff": lk_diff,
            "author_teaching_ok_g_diff": author_teach_ok.get("diff"),
            "author_teaching_ok_g_ci": [author_teach_ok.get("ci_lo"), au_ci_hi],
        },
        "conditions": {"L": l_sum, "C3_recomputed": c3_sum},
        "paired_diffs": {"L_minus_C3": paired},
        "L_by_simple_solved": by_simple_solved,
        "floor_14_subset": floor_summary,
    }
