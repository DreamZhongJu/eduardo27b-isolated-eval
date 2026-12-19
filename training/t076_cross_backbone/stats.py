"""T-076 statistical analysis, key reconciliation, process metrics, and cost/latency tables.

Implements the exact T-076 v1 & Common Spec (2026-12-19) statistical protocol:
  - Primary metric: Tiered-HW weighted normalized gain (G/W) across all classrooms.
  - Secondary metrics: Eduardo-HW raw gain G, pre/post raw accuracies on both lines.
  - Problem-level equal weighting after averaging 4 rollouts per problem.
  - Paired problem-level bootstrap: 10,000 resamples, seed=42, shared draw indices across all
    7 arms; DiD (C3 - C1) - (A6 - A1) computed within-problem on the same draws.
  - Reports point estimates & 95% CIs in percentage points (pp).
  - Reconciles all (problem_id, arm_id, rollout_idx) and (hw_key, sample_idx) keys;
    hard-flags missing/duplicate keys and >1% per-arm technical failure rate.
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.stats import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    MAX_TECH_FAIL_RATE,
    _percentile,
    classify_ci,
    compute_phase2_five_rates,
)
from training.t076_cross_backbone.arm_configs import T076_ALL_ARMS

# Scheduled T-076 pairwise comparisons: (label, tier, arm_a, arm_b) computing (arm_a - arm_b)
T076_SCHEDULED_COMPARISONS: tuple[tuple[str, str, str, str], ...] = (
    ("C3 - C1", "主对照", "C3", "C1"),
    ("C3 - A4", "同基座系统", "C3", "A4"),
    ("C2 - C1", "收尾贡献", "C2", "C1"),
    ("C3 - C2", "其余策略增量", "C3", "C2"),
    ("C1 - A1", "基座参照", "C1", "A1"),
    ("A4 - C1", "官方相对基座", "A4", "C1"),
    ("A3 - A1", "3.6 复核", "A3", "A1"),
    ("A6 - A3", "3.6 复核", "A6", "A3"),
    ("A6 - A1", "3.6 复核", "A6", "A1"),
)

T076_EXPLORATORY_DID = ("(C3 - C1) - (A6 - A1)", "探索", ("C3", "C1"), ("A6", "A1"))


def _summary_stats(vals: Sequence[float]) -> dict[str, Any]:
    clean = sorted(float(v) for v in vals if v is not None and not math.isnan(float(v)))
    if not clean:
        return {"valid_n": 0, "mean": None, "median": None, "p95": None}
    return {
        "valid_n": len(clean),
        "mean": round(sum(clean) / len(clean), 4),
        "median": round(_percentile(clean, 0.50), 4),
        "p95": round(_percentile(clean, 0.95), 4),
    }


def reconcile_slots_and_posttest(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_problem_ids: Sequence[str],
    expected_arms: Sequence[str] = T076_ALL_ARMS,
    rollouts_per_problem: int = 4,
    expected_hw_keys_by_problem: Optional[Mapping[str, Sequence[str]]] = None,
    k_samples: int = 16,
) -> dict[str, Any]:
    """Reconcile exact rollout slots and posttest sample keys; detect missing/dup/out-of-order/>1% fail."""
    expected_slots: set[tuple[str, str, int]] = set()
    for pid in expected_problem_ids:
        for arm in expected_arms:
            for ridx in range(int(rollouts_per_problem)):
                expected_slots.add((str(pid), str(arm), int(ridx)))

    seen_slots: dict[tuple[str, str, int], int] = {}
    duplicate_slots: list[tuple[str, str, int]] = []
    unexpected_slots: list[tuple[str, str, int]] = []
    out_of_order_count = 0
    prev_sort_key: Optional[tuple[str, str, int]] = None

    missing_hw_samples: list[str] = []
    duplicate_hw_samples: list[str] = []
    arm_calls: dict[str, int] = {a: 0 for a in expected_arms}
    arm_failures: dict[str, int] = {a: 0 for a in expected_arms}
    arm_retries: dict[str, int] = {a: 0 for a in expected_arms}

    for rec in records:
        pid = str(rec.get("problem_id", ""))
        arm = str(rec.get("arm_id", ""))
        ridx = int(rec.get("rollout_idx", -1))
        slot = (pid, arm, ridx)

        if prev_sort_key is not None and slot < prev_sort_key:
            out_of_order_count += 1
        prev_sort_key = slot

        seen_slots[slot] = seen_slots.get(slot, 0) + 1
        if seen_slots[slot] > 1:
            duplicate_slots.append(slot)
        if slot not in expected_slots:
            unexpected_slots.append(slot)

        if arm in arm_calls:
            arm_calls[arm] += int(rec.get("calls", 0))
            arm_failures[arm] += int(rec.get("failures", 0))
            arm_retries[arm] += int(rec.get("retries", 0))

        # Reconcile posttest hw_key x sample_idx if provided
        if expected_hw_keys_by_problem is not None and pid in expected_hw_keys_by_problem:
            pt_samples = rec.get("posttest_samples")
            if isinstance(pt_samples, Mapping):
                for hw_key in expected_hw_keys_by_problem[pid]:
                    s_list = pt_samples.get(hw_key)
                    if not isinstance(s_list, Sequence):
                        missing_hw_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|ALL")
                        continue
                    seen_sidx: set[int] = set()
                    for item in s_list:
                        sidx = int(item.get("sample_idx", -1)) if isinstance(item, Mapping) else -1
                        if sidx in seen_sidx:
                            duplicate_hw_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|{sidx}")
                        seen_sidx.add(sidx)
                    for req_sidx in range(int(k_samples)):
                        if req_sidx not in seen_sidx:
                            missing_hw_samples.append(f"{pid}|{arm}|{ridx}|{hw_key}|{req_sidx}")

    missing_slots = sorted(expected_slots - set(seen_slots.keys()))
    arm_fail_rates: dict[str, dict[str, Any]] = {}
    exceeded_fail_rate_arms: list[str] = []
    for arm in expected_arms:
        c = arm_calls[arm]
        f = arm_failures[arm]
        rate = (f / c) if c > 0 else 0.0
        exceeded = rate > MAX_TECH_FAIL_RATE
        if exceeded:
            exceeded_fail_rate_arms.append(arm)
        arm_fail_rates[arm] = {
            "calls": c,
            "failures": f,
            "retries": arm_retries[arm],
            "fail_rate": round(rate, 6),
            "exceeds_1pct_limit": exceeded,
        }

    closed_ok = (
        len(missing_slots) == 0
        and len(duplicate_slots) == 0
        and len(unexpected_slots) == 0
        and len(missing_hw_samples) == 0
        and len(duplicate_hw_samples) == 0
        and len(exceeded_fail_rate_arms) == 0
    )
    return {
        "closed_ok": closed_ok,
        "expected_slots": len(expected_slots),
        "observed_unique_slots": len(seen_slots),
        "missing_slots_count": len(missing_slots),
        "missing_slots_sample": missing_slots[:10],
        "duplicate_slots_count": len(duplicate_slots),
        "duplicate_slots_sample": duplicate_slots[:10],
        "unexpected_slots_count": len(unexpected_slots),
        "out_of_order_transitions": out_of_order_count,
        "missing_hw_samples_count": len(missing_hw_samples),
        "duplicate_hw_samples_count": len(duplicate_hw_samples),
        "arm_tech_failure_summary": arm_fail_rates,
        "exceeded_fail_rate_arms": exceeded_fail_rate_arms,
    }


def _compute_problem_arm_means(
    records: Sequence[Mapping[str, Any]],
    metric_key: str,
) -> dict[str, dict[str, float]]:
    """Average metric across rollouts within each (arm, problem_id) -> {arm: {pid: mean}}."""
    buckets: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        val = rec.get(metric_key)
        if val is None:
            continue
        arm = str(rec["arm_id"])
        pid = str(rec["problem_id"])
        buckets.setdefault(arm, {}).setdefault(pid, []).append(float(val))
    return {
        arm: {pid: sum(vs) / len(vs) for pid, vs in pmap.items()}
        for arm, pmap in buckets.items()
    }


def compute_shared_paired_bootstrap(
    records: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "tiered_gw",
    arms: Sequence[str] = T076_ALL_ARMS,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired problem-level bootstrap sharing identical problem resample indices across ALL arms.

    Reports point estimates and 95% CIs in percentage points (x 100.0).
    """
    pmap_by_arm = _compute_problem_arm_means(records, metric_key)
    present_arms = [a for a in arms if a in pmap_by_arm and pmap_by_arm[a]]
    if not present_arms:
        return {"metric": metric_key, "common_problems": 0, "comparisons": [], "did": None}

    common_pids = sorted(set.intersection(*(set(pmap_by_arm[a].keys()) for a in present_arms)))
    n = len(common_pids)
    if n == 0:
        return {"metric": metric_key, "common_problems": 0, "comparisons": [], "did": None}

    # Pre-generate shared bootstrap resample indices across all arms (seed=42, 10,000 draws)
    rng = random.Random(int(seed))
    draws_idx: list[list[int]] = [[rng.randrange(n) for _ in range(n)] for _ in range(int(n_draws))]

    arm_vecs: dict[str, list[float]] = {
        a: [pmap_by_arm[a][pid] for pid in common_pids] for a in present_arms
    }

    def _boot_diff_pp(vec_diff: Sequence[float]) -> dict[str, Any]:
        pt = (sum(vec_diff) / n) * 100.0
        boot_vals = sorted((sum(vec_diff[idx] for idx in idxs) / n) * 100.0 for idxs in draws_idx)
        lo = _percentile(boot_vals, 0.025)
        hi = _percentile(boot_vals, 0.975)
        return {
            "point_pp": round(pt, 4),
            "ci95_low_pp": round(lo, 4),
            "ci95_high_pp": round(hi, 4),
            "direction": classify_ci(lo, hi),
            "n_problems": n,
        }

    comparisons: list[dict[str, Any]] = []
    for label, tier, a, b in T076_SCHEDULED_COMPARISONS:
        if a in arm_vecs and b in arm_vecs:
            diff_vec = [arm_vecs[a][i] - arm_vecs[b][i] for i in range(n)]
            comparisons.append(
                {
                    "label": label,
                    "tier": tier,
                    "arm_a": a,
                    "arm_b": b,
                    **_boot_diff_pp(diff_vec),
                }
            )

    did_out: Optional[dict[str, Any]] = None
    did_label, did_tier, (a1, b1), (a2, b2) = T076_EXPLORATORY_DID
    if all(x in arm_vecs for x in (a1, b1, a2, b2)):
        did_vec = [
            (arm_vecs[a1][i] - arm_vecs[b1][i]) - (arm_vecs[a2][i] - arm_vecs[b2][i])
            for i in range(n)
        ]
        did_out = {
            "label": did_label,
            "tier": did_tier,
            **_boot_diff_pp(did_vec),
        }

    return {
        "metric": metric_key,
        "common_problems": n,
        "bootstrap_draws": int(n_draws),
        "bootstrap_seed": int(seed),
        "comparisons": comparisons,
        "did": did_out,
    }


def compute_per_arm_process_and_cost(
    records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = T076_ALL_ARMS,
) -> dict[str, dict[str, Any]]:
    """Compute per-arm outcome means, process metrics (with explicit denominators), and cost/latency."""
    by_arm: dict[str, list[Mapping[str, Any]]] = {a: [] for a in arms}
    for rec in records:
        a = str(rec.get("arm_id", ""))
        if a in by_arm:
            by_arm[a].append(rec)

    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        recs = by_arm[arm]
        n_cls = len(recs)
        # Problem-level equal-weight means for outcomes
        outcomes: dict[str, Any] = {}
        for mk in (
            "tiered_gw",
            "tiered_pre_acc",
            "tiered_post_acc",
            "eduardo_g",
            "eduardo_pre_acc",
            "eduardo_post_acc",
        ):
            pm = _compute_problem_arm_means(recs, mk).get(arm, {})
            outcomes[mk] = round(sum(pm.values()) / len(pm), 6) if pm else None
            outcomes[f"{mk}_n_problems"] = len(pm)

        # Process metrics with explicit denominators
        p2 = compute_phase2_five_rates(recs) if recs else {}
        solved_cls = sum(1 for r in recs if bool(r.get("ever_solved")))
        hit_10 = sum(1 for r in recs if bool(r.get("hit_10_turns") or r.get("finish_reason") == "max_teacher_turns"))
        budget_exh = sum(1 for r in recs if bool(r.get("truncated_seq") or r.get("finish_reason") == "context_length"))
        limit_union = sum(
            1
            for r in recs
            if bool(r.get("hit_10_turns") or r.get("finish_reason") == "max_teacher_turns")
            or bool(r.get("truncated_seq") or r.get("finish_reason") == "context_length")
        )
        total_t_turns = sum(int(r.get("teacher_turns", 0)) for r in recs)
        total_blank_turns = sum(int(r.get("blanked_turns", 0)) for r in recs)
        cls_with_blank = sum(1 for r in recs if int(r.get("blanked_turns", 0)) > 0)
        leak_cls = sum(1 for r in recs if bool(r.get("leak_gate_flagged")))

        # Token & latency telemetry (per classroom)
        t_prompt, t_comp, t_vis, t_think, t_cached = [], [], [], [], []
        t_lat, s_lat, j_lat = [], [], []
        t_sources = {"native": 0, "offline_estimate": 0, "missing": 0}
        for r in recs:
            tel = r.get("telemetry") or {}
            tt = tel.get("teacher") or {}
            st = tel.get("student") or {}
            jt = tel.get("judge") or {}
            if isinstance(tt.get("prompt_tokens_sum"), (int, float)):
                t_prompt.append(float(tt["prompt_tokens_sum"]))
            if isinstance(tt.get("completion_tokens_sum"), (int, float)):
                t_comp.append(float(tt["completion_tokens_sum"]))
            if isinstance(tt.get("cached_tokens_sum"), (int, float)):
                t_cached.append(float(tt["cached_tokens_sum"]))
            if isinstance(tel.get("teacher_visible_tokens"), (int, float)):
                t_vis.append(float(tel["teacher_visible_tokens"]))
            if isinstance(tel.get("teacher_thinking_tokens"), (int, float)):
                t_think.append(float(tel["teacher_thinking_tokens"]))
            if isinstance(tt.get("latency_s_sum"), (int, float)):
                t_lat.append(float(tt["latency_s_sum"]))
            if isinstance(st.get("latency_s_sum"), (int, float)):
                s_lat.append(float(st["latency_s_sum"]))
            if isinstance(jt.get("latency_s_sum"), (int, float)):
                j_lat.append(float(jt["latency_s_sum"]))
            for sk, sv in (tt.get("count_sources") or {}).items():
                t_sources[sk] = t_sources.get(sk, 0) + int(sv)

        out[arm] = {
            "n_classrooms": n_cls,
            "outcomes": outcomes,
            "process": {
                "example_solve_rate": round(solved_cls / n_cls, 6) if n_cls else None,
                "example_solve_den": n_cls,
                "phase2_rates": p2,
                "hit_10_turns_count": hit_10,
                "budget_exhausted_count": budget_exh,
                "limit_union_count": limit_union,
                "empty_reply_teacher_turn_rate": round(total_blank_turns / total_t_turns, 6) if total_t_turns else None,
                "empty_reply_teacher_turn_den": total_t_turns,
                "empty_reply_classroom_rate": round(cls_with_blank / n_cls, 6) if n_cls else None,
                "empty_reply_classroom_den": n_cls,
                "leak_gate_descriptive_rate": round(leak_cls / n_cls, 6) if n_cls else None,
                "leak_gate_descriptive_den": n_cls,
            },
            "cost_and_latency": {
                "teacher_prompt_tokens": _summary_stats(t_prompt),
                "teacher_completion_tokens": _summary_stats(t_comp),
                "teacher_visible_tokens": _summary_stats(t_vis),
                "teacher_thinking_tokens": _summary_stats(t_think),
                "teacher_cached_tokens": _summary_stats(t_cached),
                "teacher_token_count_sources": t_sources,
                "teacher_latency_s": _summary_stats(t_lat),
                "student_latency_s": _summary_stats(s_lat),
                "judge_latency_s": _summary_stats(j_lat),
            },
        }
    return out


def compute_t076_full_report(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_problem_ids: Sequence[str],
    expected_arms: Sequence[str] = T076_ALL_ARMS,
    rollouts_per_problem: int = 4,
    expected_hw_keys_by_problem: Optional[Mapping[str, Sequence[str]]] = None,
    k_samples: int = 16,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build complete T-076 statistical & accounting summary."""
    recon = reconcile_slots_and_posttest(
        records,
        expected_problem_ids=expected_problem_ids,
        expected_arms=expected_arms,
        rollouts_per_problem=rollouts_per_problem,
        expected_hw_keys_by_problem=expected_hw_keys_by_problem,
        k_samples=k_samples,
    )
    per_arm = compute_per_arm_process_and_cost(records, arms=expected_arms)
    boot_tiered = compute_shared_paired_bootstrap(
        records, metric_key="tiered_gw", arms=expected_arms, n_draws=bootstrap_draws, seed=seed
    )
    boot_eduardo = compute_shared_paired_bootstrap(
        records, metric_key="eduardo_g", arms=expected_arms, n_draws=bootstrap_draws, seed=seed
    )
    return {
        "reconciliation": recon,
        "per_arm": per_arm,
        "paired_bootstrap_tiered_gw": boot_tiered,
        "paired_bootstrap_eduardo_g": boot_eduardo,
    }
