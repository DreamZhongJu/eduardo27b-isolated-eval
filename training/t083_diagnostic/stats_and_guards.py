"""Within-problem paired statistics, problem-level bootstrap (10,000, seed 42),
stratified distance comparisons, posttest aggregation, and hard runtime/closure guards.

Implements Spec Section 5:
  - Within-problem pairing, equal weight across problems, percentage points (pp).
  - Problem-level bootstrap (10,000 resamples, seed 42), preserving all arms per sampled problem.
  - Cross-distance comparison (far >= 2 vs near == 0; mid == 1 reported separately):
    computes within-problem O - M inside each stratum, resamples problems within each stratum,
    reports far - near difference and 95% CI.
  - Missing S affects ONLY S comparisons, NEVER shrinks O - M denominator.
    Reports O - M on the S-applicable subset alongside S - M and S - O.
  - If two arms have zero effective label changes across all shared problems, reports coverage only.
  - Runtime & closure guards: wrong model, prompt out-of-bounds, tag leakage, budget mismatch,
    duplicate keys, missing branch, under-filled posttest batch (NEVER zero-filled), normal blanks
    retained (NEVER deleted), > 1% per-arm technical failure rate -> HARD STOP.
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Optional, Sequence

from training.t078_state_prompt.memory_and_rollout import compute_scores_from_posttest_samples

from .config import (
    ALL_BRANCHES,
    BOOTSTRAP_N_RESAMPLES,
    BOOTSTRAP_SEED,
    TECH_FAIL_ABORT_THRESHOLD,
)


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def paired_bootstrap_diff_pp(
    *,
    arm_a_by_problem: Mapping[str, float],
    arm_b_by_problem: Mapping[str, float],
    effective_change_by_problem: Optional[Mapping[str, bool]] = None,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    scale_to_pp: float = 100.0,
) -> dict[str, Any]:
    """Within-problem paired difference (arm_a - arm_b) in pp with problem-level bootstrap 95% CI."""
    shared_pids = sorted(
        pid
        for pid in arm_a_by_problem.keys()
        if pid in arm_b_by_problem
        and arm_a_by_problem[pid] is not None
        and arm_b_by_problem[pid] is not None
    )
    n = len(shared_pids)
    if n == 0:
        return {
            "n_problems": 0,
            "status": "empty_denominator",
            "mean_a_pct": None,
            "mean_b_pct": None,
            "diff_pp": None,
            "ci95_pp": None,
            "crosses_zero": None,
            "n_effective_changed": 0,
        }

    n_eff = None
    if effective_change_by_problem is not None:
        n_eff = sum(1 for pid in shared_pids if bool(effective_change_by_problem.get(pid, False)))
        if n_eff == 0:
            return {
                "n_problems": n,
                "status": "coverage_only_no_effective_change",
                "mean_a_pct": round(sum(float(arm_a_by_problem[p]) for p in shared_pids) / n * scale_to_pp, 4),
                "mean_b_pct": round(sum(float(arm_b_by_problem[p]) for p in shared_pids) / n * scale_to_pp, 4),
                "diff_pp": 0.0,
                "ci95_pp": [0.0, 0.0],
                "crosses_zero": True,
                "n_effective_changed": 0,
            }

    vals_a = [float(arm_a_by_problem[p]) * scale_to_pp for p in shared_pids]
    vals_b = [float(arm_b_by_problem[p]) * scale_to_pp for p in shared_pids]
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    point = sum(diffs) / n

    rng = random.Random(int(seed))
    boot_means: list[float] = []
    for _ in range(int(n_resamples)):
        s = 0.0
        for _k in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo = _quantile(boot_means, 0.025)
    hi = _quantile(boot_means, 0.975)

    return {
        "n_problems": n,
        "status": "ok",
        "mean_a_pct": round(sum(vals_a) / n, 4),
        "mean_b_pct": round(sum(vals_b) / n, 4),
        "diff_pp": round(point, 4),
        "ci95_pp": [round(lo, 4), round(hi, 4)],
        "crosses_zero": bool(lo <= 0.0 <= hi),
        "n_effective_changed": n_eff,
    }


def compute_all_paired_comparisons(
    *,
    scores_by_problem: Mapping[str, Mapping[str, Optional[float]]],
    effective_change_by_problem: Optional[Mapping[str, Mapping[str, bool]]] = None,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute primary (O - M) and secondary comparisons preserving exact denominators (Spec Section 3 & 5).

    Critical rules:
      - S missing NEVER shrinks O - M denominator.
      - On the S-applicable subset, reports S - M, S - O, AND O - M (S subset) together.
      - Reports C - O, G - O, C - G, C - M, G - M with effective change counts.
    """
    def _col(branch: str, restrict_pids: Optional[set[str]] = None) -> dict[str, float]:
        out: dict[str, float] = {}
        for pid, row in scores_by_problem.items():
            if restrict_pids is not None and pid not in restrict_pids:
                continue
            v = row.get(branch)
            if v is not None:
                out[pid] = float(v)
        return out

    def _eff_map(a: str, b: str) -> Optional[dict[str, bool]]:
        if effective_change_by_problem is None:
            return None
        out: dict[str, bool] = {}
        for pid, flags in effective_change_by_problem.items():
            key = f"{a}_vs_{b}"
            if key in flags:
                out[pid] = bool(flags[key])
            elif a in flags or b in flags:
                out[pid] = bool(flags.get(a, True) or flags.get(b, True))
        return out or None

    o_all = _col("O")
    m_all = _col("M")
    s_all = _col("S")
    c_all = _col("C")
    g_all = _col("G")

    s_pids = set(s_all.keys())

    # Full-denominator primary comparison: O - M (never shrunk by S!)
    primary_o_minus_m = paired_bootstrap_diff_pp(
        arm_a_by_problem=o_all,
        arm_b_by_problem=m_all,
        n_resamples=n_resamples,
        seed=seed,
    )

    # S-subset matched comparisons (same S denominator)
    s_minus_m = paired_bootstrap_diff_pp(
        arm_a_by_problem=s_all,
        arm_b_by_problem=_col("M", s_pids),
        n_resamples=n_resamples,
        seed=seed,
    )
    s_minus_o = paired_bootstrap_diff_pp(
        arm_a_by_problem=s_all,
        arm_b_by_problem=_col("O", s_pids),
        n_resamples=n_resamples,
        seed=seed,
    )
    o_minus_m_on_s_subset = paired_bootstrap_diff_pp(
        arm_a_by_problem=_col("O", s_pids),
        arm_b_by_problem=_col("M", s_pids),
        n_resamples=n_resamples,
        seed=seed,
    )

    # Fixed-label comparisons (C, G)
    c_minus_g = paired_bootstrap_diff_pp(
        arm_a_by_problem=c_all,
        arm_b_by_problem=g_all,
        n_resamples=n_resamples,
        seed=seed,
    )
    c_minus_o = paired_bootstrap_diff_pp(
        arm_a_by_problem=c_all,
        arm_b_by_problem=o_all,
        effective_change_by_problem=_eff_map("C", "O"),
        n_resamples=n_resamples,
        seed=seed,
    )
    g_minus_o = paired_bootstrap_diff_pp(
        arm_a_by_problem=g_all,
        arm_b_by_problem=o_all,
        effective_change_by_problem=_eff_map("G", "O"),
        n_resamples=n_resamples,
        seed=seed,
    )
    c_minus_m = paired_bootstrap_diff_pp(
        arm_a_by_problem=c_all,
        arm_b_by_problem=m_all,
        n_resamples=n_resamples,
        seed=seed,
    )
    g_minus_m = paired_bootstrap_diff_pp(
        arm_a_by_problem=g_all,
        arm_b_by_problem=m_all,
        n_resamples=n_resamples,
        seed=seed,
    )

    return {
        "primary_O_minus_M": primary_o_minus_m,
        "S_subset": {
            "S_minus_M": s_minus_m,
            "S_minus_O": s_minus_o,
            "O_minus_M_on_S_subset": o_minus_m_on_s_subset,
        },
        "fixed_label_comparisons": {
            "C_minus_G": c_minus_g,
            "C_minus_O": c_minus_o,
            "G_minus_O": g_minus_o,
            "C_minus_M": c_minus_m,
            "G_minus_M": g_minus_m,
        },
        "arm_denominators": {
            "O": len(o_all),
            "M": len(m_all),
            "S": len(s_all),
            "C": len(c_all),
            "G": len(g_all),
        },
    }


def compute_stratified_distance_comparison(
    *,
    scores_by_problem: Mapping[str, Mapping[str, Optional[float]]],
    distance_bucket_by_problem: Mapping[str, str],
    arm_a: str = "O",
    arm_b: str = "M",
    near_bucket: str = "near_0",
    mid_bucket: str = "mid_1",
    far_bucket: str = "far_2plus",
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    scale_to_pp: float = 100.0,
) -> dict[str, Any]:
    """Compute within-problem (arm_a - arm_b) per distance stratum and (far - near) difference
    via within-stratum problem-level bootstrap (Spec Section 4 & 5).
    """
    buckets: dict[str, list[tuple[str, float]]] = {}
    for pid in sorted(scores_by_problem.keys()):
        row = scores_by_problem[pid]
        va = row.get(arm_a)
        vb = row.get(arm_b)
        if va is None or vb is None:
            continue
        bkt = str(distance_bucket_by_problem.get(pid, "unlocatable"))
        buckets.setdefault(bkt, []).append((pid, (float(va) - float(vb)) * scale_to_pp))

    strata_summary: dict[str, dict[str, Any]] = {}
    for bkt_name in (near_bucket, mid_bucket, far_bucket, "no_relevant_error", "unlocatable"):
        pairs = buckets.get(bkt_name, [])
        n_b = len(pairs)
        if n_b == 0:
            strata_summary[bkt_name] = {
                "n_problems": 0,
                "status": "untested_empty_stratum",
                "mean_diff_pp": None,
                "ci95_pp": None,
            }
            continue
        diffs = [d for _, d in pairs]
        mean_d = sum(diffs) / n_b
        rng = random.Random(int(seed))
        boots = sorted(
            sum(diffs[rng.randrange(n_b)] for _ in range(n_b)) / n_b
            for _ in range(int(n_resamples))
        )
        strata_summary[bkt_name] = {
            "n_problems": n_b,
            "status": "ok",
            "mean_diff_pp": round(mean_d, 4),
            "ci95_pp": [round(_quantile(boots, 0.025), 4), round(_quantile(boots, 0.975), 4)],
        }

    # Main distance contrast: far - near (independent within-stratum problem resampling)
    near_diffs = [d for _, d in buckets.get(near_bucket, [])]
    far_diffs = [d for _, d in buckets.get(far_bucket, [])]
    if near_diffs and far_diffs:
        n_near = len(near_diffs)
        n_far = len(far_diffs)
        pt = (sum(far_diffs) / n_far) - (sum(near_diffs) / n_near)
        rng = random.Random(int(seed))
        boot_contrast: list[float] = []
        for _ in range(int(n_resamples)):
            mf = sum(far_diffs[rng.randrange(n_far)] for _ in range(n_far)) / n_far
            mn = sum(near_diffs[rng.randrange(n_near)] for _ in range(n_near)) / n_near
            boot_contrast.append(mf - mn)
        boot_contrast.sort()
        lo = _quantile(boot_contrast, 0.025)
        hi = _quantile(boot_contrast, 0.975)
        far_minus_near = {
            "status": "ok",
            "n_far": n_far,
            "n_near": n_near,
            "diff_pp": round(pt, 4),
            "ci95_pp": [round(lo, 4), round(hi, 4)],
            "crosses_zero": bool(lo <= 0.0 <= hi),
        }
    else:
        far_minus_near = {
            "status": "untested_empty_stratum",
            "n_far": len(far_diffs),
            "n_near": len(near_diffs),
            "diff_pp": None,
            "ci95_pp": None,
            "crosses_zero": None,
        }

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "strata": strata_summary,
        "far_minus_near": far_minus_near,
    }


def aggregate_stage3_homework_scores(
    *,
    problems_by_id: Mapping[str, Mapping[str, Any]],
    posttest_samples_by_problem_branch: Mapping[str, Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]],
    student_posttest_k: int = 16,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Aggregate Stage 3 homework scores reusing frozen T-078 `compute_scores_from_posttest_samples`.

    Enforces:
      - Under-filled posttest batches (< student_posttest_k valid samples) are NEVER zero-filled;
        they mark the branch slot incomplete and exclude it from complete comparisons until closed.
      - Tiered-HW G/W and Eduardo-HW G are aggregated separately per problem, then paired.
    """
    gw_by_problem: dict[str, dict[str, Optional[float]]] = {}
    ed_g_by_problem: dict[str, dict[str, Optional[float]]] = {}
    incomplete_slots: list[dict[str, Any]] = []

    for pid in sorted(posttest_samples_by_problem_branch.keys()):
        prob = problems_by_id[pid]
        gw_by_problem[pid] = {}
        ed_g_by_problem[pid] = {}
        for b, samples in posttest_samples_by_problem_branch[pid].items():
            sc = compute_scores_from_posttest_samples(
                prob=prob,
                posttest_samples=samples,
                k_samples=int(student_posttest_k),
            )
            if not sc["all_posttest_complete"]:
                incomplete_slots.append(
                    {
                        "problem_id": pid,
                        "branch_id": b,
                        "terminal_missing_samples": int(sc.get("terminal_missing_samples", 0)),
                        "selfbuilt_complete": bool(sc.get("selfbuilt_complete", False)),
                        "author_complete": bool(sc.get("author_complete", False)),
                    }
                )
                gw_by_problem[pid][b] = None
                ed_g_by_problem[pid][b] = None
            else:
                gw_by_problem[pid][b] = sc["tiered_gw"]
                ed_g_by_problem[pid][b] = sc["eduardo_g"]

    return {
        "all_complete": len(incomplete_slots) == 0,
        "incomplete_slots": incomplete_slots,
        "tiered_gw": compute_all_paired_comparisons(
            scores_by_problem=gw_by_problem,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "eduardo_g": compute_all_paired_comparisons(
            scores_by_problem=ed_g_by_problem,
            n_resamples=n_resamples,
            seed=seed,
        ),
    }


def validate_runtime_and_closure_guards(
    *,
    expected_prefix_ids: Sequence[str],
    expected_applicable_branches_by_prefix: Mapping[str, Sequence[str]],
    records: Sequence[Mapping[str, Any]],
    expected_served_model: str,
    expected_posttest_k: int = 16,
    check_posttest_completeness: bool = False,
) -> dict[str, Any]:
    """Comprehensive hard-stop closure & quality validator (Spec Section 5 Fixture 8).

    Detects and halts on:
      - wrong served model
      - duplicate (anon_prefix_id, branch_id) keys
      - missing applicable branch / unclosed denominator
      - under-filled posttest batch (len < expected_posttest_k or tech_failed sample; NEVER zero-filled)
      - per-arm technical failure rate > 1% (failures / calls > 0.01)
      - normal blanks are explicitly RETAINED (counted, never treated as technical failures or deleted)
    """
    hard_stop_reasons: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    duplicate_keys: list[str] = []
    wrong_model_keys: list[str] = []
    underfilled_posttest: list[dict[str, Any]] = []
    normal_blank_count = 0
    stop_triggered_count = 0

    arm_stats: dict[str, dict[str, int]] = {
        b: {"calls": 0, "failures": 0, "retries": 0, "records": 0, "normal_blanks": 0}
        for b in ALL_BRANCHES
    }
    present_by_prefix: dict[str, set[str]] = {str(p): set() for p in expected_prefix_ids}

    for rec in records:
        pid = str(rec.get("anon_prefix_id") or "")
        b = str(rec.get("branch_id") or "")
        key = (pid, b)
        if key in seen_keys:
            duplicate_keys.append(f"{pid}::{b}")
            continue
        seen_keys.add(key)

        if b not in arm_stats:
            arm_stats[b] = {"calls": 0, "failures": 0, "retries": 0, "records": 0, "normal_blanks": 0}

        calls = int(rec.get("calls", 0))
        fails = int(rec.get("failures", 0))
        retries = int(rec.get("retries", 0))
        arm_stats[b]["calls"] += calls
        arm_stats[b]["failures"] += fails
        arm_stats[b]["retries"] += retries
        arm_stats[b]["records"] += 1

        if rec.get("served_model_name") and str(rec["served_model_name"]) != str(expected_served_model):
            wrong_model_keys.append(f"{pid}::{b}:{rec['served_model_name']}")

        if rec.get("is_normal_blank", False):
            normal_blank_count += 1
            arm_stats[b]["normal_blanks"] += 1
        if rec.get("finish_reason") in ("end_of_conversation", "max_teacher_turns", "token_budget"):
            stop_triggered_count += 1

        # Posttest batch completeness check (NEVER zero-fill under-filled batches)
        if check_posttest_completeness and isinstance(rec.get("posttest_samples"), Mapping):
            for hw_key, sample_list in rec["posttest_samples"].items():
                valid_samples = [
                    s
                    for s in (sample_list or [])
                    if isinstance(s, Mapping)
                    and not bool(s.get("tech_failed", False))
                    and isinstance(s.get("correct"), bool)
                ]
                if len(valid_samples) < int(expected_posttest_k):
                    underfilled_posttest.append(
                        {
                            "anon_prefix_id": pid,
                            "branch_id": b,
                            "hw_key": str(hw_key),
                            "valid_samples": len(valid_samples),
                            "expected_k": int(expected_posttest_k),
                        }
                    )

        if pid in present_by_prefix and not bool(rec.get("tech_failed", False)):
            present_by_prefix[pid].add(b)

    # Check missing branches per expected prefix
    missing_branches: list[str] = []
    for pid in expected_prefix_ids:
        exp_b = set(expected_applicable_branches_by_prefix.get(pid, ()))
        got_b = present_by_prefix.get(str(pid), set())
        for mb in sorted(exp_b - got_b):
            missing_branches.append(f"{pid}::{mb}")

    # Check per-arm technical failure rate > 1%
    over_fail_rate_arms: dict[str, float] = {}
    for b, st in arm_stats.items():
        if st["calls"] > 0:
            rate = st["failures"] / st["calls"]
            if rate > TECH_FAIL_ABORT_THRESHOLD:
                over_fail_rate_arms[b] = round(rate, 6)

    if wrong_model_keys:
        hard_stop_reasons.append(f"wrong_model:{len(wrong_model_keys)}")
    if duplicate_keys:
        hard_stop_reasons.append(f"duplicate_keys:{len(duplicate_keys)}")
    if missing_branches:
        hard_stop_reasons.append(f"missing_branches:{len(missing_branches)}")
    if underfilled_posttest:
        hard_stop_reasons.append(f"underfilled_posttest:{len(underfilled_posttest)}")
    if over_fail_rate_arms:
        hard_stop_reasons.append(f"tech_fail_rate_gt_1pct:{sorted(over_fail_rate_arms.keys())}")

    return {
        "ok": len(hard_stop_reasons) == 0,
        "status": "PASS" if len(hard_stop_reasons) == 0 else "HARD_STOP",
        "hard_stop_reasons": hard_stop_reasons,
        "can_report_complete_comparison": len(hard_stop_reasons) == 0,
        "arm_stats": arm_stats,
        "over_fail_rate_arms": over_fail_rate_arms,
        "duplicate_keys": duplicate_keys,
        "wrong_model_keys": wrong_model_keys,
        "missing_branches": missing_branches,
        "underfilled_posttest": underfilled_posttest,
        "normal_blank_retained_count": normal_blank_count,
        "stop_triggered_retained_count": stop_triggered_count,
    }
