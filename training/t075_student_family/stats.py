"""Paired statistics, per-student pretest weight recomputation, and guardrails for T-075.

Key rules (Task Card):
  - Recompute pretest weights w = wnorm_weight(n_corr_16) and normalized gain from THAT student's
    own pretest, keeping the fixed Dev-100 problem set.
  - Report selfbuilt (178 items) and author (100 items) lines separately; never duplicate-weight.
  - Within-problem mean first, then equal-weight paired bootstrap across problems: 10,000 resamples,
    seed=42, point estimate + 95% CI.
  - Cross-student advantage attenuation uses difference-in-differences on common problems under the
    same raw accuracy metric; never equate "one significant, one not" with "different".
  - Hard abort if technical failure rate (by attempt count) > 1% or denominators are incomplete.
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Optional, Sequence

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42
STAGE2_SEGMENTS_PER_PROBLEM = 4
TECH_FAILURE_ABORT_THRESHOLD = 0.01

LLAMA_REFERENCE_SPEC: dict[str, Any] = {
    "source_report": "组织/结果/T-053_阶段3.md",
    "dataset": "Dev-100",
    "segments_per_problem": 4,
    "same_batch_arms": {
        "A7": {"label": "CS-BSP-27B-SFT", "dialogues": 400, "selfbuilt_gw": 0.2748, "author_g": 0.2762},
        "A4": {"label": "C7_edu27b", "dialogues": 400, "selfbuilt_gw": 0.2388, "author_g": 0.1933},
    },
    "cross_batch_descriptive_arms": {
        "A1": {"label": "C3_think (T-053 stage1)", "dialogues": 400, "selfbuilt_gw": 0.2005, "author_g": 0.1870},
    },
    "comparison_policy": "Descriptive reference on common Dev-100 problems only; never subtract T-056 test scores.",
}


def classify_stage2_reading(
    *,
    selfbuilt_diff: float,
    selfbuilt_ci_low: float,
    selfbuilt_ci_high: float,
    author_diff: float,
) -> str:
    """Locked Card v2 Stage 2 reading rule for SFT - Eduardo (never modified after seeing scores).

    Table (T-075 Card v2):
      - selfbuilt G/W CI lower bound > 0                      -> "保持"
      - selfbuilt point >= +0.02 & author G > 0 & CI covers 0 -> "方向保持、区间未定"
      - selfbuilt point <= 0                                  -> "未保持"
      - otherwise                                             -> "只作描述"
    """
    if selfbuilt_ci_low > 0.0:
        return "保持"
    if selfbuilt_diff <= 0.0:
        return "未保持"
    if selfbuilt_diff >= 0.02 and author_diff > 0.0 and selfbuilt_ci_low <= 0.0 <= selfbuilt_ci_high:
        return "方向保持、区间未定"
    return "只作描述"


def summarize_student_pretest_distribution(
    pretest_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize per-student pretest distribution, difficulty tier counts, and effective problem count.

    Reported BEFORE Stage 2 classroom rollout; descriptive only (never used to swap students or filter items).
    """
    if not pretest_records:
        raise ValueError("Empty pretest_records")
    sb_accs: list[float] = []
    au_accs: list[float] = []
    tier_counts: dict[str, int] = {"easy": 0, "moderate": 0, "hard": 0}
    by_problem_sb: dict[str, list[float]] = {}
    by_problem_au: dict[str, float] = {}

    for rec in pretest_records:
        n_scored = int(rec.get("n_scored", 16))
        if n_scored <= 0:
            raise ValueError(f"Invalid n_scored={n_scored}")
        acc = float(rec["n_correct_hybrid"]) / float(n_scored)
        sid = str(rec["source_id"])
        line = str(rec.get("line", "author" if rec.get("variant_id") == "author_transfer" else "selfbuilt"))
        if line == "author":
            au_accs.append(acc)
            by_problem_au[sid] = acc
        else:
            sb_accs.append(acc)
            by_problem_sb.setdefault(sid, []).append(acc)
            if acc >= 0.75:
                tier_counts["easy"] += 1
            elif acc >= 0.25:
                tier_counts["moderate"] += 1
            else:
                tier_counts["hard"] += 1

    def _dist(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0}
        s = sorted(vals)
        return {
            "count": len(s),
            "mean": round(sum(s) / len(s), 6),
            "min": round(s[0], 6),
            "q25": round(_percentile(s, 0.25), 6),
            "median": round(_percentile(s, 0.50), 6),
            "q75": round(_percentile(s, 0.75), 6),
            "max": round(s[-1], 6),
            "zero_count": sum(1 for x in s if x == 0.0),
            "ceiling_count": sum(1 for x in s if x == 1.0),
        }

    sb_effective_problems = sum(1 for vs in by_problem_sb.values() if any(v < 1.0 for v in vs))
    au_effective_problems = sum(1 for v in by_problem_au.values() if v < 1.0)
    return {
        "selfbuilt_distribution": _dist(sb_accs),
        "author_distribution": _dist(au_accs),
        "selfbuilt_tier_item_counts": tier_counts,
        "n_problems_selfbuilt": len(by_problem_sb),
        "effective_problems_selfbuilt_non_ceiling": sb_effective_problems,
        "n_problems_author": len(by_problem_au),
        "effective_problems_author_non_ceiling": au_effective_problems,
    }


def is_grader_unparseable_answer(
    *,
    math_verify_incorrect_format: int | bool,
    qwen4_is_unknown: bool,
    technical_failure: bool = False,
) -> bool:
    """Card v2 / Review #5 definition of unparseable posttest answer:
    math-verify failed to parse (incorrect_format != 0) AND Qwen4 judged no final answer (is_unknown=True),
    excluding transport technical failures.
    """
    if technical_failure:
        return False
    return bool(math_verify_incorrect_format) and bool(qwen4_is_unknown)


def is_missing_boxed_format(response_text: Optional[str]) -> bool:
    """Format-only descriptive indicator: student posttest response did not contain '\\boxed{'."""
    return "\\boxed{" not in (response_text or "")


def record_posttest_overflow_failure(
    *,
    teacher_id: str,
    k_attempts: int,
    overflow_failures_by_teacher: dict[str, int],
) -> tuple[int, int]:
    """Handle posttest prompt overflow as technical failure (never silently drop denominator).

    Returns (added_calls, added_failures) both equal to k_attempts so the 1% tech-failure
    guardrail counts every missed attempt, and records the count under overflow_failures_by_teacher.
    """
    k = int(k_attempts)
    if k <= 0:
        raise ValueError(f"k_attempts must be positive, got {k}")
    overflow_failures_by_teacher[teacher_id] = overflow_failures_by_teacher.get(teacher_id, 0) + k
    return k, k


def compute_unparseable_posttest_rate(
    attempt_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-teacher posttest rates (side-by-side with G/W, no thresholds):
      1. grader_unparseable_rate: math-verify parse failed AND Qwen4 judged no final answer
         (the Card v2 '无可解析答案' metric).
      2. missing_boxed_rate: text lacked '\\boxed{' (format description only).
    """
    by_teacher: dict[str, dict[str, int]] = {}
    for rec in attempt_records:
        tid = str(rec["teacher_id"])
        st = by_teacher.setdefault(
            tid,
            {"total_attempts": 0, "grader_unparseable_attempts": 0, "missing_boxed_attempts": 0},
        )
        st["total_attempts"] += 1
        if "grader_unparseable" in rec:
            is_unp = bool(rec["grader_unparseable"])
        else:
            is_unp = is_grader_unparseable_answer(
                math_verify_incorrect_format=rec.get("incorrect_format", 0),
                qwen4_is_unknown=bool(rec.get("is_unknown", False)),
                technical_failure=bool(rec.get("technical_failure", False)),
            )
        if is_unp:
            st["grader_unparseable_attempts"] += 1
        if "missing_boxed" in rec:
            is_no_box = bool(rec["missing_boxed"])
        else:
            is_no_box = is_missing_boxed_format(rec.get("response_text"))
        if is_no_box:
            st["missing_boxed_attempts"] += 1

    out: dict[str, Any] = {}
    for tid, st in sorted(by_teacher.items()):
        tot = st["total_attempts"]
        unp = st["grader_unparseable_attempts"]
        nob = st["missing_boxed_attempts"]
        out[tid] = {
            "total_attempts": tot,
            "grader_unparseable_attempts": unp,
            "grader_unparseable_rate": round(float(unp) / float(tot), 6) if tot > 0 else 0.0,
            "missing_boxed_attempts": nob,
            "missing_boxed_rate": round(float(nob) / float(tot), 6) if tot > 0 else 0.0,
        }
    return out


def _load_simple_reward_fns():
    """Import canonical Route A-2 weighted_norm functions directly from simple_reward.py."""
    from training.routeA_reward.simple_reward import (
        SimpleVariant,
        compute_weighted_norm_reward,
        wnorm_normalized_gain,
        wnorm_weight,
    )
    return SimpleVariant, compute_weighted_norm_reward, wnorm_normalized_gain, wnorm_weight


def compute_dialogue_line_metrics(
    *,
    student_pretest_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    source_id: str,
    selfbuilt_post_acc: Mapping[str, float],
    author_post_acc: Optional[float],
) -> dict[str, Optional[float]]:
    """Compute selfbuilt (G/W via simple_reward.compute_weighted_norm_reward, raw pre/post/gain)
    and author (G, author_norm_g via simple_reward.compute_weighted_norm_reward, raw pre/post).
    """
    SimpleVariant, compute_weighted_norm_reward, _, _ = _load_simple_reward_fns()

    sb_variants: list[Any] = []
    sb_pre_vals: list[float] = []
    sb_post_vals: list[float] = []

    for vid, p_post in sorted(selfbuilt_post_acc.items()):
        pt = student_pretest_by_key.get((source_id, vid))
        if pt is None:
            raise ValueError(f"Missing student pretest for selfbuilt ({source_id}, {vid})")
        n_corr = int(pt["n_correct_hybrid"])
        n_scored = int(pt.get("n_scored", 16))
        if n_scored <= 0:
            raise ValueError(f"Invalid pretest n_scored={n_scored} for ({source_id}, {vid})")
        p_pre = float(n_corr) / float(n_scored)
        sb_variants.append(
            SimpleVariant(
                variant_id=str(vid),
                problem="",
                answer="",
                p_pre=p_pre,
                n_correct_hybrid=n_corr,
            )
        )
        sb_pre_vals.append(p_pre)
        sb_post_vals.append(float(p_post))

    if not sb_variants:
        raise ValueError(f"No selfbuilt variants for {source_id}")

    sb_res = compute_weighted_norm_reward(
        variants=sb_variants,
        per_variant_p_post=sb_post_vals,
        u=0.0,
        no_leak="OK",
        teaching="OK",
    )
    selfbuilt_gw = float(sb_res["g_over_w"])
    selfbuilt_pre = sum(sb_pre_vals) / len(sb_pre_vals)
    selfbuilt_post = sum(sb_post_vals) / len(sb_post_vals)
    selfbuilt_raw_gain = selfbuilt_post - selfbuilt_pre

    author_pre: Optional[float] = None
    author_g: Optional[float] = None
    author_norm_g: Optional[float] = None
    if author_post_acc is not None:
        pt_a = student_pretest_by_key.get((source_id, "author_transfer"))
        if pt_a is None:
            raise ValueError(f"Missing student pretest for author ({source_id}, author_transfer)")
        n_corr_a = int(pt_a["n_correct_hybrid"])
        n_scored_a = int(pt_a.get("n_scored", 16))
        if n_scored_a <= 0:
            raise ValueError(f"Invalid author pretest n_scored={n_scored_a} for {source_id}")
        author_pre = float(n_corr_a) / float(n_scored_a)
        author_g = float(author_post_acc) - author_pre
        au_variant = SimpleVariant(
            variant_id="author_transfer",
            problem="",
            answer="",
            p_pre=author_pre,
            n_correct_hybrid=n_corr_a,
        )
        au_res = compute_weighted_norm_reward(
            variants=[au_variant],
            per_variant_p_post=[float(author_post_acc)],
            u=0.0,
            no_leak="OK",
            teaching="OK",
        )
        author_norm_g = float(au_res["g_over_w"])

    return {
        "selfbuilt_gw": selfbuilt_gw,
        "selfbuilt_pre_acc": selfbuilt_pre,
        "selfbuilt_post_acc": selfbuilt_post,
        "selfbuilt_raw_gain": selfbuilt_raw_gain,
        "author_pre_acc": author_pre,
        "author_post_acc": float(author_post_acc) if author_post_acc is not None else None,
        "author_g": author_g,
        "author_norm_g": author_norm_g,
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Empty bootstrap sample")
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def paired_problem_bootstrap(
    arm_a_by_problem: Mapping[str, Sequence[float]],
    arm_b_by_problem: Mapping[str, Sequence[float]],
    *,
    expected_slots_per_problem: Optional[int] = STAGE2_SEGMENTS_PER_PROBLEM,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Within-problem mean first, then equal-weight paired bootstrap across problems (10k, seed=42)."""
    if not arm_a_by_problem or set(arm_a_by_problem.keys()) != set(arm_b_by_problem.keys()):
        raise ValueError("Unpaired problem sets between arm A and arm B")

    pids = sorted(arm_a_by_problem.keys())
    diffs: list[float] = []
    mean_a_list: list[float] = []
    mean_b_list: list[float] = []

    for pid in pids:
        va = [float(x) for x in arm_a_by_problem[pid]]
        vb = [float(x) for x in arm_b_by_problem[pid]]
        if not va or not vb:
            raise ValueError(f"Empty dialogue list for problem {pid}")
        if expected_slots_per_problem is not None:
            if len(va) != expected_slots_per_problem or len(vb) != expected_slots_per_problem:
                raise ValueError(
                    f"Problem {pid} has slot counts ({len(va)}, {len(vb)}), "
                    f"expected ({expected_slots_per_problem}, {expected_slots_per_problem})"
                )
        ma = sum(va) / len(va)
        mb = sum(vb) / len(vb)
        mean_a_list.append(ma)
        mean_b_list.append(mb)
        diffs.append(ma - mb)

    n_p = len(pids)
    point = sum(diffs) / n_p
    rng = random.Random(int(seed))
    boot: list[float] = []
    for _ in range(int(n_resamples)):
        s = 0.0
        for _i in range(n_p):
            s += diffs[rng.randrange(n_p)]
        boot.append(s / n_p)
    boot.sort()

    ci_lo = _percentile(boot, 0.025)
    ci_hi = _percentile(boot, 0.975)
    return {
        "n_problems": n_p,
        "mean_a": sum(mean_a_list) / n_p,
        "mean_b": sum(mean_b_list) / n_p,
        "diff": point,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def cross_student_difference_in_differences(
    *,
    student1_arm_a: Mapping[str, Sequence[float]],
    student1_arm_b: Mapping[str, Sequence[float]],
    student2_arm_a: Mapping[str, Sequence[float]],
    student2_arm_b: Mapping[str, Sequence[float]],
    expected_slots_s1: Optional[int] = 2,
    expected_slots_s2: Optional[int] = 2,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Difference-in-differences on common problems under the SAME raw accuracy metric."""
    common = sorted(
        set(student1_arm_a.keys())
        & set(student1_arm_b.keys())
        & set(student2_arm_a.keys())
        & set(student2_arm_b.keys())
    )
    if not common:
        raise ValueError("No common problems across the two students")

    gap1_by_p: dict[str, list[float]] = {}
    gap2_by_p: dict[str, list[float]] = {}
    for pid in common:
        s1a, s1b = list(student1_arm_a[pid]), list(student1_arm_b[pid])
        s2a, s2b = list(student2_arm_a[pid]), list(student2_arm_b[pid])
        if expected_slots_s1 is not None and (len(s1a) != expected_slots_s1 or len(s1b) != expected_slots_s1):
            raise ValueError(f"Student 1 slot mismatch on {pid}")
        if expected_slots_s2 is not None and (len(s2a) != expected_slots_s2 or len(s2b) != expected_slots_s2):
            raise ValueError(f"Student 2 slot mismatch on {pid}")
        gap1_by_p[pid] = [sum(s1a) / len(s1a) - sum(s1b) / len(s1b)]
        gap2_by_p[pid] = [sum(s2a) / len(s2a) - sum(s2b) / len(s2b)]

    res = paired_problem_bootstrap(
        gap1_by_p,
        gap2_by_p,
        expected_slots_per_problem=1,
        n_resamples=n_resamples,
        seed=seed,
    )
    return {
        "n_common_problems": res["n_problems"],
        "student1_gap": res["mean_a"],
        "student2_gap": res["mean_b"],
        "did_diff": res["diff"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
        "n_resamples": res["n_resamples"],
        "seed": res["seed"],
    }


def check_tech_failure_guardrail(total_attempts: int, failed_attempts: int) -> float:
    """Compute technical failure rate by attempt count; abort if > 1%."""
    if total_attempts <= 0:
        raise ValueError("total_attempts must be positive")
    rate = float(failed_attempts) / float(total_attempts)
    if rate > TECH_FAILURE_ABORT_THRESHOLD:
        raise RuntimeError(
            f"Technical failure rate {rate:.4%} ({failed_attempts}/{total_attempts}) "
            f"exceeds 1% abort threshold"
        )
    return rate
