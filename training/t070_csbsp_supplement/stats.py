"""Statistical comparisons, paired cluster bootstrap (Bonferroni 98.75% & 95%),
Echo screening, test-set masking retention, and failure handling for T-070 (v2).

Locked statistical protocol (T-070 v2, Review #6, #7, #9, #10, #12):
  1. All dialogues included in main score (normal blank & hit-10 dialogues stay in).
  2. Within-problem mean first, then equal-weight paired cluster bootstrap across problems
     (``n_boot=10_000``, ``seed=42``).
  3. Four primary differences (R1: A7-A2, R2: A7-A6, R3a: A5-A4, R3b: A3-A1) use Bonferroni
     98.75% CI (``alpha=0.0125``) on Tiered-HW (primary line); Eduardo-HW reported at 95% CI
     and NEVER rescues the primary line.
  4. Interval classification: ``ci_low > 0`` -> ``positive``; ``ci_high < 0`` -> ``negative``;
     otherwise (including endpoint ``0.0``) -> ``inconclusive``.
  5. Echo screening (Stage 1, Dev-100): ``S = Echo_std - base_std``, ``M = Echo_srcmask - base_srcmask``,
     ``R = Echo_randmask - base_randmask``; pass requires self-built ``S >= 0.02`` and ``S - M >= 0.02``,
     author line both same direction (``> 0``), and source-mask attenuation > random-mask attenuation.
  6. Test-set masking (Stage 2, A7 - A1): advantage loss over half iff ``S > 0`` and 95% CI lowe
     bound of ``0.5*S - M`` > 0; if ``S <= 0``, retention rate is ``None``.
  7. Failure policy: retry ONLY technical failures up to 2 times on the same slot; never re-roll
     successful segments; pairwise drop any still-missing ``(source_id, dialogue_idx)`` across
     both sides of a comparison; abort if tech failure rate > 1% in any arm x mode.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Optional, Sequence

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42
PRIMARY_ALPHA_BONFERRONI = 0.0125  # 98.75% CI for 4 primary comparisons (R1, R2, R3a, R3b)
STANDARD_ALPHA = 0.05  # 95% CI
MAX_TECH_RETRIES = 2
MAX_TECH_FAIL_RATE = 0.01

PRIMARY_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("R1", "A7", "A2"),
    ("R2", "A7", "A6"),
    ("R3a", "A5", "A4"),
    ("R3b", "A3", "A1"),
)

SECONDARY_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("A7_minus_A3", "A7", "A3"),
    ("A7_minus_A5", "A7", "A5"),
    ("A2_minus_A1", "A2", "A1"),
    ("A7_minus_A1", "A7", "A1"),
)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy's default percentile behavior."""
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
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def classify_ci(ci_low: float, ci_high: float) -> str:
    """Strict T-070 interval classification: endpoints containing 0.0 are 'inconclusive'."""
    if math.isnan(ci_low) or math.isnan(ci_high):
        return "inconclusive"
    if ci_low > 0.0:
        return "positive"
    if ci_high < 0.0:
        return "negative"
    return "inconclusive"


def paired_problem_bootstrap(
    diffs_by_problem: Mapping[str, float],
    *,
    alpha: float = STANDARD_ALPHA,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Equal-weight cluster bootstrap over per-problem means/differences."""
    keys = sorted(diffs_by_problem.keys())
    vals = [float(diffs_by_problem[k]) for k in keys]
    n = len(vals)
    if n == 0:
        return {
            "n_problems": 0,
            "mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "alpha": alpha,
            "confidence_pct": round((1.0 - alpha) * 100.0, 2),
            "verdict": "inconclusive",
            "n_boot": n_boot,
            "seed": seed,
        }
    mean_obs = sum(vals) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    ci_low = _percentile(boot_means, alpha / 2.0)
    ci_high = _percentile(boot_means, 1.0 - alpha / 2.0)
    return {
        "n_problems": n,
        "mean": mean_obs,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "alpha": alpha,
        "confidence_pct": round((1.0 - alpha) * 100.0, 2),
        "verdict": classify_ci(ci_low, ci_high),
        "n_boot": n_boot,
        "seed": seed,
    }


def compute_problem_means_paired(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    metric_key: str,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, int]]:
    """Pair segments by (source_id, dialogue_idx), drop any slot missing or tech-failed on
    either side, average within problem first, and return (mean_a, mean_b, diff, drop_stats).
    """
    map_a: dict[tuple[str, int], float] = {}
    map_b: dict[tuple[str, int], float] = {}
    for r in records_a:
        if r.get("tech_failed", False):
            continue
        val = r.get(metric_key)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        map_a[(str(r["source_id"]), int(r["dialogue_idx"]))] = float(val)
    for r in records_b:
        if r.get("tech_failed", False):
            continue
        val = r.get(metric_key)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        map_b[(str(r["source_id"]), int(r["dialogue_idx"]))] = float(val)

    all_slots = set(map_a.keys()) | set(map_b.keys())
    common_slots = sorted(set(map_a.keys()) & set(map_b.keys()))
    dropped_slots = len(all_slots) - len(common_slots)

    by_prob_a: dict[str, list[float]] = defaultdict(list)
    by_prob_b: dict[str, list[float]] = defaultdict(list)
    for sid, didx in common_slots:
        by_prob_a[sid].append(map_a[(sid, didx)])
        by_prob_b[sid].append(map_b[(sid, didx)])

    mean_a: dict[str, float] = {}
    mean_b: dict[str, float] = {}
    diff: dict[str, float] = {}
    for sid in sorted(by_prob_a.keys()):
        ma = sum(by_prob_a[sid]) / len(by_prob_a[sid])
        mb = sum(by_prob_b[sid]) / len(by_prob_b[sid])
        mean_a[sid] = ma
        mean_b[sid] = mb
        diff[sid] = ma - mb

    stats = {
        "n_slots_a": len(map_a),
        "n_slots_b": len(map_b),
        "n_common_slots": len(common_slots),
        "n_pairwise_dropped_slots": dropped_slots,
        "n_problems": len(diff),
    }
    return mean_a, mean_b, diff, stats


def compare_two_arms(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    metric_key: str,
    alpha: float = STANDARD_ALPHA,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compare arm A minus arm B using within-problem averaging and paired cluster bootstrap."""
    mean_a, mean_b, diff, slot_stats = compute_problem_means_paired(
        records_a, records_b, metric_key=metric_key
    )
    boot_diff = paired_problem_bootstrap(diff, alpha=alpha, n_boot=n_boot, seed=seed)
    boot_a = paired_problem_bootstrap(mean_a, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed)
    boot_b = paired_problem_bootstrap(mean_b, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed)
    return {
        "metric_key": metric_key,
        "slot_stats": slot_stats,
        "arm_a": boot_a,
        "arm_b": boot_b,
        "diff": boot_diff,
    }


def evaluate_primary_grid(
    records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    same_batch: bool = True,
    tiered_key: str = "wnorm_g_over_w",
    eduardo_key: str = "author_transfer_g",
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run all 4 primary comparisons (Bonferroni 98.75% on Tiered-HW; 95% on Eduardo-HW)
    plus secondary comparisons, and emit the exact pre-registered paper claim rules (Review #6, #7).
    """
    primary_out: dict[str, Any] = {}
    for label, arm_a, arm_b in PRIMARY_COMPARISONS:
        if arm_a not in records_by_arm or arm_b not in records_by_arm:
            continue
        t_res = compare_two_arms(
            records_by_arm[arm_a],
            records_by_arm[arm_b],
            metric_key=tiered_key,
            alpha=PRIMARY_ALPHA_BONFERRONI,
            n_boot=n_boot,
            seed=seed,
        )
        e_res = compare_two_arms(
            records_by_arm[arm_a],
            records_by_arm[arm_b],
            metric_key=eduardo_key,
            alpha=STANDARD_ALPHA,
            n_boot=n_boot,
            seed=seed,
        )
        t_mean = t_res["diff"]["mean"]
        e_mean = e_res["diff"]["mean"]
        opposite_sign = (
            not math.isnan(t_mean)
            and not math.isnan(e_mean)
            and ((t_mean > 0 and e_mean < 0) or (t_mean < 0 and e_mean > 0))
        )
        t_verd = t_res["diff"]["verdict"]
        e_verd = e_res["diff"]["verdict"]
        dual_line_positive = (t_verd == "positive") and (e_verd == "positive")
        primary_out[label] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "tiered_hw_9875": t_res,
            "eduardo_hw_95": e_res,
            "opposite_sign_point_est": opposite_sign,
            "dual_line_positive": dual_line_positive,
            "claim_eligible": bool(same_batch and not opposite_sign),
        }

    secondary_out: dict[str, Any] = {}
    for label, arm_a, arm_b in SECONDARY_COMPARISONS:
        if arm_a not in records_by_arm or arm_b not in records_by_arm:
            continue
        secondary_out[label] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "tiered_hw_95": compare_two_arms(
                records_by_arm[arm_a],
                records_by_arm[arm_b],
                metric_key=tiered_key,
                alpha=STANDARD_ALPHA,
                n_boot=n_boot,
                seed=seed,
            ),
            "eduardo_hw_95": compare_two_arms(
                records_by_arm[arm_a],
                records_by_arm[arm_b],
                metric_key=eduardo_key,
                alpha=STANDARD_ALPHA,
                n_boot=n_boot,
                seed=seed,
            ),
        }

    # Pre-registered rewrite & contribution framing rules (Review #7)
    r1_v = primary_out.get("R1", {}).get("tiered_hw_9875", {}).get("diff", {}).get("verdict", "missing")
    r2_v = primary_out.get("R2", {}).get("tiered_hw_9875", {}).get("diff", {}).get("verdict", "missing")
    r3a_v = primary_out.get("R3a", {}).get("tiered_hw_9875", {}).get("diff", {}).get("verdict", "missing")
    r3b_v = primary_out.get("R3b", {}).get("tiered_hw_9875", {}).get("diff", {}).get("verdict", "missing")

    if not same_batch:
        framing = "cross_batch_descriptive_only"
    elif r3a_v == "positive" and r3b_v == "positive":
        if r2_v == "positive":
            framing = "parallel_phase2_and_internalization"
        else:
            framing = "phase2_primary_report_r2_verbatim"
    else:
        framing = "keep_original_framing_report_r2_independently"

    return {
        "same_batch": same_batch,
        "primary": primary_out,
        "secondary": secondary_out,
        "verdicts": {"R1": r1_v, "R2": r2_v, "R3a": r3a_v, "R3b": r3b_v},
        "contribution_framing": framing,
    }


def evaluate_echo_screening(
    *,
    echo_std: Sequence[Mapping[str, Any]],
    base_std: Sequence[Mapping[str, Any]],
    echo_srcmask: Sequence[Mapping[str, Any]],
    base_srcmask: Sequence[Mapping[str, Any]],
    echo_randmask: Sequence[Mapping[str, Any]],
    base_randmask: Sequence[Mapping[str, Any]],
    tiered_key: str = "wnorm_g_over_w",
    eduardo_key: str = "author_transfer_g",
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate Stage 1 Echo diff-in-diff screening (Review #9)."""

    def _one_line(mkey: str) -> dict[str, Any]:
        _, _, s_prob, s_slots = compute_problem_means_paired(echo_std, base_std, metric_key=mkey)
        _, _, m_prob, m_slots = compute_problem_means_paired(echo_srcmask, base_srcmask, metric_key=mkey)
        _, _, r_prob, r_slots = compute_problem_means_paired(echo_randmask, base_randmask, metric_key=mkey)
        common_p = sorted(set(s_prob) & set(m_prob) & set(r_prob))
        s_only = {p: s_prob[p] for p in common_p}
        m_only = {p: m_prob[p] for p in common_p}
        r_only = {p: r_prob[p] for p in common_p}
        s_minus_m = {p: s_prob[p] - m_prob[p] for p in common_p}
        s_minus_r = {p: s_prob[p] - r_prob[p] for p in common_p}
        src_excess_over_rand = {p: (s_prob[p] - m_prob[p]) - (s_prob[p] - r_prob[p]) for p in common_p}
        return {
            "n_problems": len(common_p),
            "slots": {"std": s_slots, "srcmask": m_slots, "randmask": r_slots},
            "S_echo_minus_base_std": paired_problem_bootstrap(s_only, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed),
            "M_echo_minus_base_srcmask": paired_problem_bootstrap(m_only, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed),
            "R_echo_minus_base_randmask": paired_problem_bootstrap(r_only, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed),
            "S_minus_M": paired_problem_bootstrap(s_minus_m, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed),
            "S_minus_R": paired_problem_bootstrap(s_minus_r, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed),
            "src_attenuation_minus_rand_attenuation": paired_problem_bootstrap(
                src_excess_over_rand, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed
            ),
        }

    t_line = _one_line(tiered_key)
    e_line = _one_line(eduardo_key)

    t_s = t_line["S_echo_minus_base_std"]["mean"]
    t_sm = t_line["S_minus_M"]["mean"]
    t_excess = t_line["src_attenuation_minus_rand_attenuation"]["mean"]
    e_s = e_line["S_echo_minus_base_std"]["mean"]
    e_sm = e_line["S_minus_M"]["mean"]

    passed = bool(
        (t_s >= 0.02)
        and (t_sm >= 0.02)
        and (e_s > 0.0)
        and (e_sm > 0.0)
        and (t_excess > 0.0)
    )
    strong_signal = bool(passed and t_s >= 0.05 and t_sm >= 0.05)

    return {
        "tiered_hw": t_line,
        "eduardo_hw": e_line,
        "screen_passed": passed,
        "strong_signal": strong_signal,
    }


def evaluate_test_masking_retention(
    *,
    a7_std: Sequence[Mapping[str, Any]],
    a1_std: Sequence[Mapping[str, Any]],
    a7_srcmask: Sequence[Mapping[str, Any]],
    a1_srcmask: Sequence[Mapping[str, Any]],
    metric_key: str = "wnorm_g_over_w",
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate Stage 2 test-set masking verdict (A7 - A1) including 'advantage loss over half'
    (Review #10): S > 0 and 95% CI lower bound of (0.5*S - M) > 0 -> escalate to user.
    """
    a7_s_p, a1_s_p, s_prob, _ = compute_problem_means_paired(a7_std, a1_std, metric_key=metric_key)
    a7_m_p, a1_m_p, m_prob, _ = compute_problem_means_paired(a7_srcmask, a1_srcmask, metric_key=metric_key)
    common_p = sorted(set(s_prob) & set(m_prob))

    s_only = {p: s_prob[p] for p in common_p}
    m_only = {p: m_prob[p] for p in common_p}
    s_minus_m = {p: s_prob[p] - m_prob[p] for p in common_p}
    half_s_minus_m = {p: 0.5 * s_prob[p] - m_prob[p] for p in common_p}
    a7_loss = {p: a7_s_p[p] - a7_m_p[p] for p in common_p}
    a1_loss = {p: a1_s_p[p] - a1_m_p[p] for p in common_p}

    boot_s = paired_problem_bootstrap(s_only, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed)
    boot_m = paired_problem_bootstrap(m_only, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed)
    boot_sm = paired_problem_bootstrap(s_minus_m, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed)
    boot_half = paired_problem_bootstrap(half_s_minus_m, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed)

    s_mean = boot_s["mean"]
    m_mean = boot_m["mean"]
    retention_rate = (m_mean / s_mean) if (not math.isnan(s_mean) and s_mean > 0.0) else None
    advantage_loss_over_half = bool(
        (not math.isnan(s_mean)) and (s_mean > 0.0) and (boot_half["ci_low"] > 0.0)
    )

    return {
        "metric_key": metric_key,
        "n_problems": len(common_p),
        "S_std": boot_s,
        "M_srcmask": boot_m,
        "S_minus_M": boot_sm,
        "half_S_minus_M": boot_half,
        "a7_same_seg_loss": paired_problem_bootstrap(a7_loss, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed),
        "a1_same_seg_loss": paired_problem_bootstrap(a1_loss, alpha=STANDARD_ALPHA, n_boot=n_boot, seed=seed),
        "retention_rate": retention_rate,
        "masked_verdict": boot_m["verdict"],
        "advantage_loss_over_half": advantage_loss_over_half,
        "escalate_to_user": advantage_loss_over_half,
    }


@dataclass
class ArmModeFailureTracker:
    """Tracks technical calls/failures per (arm, mode) with 1% hard abort & max-2 retry policy."""

    arm_id: st
    mode: str  # "rollout" | "posttest_std" | "posttest_srcmask" | "posttest_randmask"
    total_calls: int = 0
    tech_failures: int = 0
    retries_used: int = 0
    permanently_failed_slots: int = 0

    def record_attempt(self, *, calls: int, failures: int, is_retry: bool = False) -> None:
        self.total_calls += int(calls)
        self.tech_failures += int(failures)
        if is_retry:
            self.retries_used += 1

    def record_permanent_slot_failure(self) -> None:
        self.permanently_failed_slots += 1

    @property
    def tech_fail_rate(self) -> float:
        return (self.tech_failures / self.total_calls) if self.total_calls > 0 else 0.0

    def check_abort(self) -> None:
        if self.tech_fail_rate > MAX_TECH_FAIL_RATE:
            raise RuntimeError(
                f"HARD STOP: ({self.arm_id}, {self.mode}) technical failure rate "
                f"{self.tech_fail_rate:.4%} > {MAX_TECH_FAIL_RATE:.2%} "
                f"({self.tech_failures}/{self.total_calls})"
            )


def should_retry_slot(
    *,
    tech_failed: bool,
    attempt_idx: int,
    normal_blank_or_hit_cap: bool = False,
) -> bool:
    """Retry ONLY technical failures up to MAX_TECH_RETRIES (2); never re-roll normal blank/hit-cap."""
    if normal_blank_or_hit_cap and not tech_failed:
        return False
    return bool(tech_failed and attempt_idx < MAX_TECH_RETRIES)
