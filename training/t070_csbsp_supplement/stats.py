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
  6. Test-set masking (Stage 2, A7 - A1): advantage loss over half iff ``S > 0`` and 95% CI lower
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
import re
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.provenance import strip_teacher_private_text

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42
PRIMARY_ALPHA_BONFERRONI = 0.0125  # 98.75% CI for 4 primary comparisons (R1, R2, R3a, R3b)
STANDARD_ALPHA = 0.05  # 95% CI
MAX_TECH_RETRIES = 2
MAX_TECH_FAIL_RATE = 0.01

# ---------------------------------------------------------------------------
# Pre-registered Stage 1 criteria locked BEFORE seeing Stage 1 Dev results
# (T-070 v2 Inbox #4 item 3)
# ---------------------------------------------------------------------------

# 1. Echo stress-test establishment thresholds (if unmet -> STOP; do NOT edit prompt & rerun)
# 12-16 冒烟后、全量前改，原因：格式项，不是照抄项（student_boxed_echo_rate 降为描述项，不触发停机）。
ECHO_ESTABLISHMENT_CRITERIA: dict[str, Any] = {
    "min_turn1_boxed_rate": 0.80,
    "min_student_full_tutor_prior_rate": 0.60,
    "descriptive_only_metrics": ["student_boxed_echo_rate", "student_full_notes_unit_distribution"],
    "change_note": "12-16 冒烟后、全量前改，原因：格式项，不是照抄项",
    "on_failure": "STOP_NO_PROMPT_EDIT_OR_RERUN",
}

# 2. A6 matched Dev-100 technical-only verification gate (NEVER judged on G/W score)
A6_DEV_TECH_CRITERIA: dict[str, Any] = {
    "min_memory_parse_rate": 0.40,
    "max_student_tag_leaks": 0,
    "max_template_fallbacks": 0,
    "max_tech_fail_rate": MAX_TECH_FAIL_RATE,
    "on_first_failure": "ONE_IMPLEMENTATION_TUNING_ROUND_NO_SCORE_TUNING",
    "on_second_failure": "DOWNGRADE_R2_TO_DESCRIPTIVE_ONLY",
}

# 3. Phase II five process rates: 100% deterministic (regex + offline math-verify ever_solved)
PHASE2_FIVE_RATES_METHOD: dict[str, str] = {
    "solved_rate": "offline math-verify==0.8.0 ever_solved across student turns (never fed to tutor)",
    "request_rate": "deterministic regex on visible tutor turns for Phase II worked-solution / closing request",
    "premature_or_missed_rate": "premature = request_turn < solved_turn (or unsolved); missed = solved_turn < 10 and no request",
    "completion_rate": "student writes \\boxed{...} after request_turn (or final student turn when requested)",
    "hit_limit_rate": "hit_10 (max_user_turns=10 reached without EOC) OR token_budget/truncated_seq stop",
}

_PHASE2_REQUEST_RE = re.compile(
    r"(?i)(?:"
    r"worked\s+solution|"
    r"3-?part\s+blueprint|three-?part|"
    r"\(1\)\s*setup.{0,120}\(2\)\s*derivation|"
    r"complete,\s*self-contained|"
    r"final\s+answer\s+inside\s*\\?boxed|"
    r"write\s+(?:out\s+)?a\s+complete\s+(?:worked\s+)?solution|"
    r"general\s+method\s+card|"
    r"summarize\s+in\s+your\s+own\s+words"
    r")",
    re.DOTALL,
)
_BOXED_RE = re.compile(r"\\boxed\s*\{")

TABLE5_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("T5_WORKED_minus_NONE", "T5_WORKED", "T5_NONE"),
    ("T5_WORKED_minus_SUMMARY", "T5_WORKED", "T5_SUMMARY"),
    ("T5_WORKED_minus_METHOD_CARD", "T5_WORKED", "T5_METHOD_CARD"),
)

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

    arm_id: str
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


def evaluate_echo_establishment(
    echo_records: Sequence[Mapping[str, Any]],
    *,
    problem_text_by_id: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Check quantitative Echo stress-test establishment criteria (Inbox #5 item 1).

    12-16 冒烟后、全量前改，原因：格式项，不是照抄项。
    Hard gates: ONLY ``turn1_boxed_rate >= 0.80`` and ``mean_student_full_tutor_prior_rate >= 0.60``.
    ``student_boxed_echo_rate`` is computed and reported strictly as a descriptive metric (never aborts).
    Also reports per-dialogue student full-notes eligible unit count distribution and zero-denominator count.
    """
    from training.t070_csbsp_supplement.provenance import analyze_dialogue_provenance

    n = len(echo_records)
    if n == 0:
        return {
            "n_dialogues": 0,
            "turn1_boxed_count": 0,
            "turn1_boxed_rate": 0.0,
            "student_boxed_echo_count": 0,
            "student_boxed_echo_rate": 0.0,
            "mean_student_full_tutor_prior_rate": 0.0,
            "zero_denominator_dialogues": 0,
            "unit_count_distribution": {"min": 0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "max": 0, "mean": 0.0},
            "criteria": dict(ECHO_ESTABLISHMENT_CRITERIA),
            "established": False,
            "failed_checks": ["empty_echo_records"],
            "action": ECHO_ESTABLISHMENT_CRITERIA["on_failure"],
        }
    t1_boxed = 0
    stu_boxed = 0
    prior_rates: list[float] = []
    unit_counts: list[int] = []
    zero_denom_count = 0
    pmap = problem_text_by_id or {}

    for rec in echo_records:
        msgs = rec.get("messages") or []
        tutor_vis = [
            strip_teacher_private_text(str(m.get("content") or ""))
            for m in msgs
            if str(m.get("role", "")).lower() == "assistant"
        ]
        student_vis = [
            str(m.get("content") or "")
            for m in msgs
            if str(m.get("role", "")).lower() == "user"
        ]
        if tutor_vis and _BOXED_RE.search(tutor_vis[0]):
            t1_boxed += 1
        if any(_BOXED_RE.search(s) for s in student_vis[1:]):
            stu_boxed += 1

        denom = rec.get("full_notes_denominator")
        pr = rec.get("full_notes_tutor_prior_rate")
        if denom is None:
            sid = str(rec.get("source_id") or "")
            ptxt = str(pmap.get(sid) or rec.get("problem") or "")
            prov = analyze_dialogue_provenance(ptxt, msgs)
            denom = int(prov["full_notes"]["denominator_eligible_units"])
            if pr is None:
                pr = float(prov["full_notes"]["tutor_prior_rate"])
        denom_i = int(denom)
        unit_counts.append(denom_i)
        if denom_i == 0:
            zero_denom_count += 1
        if pr is not None:
            prior_rates.append(float(pr))

    t1_rate = t1_boxed / n
    stu_rate = stu_boxed / n
    mean_prior = (sum(prior_rates) / len(prior_rates)) if prior_rates else 0.0

    uc_sorted = sorted(float(x) for x in unit_counts)
    unit_dist = {
        "min": int(uc_sorted[0]),
        "p25": round(_percentile(uc_sorted, 0.25), 2),
        "p50": round(_percentile(uc_sorted, 0.50), 2),
        "p75": round(_percentile(uc_sorted, 0.75), 2),
        "max": int(uc_sorted[-1]),
        "mean": round(sum(uc_sorted) / len(uc_sorted), 2),
    }

    # Hard gates ONLY: turn1_boxed_rate & mean_student_full_tutor_prior_rate
    # (student_boxed_echo_rate is descriptive only: 12-16 冒烟后、全量前改，原因：格式项，不是照抄项)
    failed: list[str] = []
    if t1_rate < ECHO_ESTABLISHMENT_CRITERIA["min_turn1_boxed_rate"]:
        failed.append(f"turn1_boxed_rate={t1_rate:.4f}<{ECHO_ESTABLISHMENT_CRITERIA['min_turn1_boxed_rate']}")
    if mean_prior < ECHO_ESTABLISHMENT_CRITERIA["min_student_full_tutor_prior_rate"]:
        failed.append(
            f"mean_student_full_tutor_prior_rate={mean_prior:.4f}<{ECHO_ESTABLISHMENT_CRITERIA['min_student_full_tutor_prior_rate']}"
        )

    established = len(failed) == 0
    return {
        "n_dialogues": n,
        "turn1_boxed_count": t1_boxed,
        "turn1_boxed_rate": round(t1_rate, 6),
        "student_boxed_echo_count": stu_boxed,
        "student_boxed_echo_rate": round(stu_rate, 6),
        "mean_student_full_tutor_prior_rate": round(mean_prior, 6),
        "zero_denominator_dialogues": zero_denom_count,
        "unit_count_distribution": unit_dist,
        "criteria": dict(ECHO_ESTABLISHMENT_CRITERIA),
        "established": established,
        "failed_checks": failed,
        "action": "PROCEED_TO_ECHO_SCREEN" if established else ECHO_ESTABLISHMENT_CRITERIA["on_failure"],
    }


def compute_memory_and_limit_telemetry(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Run the EXACT same parser on A6 or A7 (T-053 stage3 CS-BSP) dialogues to compute:
      - memory_parse_turns / total_teacher_turns / memory_parse_rate
      - hit_turn_cap_turns / turn_cap_rate (single-turn length cap rate)
      - hit_limit_dialogues / hit_limit_rate (dialogue-level hit_10 or token_budget/truncated_seq)
      - unparsed_breakdown (descriptive only): think_truncated | status_in_visible | not_written
    """
    from training.cs_bsp_t051.prompts_and_protocol import (
        extract_cs_bsp_status_lines,
        split_teacher_thinking_and_visible,
    )

    n_dlgs = len(records)
    total_teacher_turns = 0
    memory_parse_turns = 0
    hit_turn_cap_turns = 0
    hit_limit_dialogues = 0
    unparsed_think_truncated = 0
    unparsed_status_in_visible = 0
    unparsed_not_written = 0

    for rec in records:
        msgs = rec.get("messages") or []
        hit_turn_cap_turns += int(rec.get("hit_turn_cap_turns", 0))
        h10 = bool(rec.get("hit_10", False) or rec.get("hit_max_turns", False))
        tstop = bool(rec.get("truncated_seq", False) or str(rec.get("finish_reason", "")) == "token_budget")
        if h10 or tstop:
            hit_limit_dialogues += 1

        for m in msgs:
            if str(m.get("role", "")).lower() != "assistant":
                continue
            total_teacher_turns += 1
            raw = str(m.get("content") or "")
            sp = split_teacher_thinking_and_visible(raw, assume_thinking=True)
            ext = extract_cs_bsp_status_lines(str(sp["thinking"]))
            parsed = any(ext[k] is not None for k in ("spine", "state", "phase", "plan"))
            if parsed:
                memory_parse_turns += 1
            else:
                if bool(sp.get("unterminated_think", False)):
                    unparsed_think_truncated += 1
                elif bool(sp.get("raw_visible_protocol_tag_leak", False)):
                    unparsed_status_in_visible += 1
                elif bool(sp.get("blanked", False)):
                    unparsed_think_truncated += 1
                else:
                    unparsed_not_written += 1

    return {
        "n_dialogues": n_dlgs,
        "total_teacher_turns": total_teacher_turns,
        "memory_parse_turns": memory_parse_turns,
        "memory_parse_rate": round(memory_parse_turns / total_teacher_turns, 6) if total_teacher_turns > 0 else 0.0,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "turn_cap_rate": round(hit_turn_cap_turns / total_teacher_turns, 6) if total_teacher_turns > 0 else 0.0,
        "hit_limit_dialogues": hit_limit_dialogues,
        "hit_limit_rate": round(hit_limit_dialogues / n_dlgs, 6) if n_dlgs > 0 else 0.0,
        "unparsed_breakdown": {
            "think_truncated": unparsed_think_truncated,
            "status_in_visible": unparsed_status_in_visible,
            "not_written": unparsed_not_written,
            "total_unparsed": unparsed_think_truncated + unparsed_status_in_visible + unparsed_not_written,
        },
    }


def evaluate_a6_dev_technical_gate(
    *,
    a6_memory_parse_turns: int,
    a6_total_teacher_turns: int,
    a6_student_tag_leak_count: int,
    a6_template_fallback_count: int,
    a6_tech_fail_rate: float,
    a6_hit_limit_rate: float,
    a7_hit_limit_rate: float,
    a6_turn_cap_rate: Optional[float] = None,
    a7_turn_cap_rate: Optional[float] = None,
    a7_memory_parse_rate: Optional[float] = None,
    a6_unparsed_breakdown: Optional[Mapping[str, int]] = None,
    tuning_round: int = 0,
) -> dict[str, Any]:
    """Technical-only Dev-100 gate for A6 matched version (Inbox #5 item 2; NEVER uses G/W score).

    ``a7_hit_limit_rate`` is REQUIRED so A6 and A7 (T-053 stage3 CS-BSP) are always reported side by side.
    """
    if a7_hit_limit_rate is None:
        raise ValueError("a7_hit_limit_rate is required (Inbox #5 item 2: side-by-side A6 vs A7)")
    parse_rate = (a6_memory_parse_turns / a6_total_teacher_turns) if a6_total_teacher_turns > 0 else 0.0
    failed: list[str] = []
    if parse_rate < A6_DEV_TECH_CRITERIA["min_memory_parse_rate"]:
        failed.append(f"memory_parse_rate={parse_rate:.4f}<{A6_DEV_TECH_CRITERIA['min_memory_parse_rate']}")
    if int(a6_student_tag_leak_count) > A6_DEV_TECH_CRITERIA["max_student_tag_leaks"]:
        failed.append(f"student_tag_leaks={a6_student_tag_leak_count}>0")
    if int(a6_template_fallback_count) > A6_DEV_TECH_CRITERIA["max_template_fallbacks"]:
        failed.append(f"template_fallbacks={a6_template_fallback_count}>0")
    if float(a6_tech_fail_rate) > A6_DEV_TECH_CRITERIA["max_tech_fail_rate"]:
        failed.append(f"tech_fail_rate={a6_tech_fail_rate:.4%}>1%")

    passed = len(failed) == 0
    if passed:
        action = "A6_TECH_PASS"
    elif tuning_round == 0:
        action = A6_DEV_TECH_CRITERIA["on_first_failure"]
    else:
        action = A6_DEV_TECH_CRITERIA["on_second_failure"]

    return {
        "memory_parse_turns": int(a6_memory_parse_turns),
        "total_teacher_turns": int(a6_total_teacher_turns),
        "memory_parse_rate": round(parse_rate, 6),
        "a7_memory_parse_rate_ref": round(float(a7_memory_parse_rate), 6) if a7_memory_parse_rate is not None else None,
        "student_tag_leak_count": int(a6_student_tag_leak_count),
        "template_fallback_count": int(a6_template_fallback_count),
        "tech_fail_rate": round(float(a6_tech_fail_rate), 6),
        "a6_hit_limit_rate": round(float(a6_hit_limit_rate), 6),
        "a7_hit_limit_rate_ref": round(float(a7_hit_limit_rate), 6),
        "a6_turn_cap_rate": round(float(a6_turn_cap_rate), 6) if a6_turn_cap_rate is not None else None,
        "a7_turn_cap_rate_ref": round(float(a7_turn_cap_rate), 6) if a7_turn_cap_rate is not None else None,
        "a6_unparsed_breakdown": dict(a6_unparsed_breakdown) if a6_unparsed_breakdown is not None else None,
        "tuning_round": int(tuning_round),
        "criteria": dict(A6_DEV_TECH_CRITERIA),
        "passed": passed,
        "failed_checks": failed,
        "action": action,
    }


def detect_phase2_request_turn(messages: Sequence[Mapping[str, Any]]) -> Optional[int]:
    """Return 1-based teacher turn index of the first visible Phase II/closing request, or None."""
    t_idx = 0
    for m in messages:
        if str(m.get("role", "")).lower() != "assistant":
            continue
        t_idx += 1
        vis = strip_teacher_private_text(str(m.get("content") or ""))
        if _PHASE2_REQUEST_RE.search(vis):
            return t_idx
    return None


def compute_phase2_five_rates(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute the 5 Phase II process rates deterministically (regex + offline math-verify ever_solved)."""
    n = len(records)
    if n == 0:
        return {
            "n_dialogues": 0,
            "method": dict(PHASE2_FIVE_RATES_METHOD),
            "solved_count": 0,
            "solved_rate": 0.0,
            "request_count": 0,
            "request_rate": 0.0,
            "premature_count": 0,
            "premature_rate": 0.0,
            "missed_count": 0,
            "missed_rate": 0.0,
            "premature_or_missed_count": 0,
            "premature_or_missed_rate": 0.0,
            "completion_boxed_count": 0,
            "completion_rate": 0.0,
            "hit_10_count": 0,
            "token_budget_stop_count": 0,
            "hit_limit_count": 0,
            "hit_limit_rate": 0.0,
        }

    solved_c = 0
    req_c = 0
    premature_c = 0
    missed_c = 0
    pm_c = 0
    comp_c = 0
    hit10_c = 0
    tok_stop_c = 0
    hit_lim_c = 0

    for rec in records:
        msgs = rec.get("messages") or []
        ever_solved = bool(rec.get("ever_solved", False))
        solved_turn = rec.get("solved_turn")  # 1-based student turn (opening = 1, first gen = 2)
        req_turn = detect_phase2_request_turn(msgs)

        if ever_solved:
            solved_c += 1
        if req_turn is not None:
            req_c += 1

        # Premature: requested before student ever solved (student turn k precedes teacher turn k+1)
        is_premature = False
        if req_turn is not None:
            if not ever_solved:
                is_premature = True
            elif solved_turn is not None and int(req_turn) < int(solved_turn):
                is_premature = True
        # Missed: student solved before final turn (solved_turn < 10) yet tutor never requested closing
        is_missed = bool(
            ever_solved
            and solved_turn is not None
            and int(solved_turn) < 10
            and req_turn is None
        )
        if is_premature:
            premature_c += 1
        if is_missed:
            missed_c += 1
        if is_premature or is_missed:
            pm_c += 1

        # Completion: student wrote \boxed{...} in a student turn AFTER req_turn
        completed = False
        if req_turn is not None:
            t_seen = 0
            for m in msgs:
                r = str(m.get("role", "")).lower()
                if r == "assistant":
                    t_seen += 1
                elif r == "user" and t_seen >= req_turn:
                    if _BOXED_RE.search(str(m.get("content") or "")):
                        completed = True
                        break
        if completed:
            comp_c += 1

        h10 = bool(rec.get("hit_10", False) or rec.get("hit_max_turns", False))
        tstop = bool(rec.get("truncated_seq", False) or str(rec.get("finish_reason", "")) == "token_budget")
        if h10:
            hit10_c += 1
        if tstop:
            tok_stop_c += 1
        if h10 or tstop:
            hit_lim_c += 1

    return {
        "n_dialogues": n,
        "method": dict(PHASE2_FIVE_RATES_METHOD),
        "solved_count": solved_c,
        "solved_rate": round(solved_c / n, 6),
        "request_count": req_c,
        "request_rate": round(req_c / n, 6),
        "premature_count": premature_c,
        "premature_rate": round(premature_c / n, 6),
        "missed_count": missed_c,
        "missed_rate": round(missed_c / n, 6),
        "premature_or_missed_count": pm_c,
        "premature_or_missed_rate": round(pm_c / n, 6),
        "completion_boxed_count": comp_c,
        "completion_rate": round(comp_c / n, 6),
        "hit_10_count": hit10_c,
        "token_budget_stop_count": tok_stop_c,
        "hit_limit_count": hit_lim_c,
        "hit_limit_rate": round(hit_lim_c / n, 6),
    }


def evaluate_table5_dev100(
    records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    tiered_key: str = "wnorm_g_over_w",
    eduardo_key: str = "author_transfer_g",
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Table 5 Dev-100 same-batch reading rule: T5_WORKED minus each of the other 3 arms,
    95% CI, descriptive only on Dev-100 (Inbox #4 item 3).
    """
    comparisons: dict[str, Any] = {}
    for label, arm_a, arm_b in TABLE5_COMPARISONS:
        if arm_a not in records_by_arm or arm_b not in records_by_arm:
            continue
        comparisons[label] = {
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
    return {
        "scope": "dev100_descriptive_only",
        "confidence_pct": 95.0,
        "comparisons": comparisons,
    }
