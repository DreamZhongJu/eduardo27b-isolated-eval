"""T-065 Stage 2 evaluation statistics (reuses T-063 / T-064 bootstrap & scoring)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from training.t063_example_homework.t063_stats import bootstrap_mean
from training.t064_same_batch_sft.t064_core import (
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    PA0_ARM,
    PA3_ARM,
    POSITIVE_CONTROL_THRESHOLD,
    SFT_ARM,
)
from training.t064_same_batch_sft.t064_stats import (
    _line_diff,
    aggregate_arm_scores,
    positive_control,
)
from training.t065_explainer_rl.t065_core import (
    BASE_ARM,
    GRPO_GATE_MIN_DELTA,
    RFT_BEST_ARM,
    RFT_RANDOM_ARM,
    UNDERFIT_DELTA_TOL,
    UNDERFIT_LENGTH_REL_TOL,
)


def two_line_paired_diff(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    left: str,
    right: str,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Two-line paired difference (left - right) with per-line breakdown."""
    vals: dict[str, float] = {}
    for sid, per_arm in scores.items():
        ls = (per_arm.get(left) or {}).get("self_built")
        la = (per_arm.get(left) or {}).get("author")
        rs = (per_arm.get(right) or {}).get("self_built")
        ra = (per_arm.get(right) or {}).get("author")
        if None in (ls, la, rs, ra):
            continue
        vals[str(sid)] = 0.5 * ((float(ls) - float(rs)) + (float(la) - float(ra)))

    return {
        "combined": bootstrap_mean(vals, seed=seed, draws=draws),
        "self_built": _line_diff(
            scores, line="self_built", left=left, right=right, seed=seed, draws=draws
        ),
        "author": _line_diff(
            scores, line="author", left=left, right=right, seed=seed, draws=draws
        ),
    }


def read_rft_verdict(
    delta_rft_combined: Mapping[str, Any],
    *,
    positive_control_passed: bool,
) -> str:
    if not positive_control_passed:
        return "positive_control_failed"
    mean = delta_rft_combined.get("mean")
    ci_lo = delta_rft_combined.get("ci_lo")
    if mean is None or ci_lo is None:
        return "no_go"
    if float(mean) <= 0.0:
        return "no_go"
    if float(ci_lo) > 0.0:
        return "go"
    return "conditional"


def read_grpo_gate(delta_learn_res: Mapping[str, Any]) -> bool:
    """Pass iff combined point estimate >= +0.02 and both lines have > 0 mean."""
    c_mean = (delta_learn_res.get("combined") or {}).get("mean")
    s_mean = (delta_learn_res.get("self_built") or {}).get("mean")
    a_mean = (delta_learn_res.get("author") or {}).get("mean")
    if None in (c_mean, s_mean, a_mean):
        return False
    return bool(
        float(c_mean) >= GRPO_GATE_MIN_DELTA
        and float(s_mean) > 0.0
        and float(a_mean) > 0.0
    )


def _median_within_rel_tol(
    arm_val: Any, base_val: Any, rel_tol: float = UNDERFIT_LENGTH_REL_TOL
) -> bool:
    if arm_val is None or base_val is None or float(base_val) <= 0.0:
        return False
    return abs(float(arm_val) - float(base_val)) / float(base_val) < float(rel_tol)


def classify_grpo_gate_failure(
    *,
    rft_best_minus_base: Mapping[str, Any],
    rft_random_minus_base: Mapping[str, Any],
    length_medians: Optional[Mapping[str, Mapping[str, Any]]],
) -> str:
    """Distinguish 'impl_pending_undertrained' vs 'not_learned' when gate fails."""
    b_mean = (rft_best_minus_base.get("combined") or {}).get("mean")
    r_mean = (rft_random_minus_base.get("combined") or {}).get("mean")
    if b_mean is None or r_mean is None:
        return "not_learned"
    if abs(float(b_mean)) > UNDERFIT_DELTA_TOL or abs(float(r_mean)) > UNDERFIT_DELTA_TOL:
        return "not_learned"
    if not length_medians:
        raise ValueError("length_medians is required when GRPO gate fails")
    base_len = length_medians.get(BASE_ARM) or {}
    best_len = length_medians.get(RFT_BEST_ARM) or {}
    rand_len = length_medians.get(RFT_RANDOM_ARM) or {}
    checks = (
        _median_within_rel_tol(best_len.get("visible_median"), base_len.get("visible_median")),
        _median_within_rel_tol(best_len.get("think_median"), base_len.get("think_median")),
        _median_within_rel_tol(rand_len.get("visible_median"), base_len.get("visible_median")),
        _median_within_rel_tol(rand_len.get("think_median"), base_len.get("think_median")),
    )
    return "impl_pending_undertrained" if all(checks) else "not_learned"


def evaluate_stage2_summary(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    length_medians: Optional[Mapping[str, Mapping[str, Any]]] = None,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
    pc_threshold: float = POSITIVE_CONTROL_THRESHOLD,
) -> dict[str, Any]:
    """Compute positive control, main judge delta_rft, and GRPO gate delta_learn."""
    pc = positive_control(scores, seed=seed, draws=draws, threshold=pc_threshold)
    rft_diff = two_line_paired_diff(
        scores, left=RFT_BEST_ARM, right=SFT_ARM, seed=seed, draws=draws
    )
    learn_diff = two_line_paired_diff(
        scores, left=RFT_BEST_ARM, right=RFT_RANDOM_ARM, seed=seed, draws=draws
    )
    rft_vs_base = two_line_paired_diff(
        scores, left=RFT_BEST_ARM, right=BASE_ARM, seed=seed, draws=draws
    )
    rand_vs_base = two_line_paired_diff(
        scores, left=RFT_RANDOM_ARM, right=BASE_ARM, seed=seed, draws=draws
    )
    base_vs_sft = two_line_paired_diff(
        scores, left=BASE_ARM, right=SFT_ARM, seed=seed, draws=draws
    )
    verdict = read_rft_verdict(
        rft_diff["combined"],
        positive_control_passed=bool(pc["passed"]),
    )
    grpo_gate_passed = read_grpo_gate(learn_diff) if pc["passed"] else False
    if not pc["passed"]:
        grpo_gate_reason = "positive_control_failed"
    elif grpo_gate_passed:
        grpo_gate_reason = "passed"
    else:
        grpo_gate_reason = classify_grpo_gate_failure(
            rft_best_minus_base=rft_vs_base,
            rft_random_minus_base=rand_vs_base,
            length_medians=length_medians,
        )
    return {
        "positive_control": pc,
        "delta_rft": rft_diff,
        "delta_learn": learn_diff,
        "verdict": verdict,
        "grpo_gate_passed": grpo_gate_passed,
        "grpo_gate_reason": grpo_gate_reason,
        "descriptives": {
            "rft_best_minus_base": rft_vs_base,
            "rft_random_minus_base": rand_vs_base,
            "base_minus_sft": base_vs_sft,
        },
    }
