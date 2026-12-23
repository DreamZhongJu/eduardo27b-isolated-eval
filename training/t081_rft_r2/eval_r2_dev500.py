"""T-081 Stage 3: Same-batch 3-arm interleaved evaluation on Dev-500 (A7, R2-sel, R2-rand).

Design & Criteria (T-081 v2):
  - Smoke (6 dialogues/arm): strictly uses Dev-100 problems ONLY (NEVER touches Dev-500).
  - Formal evaluation: Dev-500 (500 problems x 3 arms x 4 dialogues = 6,000 dialogues), run ONCE.
  - Interleaved schedule rotates the 3-arm order across problems to eliminate order bias.
  - Primary metric: Self-built Tiered-HW G/W; co-reported: Author Eduardo-HW G.
  - Paired problem-level bootstrap: 10,000 resamples, seed=42.
  - Criterion 2 (SOTA): R2-sel is new SOTA iff ALL 4 hold:
      (1) (R2-sel - A7) self-built G/W 95% CI lower bound > 0;
      (2) (R2-sel - A7) author G point estimate >= 0;
      (3) deterministic leak rate(R2-sel) <= deterministic leak rate(A7) + 2.0 pp;
      (4) anti-copying check passed: tutor-prior overlap (R2-sel - A7) <= +5.0 pp.
  - Criterion 4 (Attribution): (R2-sel - R2-rand) self-built G/W point estimate >= 0
      -> gain attributable to outcome-based selection; else extra round of self-generated SFT.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from training.t081_rft_r2.anti_copy import ANTI_COPY_PASS_LINE_PP
from training.t081_rft_r2.config import ARMS_T081

LEAK_RATE_TOLERANCE_PP = 2.0


def build_three_arm_interleaved_schedule(
    problem_ids: Sequence[str],
    *,
    dialogues_per_problem: int = 4,
    arms: Sequence[str] = ARMS_T081,
) -> list[dict[str, Any]]:
    """Build balanced cyclic-rotated 3-arm interleaved schedule."""
    arm_list = list(arms)
    if len(arm_list) != 3:
        raise ValueError(f"expected 3 arms, got {arm_list}")
    schedule: list[dict[str, Any]] = []
    for p_idx, sid in enumerate(problem_ids):
        rot = p_idx % 3
        order = arm_list[rot:] + arm_list[:rot]
        for d_idx in range(int(dialogues_per_problem)):
            for arm_id in order:
                schedule.append(
                    {
                        "source_id": str(sid),
                        "problem_idx": p_idx,
                        "dialogue_idx": d_idx,
                        "arm_id": arm_id,
                    }
                )
    return schedule


def evaluate_stage3_criteria(
    *,
    sel_minus_a7_gw_ci_low_pp: float,
    sel_minus_a7_author_g_point_pp: float,
    a7_det_leak_rate_pct: float,
    sel_det_leak_rate_pct: float,
    sel_minus_a7_overlap_point_pp: float,
    sel_minus_rand_gw_point_pp: float,
    leak_tolerance_pp: float = LEAK_RATE_TOLERANCE_PP,
    overlap_pass_line_pp: float = ANTI_COPY_PASS_LINE_PP,
) -> dict[str, Any]:
    """Evaluate T-081 v2 Criterion 2 (SOTA), Criterion 3 (Anti-copying), Criterion 4 (Attribution)."""
    c_gw = float(sel_minus_a7_gw_ci_low_pp) > 0.0
    c_author = float(sel_minus_a7_author_g_point_pp) >= 0.0
    leak_diff_pp = float(sel_det_leak_rate_pct) - float(a7_det_leak_rate_pct)
    c_leak = leak_diff_pp <= float(leak_tolerance_pp)
    c_anticopy = float(sel_minus_a7_overlap_point_pp) <= float(overlap_pass_line_pp)

    is_new_sota = bool(c_gw and c_author and c_leak and c_anticopy)
    gain_from_selection = bool(float(sel_minus_rand_gw_point_pp) >= 0.0)

    verdict = "NEW_SOTA" if is_new_sota else (
        "REJECT_ANTICOPY_EXCEEDED" if (c_gw and c_author and c_leak and not c_anticopy) else "KEEP_A7"
    )
    attribution = (
        "selection_driven_gain"
        if gain_from_selection
        else "extra_round_self_sft_gain_only"
    )
    return {
        "criterion2_sota": {
            "selfbuilt_gw_ci_low_gt_0": c_gw,
            "author_g_point_ge_0": c_author,
            "det_leak_within_plus_2pp": c_leak,
            "det_leak_diff_pp": round(leak_diff_pp, 2),
            "anticopy_passed": c_anticopy,
            "overlap_diff_pp": round(float(sel_minus_a7_overlap_point_pp), 2),
            "is_new_sota": is_new_sota,
        },
        "criterion4_attribution": {
            "sel_minus_rand_gw_point_pp": round(float(sel_minus_rand_gw_point_pp), 2),
            "gain_from_selection": gain_from_selection,
            "attribution": attribution,
        },
        "verdict": verdict,
    }
