"""Adaptive 2-homework GRPO reward & mean-only advantage for J-002 Step 5.

Spec (v2 scheme line 91):
  - Teacher generates 8 explanations (thinking OFF, temp=1.0, top_p=0.95).
  - Student solves 1 medium homework for all 8 explanations:
      * all 8 right -> add 1 hard homework for all 8
      * all 8 wrong -> add 1 easy homework for all 8
      * mixed       -> add 1 more medium homework for all 8
  - Missing required tier excludes the problem from Step 5.
  - Invalid explanation scores 0.0; incomplete grading blocks the group.
  - Advantage = r_i - mean(r_1..r_8) (NO std division!).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from t093_error_explanation.constants import TEACHER_SLOTS_TRAIN, parse_allowed_grade_labels


def has_all_grpo_tiers(homeworks: Sequence[Mapping[str, Any]], *, allowed_grade_labels: Any = None) -> bool:
    """Require >=1 easy, >=2 medium (for mixed branch!), and >=1 hard qualified homework."""
    allowed_lbls = parse_allowed_grade_labels(allowed_grade_labels)
    tiers: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0}
    for hw in homeworks:
        lbl = str(hw.get("grade_label") or "").strip().upper()
        diff = str(hw.get("difficulty") or "").strip().lower()
        if lbl in allowed_lbls and diff in tiers:
            tiers[diff] += 1
    return tiers["easy"] >= 1 and tiers["medium"] >= 2 and tiers["hard"] >= 1


def select_second_homework_tier(first_round_correct: Sequence[Optional[int]], *, attempts_per_slot: int = 8) -> str:
    """Decide second homework difficulty strictly from first-round (medium) scores."""
    if len(first_round_correct) != TEACHER_SLOTS_TRAIN:
        raise ValueError(f"expected {TEACHER_SLOTS_TRAIN} slots, got {len(first_round_correct)}")
    if any(x is None for x in first_round_correct):
        raise ValueError("incomplete first-round scores cannot pick adaptive tier")
    vals = [int(x) for x in first_round_correct]  # type: ignore[arg-type]
    if all(v == int(attempts_per_slot) for v in vals):
        return "hard"
    if all(v == 0 for v in vals):
        return "easy"
    return "medium"


def compute_grpo_group_rewards_and_advantages(
    *,
    slot_valid: Sequence[bool],
    hw1_scores: Sequence[Optional[float]],
    hw2_scores: Sequence[Optional[float]],
    expected_slots: int = TEACHER_SLOTS_TRAIN,
) -> dict[str, Any]:
    """Compute combined 2-homework rewards and mean-only GRPO advantages (NO std division)."""
    if not (len(slot_valid) == len(hw1_scores) == len(hw2_scores) == int(expected_slots)):
        raise ValueError(f"all inputs must have length {expected_slots}")
    rewards: list[float] = []
    for i in range(int(expected_slots)):
        if not slot_valid[i]:
            rewards.append(0.0)
            continue
        s1, s2 = hw1_scores[i], hw2_scores[i]
        if s1 is None or s2 is None:
            return {
                "complete": False,
                "reason": "INCOMPLETE_GROUP_SCORE",
                "rewards": None,
                "mean_reward": None,
                "advantages": None,
            }
        rewards.append(0.5 * (float(s1) + float(s2)))

    mean_r = sum(rewards) / len(rewards)
    # STRICT rule: subtract group mean ONLY, NEVER divide by std!
    advantages = [r - mean_r for r in rewards]
    return {
        "complete": True,
        "reason": "OK",
        "rewards": rewards,
        "mean_reward": mean_r,
        "advantages": advantages,
        "norm_by_std": False,
    }


def j002_adaptive_grpo_reward(
    data_source: str,
    solution_str: str,
    ground_truth: Any = None,
    extra_info: Optional[Mapping[str, Any]] = None,
    **kwargs: Any,
) -> float:
    """Single-turn veRL 0.7.1 custom_reward_function entrypoint (zero eduardo imports).

    Returns 0.0 for empty/over-long/missing-tag explanations; for valid explanations
    combines pre-computed or live 2-homework scores (hw1_score, hw2_score in extra_info
    for deterministic/offline evaluation, or raises NotImplementedError when live
    student/judge endpoints require async driver integration).
    """
    from t093_error_explanation.isolation import validate_teacher_candidate
    info = dict(extra_info or {})
    ref_tok = int(info.get("ref_visible_tokens") or 0)
    count_fn = kwargs.get("count_tokens_fn") or (lambda t: len(str(t or "").split()))
    v = validate_teacher_candidate(
        raw_content=solution_str,
        reasoning_content=str(info.get("reasoning_content") or ""),
        ref_visible_tokens=ref_tok,
        count_tokens_fn=count_fn,
    )
    if not v["valid"]:
        return 0.0
    if "hw1_score" in info and "hw2_score" in info:
        s1, s2 = info["hw1_score"], info["hw2_score"]
        if s1 is None or s2 is None:
            raise ValueError("INCOMPLETE_HOMEWORK_SCORE_IN_GRPO_REWARD")
        return 0.5 * (float(s1) + float(s2))
    online_fn = kwargs.get("online_driver_fn")
    if callable(online_fn):
        grp = online_fn(
            example_problem=str(info["example_problem"]),
            ref_solution_visible=str(info["ref_solution_visible"]),
            ref_visible_tokens=ref_tok,
            homeworks=info["homeworks"],
            teacher_outputs=info["teacher_outputs"],
        )
        if not grp.get("complete"):
            raise RuntimeError(f"GRPO_GROUP_INCOMPLETE:{grp.get('reason')}")
        slot_i = info.get("slot_idx")
        if slot_i is not None:
            return float(grp["rewards"][int(slot_i)])
        return float(grp["mean_reward"])
    raise RuntimeError("LIVE_ADAPTIVE_GRPO_REWARD_REQUIRES_ONLINE_DRIVER_FN")
