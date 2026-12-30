"""Online adaptive student + grader callback driver for J-002 Step 5 single-turn veRL GRPO (item 24).

Replaces pre-scored stubs with REAL student & grader calls:
  1. Validates all 8 teacher explanations (thinking off, two-part tags, length cap; invalid = 0.0).
  2. Round 1: calls student (8x, 2048 tokens) + grader on the problem's medium homework.
  3. Adaptive tier pick via select_second_homework_tier():
       all 8 right -> hard, all 8 wrong -> easy, mixed -> second medium.
  4. Round 2: calls student (8x, 2048 tokens) + grader on the picked homework.
  5. Computes combined 2-homework rewards & mean-only advantages (NO std division!).
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Mapping, Optional, Sequence

from t093_error_explanation.constants import (
    STUDENT_MAX_TOKENS,
    STUDENT_TEMPERATURE,
    STUDENT_TOP_P,
    TEACHER_SLOTS_TRAIN,
)
from t093_error_explanation.isolation import (
    assert_student_isolation,
    build_student_homework_messages,
    validate_teacher_candidate,
)
from t093_error_explanation.constants import parse_allowed_grade_labels
from .grpo_reward import (
    compute_grpo_group_rewards_and_advantages,
    has_all_grpo_tiers,
    select_second_homework_tier,
)


def _pick_tier_homeworks(homeworks: Sequence[Mapping[str, Any]], *, allowed_grade_labels: Any = None) -> dict[str, Mapping[str, Any]]:
    allowed_lbls = parse_allowed_grade_labels(allowed_grade_labels)
    if not has_all_grpo_tiers(homeworks, allowed_grade_labels=allowed_lbls):
        raise ValueError(f"MISSING_GRPO_TIERS: need >=1 easy, >=2 medium, >=1 hard homeworks in {sorted(allowed_lbls)}")
    easy = next(h for h in homeworks if str(h.get("grade_label") or "").strip().upper() in allowed_lbls and str(h.get("difficulty") or "").lower() == "easy")
    meds = [h for h in homeworks if str(h.get("grade_label") or "").strip().upper() in allowed_lbls and str(h.get("difficulty") or "").lower() == "medium"]
    hard = next(h for h in homeworks if str(h.get("grade_label") or "").strip().upper() in allowed_lbls and str(h.get("difficulty") or "").lower() == "hard")
    return {"medium": meds[0], "medium2": meds[1], "easy": easy, "hard": hard}


async def _score_hw_slot(
    student_backend: Any,
    grader: Any,
    *,
    example_problem: str,
    ref_solution_visible: str,
    hw: Mapping[str, Any],
    explanation: str,
    diagnosis: str,
    reasoning_content: str,
    arm: str,
    attempts: int = 8,
    seed: int = 42,
) -> tuple[Optional[int], Optional[float], int, int]:
    hw_prob = str(hw["problem"])
    hw_ans = str(hw["answer"])
    hw_sol = str(hw.get("solution") or "")
    msgs = build_student_homework_messages(
        example_problem=example_problem,
        ref_solution_visible=ref_solution_visible,
        homework_problem=hw_prob,
        explanation=explanation,
    )
    assert_student_isolation(
        msgs, arm=arm, example_problem=example_problem, ref_solution_visible=ref_solution_visible,
        homework_problem=hw_prob, explanation=explanation,
        forbidden_diagnosis=diagnosis, forbidden_thinking=reasoning_content,
        forbidden_homework_solution=hw_sol, forbidden_homework_answer=hw_ans,
    )
    calls = attempts
    fails = 0
    try:
        choices = await student_backend.chat_n(
            messages=msgs, n=attempts, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
            max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed,
        )
    except Exception:
        return None, None, calls, attempts
    ok = corr = 0
    for i in range(attempts):
        if i >= len(choices):
            fails += 1
            continue
        ch = choices[i]
        gr = await grader.grade(question=hw_prob, gold_answer=hw_ans, response_text=str(ch.get("content") or ""), finish_reason=ch.get("finish_reason"))
        if gr["status"] == "ok":
            ok += 1
            if gr["is_correct"]:
                corr += 1
        elif gr["status"] == "technical_failure":
            fails += 1
    if ok != attempts:
        return None, None, calls, fails
    return corr, corr / float(attempts), calls, fails


async def run_adaptive_group_online(
    *,
    example_problem: str,
    ref_solution_visible: str,
    ref_visible_tokens: int,
    homeworks: Sequence[Mapping[str, Any]],
    teacher_outputs: Sequence[Mapping[str, Any]],
    student_backend: Any,
    grader: Any,
    count_tokens_fn: Callable[[str], int],
    hw_attempts: int = 8,
    seed: int = 42,
    allowed_grade_labels: Any = None,
) -> dict[str, Any]:
    """Execute real online 2-round adaptive student grading for an 8-explanation GRPO group."""
    if len(teacher_outputs) != TEACHER_SLOTS_TRAIN:
        raise ValueError(f"expected {TEACHER_SLOTS_TRAIN} teacher outputs, got {len(teacher_outputs)}")
    tiers = _pick_tier_homeworks(homeworks, allowed_grade_labels=allowed_grade_labels)
    hw1 = tiers["medium"]

    slot_valid: list[bool] = []
    parsed: list[dict[str, Any]] = []
    for out in teacher_outputs:
        if bool(out.get("technical_failure", False)):
            return {
                "complete": False,
                "reason": "TEACHER_TECH_FAIL_IN_GROUP",
                "calls": 0,
                "failures": 1,
                "rewards": None,
                "advantages": None,
            }
        v = validate_teacher_candidate(
            raw_content=str(out.get("content") or ""),
            reasoning_content=str(out.get("reasoning_content") or ""),
            ref_visible_tokens=int(ref_visible_tokens),
            count_tokens_fn=count_tokens_fn,
            technical_failure=False,
        )
        slot_valid.append(bool(v["valid"]))
        parsed.append(v)

    total_calls = 0
    total_fails = 0
    r1_correct_for_tier: list[Optional[int]] = []
    hw1_scores: list[Optional[float]] = []

    for si in range(TEACHER_SLOTS_TRAIN):
        if not slot_valid[si]:
            r1_correct_for_tier.append(0)
            hw1_scores.append(0.0)
            continue
        corr, sc, c, f = await _score_hw_slot(
            student_backend, grader,
            example_problem=example_problem, ref_solution_visible=ref_solution_visible,
            hw=hw1, explanation=parsed[si]["explanation"], diagnosis=parsed[si]["diagnosis"],
            reasoning_content=str(teacher_outputs[si].get("reasoning_content") or ""),
            arm=f"grpo_r1_s{si}", attempts=hw_attempts, seed=seed + si,
        )
        total_calls += c
        total_fails += f
        if corr is None or sc is None:
            return {"complete": False, "reason": "INCOMPLETE_ROUND1", "calls": total_calls, "failures": total_fails, "rewards": None, "advantages": None}
        r1_correct_for_tier.append(corr)
        hw1_scores.append(sc)

    chosen_tier = select_second_homework_tier(r1_correct_for_tier, attempts_per_slot=hw_attempts)
    hw2 = tiers["medium2"] if chosen_tier == "medium" else tiers[chosen_tier]

    hw2_scores: list[Optional[float]] = []
    for si in range(TEACHER_SLOTS_TRAIN):
        if not slot_valid[si]:
            hw2_scores.append(0.0)
            continue
        corr2, sc2, c2, f2 = await _score_hw_slot(
            student_backend, grader,
            example_problem=example_problem, ref_solution_visible=ref_solution_visible,
            hw=hw2, explanation=parsed[si]["explanation"], diagnosis=parsed[si]["diagnosis"],
            reasoning_content=str(teacher_outputs[si].get("reasoning_content") or ""),
            arm=f"grpo_r2_s{si}", attempts=hw_attempts, seed=seed + 100 + si,
        )
        total_calls += c2
        total_fails += f2
        if corr2 is None or sc2 is None:
            return {"complete": False, "reason": "INCOMPLETE_ROUND2", "chosen_tier": chosen_tier, "calls": total_calls, "failures": total_fails, "rewards": None, "advantages": None}
        hw2_scores.append(sc2)

    grp = compute_grpo_group_rewards_and_advantages(slot_valid=slot_valid, hw1_scores=hw1_scores, hw2_scores=hw2_scores)
    grp.update({
        "chosen_tier": chosen_tier,
        "slot_valid": slot_valid,
        "hw1_scores": hw1_scores,
        "hw2_scores": hw2_scores,
        "calls": total_calls,
        "failures": total_fails,
    })
    return grp


def make_verl_online_reward_fn(
    *,
    student_backend: Any,
    grader: Any,
    count_tokens_fn: Callable[[str], int],
    hw_attempts: int = 8,
    seed: int = 42,
    allowed_grade_labels: Any = None,
) -> Callable[..., dict[str, Any]]:
    """Return a synchronous group-reward callback wired directly to live student + grader."""
    def _callback(
        *,
        example_problem: str,
        ref_solution_visible: str,
        ref_visible_tokens: int,
        homeworks: Sequence[Mapping[str, Any]],
        teacher_outputs: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        return asyncio.run(
            run_adaptive_group_online(
                example_problem=example_problem,
                ref_solution_visible=ref_solution_visible,
                ref_visible_tokens=ref_visible_tokens,
                homeworks=homeworks,
                teacher_outputs=teacher_outputs,
                student_backend=student_backend,
                grader=grader,
                count_tokens_fn=count_tokens_fn,
                hw_attempts=hw_attempts,
                seed=seed,
                allowed_grade_labels=allowed_grade_labels,
            )
        )
    return _callback
