"""Core T-093 v2 algorithms: wrong-attempt selection, budgeting, bidirectional
cross-homework evaluation, stop rule #1, and Step 4 SFT sample selection.
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Optional, Sequence

from .constants import (
    BASELINE_ARM,
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_SEED,
    HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    MAX_STAGE_WALL_SECONDS,
    MAX_WRONG_ATTEMPTS_FOR_TEACHER,
    MIN_TRAIN_PROBLEMS,
    TARGET_TRAIN_PROBLEMS,
    TEACHER_SLOTS_TRAIN,
)
from .grading import normalize_answer_key


def select_wrong_attempts(
    attempts: Sequence[Mapping[str, Any]],
    *,
    expected_total: int = 16,
    max_select: int = MAX_WRONG_ATTEMPTS_FOR_TEACHER,
) -> dict[str, Any]:
    """Classify 16 student example attempts & pick up to 3 genuine wrongs.

    Never conflates missing, technical_failure, or unknown with wrong or all-correct.
    Prioritizes distinct extracted final answers.
    """
    total_present = len(attempts)
    missing_count = max(0, int(expected_total) - total_present)
    seen_attempt_idxs: list[int] = []
    missing_idx_key = False
    correct_count = 0
    wrong_items: list[dict[str, Any]] = []
    unknown_count = 0
    tech_fail_count = 0
    truncated_count = 0
    parse_fault_reasons = ("judge_unparseable_json",)

    for idx, att in enumerate(attempts):
        raw_ai = att.get("attempt_idx")
        if raw_ai is None or isinstance(raw_ai, bool):
            missing_idx_key = True
            a_idx = -1
        else:
            try:
                a_idx = int(raw_ai)
            except (TypeError, ValueError):
                missing_idx_key = True
                a_idx = -1
        seen_attempt_idxs.append(a_idx)
        if bool(att.get("truncated")):
            truncated_count += 1
        status = str(att.get("status") or "").strip().lower()
        reason = str(att.get("reason") or "").strip().lower()
        is_corr = att.get("is_correct")
        if status == "technical_failure":
            tech_fail_count += 1
        elif reason in parse_fault_reasons or reason.startswith("rule_exception:"):
            # Item 70: judge parse faults and rule exceptions are technical faults, never ordinary unknown.
            tech_fail_count += 1
        elif status == "unknown" and is_corr is None:
            unknown_count += 1
        elif status == "ok" and is_corr is True:
            correct_count += 1
        elif status == "ok" and is_corr is False:
            raw_ans = str(att.get("extracted_answer") or "").strip()
            ans_key = normalize_answer_key(raw_ans)
            wrong_items.append(
                {
                    "attempt_idx": a_idx,
                    "text": str(att.get("text") or "").strip(),
                    "extracted_answer": raw_ans,
                    "answer_key": ans_key,
                    "truncated": bool(att.get("truncated")),
                }
            )
        else:
            tech_fail_count += 1

    index_mismatch = (
        missing_idx_key
        or total_present != int(expected_total)
        or sorted(seen_attempt_idxs) != list(range(int(expected_total)))
    )

    all_correct = (
        missing_count == 0
        and total_present == int(expected_total)
        and correct_count == int(expected_total)
        and len(wrong_items) == 0
        and unknown_count == 0
        and tech_fail_count == 0
        and not index_mismatch
    )

    selected: list[dict[str, Any]] = []
    selected_indices: set[int] = set()
    seen_keys: set[str] = set()
    for item in wrong_items:
        if len(selected) >= int(max_select):
            break
        key = item["answer_key"]
        if key and key not in seen_keys and item["text"]:
            seen_keys.add(key)
            selected.append(item)
            selected_indices.add(item["attempt_idx"])

    for item in wrong_items:
        if len(selected) >= int(max_select):
            break
        if item["attempt_idx"] not in selected_indices and item["text"]:
            selected.append(item)
            selected_indices.add(item["attempt_idx"])

    distinct_wrong_keys = {w["answer_key"] for w in wrong_items if w["answer_key"]}
    return {
        "expected_total": int(expected_total),
        "present_count": total_present,
        "missing_count": missing_count,
        "correct_count": correct_count,
        "wrong_count": len(wrong_items),
        "distinct_wrong_answers": len(distinct_wrong_keys),
        "unknown_count": unknown_count,
        "tech_fail_count": tech_fail_count,
        "truncated_count": truncated_count,
        "all_correct": all_correct,
        "has_usable_wrong": len(selected) > 0,
        "index_mismatch": index_mismatch,
        "incomplete_or_failed": (
            missing_count > 0
            or index_mismatch
            or tech_fail_count > 0
            or (unknown_count > 0 and len(selected) == 0)
        ),
        "selected_attempts": selected,
        "selected_indices": [s["attempt_idx"] for s in selected],
    }


def decide_budget_problem_count(
    *,
    available_problems: int,
    smoke_problem_count: int,
    smoke_example_s: float,
    smoke_teacher_s: float,
    smoke_hw_eval_s: float,
    smoke_ref_s: float = 0.0,
    fixed_overhead_s: float = 900.0,
    max_budget_s: float = MAX_STAGE_WALL_SECONDS,
    target_n: int = TARGET_TRAIN_PROBLEMS,
    min_n: int = MIN_TRAIN_PROBLEMS,
) -> dict[str, Any]:
    """Choose problem count N in [min_n, target_n] strictly from smoke timing BEFORE scores."""
    sp = int(smoke_problem_count)
    if sp <= 0:
        raise ValueError("smoke_problem_count must be > 0")
    if smoke_ref_s < 0 or smoke_example_s < 0 or smoke_teacher_s < 0 or smoke_hw_eval_s < 0:
        raise ValueError("smoke timings must be non-negative")
    per_prob_s = (float(smoke_ref_s) + float(smoke_example_s) + float(smoke_teacher_s) + float(smoke_hw_eval_s)) / sp
    usable_budget_s = float(max_budget_s) - float(fixed_overhead_s)
    upper = min(int(available_problems), int(target_n))

    if per_prob_s <= 0:
        chosen = upper
    elif usable_budget_s <= 0:
        chosen = 0
    else:
        chosen = min(upper, int(math.floor(usable_budget_s / per_prob_s)))

    status = "OK"
    if chosen < int(min_n):
        if int(available_problems) < int(min_n):
            status = "INSUFFICIENT_PROBLEMS_BELOW_100"
        else:
            status = "BUDGET_EXCEEDED_AT_100"
        chosen = max(0, chosen)

    est_total_s = float(fixed_overhead_s) + chosen * per_prob_s
    return {
        "status": status,
        "chosen_problems": chosen,
        "available_problems": int(available_problems),
        "target_n": int(target_n),
        "min_n": int(min_n),
        "per_problem_seconds": per_prob_s,
        "fixed_overhead_seconds": float(fixed_overhead_s),
        "max_budget_seconds": float(max_budget_s),
        "estimated_total_seconds": est_total_s,
        "planned_teacher_explanations": chosen * TEACHER_SLOTS_TRAIN,
        "planned_max_homework_answers": chosen * (TEACHER_SLOTS_TRAIN + 1) * 2 * HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    }


def paired_bootstrap_ci_pp(
    diffs_pp: Sequence[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Optional[float]]:
    n = len(diffs_pp)
    if n == 0:
        return {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}
    vals = [float(x) for x in diffs_pp]
    mean_pp = sum(vals) / n
    if n == 1:
        return {"mean_pp": mean_pp, "ci_low_pp": mean_pp, "ci_high_pp": mean_pp}
    rng = random.Random(int(seed))
    boot: list[float] = []
    for _ in range(int(n_resamples)):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()
    lo_idx = int(0.025 * (len(boot) - 1))
    hi_idx = int(0.975 * (len(boot) - 1))
    return {"mean_pp": mean_pp, "ci_low_pp": boot[lo_idx], "ci_high_pp": boot[hi_idx]}


def _pick_best_slot_complete(
    scores: Mapping[int, Optional[float]],
    slot_order: Sequence[int],
) -> dict[str, Any]:
    """Pick best slot ONLY when every slot in slot_order has a complete non-None score."""
    missing = [idx for idx in slot_order if scores.get(idx) is None]
    if missing:
        return {"picked_slot": None, "best_score": None, "tie": False, "tied_slots": [], "missing_slots": missing}
    best_score = max(float(scores[idx]) for idx in slot_order)
    tied = [idx for idx in slot_order if abs(float(scores[idx]) - best_score) <= 1e-12]
    return {"picked_slot": tied[0], "best_score": best_score, "tie": len(tied) > 1, "tied_slots": tied, "missing_slots": []}


def _arm_score_complete_8(
    score: Optional[float],
    detail: Optional[Mapping[str, Any]],
    expected_attempts: int,
) -> tuple[bool, str]:
    """Verify strict fixed-denominator (expected_attempts=8) completeness for one (arm, hw)."""
    if detail is not None:
        if bool(detail.get("skipped_invalid_slot")):
            return True, "invalid_zero"
        ok_cnt = int(detail.get("graded_ok_count", 0))
        unk_cnt = int(detail.get("unknown_count", 0))
        tf_cnt = int(detail.get("tech_fail_count", 0))
        miss_cnt = int(detail.get("missing_count", max(0, int(expected_attempts) - ok_cnt - unk_cnt - tf_cnt)))
        incomp = unk_cnt + tf_cnt + miss_cnt
        if incomp == 0 and ok_cnt == int(expected_attempts) and score is not None:
            return True, "complete"
        return False, ("all_missing" if ok_cnt == 0 else "partial_missing")
    if score is None:
        return False, "all_missing"
    return True, "complete"


def cross_homework_evaluate(
    problem_results: Sequence[Mapping[str, Any]],
    *,
    expected_slots: int = TEACHER_SLOTS_TRAIN,
    expected_attempts: int = HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
    example_incomplete_count: int = 0,
) -> dict[str, Any]:
    """Bidirectional cross-homework pick & evaluation (Step 3, strict 8-attempt parity).

    Invalid slots are forced to 0.0 (preserving original denominator).
    If baseline OR ANY valid slot has partial or total missing data (unknown /
    technical_failure / missing) on hw1 or hw2, the entire problem is marked
    ``incomplete_eval``: NO shrinking denominator, NO skipping slots, NO winner pick,
    NO effect-stop trigger, and NO SFT selection when comparison_complete is False.
    """
    slot_order = tuple(range(int(expected_slots)))
    per_problem: list[dict[str, Any]] = []
    dir12_list: list[float] = []
    dir21_list: list[float] = []
    avg_list: list[float] = []

    tie_hw1_count = 0
    tie_hw2_count = 0
    no_valid_candidate_count = 0
    incomplete_eval_count = 0
    partial_missing_problem_count = 0
    all_missing_problem_count = 0
    pos_count = 0
    zero_count = 0
    neg_count = 0

    for pr in problem_results:
        sid = str(pr["source_id"])
        valid_map = {i: bool(pr["slot_valid"].get(i, False)) for i in slot_order}
        any_valid = any(valid_map.values())
        if not any_valid:
            no_valid_candidate_count += 1

        hw1_details = pr.get("hw1_details") or {}
        hw2_details = pr.get("hw2_details") or {}
        hw1_slot_scores: dict[int, Optional[float]] = {}
        hw2_slot_scores: dict[int, Optional[float]] = {}
        incomplete_arms_hw1: dict[str, str] = {}
        incomplete_arms_hw2: dict[str, str] = {}

        std1_raw = pr["hw1_scores"].get(BASELINE_ARM)
        std2_raw = pr["hw2_scores"].get(BASELINE_ARM)
        ok_b1, st_b1 = _arm_score_complete_8(std1_raw, hw1_details.get(BASELINE_ARM), expected_attempts)
        ok_b2, st_b2 = _arm_score_complete_8(std2_raw, hw2_details.get(BASELINE_ARM), expected_attempts)
        std_hw1 = float(std1_raw) if ok_b1 and std1_raw is not None else None
        std_hw2 = float(std2_raw) if ok_b2 and std2_raw is not None else None
        if not ok_b1:
            incomplete_arms_hw1[BASELINE_ARM] = st_b1
        if not ok_b2:
            incomplete_arms_hw2[BASELINE_ARM] = st_b2

        for i in slot_order:
            d1_i = hw1_details.get(str(i)) or {}
            d2_i = hw2_details.get(str(i)) or {}
            if (
                d1_i.get("skipped_tech_fail") is True
                or d2_i.get("skipped_tech_fail") is True
                or (not valid_map[i] and (pr["hw1_scores"].get(i) is None or pr["hw2_scores"].get(i) is None) and (i in pr["hw1_scores"] or i in pr["hw2_scores"]))
            ):
                hw1_slot_scores[i] = None
                hw2_slot_scores[i] = None
                incomplete_arms_hw1[str(i)] = "teacher_tech_fail"
                incomplete_arms_hw2[str(i)] = "teacher_tech_fail"
                continue
            if not valid_map[i]:
                hw1_slot_scores[i] = 0.0
                hw2_slot_scores[i] = 0.0
                continue
            s1_raw = pr["hw1_scores"].get(i)
            s2_raw = pr["hw2_scores"].get(i)
            ok1, st1 = _arm_score_complete_8(s1_raw, hw1_details.get(str(i)), expected_attempts)
            ok2, st2 = _arm_score_complete_8(s2_raw, hw2_details.get(str(i)), expected_attempts)
            hw1_slot_scores[i] = float(s1_raw) if ok1 and s1_raw is not None else None
            hw2_slot_scores[i] = float(s2_raw) if ok2 and s2_raw is not None else None
            if not ok1:
                incomplete_arms_hw1[str(i)] = st1
            if not ok2:
                incomplete_arms_hw2[str(i)] = st2

        if incomplete_arms_hw1 or incomplete_arms_hw2:
            incomplete_eval_count += 1
            all_statuses = list(incomplete_arms_hw1.values()) + list(incomplete_arms_hw2.values())
            if "partial_missing" in all_statuses:
                partial_missing_problem_count += 1
            if "all_missing" in all_statuses:
                all_missing_problem_count += 1
            per_problem.append(
                {
                    "source_id": sid,
                    "status": "incomplete_eval",
                    "no_valid_candidate": not any_valid,
                    "incomplete_arms_hw1": incomplete_arms_hw1,
                    "incomplete_arms_hw2": incomplete_arms_hw2,
                    "pick_from_hw1": None,
                    "pick_from_hw2": None,
                }
            )
            continue

        pick1 = _pick_best_slot_complete(hw1_slot_scores, slot_order)
        pick2 = _pick_best_slot_complete(hw2_slot_scores, slot_order)
        if pick1["tie"]:
            tie_hw1_count += 1
        if pick2["tie"]:
            tie_hw2_count += 1

        s12 = float(hw2_slot_scores[pick1["picked_slot"]])
        s21 = float(hw1_slot_scores[pick2["picked_slot"]])
        d12_pp = (s12 - float(std_hw2)) * 100.0
        d21_pp = (s21 - float(std_hw1)) * 100.0
        avg_pp = 0.5 * (d12_pp + d21_pp)

        dir12_list.append(d12_pp)
        dir21_list.append(d21_pp)
        avg_list.append(avg_pp)
        if avg_pp > 1e-12:
            pos_count += 1
        elif avg_pp < -1e-12:
            neg_count += 1
        else:
            zero_count += 1

        per_problem.append(
            {
                "source_id": sid,
                "status": "ok",
                "no_valid_candidate": not any_valid,
                "valid_slot_count": sum(1 for v in valid_map.values() if v),
                "pick_from_hw1": pick1["picked_slot"],
                "tie_hw1": pick1["tie"],
                "eval_on_hw2": s12,
                "std_on_hw2": float(std_hw2),
                "dir_1to2_pp": d12_pp,
                "pick_from_hw2": pick2["picked_slot"],
                "tie_hw2": pick2["tie"],
                "eval_on_hw1": s21,
                "std_on_hw1": float(std_hw1),
                "dir_2to1_pp": d21_pp,
                "avg_delta_pp": avg_pp,
                "std_mean_acc": 0.5 * (float(std_hw1) + float(std_hw2)),
            }
        )

    n_eval = len(avg_list)
    comparison_complete = (incomplete_eval_count == 0 and int(example_incomplete_count) == 0 and n_eval > 0)
    if comparison_complete:
        dir_1to2_pp = sum(dir12_list) / n_eval
        dir_2to1_pp = sum(dir21_list) / n_eval
        cross_delta_pp = sum(avg_list) / n_eval
        ci = paired_bootstrap_ci_pp(avg_list, n_resamples=bootstrap_samples, seed=seed)
    else:
        # Item 40: NEVER expose subset delta when any example or homework eval is incomplete!
        dir_1to2_pp = None
        dir_2to1_pp = None
        cross_delta_pp = None
        ci = {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None}

    if not comparison_complete:
        proceed_to_step4 = False
        stop_reason = "INCOMPLETE_EVAL" if (incomplete_eval_count > 0 or int(example_incomplete_count) > 0) else "NO_EVALUATED_PROBLEMS"
    elif cross_delta_pp > 0.0:
        proceed_to_step4 = True
        stop_reason = None
    else:
        proceed_to_step4 = False
        stop_reason = "NO_POSITIVE_CROSS_HOMEWORK_GAIN"

    return {
        "evaluated_problems": n_eval,
        "incomplete_eval_problems": incomplete_eval_count,
        "partial_missing_problems": partial_missing_problem_count,
        "all_missing_problems": all_missing_problem_count,
        "comparison_complete": comparison_complete,
        "no_valid_candidate_problems": no_valid_candidate_count,
        "tie_hw1_problems": tie_hw1_count,
        "tie_hw2_problems": tie_hw2_count,
        "positive_problems": pos_count,
        "zero_problems": zero_count,
        "negative_problems": neg_count,
        "dir_1to2_pp": dir_1to2_pp,
        "dir_2to1_pp": dir_2to1_pp,
        "cross_delta_pp": cross_delta_pp,
        "paired_bootstrap_ci_pp": ci,
        "proceed_to_step4": proceed_to_step4,
        "stop_reason": stop_reason,
        "per_problem": per_problem,
    }


def select_sft_candidates(
    *,
    cross_eval: Mapping[str, Any],
    teacher_candidates_by_problem: Mapping[str, Sequence[Mapping[str, Any]]],
    problem_results: Sequence[Mapping[str, Any]],
    max_per_problem: int = 2,
) -> dict[str, Any]:
    """Select Step 4 LoRA SFT targets: valid only, strictly > baseline mean, max 2/prob.

    Target text is <diagnosis>...</diagnosis>\\n<explanation>...</explanation> ONLY (no <think>).
    Refuses to select if cross_eval['proceed_to_step4'] is False.
    """
    if not bool(cross_eval.get("comparison_complete", True)):
        return {"enabled": False, "reason": str(cross_eval.get("stop_reason") or "INCOMPLETE_EVAL"), "selected_count": 0, "problems_with_selected": 0, "rows": []}
    if not bool(cross_eval.get("proceed_to_step4")):
        return {
            "enabled": False,
            "reason": str(cross_eval.get("stop_reason") or "CROSS_EVAL_NOT_POSITIVE"),
            "selected_count": 0,
            "problems_with_selected": 0,
            "rows": [],
        }

    selected_rows: list[dict[str, Any]] = []
    problems_with_selected = 0
    for pr in problem_results:
        sid = str(pr["source_id"])
        std1 = pr["hw1_scores"].get(BASELINE_ARM)
        std2 = pr["hw2_scores"].get(BASELINE_ARM)
        if std1 is None or std2 is None:
            continue
        std_mean = 0.5 * (float(std1) + float(std2))

        cand_list = {int(c["slot_idx"]): c for c in teacher_candidates_by_problem.get(sid, ())}
        winners: list[tuple[float, int, Mapping[str, Any]]] = []
        for slot_idx, is_valid in sorted(pr["slot_valid"].items()):
            if not is_valid:
                continue
            cand = cand_list.get(int(slot_idx))
            if cand is None or not bool(cand.get("valid")):
                continue
            s1 = pr["hw1_scores"].get(int(slot_idx))
            s2 = pr["hw2_scores"].get(int(slot_idx))
            if s1 is None or s2 is None:
                continue
            mean_acc = 0.5 * (float(s1) + float(s2))
            if mean_acc > std_mean + 1e-12:
                sft_target = str(cand.get("sft_target") or "").strip()
                if sft_target and "<think>" not in sft_target.lower() and "</think>" not in sft_target.lower():
                    winners.append((mean_acc, int(slot_idx), cand))

        winners.sort(key=lambda x: (-x[0], x[1]))
        picked = winners[: int(max_per_problem)]
        if picked:
            problems_with_selected += 1
        for mean_acc, slot_idx, cand in picked:
            selected_rows.append(
                {
                    "source_id": sid,
                    "slot_idx": slot_idx,
                    "mean_hw_acc": mean_acc,
                    "baseline_mean_hw_acc": std_mean,
                    "delta_vs_baseline_pp": (mean_acc - std_mean) * 100.0,
                    "teacher_messages": cand["teacher_messages"],
                    "sft_target": cand["sft_target"],
                }
            )

    return {
        "enabled": True,
        "reason": "OK",
        "selected_count": len(selected_rows),
        "problems_with_selected": problems_with_selected,
        "rows": selected_rows,
    }
