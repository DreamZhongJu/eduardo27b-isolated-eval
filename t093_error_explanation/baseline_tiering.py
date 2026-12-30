"""Post-Step-3 baseline-8 difficulty tiering for Step 5 GRPO (J-002 item 29).

Rules (strict):
  - Runs ONLY after Step 3 completes formally with strictly positive gain
    (mode != smoke, rc == 0, ref_failed_4x == 0, comparison_complete == True,
     proceed_to_step4 == True, cross_delta_pp > 0).
  - Reuses Step 3's locked hw1 & hw2 standard_solution baseline (8 attempts each)
    verbatim; NEVER re-runs them, NEVER modifies primary Step 3 numbers, NEVER reads
    teacher explanation scores, NEVER touches dev/test or legacy dataset difficulty tags.
  - Supplements ONLY remaining distinct qualified C/D homeworks on those same training
    problems with the exact same standard_solution baseline (8 attempts, max_tokens=2048).
  - Buckets strictly from baseline correct/8:
      6-8 -> easy, 3-5 -> medium, 0-2 -> hard; incomplete/missing -> incomplete.
  - Reports both all-3-tiers-complete (>=1 easy, >=1 medium, >=1 hard) AND
    Step 5 executable (>=1 easy, >=2 distinct medium, >=1 hard).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from .constants import (
    QUALIFIED_HOMEWORK_LABELS,
    parse_allowed_grade_labels,
    BASELINE_ARM,
    STUDENT_MAX_TOKENS,
    STUDENT_TEMPERATURE,
    STUDENT_TOP_P,
)
from .isolation import assert_student_isolation, build_student_homework_messages


def bucket_from_baseline_correct(correct: Optional[int], *, complete: bool, expected_attempts: int = 8) -> str:
    if not complete or correct is None or int(expected_attempts) != 8:
        return "incomplete"
    c = int(correct)
    if 6 <= c <= 8:
        return "easy"
    if 3 <= c <= 5:
        return "medium"
    if 0 <= c <= 2:
        return "hard"
    return "incomplete"


def assert_tiering_allowed(step3_summary: Mapping[str, Any]) -> None:
    s_mode = str(step3_summary.get("mode") or "").strip().lower()
    s_st = str(step3_summary.get("status") or "").upper()
    if s_mode == "smoke" or s_st.startswith("SMOKE"):
        raise RuntimeError("TIERING_BLOCKED: smoke run cannot trigger baseline tiering")
    if step3_summary.get("rc") != 0:
        raise RuntimeError(f"TIERING_BLOCKED: step3 rc={step3_summary.get('rc')!r} != 0")
    if int(step3_summary.get("problems_ref_failed_4x", 0) or 0) > 0:
        raise RuntimeError("TIERING_BLOCKED: problems_ref_failed_4x > 0")
    if step3_summary.get("comparison_complete") is not True or step3_summary.get("proceed_to_step4") is not True:
        raise RuntimeError("TIERING_BLOCKED: step3 not formally admitted")
    cd = step3_summary.get("cross_delta_pp")
    if cd is None or float(cd) <= 0.0:
        raise RuntimeError(f"TIERING_BLOCKED: cross_delta_pp={cd!r} <= 0")


async def run_baseline_8_tiering(
    *,
    step3_summary: Mapping[str, Any],
    train_manifest_rows: Sequence[Mapping[str, Any]],
    ref_solutions_by_sid: Mapping[str, Mapping[str, Any]],
    locked_hw_eval_by_sid: Mapping[str, Mapping[str, Any]],
    student_backend: Any,
    grader: Any,
    attempts: int = 8,
    seed: int = 42,
    allowed_grade_labels: Any = None,
) -> dict[str, Any]:
    assert_tiering_allowed(step3_summary)
    if int(attempts) != 8:
        raise ValueError("item 29 locks baseline tiering to exactly 8 attempts per homework")
    allowed_lbls = parse_allowed_grade_labels(allowed_grade_labels)

    extra_calls = 0
    extra_failures = 0
    reused_hw_count = 0
    supplemented_hw_count = 0
    incomplete_hw_count = 0
    per_problem_tiers: dict[str, list[dict[str, Any]]] = {}
    all_3_tiers_sids: list[str] = []
    step5_exec_sids: list[str] = []

    for row in train_manifest_rows:
        sid = str(row["source_id"])
        ref_rec = ref_solutions_by_sid.get(sid)
        if not ref_rec or ref_rec.get("verified") is not True:
            continue
        ref_vis = str(ref_rec.get("ref_solution_visible") or "").strip()
        if not ref_vis:
            continue
        ex_prob = str(row["source_problem"])

        # Reuse Step 3 locked hw1 & hw2 baseline scores verbatim (keyed strictly by homework_id!)
        locked_by_hw_id: dict[str, tuple[Optional[int], bool]] = {}
        lrec = locked_hw_eval_by_sid.get(sid) or {}
        det = lrec.get("detail") or {}
        hm = lrec.get("homework_meta") or {}
        for hk in ("hw1", "hw2"):
            hid = str((hm.get(hk) or {}).get("homework_id") or "")
            b_arm = (det.get(hk) or {}).get(BASELINE_ARM) or {}
            if hid and b_arm:
                ok_flag = bool(b_arm.get("score_is_complete", False))
                corr_val = b_arm.get("correct_count") if ok_flag else None
                locked_by_hw_id[hid] = (int(corr_val) if corr_val is not None else None, ok_flag)

        seen_hids: set[str] = set()
        items: list[dict[str, Any]] = []
        counts = {"easy": 0, "medium": 0, "hard": 0, "incomplete": 0}
        for hw in (row.get("homeworks") or ()):
            lbl = str(hw.get("grade_label") or "").strip().upper()
            if lbl not in allowed_lbls:
                continue
            hid = str(hw.get("homework_id") or "").strip()
            if not hid or hid in seen_hids:
                continue
            seen_hids.add(hid)

            if hid in locked_by_hw_id:
                corr, comp = locked_by_hw_id[hid]
                src_tag = "reused_step3_baseline"
                reused_hw_count += 1
            else:
                src_tag = "supplemented_baseline_8"
                supplemented_hw_count += 1
                hp = str(hw["problem"])
                ha = str(hw["answer"])
                hsol = str(hw.get("solution") or "")
                msgs = build_student_homework_messages(
                    example_problem=ex_prob, ref_solution_visible=ref_vis,
                    homework_problem=hp, explanation=None,
                )
                assert_student_isolation(
                    msgs, arm=BASELINE_ARM, example_problem=ex_prob, ref_solution_visible=ref_vis,
                    homework_problem=hp, explanation=None,
                    forbidden_homework_solution=hsol, forbidden_homework_answer=ha,
                )
                extra_calls += 8
                try:
                    choices = await student_backend.chat_n(
                        messages=msgs, n=8, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
                        max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed,
                    )
                    fail_all = False
                except Exception:
                    extra_failures += 8
                    choices = []
                    fail_all = True
                ok_n = corr_n = 0
                for i in range(8):
                    if fail_all or i >= len(choices):
                        if not fail_all:
                            extra_failures += 1
                        continue
                    ch = choices[i]
                    gr = await grader.grade(question=hp, gold_answer=ha, response_text=str(ch.get("content") or ""), finish_reason=ch.get("finish_reason"))
                    if gr["status"] == "ok":
                        ok_n += 1
                        if gr["is_correct"]:
                            corr_n += 1
                    elif gr["status"] == "technical_failure":
                        extra_failures += 1
                comp = (ok_n == 8)
                corr = corr_n if comp else None

            tier = bucket_from_baseline_correct(corr, complete=comp, expected_attempts=8)
            counts[tier] += 1
            if tier == "incomplete":
                incomplete_hw_count += 1
            items.append({
                "homework_id": hid,
                "problem": str(hw.get("problem") or ""),
                "grade_label": lbl,
                "baseline_correct": corr,
                "baseline_complete": comp,
                "tier": tier,
                "tier_from_baseline_8": tier,
                "source": src_tag,
            })

        per_problem_tiers[sid] = items
        if counts["easy"] >= 1 and counts["medium"] >= 1 and counts["hard"] >= 1:
            all_3_tiers_sids.append(sid)
        if counts["easy"] >= 1 and counts["medium"] >= 2 and counts["hard"] >= 1:
            step5_exec_sids.append(sid)

    return {
        "status": "BASELINE_TIERING_DONE",
        "reused_homeworks": reused_hw_count,
        "supplemented_homeworks": supplemented_hw_count,
        "incomplete_homeworks": incomplete_hw_count,
        "extra_student_samples": extra_calls,
        "extra_failures": extra_failures,
        "all_3_tiers_complete_problems": len(all_3_tiers_sids),
        "step5_executable_problems": len(step5_exec_sids),
        "per_problem": per_problem_tiers,
    }
