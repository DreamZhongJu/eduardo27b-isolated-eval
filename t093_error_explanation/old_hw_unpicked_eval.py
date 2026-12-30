"""Item 42: Old-homework Near/Far unpicked evaluation entrypoint (all 8 explanations, NO picking).

Rules (inbox item 42, overriding conflicting earlier rules for the FIRST number):
  - Evaluates old homeworks ONLY (train & dev kept strictly separate; NO test set!).
  - NO 100/50 threshold, NO 2-homework cap, NO C/D-only filter, NO picking, NO SFT selection!
  - Judge-label grouping (locked judge):
      * A / B -> near (split by source: `self_built` vs `author_paper`)
      * C / D -> far  (primary result)
      * E / unjudged -> excluded from both groups, counted separately only
  - Per problem: 1 fixed verified ref_solution (no thinking), 16 student example attempts
    (16/16 all-correct separated & reported; incomplete example flagged).
  - Teacher generates 8 explanations (thinking OFF, temp=1.0, top_p=0.95, exact v2 prompt).
    Real invalid slot -> scores 0.0; technical failure / short return -> None (incomplete, NEVER 0.0).
  - Student solves each homework 8 times under standard_solution and 8 times under each explanation
    (unified 2048 tokens; incomplete attempts flagged, NEVER 0.0).
  - Aggregation: average within `source_id` first per (split, transfer_group, source_bucket),
    then equal-weight average across `source_id`s; 95% paired bootstrap CI resampled STRICTLY
    by `source_id` (never splitting same-problem homeworks as independent samples).
  - Far group < 30 problems -> note "题数少，只看方向".
  - `proceed_to_step4` is ALWAYS False (training decision ONLY comes from bidirectional cross-homework).
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .constants import (
    BASELINE_ARM,
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_SEED,
    EXAMPLE_ATTEMPTS_PER_PROBLEM,
    HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    REF_SOLVE_ENABLE_THINKING,
    REF_SOLVE_MAX_ATTEMPTS,
    REF_SOLVE_REQUESTED_MAX_TOKENS,
    REF_SOLVE_SYSTEM_PROMPT,
    REF_SOLVE_TEMPERATURE,
    REF_SOLVE_TOP_P,
    STUDENT_MAX_TOKENS,
    STUDENT_TEMPERATURE,
    STUDENT_TOP_P,
    TEACHER_ENABLE_THINKING,
    TEACHER_MAX_TOKENS,
    TEACHER_SLOTS_TRAIN,
    TEACHER_TEMPERATURE,
    TEACHER_TOP_P,
)
from .grading import HybridMathGrader
from .isolation import (
    assert_not_test_set_path,
    assert_student_isolation,
    assert_teacher_isolation,
    build_student_example_messages,
    build_student_homework_messages,
    build_teacher_messages,
    strip_thinking,
    validate_teacher_candidate,
)
from .selection import paired_bootstrap_ci_pp, select_wrong_attempts

LOW_FAR_N_NOTE = "题数少，只看方向"
NEAR_LABELS = frozenset({"A", "B"})
FAR_LABELS = frozenset({"C", "D"})


def classify_old_hw_cell(hw: Mapping[str, Any]) -> tuple[str, str]:
    """Return (transfer_group, cell_key) for an old homework per item 42."""
    lbl = str(hw.get("grade_label") or "").strip().upper()
    st = str(hw.get("source_type") or "").strip().lower()
    orig = str(hw.get("origin") or "").strip().lower()
    is_paper = any(tok in st for tok in ("author", "paper", "original")) or any(tok in orig for tok in ("author", "paper", "original"))
    src_bucket = "author_paper" if is_paper else "self_built"

    # Item 42: verified/judged dev original-paper homeworks (89) go directly to near/author_paper
    if is_paper and hw.get("force_near_author_paper", False) is True:
        return "near", "near_author_paper"
    if lbl in NEAR_LABELS:
        return "near", f"near_{src_bucket}"
    if lbl in FAR_LABELS:
        return "far", "far"
    if lbl == "E":
        return "irrelevant", "irrelevant_E"
    return "unjudged", "unjudged"


def _write_json_excl_0600(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _write_jsonl_excl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def aggregate_old_hw_cells(
    *,
    hw_records: Sequence[Mapping[str, Any]],
    split_name: str,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Problem-level equal-weight aggregation + 95% bootstrap CI resampled strictly by source_id."""
    # cell_key -> source_id -> list of (base_acc, mean8_acc)
    cell_probs: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    cell_hw_counts: dict[str, int] = defaultdict(int)
    cell_incomplete: dict[str, int] = defaultdict(int)
    excluded = {"irrelevant_E": 0, "unjudged": 0}
    trunc_num = trunc_den = 0

    for rec in hw_records:
        grp = str(rec["transfer_group"])
        cell = str(rec["cell_key"])
        if grp in ("irrelevant", "unjudged"):
            excluded[cell] = excluded.get(cell, 0) + 1
            continue
        cell_hw_counts[cell] += 1
        trunc_num += int(rec.get("truncated_attempts", 0) or 0)
        trunc_den += int(rec.get("planned_attempts", 0) or 0)
        if not rec.get("complete", False) or rec.get("base_acc") is None or rec.get("mean8_acc") is None:
            cell_incomplete[cell] += 1
            continue
        cell_probs[cell][str(rec["source_id"])].append((float(rec["base_acc"]), float(rec["mean8_acc"])))

    rows: list[dict[str, Any]] = []
    for cell_key, label_zh in (
        ("far", "远组（C/D，主看）"),
        ("near_self_built", "近组-自建（A/B，对照）"),
        ("near_author_paper", "近组-原论文（对照）"),
    ):
        by_sid = cell_probs.get(cell_key) or {}
        n_hw = int(cell_hw_counts.get(cell_key, 0))
        n_inc = int(cell_incomplete.get(cell_key, 0))
        if not by_sid or n_inc > 0:
            rows.append({
                "split": split_name,
                "cell": cell_key,
                "label": label_zh,
                "n_problems": len(by_sid),
                "n_homeworks": n_hw,
                "incomplete_homeworks": n_inc,
                "complete": (n_inc == 0 and len(by_sid) > 0),
                "base_acc": None,
                "expl_mean8_acc": None,
                "delta_pp": None,
                "ci95_pp": {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None},
                "note": "存在缺测，不出全体差" if n_inc > 0 else "无样本",
            })
            continue
        pb = [sum(x[0] for x in vs) / len(vs) for vs in by_sid.values()]
        pe = [sum(x[1] for x in vs) / len(vs) for vs in by_sid.values()]
        pd = [(e - b) * 100.0 for b, e in zip(pb, pe)]
        ci = paired_bootstrap_ci_pp(pd, n_resamples=int(bootstrap_samples), seed=int(seed))
        note = LOW_FAR_N_NOTE if (cell_key == "far" and len(by_sid) < 30) else ("题数少，只看方向" if len(by_sid) < 20 else "")
        rows.append({
            "split": split_name,
            "cell": cell_key,
            "label": label_zh,
            "n_problems": len(by_sid),
            "n_homeworks": n_hw,
            "incomplete_homeworks": 0,
            "complete": True,
            "base_acc": sum(pb) / len(pb),
            "expl_mean8_acc": sum(pe) / len(pe),
            "delta_pp": sum(pd) / len(pd),
            "ci95_pp": ci,
            "note": note,
        })

    return {
        "split": split_name,
        "rows": rows,
        "excluded_homeworks": excluded,
        "truncation_rate": (trunc_num / trunc_den) if trunc_den > 0 else None,
        "proceed_to_step4": False,
        "training_decision": "NEVER_FROM_NEAR_OR_UNPICKED_USE_CROSS_HOMEWORK_ONLY",
    }


async def run_old_hw_unpicked_eval(
    *,
    problem_rows: Sequence[Mapping[str, Any]],
    split_name: str,
    run_dir: Path,
    teacher_backend: Any,
    student_backend: Any,
    grader: HybridMathGrader,
    count_tokens_fn: Callable[[str], int],
    example_attempts: int = EXAMPLE_ATTEMPTS_PER_PROBLEM,
    teacher_slots: int = TEACHER_SLOTS_TRAIN,
    hw_attempts: int = HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run item 42 old-homework near/far unpicked eval end-to-end on one split (`train` or `dev`)."""
    sp = str(split_name).strip().lower()
    if sp not in ("train", "dev"):
        raise ValueError(f"unsupported split_name={split_name!r}; test split is strictly forbidden")
    assert_not_test_set_path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"run_dir must be a fresh exclusive directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)

    t0 = time.monotonic()
    total_calls = total_failures = 0
    all_correct_16 = no_usable_wrong = example_incomplete = ref_failed_4x = 0
    ref_disk: list[dict[str, Any]] = []
    ex_disk: list[dict[str, Any]] = []
    t_disk: list[dict[str, Any]] = []
    hw_eval_disk: list[dict[str, Any]] = []
    hw_summary_recs: list[dict[str, Any]] = []

    for row in problem_rows:
        sid = str(row["source_id"]).strip()
        assert_not_test_set_path(sid)
        row_sp = str(row.get("split") or "").strip().lower()
        if row_sp != sp:
            raise ValueError(f"{sid}: row split={row_sp!r} != expected {sp!r}")
        ex_prob = str(row["source_problem"])
        ex_ans = str(row["source_answer"])

        # Phase A: fixed single verified ref solution (reuse T-065 first)
        ref_vis = None
        ref_src = "missing"
        if row.get("ref_solution_verified") is True and str(row.get("ref_solution") or "").strip():
            v0, _, u0 = strip_thinking(str(row["ref_solution"]))
            if not u0 and v0.strip():
                ref_vis = v0.strip()
                ref_src = str(row.get("ref_solution_source") or "t065_reused")
        if ref_vis is None:
            for att_i in range(REF_SOLVE_MAX_ATTEMPTS):
                total_calls += 1
                try:
                    ch = await teacher_backend.chat_n(
                        messages=[{"role": "system", "content": REF_SOLVE_SYSTEM_PROMPT}, {"role": "user", "content": ex_prob}], n=1,
                        temperature=REF_SOLVE_TEMPERATURE, top_p=REF_SOLVE_TOP_P,
                        max_tokens=REF_SOLVE_REQUESTED_MAX_TOKENS,
                        enable_thinking=REF_SOLVE_ENABLE_THINKING, seed=seed + att_i,
                    )
                    raw_c = str(ch[0].get("content") or "") if ch else ""
                except Exception:
                    total_failures += 1
                    continue
                v1, _, u1 = strip_thinking(raw_c)
                if u1 or not v1.strip():
                    continue
                gr = await grader.grade(question=ex_prob, gold_answer=ex_ans, response_text=v1)
                if gr["status"] == "ok" and gr["is_correct"] is True:
                    ref_vis = v1.strip()
                    ref_src = f"generated_attempt_{att_i+1}"
                    break
        if ref_vis is None:
            ref_failed_4x += 1
            ref_disk.append({"source_id": sid, "verified": False, "source": "failed_4x", "ref_solution_visible": None})
            continue
        ref_tok = int(count_tokens_fn(ref_vis))
        ref_disk.append({"source_id": sid, "verified": True, "source": ref_src, "ref_solution_visible": ref_vis, "ref_visible_tokens": ref_tok})

        # Phase B: 16 student attempts on example
        ex_msgs = build_student_example_messages(ex_prob)
        total_calls += int(example_attempts)
        try:
            ex_ch = await student_backend.chat_n(
                messages=ex_msgs, n=int(example_attempts),
                temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
                max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed,
            )
        except Exception:
            total_failures += int(example_attempts)
            ex_ch = [{"content": "", "_gen_failed": True} for _ in range(int(example_attempts))]
        graded_ex = []
        for ai in range(int(example_attempts)):
            c = ex_ch[ai] if ai < len(ex_ch) else {"content": "", "_gen_failed": True}
            gr = await grader.grade(
                question=ex_prob, gold_answer=ex_ans,
                response_text=str(c.get("content") or ""),
                finish_reason=c.get("finish_reason"),
                generation_failed=bool(c.get("_gen_failed", False)),
            )
            if gr["status"] == "technical_failure" and not c.get("_gen_failed"):
                total_failures += 1
            graded_ex.append({"attempt_idx": ai, **gr, "text": str(c.get("content") or "")})
        sel = select_wrong_attempts(graded_ex, expected_total=int(example_attempts))
        ex_disk.append({"source_id": sid, "selection": {k: v for k, v in sel.items() if k != "selected_attempts"}})
        if sel.get("incomplete_or_failed") is True:
            example_incomplete += 1
            continue
        if sel["all_correct"]:
            all_correct_16 += 1
            continue
        if not sel["has_usable_wrong"]:
            no_usable_wrong += 1
            continue

        # Phase C: Teacher generates 8 explanations (strictly blind to ALL homeworks!)
        t_msgs = build_teacher_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, wrong_attempts=sel["selected_attempts"])
        hws_all = list(row.get("homeworks") or ())
        assert_teacher_isolation(
            t_msgs,
            expected_example=ex_prob,
            expected_ref_solution=ref_vis,
            expected_wrong_attempts=sel["selected_attempts"],
            forbidden_homework_texts=[str(h.get("problem") or "") for h in hws_all] + [str(h.get("solution") or "") for h in hws_all],
            forbidden_homework_answers=[str(h.get("answer") or "") for h in hws_all],
        )
        total_calls += int(teacher_slots)
        try:
            t_ch = await teacher_backend.chat_n(
                messages=t_msgs, n=int(teacher_slots),
                temperature=TEACHER_TEMPERATURE, top_p=TEACHER_TOP_P,
                max_tokens=TEACHER_MAX_TOKENS, enable_thinking=TEACHER_ENABLE_THINKING, seed=seed,
            )
        except Exception:
            total_failures += int(teacher_slots)
            t_ch = []
        cands = []
        for si in range(int(teacher_slots)):
            if si >= len(t_ch):
                rec = {"source_id": sid, "slot_idx": si, "valid": False, "technical_failure": True, "explanation": "", "diagnosis": ""}
            else:
                v = validate_teacher_candidate(
                    raw_content=str(t_ch[si].get("content") or ""),
                    reasoning_content=str(t_ch[si].get("reasoning_content") or ""),
                    ref_visible_tokens=ref_tok, count_tokens_fn=count_tokens_fn,
                    technical_failure=False,
                )
                rec = {"source_id": sid, "slot_idx": si, "technical_failure": False, **v}
            cands.append(rec)
            t_disk.append(rec)

        # Phase D: Evaluate ALL old homeworks (unpicked, all 8 slots + standard_solution baseline)
        for hw in hws_all:
            grp, cell = classify_old_hw_cell(hw)
            hid = str(hw.get("homework_id") or "")
            if grp in ("irrelevant", "unjudged"):
                hw_summary_recs.append({"source_id": sid, "homework_id": hid, "transfer_group": grp, "cell_key": cell, "complete": False})
                continue
            hp, ha, hsol = str(hw["problem"]), str(hw["answer"]), str(hw.get("solution") or "")

            async def _eval_arm(arm_name: str, expl_text: Optional[str], diag_txt: str = "") -> tuple[Optional[float], int, int, bool]:
                msgs = build_student_homework_messages(
                    example_problem=ex_prob, ref_solution_visible=ref_vis,
                    homework_problem=hp, explanation=expl_text,
                )
                assert_student_isolation(
                    msgs, arm=arm_name, example_problem=ex_prob, ref_solution_visible=ref_vis,
                    homework_problem=hp, explanation=expl_text,
                    forbidden_diagnosis=diag_txt,
                    forbidden_thinking="",
                    forbidden_homework_solution=hsol, forbidden_homework_answer=ha,
                )
                nonlocal total_calls, total_failures
                total_calls += int(hw_attempts)
                try:
                    ch = await student_backend.chat_n(
                        messages=msgs, n=int(hw_attempts),
                        temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
                        max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed,
                    )
                except Exception:
                    total_failures += int(hw_attempts)
                    return None, 0, int(hw_attempts), False
                if len(ch) != int(hw_attempts):
                    total_failures += max(0, int(hw_attempts) - len(ch))
                    return None, 0, int(hw_attempts), False
                corr = ok_n = tr_n = 0
                for ci in ch:
                    gr = await grader.grade(
                        question=hp, gold_answer=ha,
                        response_text=str(ci.get("content") or ""),
                        finish_reason=ci.get("finish_reason"),
                    )
                    if gr["truncated"]:
                        tr_n += 1
                    if gr["status"] == "ok":
                        ok_n += 1
                        if gr["is_correct"]:
                            corr += 1
                    elif gr["status"] == "technical_failure":
                        total_failures += 1
                if ok_n != int(hw_attempts):
                    return None, tr_n, int(hw_attempts), False
                return corr / float(hw_attempts), tr_n, int(hw_attempts), True

            base_acc, b_tr, b_pl, b_ok = await _eval_arm(BASELINE_ARM, None)
            slot_scores: list[Optional[float]] = []
            tr_sum, pl_sum = b_tr, b_pl
            slots_ok = b_ok
            for c in cands:
                if c.get("technical_failure") is True:
                    slot_scores.append(None)
                    slots_ok = False
                    continue
                if c.get("valid") is not True:
                    slot_scores.append(0.0)
                    continue
                sc, st_tr, st_pl, st_ok = await _eval_arm(f"slot_{c['slot_idx']}", str(c["explanation"]), str(c.get("diagnosis") or ""))
                tr_sum += st_tr
                pl_sum += st_pl
                if not st_ok or sc is None:
                    slots_ok = False
                slot_scores.append(sc)

            mean8 = (sum(float(x) for x in slot_scores) / len(slot_scores)) if (slots_ok and len(slot_scores) == int(teacher_slots)) else None
            rec_out = {
                "source_id": sid, "homework_id": hid, "transfer_group": grp, "cell_key": cell,
                "complete": bool(slots_ok and base_acc is not None and mean8 is not None),
                "base_acc": base_acc, "mean8_acc": mean8, "slot_scores": slot_scores,
                "truncated_attempts": tr_sum, "planned_attempts": pl_sum,
            }
            hw_summary_recs.append(rec_out)
            hw_eval_disk.append(rec_out)

    agg = aggregate_old_hw_cells(hw_records=hw_summary_recs, split_name=sp, bootstrap_samples=bootstrap_samples, seed=seed)
    elapsed_s = time.monotonic() - t0
    summary = {
        "status": "OLD_HW_UNPICKED_DONE" if (ref_failed_4x == 0 and example_incomplete == 0) else "OLD_HW_UNPICKED_PARTIAL",
        "rc": 0,
        "split": sp,
        "elapsed_s": round(elapsed_s, 3),
        "total_calls": total_calls,
        "total_failures": total_failures,
        "problems_total": len(problem_rows),
        "problems_ref_failed_4x": ref_failed_4x,
        "problems_example_incomplete": example_incomplete,
        "problems_all_correct_16": all_correct_16,
        "problems_no_usable_wrong": no_usable_wrong,
        **agg,
    }
    _write_jsonl_excl_0600(run_dir / "ref_solutions.jsonl", ref_disk)
    _write_jsonl_excl_0600(run_dir / "example_attempts.jsonl", ex_disk)
    _write_jsonl_excl_0600(run_dir / "teacher_candidates.jsonl", t_disk)
    _write_jsonl_excl_0600(run_dir / "old_hw_eval.jsonl", hw_eval_disk)
    _write_json_excl_0600(run_dir / "summary.json", summary)
    return summary
