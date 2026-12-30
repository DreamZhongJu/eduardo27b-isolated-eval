"""Formal two-phase J-002 (orig. T-093) v2 pipeline for Steps 2 & 3."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from .constants import (
    BASELINE_ARM,
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_SEED,
    EXAMPLE_ATTEMPTS_PER_PROBLEM,
    HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    MAX_STAGE_WALL_SECONDS,
    MAX_TECH_FAILURE_RATE,
    REF_SOLVE_ENABLE_THINKING,
    REF_SOLVE_MAX_ATTEMPTS,
    REF_SOLVE_REQUESTED_MAX_TOKENS,
    REF_SOLVE_SYSTEM_PROMPT,
    REF_SOLVE_TEMPERATURE,
    REF_SOLVE_TOP_P,
    SPEC_VERSION,
    STUDENT_MAX_TOKENS,
    STUDENT_TEMPERATURE,
    STUDENT_TOP_P,
    SUMMARY_FIELDS,
    TEACHER_ENABLE_THINKING,
    TEACHER_MAX_TOKENS,
    TEACHER_SLOTS_TRAIN,
    TEACHER_TEMPERATURE,
    TEACHER_TOP_P,
)
from .grading import HybridMathGrader
from .isolation import (
    assert_paths_safe,
    assert_student_isolation,
    assert_teacher_isolation,
    build_student_example_messages,
    build_student_homework_messages,
    build_teacher_messages,
    strip_thinking,
    validate_teacher_candidate,
)
from .selection import (
    cross_homework_evaluate,
    decide_budget_problem_count,
    select_sft_candidates,
    select_wrong_attempts,
)


class ChatBackend(Protocol):
    async def chat_n(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        n: int = 1,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        enable_thinking: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> list[dict[str, Any]]: ...


def _deterministic_seed(*parts: Any) -> int:
    return random.Random("|".join(str(p) for p in parts)).randrange(1, (1 << 31) - 1)


def _write_json_0600(path: Path, obj: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def _ensure_fresh_run_dir(run_dir: Path) -> None:
    p = Path(run_dir)
    assert_paths_safe([p])
    if p.exists() and any(p.iterdir()):
        raise FileExistsError(f"run_dir must be empty/fresh: {p}")
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(str(p), 0o700)


def _strip_homework_for_teacher_phase(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    teacher_view: list[dict[str, Any]] = []
    hw_vault: dict[str, dict[str, Any]] = {}
    for r in rows:
        sid = str(r["source_id"])
        teacher_view.append(
            {
                "source_id": sid,
                "split": r["split"],
                "source_problem": r["source_problem"],
                "source_answer": r["source_answer"],
                "ref_solution": r.get("ref_solution"),
                "ref_solution_verified": bool(r.get("ref_solution_verified")),
                "ref_solution_source": r.get("ref_solution_source", "missing"),
            }
        )
        pair = r["locked_pair"]
        hw_vault[sid] = {"source_id": sid, "hw1": dict(pair[0]), "hw2": dict(pair[1])}
    return teacher_view, hw_vault


def format_summary_block(summary: Mapping[str, Any]) -> str:
    def _fmt(v: Any) -> str:
        if v is None:
            return "NA"
        if isinstance(v, float):
            return f"{v:.6f}"
        return str(v)

    lines = [f"{k}: {_fmt(summary.get(k))}" for k in SUMMARY_FIELDS]
    for extra_k in (
        "spec_version",
        "problems_total",
        "problems_ref_reused",
        "problems_ref_generated",
        "problems_ref_failed_4x",
        "problems_example_all_correct",
        "problems_example_no_usable_wrong",
        "problems_teacher_entered",
        "problems_evaluated",
        "problems_incomplete_eval",
        "problems_partial_missing",
        "problems_all_missing",
        "comparison_complete",
        "problems_no_valid_candidate",
        "problems_tie_hw1",
        "problems_tie_hw2",
        "teacher_valid_slots",
        "teacher_invalid_slots",
        "teacher_tech_failures",
        "example_truncated",
        "homework_truncated",
        "homework_unknown",
        "homework_tech_failures",
        "tech_failure_rate",
        "proceed_to_step4",
        "stop_reason",
        "sft_selected_count",
        "budget_status",
        "chosen_problems",
    ):
        if extra_k in summary:
            lines.append(f"{extra_k}: {_fmt(summary[extra_k])}")
    return "\n".join(lines)


async def run_step2_3_pipeline(
    *,
    manifest_rows: Sequence[Mapping[str, Any]],
    run_dir: Path,
    teacher_backend: ChatBackend,
    student_backend: ChatBackend,
    grader: HybridMathGrader,
    count_tokens_fn: Callable[[str], int],
    mode: str = "full",
    smoke_timing: Optional[Mapping[str, Any]] = None,
    ref_max_attempts: int = REF_SOLVE_MAX_ATTEMPTS,
    example_attempts: int = EXAMPLE_ATTEMPTS_PER_PROBLEM,
    teacher_slots: int = TEACHER_SLOTS_TRAIN,
    hw_attempts: int = HOMEWORK_ATTEMPTS_PER_CANDIDATE,
    student_max_tokens: int = STUDENT_MAX_TOKENS,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
    max_budget_s: Optional[float] = None,
) -> dict[str, Any]:
    """Execute Steps 2 & 3 end-to-end with strict two-phase isolation."""
    _ensure_fresh_run_dir(run_dir)
    if int(student_max_tokens) != STUDENT_MAX_TOKENS:
        raise ValueError(f"student_max_tokens must be locked to {STUDENT_MAX_TOKENS}")

    budget_info: dict[str, Any] = {"status": "NOT_APPLICABLE", "chosen_problems": len(manifest_rows)}
    selected_manifest = list(manifest_rows)
    if mode == "full" and smoke_timing is not None:
        budget_info = decide_budget_problem_count(
            available_problems=len(manifest_rows),
            smoke_problem_count=int(smoke_timing["smoke_problems"]),
            smoke_ref_s=float(smoke_timing.get("ref_seconds", 0.0)),
            smoke_example_s=float(smoke_timing["example_seconds"]),
            smoke_teacher_s=float(smoke_timing["teacher_seconds"]),
            smoke_hw_eval_s=float(smoke_timing["hw_eval_seconds"]),
            max_budget_s=(MAX_STAGE_WALL_SECONDS if max_budget_s is None else min(float(MAX_STAGE_WALL_SECONDS), float(max_budget_s))),
        )
        if budget_info["status"] != "OK":
            summary = {
                "status": budget_info["status"],
                "rc": 2,
                "calls": 0,
                "failures": 0,
                "cross_delta_pp": None,
                "dir_1to2_pp": None,
                "dir_2to1_pp": None,
                "truncation_rate": None,
                "spec_version": SPEC_VERSION,
                "budget_status": budget_info["status"],
                "chosen_problems": budget_info["chosen_problems"],
                "proceed_to_step4": False,
                "stop_reason": budget_info["status"],
            }
            _write_json_0600(run_dir / "budget_decision.json", budget_info)
            _write_json_0600(run_dir / "summary.json", summary)
            return {"summary": summary, "budget": budget_info}
        selected_manifest = list(manifest_rows[: int(budget_info["chosen_problems"])])
    _write_json_0600(run_dir / "budget_decision.json", budget_info)

    teacher_view, hw_vault = _strip_homework_for_teacher_phase(selected_manifest)
    total_calls = 0
    total_failures = 0

    # Phase A: Complete reference solution (reuse T-065 or Qwen3.6-27B thinking ON <= 4x)
    t_ref0 = time.monotonic()
    ref_records: dict[str, dict[str, Any]] = {}
    ref_rows_disk: list[dict[str, Any]] = []
    ref_reused_count = 0
    ref_generated_count = 0
    ref_failed_4x_count = 0

    for row in teacher_view:
        sid = row["source_id"]
        if row["ref_solution_verified"] and row["ref_solution"]:
            vis, _, unterminated = strip_thinking(row["ref_solution"])
            if not unterminated and vis.strip():
                rec = {
                    "source_id": sid,
                    "verified": True,
                    "source": row["ref_solution_source"] or "t065_reused",
                    "attempts_used": 0,
                    "ref_solution_visible": vis,
                    "ref_visible_tokens": int(count_tokens_fn(vis)),
                }
                ref_records[sid] = rec
                ref_rows_disk.append(rec)
                ref_reused_count += 1
                continue

        verified_rec: Optional[dict[str, Any]] = None
        attempts_used = 0
        for att_idx in range(int(ref_max_attempts)):
            attempts_used += 1
            msgs = [
                {"role": "system", "content": REF_SOLVE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Problem:\n{row['source_problem']}"},
            ]
            total_calls += 1
            try:
                choices = await teacher_backend.chat_n(
                    messages=msgs,
                    n=1,
                    temperature=REF_SOLVE_TEMPERATURE,
                    top_p=REF_SOLVE_TOP_P,
                    max_tokens=REF_SOLVE_REQUESTED_MAX_TOKENS,
                    enable_thinking=REF_SOLVE_ENABLE_THINKING,
                    seed=_deterministic_seed("ref", seed, sid, att_idx),
                )
                ch = choices[0]
                vis, _, unterminated = strip_thinking(
                    ch.get("content"), reasoning_content=ch.get("reasoning_content")
                )
                if unterminated or not vis.strip():
                    continue
                ok, _ = grader.grade_rule_only(response_text=vis, gold_answer=row["source_answer"])
                if ok:
                    verified_rec = {
                        "source_id": sid,
                        "verified": True,
                        "source": "generated",
                        "attempts_used": attempts_used,
                        "ref_solution_visible": vis,
                        "ref_visible_tokens": int(count_tokens_fn(vis)),
                    }
                    break
            except Exception:
                total_failures += 1
                continue

        if verified_rec is not None:
            ref_records[sid] = verified_rec
            ref_rows_disk.append(verified_rec)
            ref_generated_count += 1
        else:
            ref_failed_4x_count += 1
            ref_rows_disk.append(
                {
                    "source_id": sid,
                    "verified": False,
                    "source": "failed_4x",
                    "attempts_used": attempts_used,
                    "ref_solution_visible": "",
                    "ref_visible_tokens": 0,
                }
            )
    ref_elapsed_s = time.monotonic() - t_ref0
    _write_jsonl_0600(run_dir / "ref_solutions.jsonl", ref_rows_disk)

    # Phase B: Frozen student example attempts (16x, 2048 tokens)
    t_ex0 = time.monotonic()
    example_selections: dict[str, dict[str, Any]] = {}
    example_rows_disk: list[dict[str, Any]] = []
    all_correct_count = 0
    no_usable_wrong_count = 0
    example_incomplete_count = 0
    example_truncated_total = 0

    for row in teacher_view:
        sid = row["source_id"]
        if sid not in ref_records:
            continue
        msgs = build_student_example_messages(row["source_problem"])
        graded_attempts: list[dict[str, Any]] = []
        total_calls += int(example_attempts)
        try:
            choices = await student_backend.chat_n(
                messages=msgs,
                n=int(example_attempts),
                temperature=STUDENT_TEMPERATURE,
                top_p=STUDENT_TOP_P,
                max_tokens=STUDENT_MAX_TOKENS,
                enable_thinking=False,
                seed=_deterministic_seed("example", seed, sid),
            )
        except Exception:
            total_failures += int(example_attempts)
            choices = [{"content": "", "finish_reason": "", "_gen_failed": True} for _ in range(int(example_attempts))]

        attempts_disk: list[dict[str, Any]] = []
        for att_idx in range(int(example_attempts)):
            if att_idx >= len(choices):
                attempts_disk.append(
                    {
                        "attempt_idx": att_idx,
                        "text": "",
                        "status": "missing",
                        "is_correct": None,
                        "extracted_answer": "",
                        "truncated": False,
                        "finish_reason": "",
                        "method": "none",
                        "reason": "missing_choice",
                    }
                )
                continue
            ch = choices[att_idx]
            gen_failed = bool(ch.get("_gen_failed", False))
            res = await grader.grade(
                question=row["source_problem"],
                gold_answer=row["source_answer"],
                response_text=str(ch.get("content") or ""),
                finish_reason=ch.get("finish_reason"),
                generation_failed=gen_failed,
            )
            if res["status"] == "technical_failure" and not gen_failed:
                total_failures += 1
            if res["truncated"]:
                example_truncated_total += 1
            rec = {
                "attempt_idx": att_idx,
                "text": str(ch.get("content") or ""),
                "status": res["status"],
                "is_correct": res["is_correct"],
                "extracted_answer": res["extracted_answer"],
                "truncated": res["truncated"],
                "finish_reason": str(ch.get("finish_reason") or ""),
                "method": res["method"],
                "reason": res["reason"],
            }
            graded_attempts.append(rec)
            attempts_disk.append(rec)
        sel = select_wrong_attempts(graded_attempts, expected_total=int(example_attempts))
        example_selections[sid] = sel
        if sel.get("incomplete_or_failed") is True:
            example_incomplete_count += 1
        if sel["all_correct"]:
            all_correct_count += 1
        elif not sel["has_usable_wrong"]:
            no_usable_wrong_count += 1
        example_rows_disk.append(
            {
                "source_id": sid,
                "selection": {k: v for k, v in sel.items() if k != "selected_attempts"},
                "selected_attempts": sel["selected_attempts"],
                "attempts": attempts_disk,
            }
        )
    example_elapsed_s = time.monotonic() - t_ex0
    _write_jsonl_0600(run_dir / "example_attempts.jsonl", example_rows_disk)

    # Phase C: Teacher generates 8 candidates (thinking OFF, temp=1.0, top_p=0.95)
    t_teach0 = time.monotonic()
    teacher_candidates_by_problem: dict[str, list[dict[str, Any]]] = {}
    teacher_rows_disk: list[dict[str, Any]] = []
    teacher_valid_slots = 0
    teacher_invalid_slots = 0
    teacher_tech_failures = 0

    for row in teacher_view:
        sid = row["source_id"]
        if sid not in ref_records or sid not in example_selections:
            continue
        sel = example_selections[sid]
        if sel["all_correct"] or not sel["has_usable_wrong"]:
            continue
        ref_rec = ref_records[sid]
        t_msgs = build_teacher_messages(
            example_problem=row["source_problem"],
            ref_solution_visible=ref_rec["ref_solution_visible"],
            wrong_attempts=sel["selected_attempts"],
        )
        vault_entry = hw_vault[sid]
        assert_teacher_isolation(
            t_msgs,
            expected_example=row["source_problem"],
            expected_ref_solution=ref_rec["ref_solution_visible"],
            expected_wrong_attempts=sel["selected_attempts"],
            forbidden_homework_texts=(
                vault_entry["hw1"]["problem"],
                vault_entry["hw2"]["problem"],
                vault_entry["hw1"].get("solution", ""),
                vault_entry["hw2"].get("solution", ""),
            ),
            forbidden_homework_answers=(
                vault_entry["hw1"]["answer"],
                vault_entry["hw2"]["answer"],
            ),
        )

        total_calls += int(teacher_slots)
        try:
            choices = await teacher_backend.chat_n(
                messages=t_msgs,
                n=int(teacher_slots),
                temperature=TEACHER_TEMPERATURE,
                top_p=TEACHER_TOP_P,
                max_tokens=TEACHER_MAX_TOKENS,
                enable_thinking=TEACHER_ENABLE_THINKING,
                seed=_deterministic_seed("teacher", seed, sid),
            )
            gen_failed_all = False
        except Exception:
            total_failures += int(teacher_slots)
            teacher_tech_failures += int(teacher_slots)
            choices = []
            gen_failed_all = True

        prob_cands: list[dict[str, Any]] = []
        for slot_idx in range(int(teacher_slots)):
            if gen_failed_all or slot_idx >= len(choices):
                v = validate_teacher_candidate(
                    raw_content="",
                    ref_visible_tokens=ref_rec["ref_visible_tokens"],
                    count_tokens_fn=count_tokens_fn,
                    technical_failure=True,
                )
                rc_raw = ""
                t_raw_content = ""
                t_finish_reason = ""
                if not gen_failed_all:
                    total_failures += 1
                    teacher_tech_failures += 1
            else:
                ch = choices[slot_idx]
                rc_raw = str(ch.get("reasoning_content") or "")
                t_raw_content = str(ch.get("content") or "")
                t_finish_reason = str(ch.get("finish_reason") or "")
                v = validate_teacher_candidate(
                    raw_content=ch.get("content"),
                    reasoning_content=rc_raw,
                    ref_visible_tokens=ref_rec["ref_visible_tokens"],
                    count_tokens_fn=count_tokens_fn,
                    technical_failure=False,
                )
            is_tf_slot = bool(gen_failed_all or slot_idx >= len(choices))
            if v["valid"]:
                teacher_valid_slots += 1
            elif not is_tf_slot:
                teacher_invalid_slots += 1
            cand = {
                "source_id": sid,
                "slot_idx": slot_idx,
                "valid": v["valid"],
                "technical_failure": is_tf_slot,
                "reasons": v["reasons"],
                "diagnosis": v["diagnosis"],
                "explanation": v["explanation"],
                "explanation_tokens": v["explanation_tokens"],
                "token_cap": v["token_cap"],
                "sft_target": v["sft_target"],
                "raw_content": t_raw_content,
                "finish_reason": t_finish_reason,
                "raw_reasoning_content": rc_raw,
                "teacher_messages": t_msgs,
            }
            prob_cands.append(cand)
            teacher_rows_disk.append(cand)
        teacher_candidates_by_problem[sid] = prob_cands

    teacher_elapsed_s = time.monotonic() - t_teach0
    _write_jsonl_0600(run_dir / "teacher_candidates.jsonl", teacher_rows_disk)

    # Phase D: Homework evaluation (baseline + 8 teacher slots on hw1 & hw2)
    t_hw0 = time.monotonic()
    problem_results: list[dict[str, Any]] = []
    hw_rows_disk: list[dict[str, Any]] = []
    hw_total_calls = 0
    hw_truncated_count = 0
    hw_unknown_count = 0
    hw_tech_fail_count = 0

    for row in teacher_view:
        sid = row["source_id"]
        if sid not in teacher_candidates_by_problem:
            continue
        ref_rec = ref_records[sid]
        vault_entry = hw_vault[sid]
        cands = teacher_candidates_by_problem[sid]
        slot_valid = {int(c["slot_idx"]): bool(c["valid"]) for c in cands}

        scores_by_hw: dict[str, dict[Any, Optional[float]]] = {"hw1": {}, "hw2": {}}
        hw_detail: dict[str, dict[str, Any]] = {"hw1": {}, "hw2": {}}
        hw_meta: dict[str, dict[str, Any]] = {}

        for hw_key in ("hw1", "hw2"):
            hw_obj = vault_entry[hw_key]
            hw_meta[hw_key] = {
                "homework_id": str(hw_obj.get("homework_id") or ""),
                "grade_label": str(hw_obj.get("grade_label") or ""),
                "difficulty": hw_obj.get("difficulty"),
                "source_type": str(hw_obj.get("source_type") or ""),
                "origin": str(hw_obj.get("origin") or ""),
            }
            arms_to_run: list[tuple[Any, Optional[str], Optional[str], Optional[str]]] = [
                (BASELINE_ARM, None, None, None)
            ]
            for c in cands:
                si = int(c["slot_idx"])
                if c.get("technical_failure") is True:
                    # Item 30: teacher request failure / short return MUST stay missing (None), NEVER score 0.0!
                    scores_by_hw[hw_key][si] = None
                    hw_detail[hw_key][str(si)] = {
                        "homework_id": hw_meta[hw_key]["homework_id"],
                        "grade_label": hw_meta[hw_key]["grade_label"],
                        "difficulty": hw_meta[hw_key]["difficulty"],
                        "skipped_invalid_slot": False,
                        "skipped_tech_fail": True,
                        "score": None,
                        "score_is_complete": False,
                        "reasons": c["reasons"],
                        "attempts": [],
                    }
                elif not c["valid"]:
                    scores_by_hw[hw_key][si] = 0.0
                    hw_detail[hw_key][str(si)] = {
                        "homework_id": hw_meta[hw_key]["homework_id"],
                        "grade_label": hw_meta[hw_key]["grade_label"],
                        "difficulty": hw_meta[hw_key]["difficulty"],
                        "skipped_invalid_slot": True,
                        "skipped_tech_fail": False,
                        "score": 0.0,
                        "reasons": c["reasons"],
                        "attempts": [],
                    }
                else:
                    arms_to_run.append((si, c["explanation"], c["diagnosis"], c["raw_reasoning_content"]))

            for arm, expl, diag, raw_think in arms_to_run:
                s_msgs = build_student_homework_messages(
                    example_problem=row["source_problem"],
                    ref_solution_visible=ref_rec["ref_solution_visible"],
                    homework_problem=hw_obj["problem"],
                    explanation=expl,
                )
                assert_student_isolation(
                    s_msgs,
                    arm=str(arm),
                    example_problem=row["source_problem"],
                    ref_solution_visible=ref_rec["ref_solution_visible"],
                    homework_problem=hw_obj["problem"],
                    explanation=expl,
                    forbidden_diagnosis=diag,
                    forbidden_thinking=raw_think,
                    forbidden_homework_solution=hw_obj.get("solution", ""),
                    forbidden_homework_answer=hw_obj["answer"],
                )

                hw_total_calls += int(hw_attempts)
                total_calls += int(hw_attempts)
                try:
                    choices = await student_backend.chat_n(
                        messages=s_msgs,
                        n=int(hw_attempts),
                        temperature=STUDENT_TEMPERATURE,
                        top_p=STUDENT_TOP_P,
                        max_tokens=STUDENT_MAX_TOKENS,
                        enable_thinking=False,
                        seed=_deterministic_seed("hw", seed, sid, hw_key, arm),
                    )
                    gen_failed_all = False
                except Exception:
                    total_failures += int(hw_attempts)
                    hw_tech_fail_count += int(hw_attempts)
                    choices = []
                    gen_failed_all = True

                ok_cnt = 0
                corr_cnt = 0
                wrong_cnt = 0
                unk_cnt = 0
                tf_cnt = 0
                miss_cnt = 0
                trunc_cnt = 0
                hw_attempts_disk: list[dict[str, Any]] = []
                for att_idx in range(int(hw_attempts)):
                    if gen_failed_all:
                        tf_cnt += 1
                        hw_attempts_disk.append(
                            {
                                "attempt_idx": att_idx,
                                "status": "technical_failure",
                                "is_correct": None,
                                "extracted_answer": "",
                                "truncated": False,
                                "finish_reason": "",
                                "method": "none",
                                "reason": "student_generation_failed",
                                "text": "",
                            }
                        )
                        continue
                    if att_idx >= len(choices):
                        miss_cnt += 1
                        total_failures += 1
                        hw_tech_fail_count += 1
                        hw_attempts_disk.append(
                            {
                                "attempt_idx": att_idx,
                                "status": "missing",
                                "is_correct": None,
                                "extracted_answer": "",
                                "truncated": False,
                                "finish_reason": "",
                                "method": "none",
                                "reason": "missing_choice",
                                "text": "",
                            }
                        )
                        continue
                    ch = choices[att_idx]
                    ch_text = str(ch.get("content") or "")
                    ch_fr = str(ch.get("finish_reason") or "")
                    res = await grader.grade(
                        question=hw_obj["problem"],
                        gold_answer=hw_obj["answer"],
                        response_text=ch_text,
                        finish_reason=ch.get("finish_reason"),
                        generation_failed=False,
                    )
                    if res["truncated"]:
                        trunc_cnt += 1
                        hw_truncated_count += 1
                    if res["status"] == "ok":
                        ok_cnt += 1
                        if res["is_correct"]:
                            corr_cnt += 1
                        else:
                            wrong_cnt += 1
                    elif res["status"] == "unknown":
                        unk_cnt += 1
                        hw_unknown_count += 1
                    else:
                        tf_cnt += 1
                        total_failures += 1
                        hw_tech_fail_count += 1
                    hw_attempts_disk.append(
                        {
                            "attempt_idx": att_idx,
                            "status": res["status"],
                            "is_correct": res["is_correct"],
                            "extracted_answer": res["extracted_answer"],
                            "truncated": bool(res["truncated"]),
                            "finish_reason": ch_fr,
                            "method": res["method"],
                            "reason": res["reason"],
                            "text": ch_text,
                        }
                    )

                incomplete_cnt = unk_cnt + tf_cnt + miss_cnt
                is_complete = (incomplete_cnt == 0 and ok_cnt == int(hw_attempts) and corr_cnt + wrong_cnt == int(hw_attempts))
                acc = (corr_cnt / int(hw_attempts)) if is_complete else None
                scores_by_hw[hw_key][arm] = acc
                hw_detail[hw_key][str(arm)] = {
                    "homework_id": hw_meta[hw_key]["homework_id"],
                    "grade_label": hw_meta[hw_key]["grade_label"],
                    "difficulty": hw_meta[hw_key]["difficulty"],
                    "skipped_invalid_slot": False,
                    "score": acc,
                    "score_is_complete": is_complete,
                    "score_status": "complete" if is_complete else ("all_missing" if ok_cnt == 0 else "partial_missing"),
                    "diagnostic_correct_over_8": (corr_cnt / int(hw_attempts)) if int(hw_attempts) > 0 else None,
                    "planned_attempts": int(hw_attempts),
                    "correct_count": corr_cnt,
                    "wrong_count": wrong_cnt,
                    "graded_ok_count": ok_cnt,
                    "unknown_count": unk_cnt,
                    "tech_fail_count": tf_cnt,
                    "missing_count": miss_cnt,
                    "truncated_count": trunc_cnt,
                    "attempts": hw_attempts_disk,
                }

        problem_results.append(
            {
                "source_id": sid,
                "slot_valid": slot_valid,
                "hw1_scores": scores_by_hw["hw1"],
                "hw2_scores": scores_by_hw["hw2"],
                "hw1_details": hw_detail["hw1"],
                "hw2_details": hw_detail["hw2"],
            }
        )
        hw_rows_disk.append(
            {
                "source_id": sid,
                "slot_valid": slot_valid,
                "homework_meta": hw_meta,
                "detail": hw_detail,
            }
        )

    hw_elapsed_s = time.monotonic() - t_hw0
    _write_jsonl_0600(run_dir / "homework_eval.jsonl", hw_rows_disk)

    # Phase E: Cross-homework eval, Stop Rule #1, SFT selection, summary
    cross_eval = cross_homework_evaluate(
        problem_results,
        expected_slots=int(teacher_slots),
        expected_attempts=int(hw_attempts),
        bootstrap_samples=int(bootstrap_samples),
        seed=int(seed),
        example_incomplete_count=example_incomplete_count,
    )
    sft_sel = select_sft_candidates(
        cross_eval=cross_eval,
        teacher_candidates_by_problem=teacher_candidates_by_problem,
        problem_results=problem_results,
        max_per_problem=2,
    )
    _write_json_0600(run_dir / "cross_homework_eval.json", cross_eval)

    tech_failure_rate = (total_failures / total_calls) if total_calls > 0 else 0.0
    truncation_rate = (hw_truncated_count / hw_total_calls) if hw_total_calls > 0 else 0.0

    if tech_failure_rate > MAX_TECH_FAILURE_RATE:
        status = "STOP_TECH_FAILURE_RATE_EXCEEDED"
        stop_reason = status
        rc = 3
        sft_sel_enabled = False
    elif mode == "smoke":
        status = "SMOKE_DONE"
        stop_reason = cross_eval["stop_reason"]
        rc = 0
        # Smoke outputs must never be fed directly into Step 4 training.
        sft_sel_enabled = False
    elif ref_failed_4x_count > 0:
        status = "STOP_REF_FAILED_4X_NEEDS_REPLACEMENT"
        stop_reason = status
        rc = 5
        sft_sel_enabled = False
    elif not cross_eval["proceed_to_step4"]:
        status = f"STOP_{cross_eval['stop_reason']}"
        stop_reason = cross_eval["stop_reason"]
        rc = 0
        sft_sel_enabled = False
    else:
        status = "STEP2_3_DONE_PROCEED_STEP4"
        stop_reason = None
        rc = 0
        sft_sel_enabled = True

    _write_jsonl_0600(run_dir / "sft_selected.jsonl", sft_sel["rows"] if sft_sel_enabled else [])

    timing = {
        "smoke_problems": len(selected_manifest),
        "ref_seconds": round(ref_elapsed_s, 4),
        "example_seconds": round(example_elapsed_s, 4),
        "teacher_seconds": round(teacher_elapsed_s, 4),
        "hw_eval_seconds": round(hw_elapsed_s, 4),
        "total_seconds": round(ref_elapsed_s + example_elapsed_s + teacher_elapsed_s + hw_elapsed_s, 4),
    }
    _write_json_0600(run_dir / "timing.json", timing)

    summary = {
        "status": status,
        "rc": rc,
        "calls": total_calls,
        "failures": total_failures,
        "cross_delta_pp": cross_eval["cross_delta_pp"],
        "dir_1to2_pp": cross_eval["dir_1to2_pp"],
        "dir_2to1_pp": cross_eval["dir_2to1_pp"],
        "truncation_rate": truncation_rate,
        "mode": mode,
        "spec_version": SPEC_VERSION,
        "problems_total": len(selected_manifest),
        "problems_ref_reused": ref_reused_count,
        "problems_ref_generated": ref_generated_count,
        "problems_ref_failed_4x": ref_failed_4x_count,
        "problems_example_incomplete": example_incomplete_count,
        "problems_example_all_correct": all_correct_count,
        "problems_example_no_usable_wrong": no_usable_wrong_count,
        "problems_teacher_entered": len(teacher_candidates_by_problem),
        "problems_evaluated": cross_eval["evaluated_problems"],
        "problems_incomplete_eval": cross_eval["incomplete_eval_problems"],
        "problems_partial_missing": cross_eval["partial_missing_problems"],
        "problems_all_missing": cross_eval["all_missing_problems"],
        "comparison_complete": cross_eval["comparison_complete"],
        "problems_no_valid_candidate": cross_eval["no_valid_candidate_problems"],
        "problems_tie_hw1": cross_eval["tie_hw1_problems"],
        "problems_tie_hw2": cross_eval["tie_hw2_problems"],
        "teacher_valid_slots": teacher_valid_slots,
        "teacher_invalid_slots": teacher_invalid_slots,
        "teacher_tech_failures": teacher_tech_failures,
        "example_truncated": example_truncated_total,
        "homework_truncated": hw_truncated_count,
        "homework_unknown": hw_unknown_count,
        "homework_tech_failures": hw_tech_fail_count,
        "tech_failure_rate": tech_failure_rate,
        "proceed_to_step4": sft_sel_enabled,
        "stop_reason": stop_reason,
        "sft_selected_count": sft_sel["selected_count"] if sft_sel_enabled else 0,
        "budget_status": budget_info["status"],
        "chosen_problems": budget_info["chosen_problems"],
    }
    _write_json_0600(run_dir / "summary.json", summary)
    return {
        "summary": summary,
        "timing": timing,
        "budget": budget_info,
        "cross_eval": cross_eval,
        "sft_selection": sft_sel,
    }
