"""End-to-end Dev evaluation runner from real J-002 dev_manifest.jsonl (item 20).

Generates ref_solution (or reuses verified), 16x student example attempts,
4 unpicked teacher slots (thinking OFF, temp=1.0, top_p=0.95), and 8x hw1
baseline + valid slots; tracks REAL actual_calls & actual_failures per problem;
feeds directly into evaluate_dev_unpicked(..., expected_dev_ids=...).
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Mapping, Optional, Sequence

from t093_error_explanation.constants import (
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
    TEACHER_SLOTS_DEV,
    TEACHER_TEMPERATURE,
    TEACHER_TOP_P,
)
from t093_error_explanation.isolation import (
    assert_student_isolation,
    assert_teacher_isolation,
    build_student_example_messages,
    build_student_homework_messages,
    build_teacher_messages,
    strip_thinking,
    validate_teacher_candidate,
)
from t093_error_explanation.selection import select_wrong_attempts


async def generate_dev_eval_records(
    *,
    dev_manifest_rows: Sequence[Mapping[str, Any]],
    teacher_backend: Any,
    student_backend: Any,
    grader: Any,
    count_tokens_fn: Callable[[str], int],
    example_attempts: int = 16,
    dev_slots: int = TEACHER_SLOTS_DEV,
    hw_attempts: int = 8,
    seed: int = 42,
    allow_ref_generation: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in dev_manifest_rows:
        sid = str(row["source_id"])
        ex_prob = str(row["source_problem"])
        ex_ans = str(row["source_answer"])
        hw = row["homeworks"][0]
        hw_prob = str(hw["problem"])
        hw_ans = str(hw["answer"])
        hw_sol = str(hw.get("solution") or "")
        calls = 0
        fails = 0

        # 1. Reuse verified ref_solution or generate (thinking ON, <= 4 tries)
        ref_vis = str(row.get("ref_solution") or "").strip() if row.get("ref_solution_verified") is True else ""
        if ref_vis:
            v_txt, _, unterm = strip_thinking(ref_vis)
            ref_vis = "" if unterm else v_txt.strip()
        if not ref_vis and not allow_ref_generation:
            raise ValueError(f"DEV_MISSING_FIXED_REF_SOLUTION: {sid} (Table 9 requires the same pre-verified ref_solution across all arms; pass allow_ref_generation=True ONLY when generating the initial base ruler)")
        if not ref_vis:
            r_msgs = [{"role": "system", "content": REF_SOLVE_SYSTEM_PROMPT}, {"role": "user", "content": ex_prob}]
            for att in range(REF_SOLVE_MAX_ATTEMPTS):
                calls += 1
                try:
                    ch = (await teacher_backend.chat_n(
                        messages=r_msgs, n=1, temperature=REF_SOLVE_TEMPERATURE, top_p=REF_SOLVE_TOP_P,
                        max_tokens=REF_SOLVE_REQUESTED_MAX_TOKENS, enable_thinking=REF_SOLVE_ENABLE_THINKING, seed=seed + att,
                    ))[0]
                except Exception:
                    fails += 1
                    continue
                rc_raw = str(ch.get("reasoning_content") or "")
                vis, _, unterm = strip_thinking(str(ch.get("content") or ""))
                if unterm or not vis.strip() or (not vis.strip() and rc_raw):
                    continue
                gr = await grader.grade(question=ex_prob, gold_answer=ex_ans, response_text=vis, finish_reason=ch.get("finish_reason"))
                if gr["status"] == "ok" and gr["is_correct"]:
                    ref_vis = vis.strip()
                    break

        ref_tok = int(count_tokens_fn(ref_vis)) if ref_vis else 0
        if not ref_vis:
            records.append({
                "source_id": sid, "source_problem": ex_prob, "ref_solution_visible": "",
                "ref_visible_tokens": 0, "homework_problem": hw_prob,
                "example_all_correct": False, "baseline_correct": 0, "baseline_graded_ok": 0,
                "baseline_incomplete": hw_attempts, "slots": [],
                "requested_samples": calls, "actual_calls": calls, "actual_failures": fails, "actual_http_requests": None, "actual_http_retries": None, "ref_failed": True,
            })
            continue

        # 2. Frozen student baseline on hw1 (8x, max_tokens=2048)
        b_msgs = build_student_homework_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hw_prob, explanation=None)
        assert_student_isolation(
            b_msgs, arm="standard_solution", example_problem=ex_prob, ref_solution_visible=ref_vis,
            homework_problem=hw_prob, explanation=None,
            forbidden_homework_solution=hw_sol, forbidden_homework_answer=hw_ans,
        )
        calls += hw_attempts
        b_corr = b_ok = b_inc = 0
        try:
            b_choices = await student_backend.chat_n(
                messages=b_msgs, n=hw_attempts, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
                max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed,
            )
            b_failed_all = False
        except Exception:
            fails += hw_attempts
            b_choices = []
            b_failed_all = True
        for i in range(hw_attempts):
            if b_failed_all or i >= len(b_choices):
                b_inc += 1
                if not b_failed_all:
                    fails += 1
                continue
            ch = b_choices[i]
            gr = await grader.grade(question=hw_prob, gold_answer=hw_ans, response_text=str(ch.get("content") or ""), finish_reason=ch.get("finish_reason"))
            if gr["status"] == "ok":
                b_ok += 1
                if gr["is_correct"]:
                    b_corr += 1
            else:
                b_inc += 1
                if gr["status"] == "technical_failure":
                    fails += 1

        # 3. Frozen student 16x example attempts (detect all_correct fallback)
        ex_msgs = build_student_example_messages(ex_prob)
        calls += example_attempts
        graded_ex: list[dict[str, Any]] = []
        try:
            ex_choices = await student_backend.chat_n(
                messages=ex_msgs, n=example_attempts, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
                max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed,
            )
            ex_failed_all = False
        except Exception:
            fails += example_attempts
            ex_choices = []
            ex_failed_all = True
        for i in range(example_attempts):
            if ex_failed_all or i >= len(ex_choices):
                if not ex_failed_all:
                    fails += 1
                continue
            ch = ex_choices[i]
            gr = await grader.grade(question=ex_prob, gold_answer=ex_ans, response_text=str(ch.get("content") or ""), finish_reason=ch.get("finish_reason"))
            if gr["status"] == "technical_failure":
                fails += 1
            graded_ex.append({
                "attempt_idx": i, "text": str(ch.get("content") or ""),
                "status": gr["status"], "is_correct": gr["is_correct"],
                "extracted_answer": gr["extracted_answer"], "truncated": gr["truncated"],
            })
        sel = select_wrong_attempts(graded_ex, expected_total=example_attempts)
        if sel["all_correct"]:
            records.append({
                "source_id": sid, "source_problem": ex_prob, "ref_solution_visible": ref_vis,
                "ref_visible_tokens": ref_tok, "homework_problem": hw_prob,
                "example_all_correct": True, "baseline_correct": b_corr, "baseline_graded_ok": b_ok,
                "baseline_incomplete": b_inc, "slots": [],
                "requested_samples": calls, "actual_calls": calls, "actual_failures": fails, "actual_http_requests": None, "actual_http_retries": None,
            })
            continue

        # 4. Teacher 4 unpicked slots (thinking OFF, NO homework visible!)
        t_msgs = build_teacher_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, wrong_attempts=sel["selected_attempts"])
        assert_teacher_isolation(
            t_msgs, expected_example=ex_prob, expected_ref_solution=ref_vis,
            expected_wrong_attempts=sel["selected_attempts"],
            forbidden_homework_texts=(hw_prob, hw_sol), forbidden_homework_answers=(hw_ans,),
        )
        calls += dev_slots
        try:
            t_choices = await teacher_backend.chat_n(
                messages=t_msgs, n=dev_slots, temperature=TEACHER_TEMPERATURE, top_p=TEACHER_TOP_P,
                max_tokens=TEACHER_MAX_TOKENS, enable_thinking=TEACHER_ENABLE_THINKING, seed=seed,
            )
            t_failed_all = False
        except Exception:
            fails += dev_slots
            t_choices = []
            t_failed_all = True

        slots_out: list[dict[str, Any]] = []
        for si in range(dev_slots):
            if t_failed_all or si >= len(t_choices):
                if not t_failed_all:
                    fails += 1
                slots_out.append({"slot_idx": si, "raw_content": "", "reasoning_content": "", "technical_failure": True, "correct": 0, "graded_ok": 0, "incomplete": 0})
                continue
            tch = t_choices[si]
            rc_raw = str(tch.get("reasoning_content") or "")
            raw_c = str(tch.get("content") or "")
            v = validate_teacher_candidate(raw_content=raw_c, reasoning_content=rc_raw, ref_visible_tokens=ref_tok, count_tokens_fn=count_tokens_fn)
            if not v["valid"]:
                slots_out.append({"slot_idx": si, "raw_content": raw_c, "reasoning_content": rc_raw, "technical_failure": False, "correct": 0, "graded_ok": 0, "incomplete": 0})
                continue
            s_msgs = build_student_homework_messages(example_problem=ex_prob, ref_solution_visible=ref_vis, homework_problem=hw_prob, explanation=v["explanation"])
            assert_student_isolation(
                s_msgs, arm=f"dev_slot_{si}", example_problem=ex_prob, ref_solution_visible=ref_vis,
                homework_problem=hw_prob, explanation=v["explanation"],
                forbidden_diagnosis=v["diagnosis"], forbidden_thinking=rc_raw,
                forbidden_homework_solution=hw_sol, forbidden_homework_answer=hw_ans,
            )
            calls += hw_attempts
            sc = sok = sinc = 0
            try:
                s_choices = await student_backend.chat_n(
                    messages=s_msgs, n=hw_attempts, temperature=STUDENT_TEMPERATURE, top_p=STUDENT_TOP_P,
                    max_tokens=STUDENT_MAX_TOKENS, enable_thinking=False, seed=seed + si,
                )
                s_failed_all = False
            except Exception:
                fails += hw_attempts
                s_choices = []
                s_failed_all = True
            for ai in range(hw_attempts):
                if s_failed_all or ai >= len(s_choices):
                    sinc += 1
                    if not s_failed_all:
                        fails += 1
                    continue
                sch = s_choices[ai]
                gr = await grader.grade(question=hw_prob, gold_answer=hw_ans, response_text=str(sch.get("content") or ""), finish_reason=sch.get("finish_reason"))
                if gr["status"] == "ok":
                    sok += 1
                    if gr["is_correct"]:
                        sc += 1
                else:
                    sinc += 1
                    if gr["status"] == "technical_failure":
                        fails += 1
            slots_out.append({"slot_idx": si, "raw_content": raw_c, "reasoning_content": rc_raw, "technical_failure": False, "correct": sc, "graded_ok": sok, "incomplete": sinc})

        records.append({
            "source_id": sid, "source_problem": ex_prob, "ref_solution_visible": ref_vis,
            "ref_visible_tokens": ref_tok, "homework_problem": hw_prob,
            "example_all_correct": False, "baseline_correct": b_corr, "baseline_graded_ok": b_ok,
            "baseline_incomplete": b_inc, "slots": slots_out,
            "requested_samples": calls, "actual_calls": calls, "actual_failures": fails, "actual_http_requests": None, "actual_http_retries": None,
        })
    return records
