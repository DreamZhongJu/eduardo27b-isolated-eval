"""Two-stage (simple -> original) C3 rollout and online solve check for T-045.

Privacy guarantee: NEVER logs or prints problem statements, answers, or transcripts.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Callable, Mapping, Optional, Sequence

from training.routeA_reward.stage2_dev_sim import (
    END_OF_CONVERSATION,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_OPENING_TEMPLATE,
)
from training.schema_grounded.schema_validator import (
    extract_boxed_answer,
    validate_g2_math_equivalence,
)

_FINAL_ANSWER_LINE_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n.;]+)",
    re.IGNORECASE,
)


def extract_candidate_answer_t042_style(text: str) -> tuple[str, str]:
    """Extract candidate final answer using T-042 SW/SW-2 extraction order.

    Returns ``(candidate_str, extraction_source)``.
    """
    raw = str(text or "").strip()
    if not raw:
        return "", "empty"

    cand = extract_boxed_answer(raw)
    if cand:
        return cand, "boxed"

    matches = _FINAL_ANSWER_LINE_RE.findall(raw)
    if matches:
        extracted_line = matches[-1].strip().strip("$").rstrip(".,;")
        if extracted_line:
            return extracted_line, "answer_is_line"

    non_empty = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if non_empty:
        tail = non_empty[-1]
        tail_cand = (
            tail.split("=")[-1].strip().strip("$").rstrip(".,;")
            if "=" in tail
            else tail
        )
        if tail_cand and len(tail_cand) <= 160:
            return tail_cand, "last_line"

    return "", "unextracted"


def check_student_solved_online(
    student_reply: str,
    gold_answer: str,
    *,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> dict[str, Any]:
    """Check whether a student's conversational reply solved the problem (T-042 SW/SW-2 rules)."""
    cand, source = extract_candidate_answer_t042_style(student_reply)
    if not cand:
        return {"solved": False, "extraction_source": source, "reason": "empty_candidate"}
    ok, reasons = validate_g2_math_equivalence(cand, gold_answer, verify_fn=verify_fn)
    return {
        "solved": bool(ok),
        "extraction_source": source,
        "reason": "ok" if ok else (str(reasons[0]) if reasons else "mismatch"),
    }


def build_c3_tutor_messages(
    teacher_sys: str,
    transcript: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Build exact C3 tutor messages: [system(teacher_sys), *transcript]."""
    return [{"role": "system", "content": teacher_sys}] + [
        {"role": str(m["role"]), "content": str(m.get("content") or "")}
        for m in transcript
    ]


def build_c3_student_messages(
    student_sys: str,
    transcript: Sequence[Mapping[str, str]],
    strip_teacher_controls_fn: Callable[..., str],
) -> list[dict[str, str]]:
    """Build exact C3 student messages with flipped roles and stripped tutor controls."""
    student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
    for m in transcript:
        role = str(m["role"])
        content = str(m.get("content") or "")
        if role == "assistant":
            student_msgs.append(
                {
                    "role": "user",
                    "content": strip_teacher_controls_fn(content, assume_thinking=False),
                }
            )
        else:
            student_msgs.append({"role": "assistant", "content": content})
    return student_msgs


async def rollout_ladder_dialogue(
    *,
    orig_problem: str,
    simple_problem: Optional[str],
    simple_answer: Optional[str],
    teacher_prompt_tmpl: str,
    student_prompt_tmpl: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore],
    student_semaphore: Optional[asyncio.Semaphore],
    strip_teacher_controls_fn: Callable[..., str],
    enable_stage1: bool = True,
    max_stage1_turns: int = 3,
    max_user_turns: int = 10,
    min_teacher_turns_before_eoc: int = 3,
    temperature: float = 0.6,
    top_p: Optional[float] = 0.95,
    max_tokens_per_turn: int = 150,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    on_tutor_request: Optional[Callable[[int, int, list[dict[str, str]]], None]] = None,
    on_student_request: Optional[Callable[[int, int, list[dict[str, str]]], None]] = None,
) -> dict[str, Any]:
    """Run Condition L (Stage 1 simple -> Stage 2 original) or pure C3 when enable_stage1=False."""
    from eduardo.utils import call_openai_with_retries

    async def _call_tutor_chat(msgs: list[dict[str, str]]) -> tuple[str, bool]:
        kwargs: dict[str, Any] = {
            "model": tutor_model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens_per_turn,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        if top_p is not None:
            kwargs["top_p"] = top_p
        resp = await tutor_client.chat.completions.create(**kwargs)
        fin = getattr(resp.choices[0], "finish_reason", None)
        return (resp.choices[0].message.content or "").strip(), (fin == "length")

    async def _call_student(msgs: list[dict[str, str]]) -> str:
        resp = await student_client.chat.completions.create(
            model=student_model,
            messages=msgs,
            temperature=STUDENT_INTERACTION_TEMP,
            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
        )
        return (resp.choices[0].message.content or "").strip()

    hit_turn_cap_turns = 0
    eoc_used = False
    tutor_failed = False
    student_failed = False
    tutor_calls = 0
    student_calls = 0

    stage1_transcript: list[dict[str, str]] = []
    stage1_teacher_turns = 0
    stage1_student_turns = 0
    simple_solved_online = False
    simple_solved_turn: Optional[int] = None
    transition_turn = 0
    stage1_solve_checks: list[dict[str, Any]] = []

    if enable_stage1:
        if simple_problem is None or simple_answer is None:
            raise ValueError("simple_problem and simple_answer are required when enable_stage1=True")
        s1_teacher_sys = teacher_prompt_tmpl.format(problem=simple_problem)
        s1_student_sys = student_prompt_tmpl.format(problem=simple_problem)
        s1_opening = STUDENT_OPENING_TEMPLATE.format(problem=simple_problem)
        stage1_transcript = [{"role": "user", "content": s1_opening}]

        for s1_idx in range(max_stage1_turns):
            s1_round = s1_idx + 1
            tutor_msgs = build_c3_tutor_messages(s1_teacher_sys, stage1_transcript)
            if on_tutor_request is not None:
                on_tutor_request(1, s1_round, tutor_msgs)
            tutor_calls += 1
            try:
                reply, hit_len = await call_openai_with_retries(
                    _call_tutor_chat,
                    tutor_msgs,
                    label="tutor_27b_chat",
                    num_retries=3,
                    backoff_base=2.0,
                    backoff_cap=30.0,
                    jitter=True,
                    use_fallback=False,
                    semaphore=tutor_semaphore,
                )
            except Exception:
                tutor_failed = True
                break

            if hit_len:
                hit_turn_cap_turns += 1
            stage1_transcript.append({"role": "assistant", "content": reply})
            stage1_teacher_turns += 1

            student_msgs = build_c3_student_messages(
                s1_student_sys, stage1_transcript, strip_teacher_controls_fn
            )
            if on_student_request is not None:
                on_student_request(1, s1_round, student_msgs)
            student_calls += 1
            try:
                student_reply = await call_openai_with_retries(
                    _call_student,
                    student_msgs,
                    label="student_interaction",
                    num_retries=3,
                    backoff_base=2.0,
                    backoff_cap=30.0,
                    jitter=True,
                    use_fallback=False,
                    semaphore=student_semaphore,
                )
            except Exception:
                student_failed = True
                break

            stage1_transcript.append({"role": "user", "content": student_reply})
            stage1_student_turns += 1
            transition_turn = s1_round

            chk = check_student_solved_online(
                student_reply, simple_answer, verify_fn=verify_fn
            )
            stage1_solve_checks.append({"round": s1_round, **chk})
            if chk["solved"]:
                simple_solved_online = True
                simple_solved_turn = s1_round
                break

    stage2_transcript: list[dict[str, str]] = []
    full_transcript: list[dict[str, str]] = list(stage1_transcript)
    stage2_teacher_turns = 0
    stage2_student_turns = 0

    if not tutor_failed and not student_failed:
        s2_teacher_sys = teacher_prompt_tmpl.format(problem=orig_problem)
        s2_student_sys = student_prompt_tmpl.format(problem=orig_problem)
        s2_opening = {"role": "user", "content": STUDENT_OPENING_TEMPLATE.format(problem=orig_problem)}
        stage2_transcript = [s2_opening]
        full_transcript.append(s2_opening)

        remaining_user_turns = max(0, int(max_user_turns) - int(stage1_student_turns))
        for turn_idx in range(remaining_user_turns + 1):
            s2_round = turn_idx + 1
            tutor_msgs = build_c3_tutor_messages(s2_teacher_sys, full_transcript)
            if on_tutor_request is not None:
                on_tutor_request(2, s2_round, tutor_msgs)
            tutor_calls += 1
            try:
                reply, hit_len = await call_openai_with_retries(
                    _call_tutor_chat,
                    tutor_msgs,
                    label="tutor_27b_chat",
                    num_retries=3,
                    backoff_base=2.0,
                    backoff_cap=30.0,
                    jitter=True,
                    use_fallback=False,
                    semaphore=tutor_semaphore,
                )
            except Exception:
                tutor_failed = True
                break

            if hit_len:
                hit_turn_cap_turns += 1
            asst_msg = {"role": "assistant", "content": reply}
            stage2_transcript.append(asst_msg)
            full_transcript.append(asst_msg)
            stage2_teacher_turns += 1

            total_teacher_turns = stage1_teacher_turns + stage2_teacher_turns
            n_prior_total = total_teacher_turns - 1
            if END_OF_CONVERSATION in reply and n_prior_total >= min_teacher_turns_before_eoc:
                eoc_used = True
                break
            if turn_idx >= remaining_user_turns:
                break

            student_msgs = build_c3_student_messages(
                s2_student_sys, full_transcript, strip_teacher_controls_fn
            )
            if on_student_request is not None:
                on_student_request(2, s2_round, student_msgs)
            student_calls += 1
            try:
                student_reply = await call_openai_with_retries(
                    _call_student,
                    student_msgs,
                    label="student_interaction",
                    num_retries=3,
                    backoff_base=2.0,
                    backoff_cap=30.0,
                    jitter=True,
                    use_fallback=False,
                    semaphore=student_semaphore,
                )
            except Exception:
                student_failed = True
                break

            stu_msg = {"role": "user", "content": student_reply}
            stage2_transcript.append(stu_msg)
            full_transcript.append(stu_msg)
            stage2_student_turns += 1

    total_teacher_turns = stage1_teacher_turns + stage2_teacher_turns
    total_student_turns = stage1_student_turns + stage2_student_turns

    return {
        "transcript": full_transcript,
        "stage1_transcript": stage1_transcript,
        "stage2_transcript": stage2_transcript,
        "stage1_teacher_turns": stage1_teacher_turns,
        "stage1_student_turns": stage1_student_turns,
        "stage2_teacher_turns": stage2_teacher_turns,
        "stage2_student_turns": stage2_student_turns,
        "teacher_turns": total_teacher_turns,
        "student_turns": total_student_turns,
        "simple_solved_online": simple_solved_online,
        "simple_solved_turn": simple_solved_turn,
        "transition_turn": transition_turn,
        "stage1_solve_checks": stage1_solve_checks,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "eoc_used": eoc_used,
        "truncated_seq": False,
        "tutor_calls": tutor_calls,
        "student_calls": student_calls,
        "tutor_failed": tutor_failed,
        "student_interaction_failed": student_failed,
    }
