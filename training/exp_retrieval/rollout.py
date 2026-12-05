"""Shared C3 and retrieval-augmented C3 rollout loop for T-044.

Supports both Stage 1 (no retrieval, k=0, byte-for-byte identical to C3) and
Stage 2 (Doctor-R1 per-turn experience retrieval on the tutor side only).

Privacy guarantee: NEVER logs or returns problem/dialogue text in summaries.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from training.exp_retrieval.experience_repo import (
    ExperienceEntry,
    assert_no_retrieval_in_student_messages,
    build_c3_or_retrieval_tutor_messages,
    format_state_text,
)
from training.routeA_reward.stage2_dev_sim import (
    END_OF_CONVERSATION,
    STUDENT_INTERACTION_MAX_TOKENS,
    STUDENT_INTERACTION_TEMP,
    STUDENT_OPENING_TEMPLATE,
)


async def rollout_c3_with_retrieval(
    *,
    problem: str,
    teacher_sys: str,
    student_sys: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore],
    student_semaphore: Optional[asyncio.Semaphore],
    strip_teacher_controls_fn: Callable[..., str],
    retrieve_fn: Optional[Callable[[str], Any]] = None,
    temperature: float = 0.6,
    top_p: Optional[float] = 0.95,
    max_tokens_per_turn: int = 150,
    max_user_turns: int = 10,
    min_teacher_turns_before_eoc: int = 3,
) -> dict[str, Any]:
    """Run one C3 (or retrieval-augmented C3) dialogue via OpenAI chat completions.

    When ``retrieve_fn`` is None, every tutor call receives the exact same
    ``[{"role": "system", "content": teacher_sys}, *transcript]`` payload as
    T-038/T-042 C3.
    """
    from eduardo.utils import call_openai_with_retries

    student_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)
    transcript: list[dict[str, str]] = [{"role": "user", "content": student_opening}]
    teacher_turns = 0
    student_turns = 0
    tutor_calls = 0
    tutor_failed = False
    student_failed = False
    hit_turn_cap_turns = 0
    eoc_used = False
    retrieval_turn_stats: list[dict[str, Any]] = []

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

    for turn_idx in range(max_user_turns + 1):
        tutor_turn_num = turn_idx + 1
        retrieved_entries: list[ExperienceEntry] = []
        if retrieve_fn is not None:
            last_stu = "" if tutor_turn_num == 1 else transcript[-1]["content"]
            query_text = format_state_text(problem, last_stu, tutor_turn_num)
            res = retrieve_fn(query_text)
            if asyncio.iscoroutine(res):
                res = await res
            retrieved_entries, r_tel = res
            retrieval_turn_stats.append(
                {
                    "tutor_turn": tutor_turn_num,
                    "n_returned": int(r_tel.get("n_returned", len(retrieved_entries))),
                    "top1_sim": r_tel.get("top1_sim"),
                    "retrieved_source_ids": list(r_tel.get("retrieved_source_ids") or []),
                }
            )

        tutor_msgs = build_c3_or_retrieval_tutor_messages(
            teacher_sys, transcript, retrieved_experiences=retrieved_entries
        )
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
        transcript.append({"role": "assistant", "content": reply})
        teacher_turns += 1

        n_prior = teacher_turns - 1
        if END_OF_CONVERSATION in reply and n_prior >= min_teacher_turns_before_eoc:
            eoc_used = True
            break
        if turn_idx >= max_user_turns:
            break

        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                student_msgs.append(
                    {
                        "role": "user",
                        "content": strip_teacher_controls_fn(
                            m["content"], assume_thinking=False
                        ),
                    }
                )
            else:
                student_msgs.append({"role": "assistant", "content": m["content"]})

        assert_no_retrieval_in_student_messages(student_sys, student_msgs)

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

        transcript.append({"role": "user", "content": student_reply})
        student_turns += 1

    return {
        "transcript": transcript,
        "teacher_turns": teacher_turns,
        "student_turns": student_turns,
        "tutor_calls": tutor_calls,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "eoc_used": eoc_used,
        "truncated_seq": False,
        "student_interaction_failed": student_failed,
        "tutor_failed": tutor_failed,
        "retrieval_turn_stats": retrieval_turn_stats,
    }
