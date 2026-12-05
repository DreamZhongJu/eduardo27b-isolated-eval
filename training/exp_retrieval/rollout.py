"""Shared C3 and retrieval-augmented C3 rollout loop for T-044.

Supports both Stage 1 (no retrieval, k=0, byte-for-byte identical to C3) and
Stage 2 (Doctor-R1 per-turn experience retrieval on the tutor side only).

Privacy guarantee: NEVER logs or returns problem/dialogue text in summaries.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from training.exp_retrieval.experience_repo import (
    RETRIEVAL_BLOCK_HEADER,
    ExperienceEntry,
    assert_no_retrieval_in_student_messages,
    build_c3_or_retrieval_tutor_messages,
    build_r2_tutor_messages,
    format_retrieved_examples_v2,
    format_retrieved_experiences_block,
    format_state_text,
    format_v2_state_text,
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
    retrieve_fn: Optional[Callable[..., Any]] = None,
    retrieval_mode: str = "v1",
    token_count_fn: Optional[Callable[[str], int]] = None,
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
        r_tel: dict[str, Any] = {}
        if retrieve_fn is not None:
            last_stu = "" if tutor_turn_num == 1 else transcript[-1]["content"]
            if retrieval_mode == "v2":
                query_text = format_v2_state_text(problem, last_stu, tutor_turn_num)
                res = retrieve_fn(tutor_turn_num, query_text)
            else:
                query_text = format_state_text(problem, last_stu, tutor_turn_num)
                res = retrieve_fn(query_text)
            if asyncio.iscoroutine(res):
                res = await res
            retrieved_entries, r_tel = res

        if retrieval_mode == "v2":
            tutor_msgs = build_r2_tutor_messages(
                teacher_sys, transcript, retrieved_experiences=retrieved_entries
            )
            block_text = (
                format_retrieved_examples_v2(retrieved_entries) if retrieved_entries else ""
            )
            # Runtime isolation check: system prompt and prior turns NEVER contain retrieval block.
            if RETRIEVAL_BLOCK_HEADER in tutor_msgs[0]["content"]:
                raise AssertionError("v2 placement violation: retrieval block found in system prompt")
            for h_idx, h_msg in enumerate(tutor_msgs[1:-1], 1):
                if RETRIEVAL_BLOCK_HEADER in h_msg["content"]:
                    raise AssertionError(
                        f"v2 placement violation: retrieval block leaked into history msg[{h_idx}]"
                    )
        else:
            tutor_msgs = build_c3_or_retrieval_tutor_messages(
                teacher_sys, transcript, retrieved_experiences=retrieved_entries
            )
            block_text = (
                format_retrieved_experiences_block(retrieved_entries) if retrieved_entries else ""
            )

        if retrieve_fn is None:
            for m_idx, m in enumerate(tutor_msgs):
                if RETRIEVAL_BLOCK_HEADER in m["content"]:
                    raise AssertionError(f"k=0 violation: retrieval block found in tutor_msgs[{m_idx}]")

        block_tokens = int(token_count_fn(block_text)) if (block_text and token_count_fn is not None) else 0
        retrieval_turn_stats.append(
            {
                "tutor_turn": tutor_turn_num,
                "has_retrieval_block": bool(retrieved_entries),
                "retrieval_block_tokens": block_tokens,
                "n_returned": int(r_tel.get("n_returned", len(retrieved_entries))),
                "top1_sim": r_tel.get("top1_sim"),
                "retrieved_source_ids": list(r_tel.get("retrieved_source_ids") or []),
                "retrieved_dialogue_keys": list(r_tel.get("retrieved_dialogue_keys") or []),
            }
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
