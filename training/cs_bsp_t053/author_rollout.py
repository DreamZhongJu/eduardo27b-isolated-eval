"""Author-style evaluation rollout: re-render the whole conversation with the model's own template.

Difference to the T-038 raw token-continuation loop (``headroom_runner._rollout_parameterized_raw_loop``):
that loop appends generated text to a single growing ``prompt_str`` (the verl training splice, which
keeps every old ``<think>``), while the author eval scripts re-render ``conv.teacher_view()`` with
``apply_chat_template`` on every turn, so the template decides whether old thinking survives.

Everything else stays as before: vLLM ``completions`` with ``skip_special_tokens=False`` and
``include_stop_str_in_output=True``, ``<|im_end|>`` completion when vLLM stops on the stop string,
fixed per-turn ``max_tokens``, the same 8B student and the same EoC rule.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from training.cs_bsp_t053.author_render import (
    count_conversation_tokens,
    render_teacher_prompt,
    resolve_assume_thinking,
)


async def rollout_author_rerender_loop(
    *,
    tokenizer: Any,
    teacher_sys: str,
    student_sys: str,
    student_opening: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    max_tokens_per_turn: int,
    max_conversation_tokens: int,
    temperature: float,
    top_p: Optional[float],
    max_user_turns: int,
    min_teacher_turns_before_eoc: int,
    enable_thinking: bool = True,
    assume_thinking: Optional[bool] = None,
    preserve_thinking: bool = False,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    strip_teacher_controls_fn: Callable[..., str],
) -> dict[str, Any]:
    """One tutor<->student dialogue, author eval rendering, fixed per-turn budget.

    Conversation budget follows the author counter: content tokens of all messages (system prompt
    and template wrappers excluded) compared with ``> max_conversation_tokens``, checked once after
    the tutor turn and once after the student turn.
    """
    from eduardo.utils import call_openai_with_retries
    from training.routeA_reward.stage2_dev_sim import (
        END_OF_CONVERSATION,
        STUDENT_INTERACTION_MAX_TOKENS,
        STUDENT_INTERACTION_TEMP,
    )

    transcript: list[dict[str, str]] = [{"role": "user", "content": str(student_opening)}]
    max_teacher_turns = int(max_user_turns) + 1
    teacher_turns = 0
    student_turns = 0
    hit_turn_cap_turns = 0
    eoc_used = False
    truncated_seq = False
    student_failed = False
    tutor_failed = False
    finish_reason = "running"
    resolved_assume: Optional[bool] = None
    first_prompt_tokens: Optional[int] = None
    conv_tokens = 0
    requested_max_tokens: list[int] = []

    async def _call_tutor_raw(p_str: str, max_tokens: int) -> tuple[Optional[str], bool]:
        kwargs: dict[str, Any] = {
            "model": tutor_model,
            "prompt": p_str,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra_body": {
                "skip_special_tokens": False,
                "include_stop_str_in_output": True,
            },
        }
        if top_p is not None:
            kwargs["top_p"] = top_p
        try:
            resp = await tutor_client.completions.create(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if getattr(exc, "status_code", None) == 400 and (
                "maximum context length" in msg or "context_length_exceeded" in msg
            ):
                return None, False
            raise
        text = resp.choices[0].text or ""
        fin = getattr(resp.choices[0], "finish_reason", None)
        if fin == "stop" and not text.endswith("<|im_end|>"):
            text += "<|im_end|>"
        return text, (fin == "length")

    async def _call_student(msgs: list[dict[str, str]]) -> str:
        resp = await student_client.chat.completions.create(
            model=student_model,
            messages=msgs,
            temperature=STUDENT_INTERACTION_TEMP,
            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
        )
        return (resp.choices[0].message.content or "").strip()

    for _turn_idx in range(max_teacher_turns):
        prompt_str = render_teacher_prompt(
            tokenizer,
            teacher_sys,
            transcript,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
        )
        if resolved_assume is None:
            resolved_assume = resolve_assume_thinking(prompt_str, assume_thinking)
            first_prompt_tokens = len(tokenizer.encode(prompt_str, add_special_tokens=False))

        try:
            requested_max_tokens.append(int(max_tokens_per_turn))
            raw_text, hit_len = await call_openai_with_retries(
                _call_tutor_raw,
                prompt_str,
                int(max_tokens_per_turn),
                label="tutor_rollout",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=tutor_semaphore,
            )
        except Exception:
            tutor_failed = True
            finish_reason = "tutor_failed"
            break

        if raw_text is None:
            truncated_seq = True
            finish_reason = "context_length"
            break
        if hit_len:
            hit_turn_cap_turns += 1

        raw_ids = tokenizer.encode(raw_text, add_special_tokens=False)
        # Author run_middleturn_eval.py:515 strips the tutor text before it is archived; without it
        # edge whitespace leaks into the next prompt and into the 16,384 content-token count.
        clean_text = tokenizer.decode(raw_ids, skip_special_tokens=True).strip()
        transcript.append({"role": "assistant", "content": clean_text})
        teacher_turns += 1
        conv_tokens = count_conversation_tokens(tokenizer, transcript)

        if not clean_text.strip():
            tutor_failed = True
            finish_reason = "teacher_empty"
            break
        n_prior = teacher_turns - 1
        if END_OF_CONVERSATION in clean_text and n_prior >= int(min_teacher_turns_before_eoc):
            eoc_used = True
            finish_reason = "end_of_conversation"
            break
        if teacher_turns >= max_teacher_turns:
            finish_reason = "max_teacher_turns"
            break
        if conv_tokens > int(max_conversation_tokens):
            truncated_seq = True
            finish_reason = "token_budget"
            break

        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                student_msgs.append(
                    {
                        "role": "user",
                        "content": strip_teacher_controls_fn(
                            m["content"], assume_thinking=bool(resolved_assume)
                        ),
                    }
                )
            else:
                student_msgs.append({"role": "assistant", "content": m["content"]})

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
            finish_reason = "student_failed"
            break

        transcript.append({"role": "user", "content": student_reply})
        student_turns += 1
        conv_tokens = count_conversation_tokens(tokenizer, transcript)
        if conv_tokens > int(max_conversation_tokens):
            truncated_seq = True
            finish_reason = "token_budget"
            break

    return {
        "transcript": transcript,
        "teacher_turns": teacher_turns,
        "student_turns": student_turns,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "eoc_used": eoc_used,
        "truncated_seq": truncated_seq,
        "student_interaction_failed": student_failed,
        "tutor_failed": tutor_failed,
        "assume_thinking": bool(resolved_assume),
        "conversation_tokens_final": int(conv_tokens),
        "first_prompt_tokens": first_prompt_tokens,
        "finish_reason": finish_reason,
        "clamped_turns": int(sum(1 for r in requested_max_tokens if r < int(max_tokens_per_turn))),
        "requested_max_tokens_min": int(min(requested_max_tokens)) if requested_max_tokens else 0,
    }
