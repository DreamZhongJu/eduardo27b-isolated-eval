"""T-063 explanation generation: 8 slots per example, at most 2 resamples per slot.

The teacher request is the locked prompt rendered with the example problem and its
verified reference solution only; the code asserts that no homework variant text
reaches the teacher. Records keep the raw explanation for the Pro 5000 run
directory (``0600``); nothing here prints text.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_core import (
    EXPLANATIONS_PER_PROBLEM,
    MAX_RESAMPLES_PER_SLOT,
    MAX_VISIBLE_TOKENS,
    MIN_VALID_EXPLANATIONS,
    TEACHER_MAX_OUTPUT_TOKENS,
    TEACHER_TEMPERATURE,
    TEACHER_TOP_P,
    assert_no_variant_text,
    build_teacher_messages,
    check_explanation_validity,
    split_explanation,
    summarize_problem_explanations,
    summarize_slot_attempts,
)

EXPLANATION_TECH_FAIL_LIMIT = 0.02
MAX_EXCLUDED_PROBLEMS = 9


def make_token_counter(tokenizer_path: str) -> Callable[[str], int]:
    """Visible-part token count from the teacher tokenizer (Pro 5000 only)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)

    def _count(text: str) -> int:
        return int(len(tok(str(text or ""), add_special_tokens=False)["input_ids"]))

    return _count


async def sample_teacher_explanation(
    client: Any,
    model: str,
    messages: Sequence[Mapping[str, str]],
    *,
    count_tokens: Optional[Callable[[str], int]] = None,
    tokenizer: Any = None,
    max_model_len: Optional[int] = None,
    temperature: float = TEACHER_TEMPERATURE,
    top_p: float = TEACHER_TOP_P,
    max_output_tokens: int = TEACHER_MAX_OUTPUT_TOKENS,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """One teacher call; thinking stays out of the visible explanation."""
    effective_max = int(max_output_tokens)
    if max_model_len is not None:
        from training.schema_grounded.self_solve_worker import compute_safe_max_tokens

        effective_max = int(
            compute_safe_max_tokens(
                messages,
                tokenizer=tokenizer,
                requested_max_tokens=int(max_output_tokens),
                max_model_len=int(max_model_len),
            )
        )
    resp = await client.chat.completions.create(
        model=model,
        messages=[dict(m) for m in messages],
        temperature=temperature,
        top_p=top_p,
        max_tokens=effective_max,
        extra_body={"chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}},
    )
    choice = resp.choices[0]
    msg = choice.message
    split = split_explanation(
        getattr(msg, "content", None),
        reasoning_content=getattr(msg, "reasoning_content", None),
        finish_reason=getattr(choice, "finish_reason", None),
    )
    usage = getattr(resp, "usage", None)
    return {
        "visible": split["visible"],
        "thinking": split["thinking"],
        "unterminated_thinking": split["unterminated_thinking"],
        "budget_exhausted": split["budget_exhausted"],
        "finish_reason": split["finish_reason"],
        "visible_tokens": (count_tokens(split["visible"]) if count_tokens else None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "effective_max_tokens": effective_max,
        "max_tokens_clamped": bool(effective_max < int(max_output_tokens)),
    }


def explanation_attempt_sampler(
    *,
    client: Any,
    model: str,
    source_problem: str,
    ref_solution: str,
    source_answer: str,
    count_tokens: Optional[Callable[[str], int]] = None,
    tokenizer: Any = None,
    max_model_len: Optional[int] = None,
    boxed_extract: Optional[Callable[[str], str]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    answer_check: Optional[Callable[[str, str], tuple[bool, list[str]]]] = None,
    forbidden_texts: Iterable[str] = (),
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Callable[[], Any]:
    """One teacher attempt against the locked prompt; asserts no variant text leaks."""
    messages = build_teacher_messages(source_problem, ref_solution)
    assert_no_variant_text(messages, forbidden_texts)

    async def _one_attempt() -> dict[str, Any]:
        try:
            if semaphore is not None:
                async with semaphore:
                    sampled = await sample_teacher_explanation(
                        client,
                        model,
                        messages,
                        count_tokens=count_tokens,
                        tokenizer=tokenizer,
                        max_model_len=max_model_len,
                    )
            else:
                sampled = await sample_teacher_explanation(
                    client,
                    model,
                    messages,
                    count_tokens=count_tokens,
                    tokenizer=tokenizer,
                    max_model_len=max_model_len,
                )
        except Exception as exc:  # noqa: BLE001 - technical failure is a counted outcome
            return {
                "valid": False,
                "reasons": ["technical_failure"],
                "technical_failure": True,
                "error_type": type(exc).__name__,
                "visible": "",
                "visible_tokens": None,
            }
        valid, reasons = check_explanation_validity(
            visible=sampled["visible"],
            source_answer=source_answer,
            visible_tokens=sampled["visible_tokens"],
            technical_failure=False,
            unterminated_thinking=bool(sampled["unterminated_thinking"]),
            boxed_extract=boxed_extract,
            verify_fn=verify_fn,
            answer_check=answer_check,
        )
        return {
            "valid": bool(valid),
            "reasons": list(reasons),
            "technical_failure": False,
            "visible": sampled["visible"],
            "visible_tokens": sampled["visible_tokens"],
            "finish_reason": sampled["finish_reason"],
            "budget_exhausted": bool(sampled["budget_exhausted"]),
            "max_tokens_clamped": bool(sampled["max_tokens_clamped"]),
            "effective_max_tokens": sampled["effective_max_tokens"],
        }

    return _one_attempt


async def generate_explanations_for_problem(
    *,
    client: Any,
    model: str,
    source_id: str,
    source_problem: str,
    ref_solution: str,
    source_answer: str,
    count_tokens: Optional[Callable[[str], int]] = None,
    tokenizer: Any = None,
    max_model_len: Optional[int] = None,
    boxed_extract: Optional[Callable[[str], str]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    answer_check: Optional[Callable[[str, str], tuple[bool, list[str]]]] = None,
    forbidden_texts: Iterable[str] = (),
    explanations_per_problem: int = EXPLANATIONS_PER_PROBLEM,
    max_resamples_per_slot: int = MAX_RESAMPLES_PER_SLOT,
    min_valid: int = MIN_VALID_EXPLANATIONS,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Fill ``explanations_per_problem`` slots; first valid attempt wins each slot."""
    sampler = explanation_attempt_sampler(
        client=client,
        model=model,
        source_problem=source_problem,
        ref_solution=ref_solution,
        source_answer=source_answer,
        count_tokens=count_tokens,
        tokenizer=tokenizer,
        max_model_len=max_model_len,
        boxed_extract=boxed_extract,
        verify_fn=verify_fn,
        answer_check=answer_check,
        forbidden_texts=forbidden_texts,
        semaphore=semaphore,
    )

    slots: list[dict[str, Any]] = []
    for slot_idx in range(int(explanations_per_problem)):
        attempts: list[dict[str, Any]] = []
        for _ in range(int(max_resamples_per_slot) + 1):
            attempts.append(await sampler())
            if attempts[-1]["valid"]:
                break
        summary = summarize_slot_attempts(attempts)
        chosen = attempts[summary["chosen_attempt_idx"]] if summary["valid"] else None
        slots.append(
            {
                "slot": slot_idx + 1,
                "arm": f"EX-{slot_idx + 1}",
                "attempts": attempts,
                "summary": summary,
                "visible": (chosen["visible"] if chosen else None),
                "visible_tokens": (chosen["visible_tokens"] if chosen else None),
            }
        )

    problem_summary = summarize_problem_explanations(
        [s["summary"] for s in slots],
        expected_slots=int(explanations_per_problem),
        min_valid=int(min_valid),
    )
    all_attempts = [a for s in slots for a in s["attempts"]]
    return {
        "source_id": str(source_id),
        "slots": slots,
        "problem_summary": problem_summary,
        "attempts_total": len(all_attempts),
        "technical_failures": sum(1 for a in all_attempts if a["technical_failure"]),
        "explanations": {
            s["arm"]: s["visible"] for s in slots if s["visible"] is not None
        },
        "visible_tokens": {
            s["arm"]: s["visible_tokens"] for s in slots if s["visible_tokens"] is not None
        },
    }


def rejudge_attempt(
    attempt: Mapping[str, Any], *, max_visible_tokens: int = MAX_VISIBLE_TOKENS
) -> dict[str, Any]:
    """Copy an attempt with only the length rule recomputed under the new cap.

    The other validity reasons (technical failure, empty visible part, boxed answer)
    do not depend on the cap, so they are reused as recorded.
    """
    out = dict(attempt)
    reasons = [
        str(r) for r in (attempt.get("reasons") or []) if str(r) != "visible_too_long"
    ]
    vt = attempt.get("visible_tokens")
    if isinstance(vt, int) and int(vt) > int(max_visible_tokens):
        reasons.append("visible_too_long")
    out["reasons"] = reasons
    out["valid"] = not reasons
    return out


def rejudge_slots(
    record: Mapping[str, Any], *, max_visible_tokens: int = MAX_VISIBLE_TOKENS
) -> list[dict[str, Any]]:
    """Per-slot attempts of an existing record, rejudged (no summaries yet)."""
    return [
        {
            "slot": slot["slot"],
            "arm": slot["arm"],
            "attempts": [
                rejudge_attempt(a, max_visible_tokens=max_visible_tokens)
                for a in (slot.get("attempts") or [])
            ],
        }
        for slot in (record.get("slots") or [])
    ]


def problem_record_from_slots(
    source_id: str,
    slots: Sequence[Mapping[str, Any]],
    *,
    explanations_per_problem: int = EXPLANATIONS_PER_PROBLEM,
    min_valid: int = MIN_VALID_EXPLANATIONS,
) -> dict[str, Any]:
    """Rebuild a generation record from slots (first valid attempt wins each slot)."""
    rebuilt: list[dict[str, Any]] = []
    for slot in slots:
        attempts = list(slot.get("attempts") or [])
        summary = summarize_slot_attempts(attempts)
        chosen = attempts[summary["chosen_attempt_idx"]] if summary["valid"] else None
        rebuilt.append(
            {
                "slot": slot["slot"],
                "arm": slot["arm"],
                "attempts": attempts,
                "summary": summary,
                "visible": (chosen["visible"] if chosen else None),
                "visible_tokens": (chosen["visible_tokens"] if chosen else None),
            }
        )
    problem_summary = summarize_problem_explanations(
        [s["summary"] for s in rebuilt],
        expected_slots=int(explanations_per_problem),
        min_valid=int(min_valid),
    )
    all_attempts = [a for s in rebuilt for a in s["attempts"]]
    return {
        "source_id": str(source_id),
        "slots": rebuilt,
        "problem_summary": problem_summary,
        "attempts_total": len(all_attempts),
        "technical_failures": sum(1 for a in all_attempts if a["technical_failure"]),
        "explanations": {
            s["arm"]: s["visible"] for s in rebuilt if s["visible"] is not None
        },
        "visible_tokens": {
            s["arm"]: s["visible_tokens"] for s in rebuilt if s["visible_tokens"] is not None
        },
    }


def rejudge_problem_record(
    record: Mapping[str, Any],
    *,
    explanations_per_problem: int = EXPLANATIONS_PER_PROBLEM,
    min_valid: int = MIN_VALID_EXPLANATIONS,
    max_visible_tokens: int = MAX_VISIBLE_TOKENS,
) -> dict[str, Any]:
    """A generation record rejudged under ``max_visible_tokens`` (no new calls)."""
    return problem_record_from_slots(
        str(record.get("source_id")),
        rejudge_slots(record, max_visible_tokens=max_visible_tokens),
        explanations_per_problem=int(explanations_per_problem),
        min_valid=int(min_valid),
    )


def invalid_reason_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Counts by validity reason over every attempt of every record (no text)."""
    counts: dict[str, int] = {}
    for record in records:
        for slot in record.get("slots") or []:
            for attempt in slot.get("attempts") or []:
                for reason in attempt.get("reasons") or []:
                    counts[str(reason)] = counts.get(str(reason), 0) + 1
    return dict(sorted(counts.items()))


def explanation_run_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts only, plus the two explanation stop lines of the card."""
    n_problems = len(records)
    attempts = sum(int(r.get("attempts_total") or 0) for r in records)
    tech = sum(int(r.get("technical_failures") or 0) for r in records)
    excluded = sum(
        1 for r in records if bool((r.get("problem_summary") or {}).get("excluded"))
    )
    valid = sum(
        int((r.get("problem_summary") or {}).get("valid_explanations") or 0) for r in records
    )
    resamples = sum(
        int((r.get("problem_summary") or {}).get("resamples_used") or 0) for r in records
    )
    tech_rate = (tech / attempts) if attempts else None
    return {
        "n_problems": n_problems,
        "attempts_total": attempts,
        "technical_failures": tech,
        "technical_failure_rate": tech_rate,
        "valid_explanations": valid,
        "resamples_used": resamples,
        "excluded_problems": excluded,
        "stop_tech_failure": bool(tech_rate is not None and tech_rate > EXPLANATION_TECH_FAIL_LIMIT),
        "stop_excluded_problems": bool(excluded > MAX_EXCLUDED_PROBLEMS),
    }
