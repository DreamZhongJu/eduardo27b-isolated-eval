"""Exact tokenizer-based truncation at 800 / 1,024 / 2,048 tokens & multi-ruler grading.

One generation at max_tokens=2,048, three rulers scored consistently:
  - If token_len <= 800: grade ONCE and reuse verdict for 800, 1,024, and 2,048.
  - If 800 < token_len <= 1,024: grade truncated@800 and full (reused for 1,024 and 2,048).
  - If token_len > 1,024: grade truncated@800, truncated@1,024, and full@2,048.
"""
from __future__ import annotations

import asyncio
import random
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import assert_messages_no_private_tags
from training.item131_scorecard_zero.config import LENGTH_RULERS, LOCKED_CHUNK_N, LOCKED_MAX_TOKENS, LOCKED_STUDENT_TEMP


class WhitespaceSyntheticTokenizer:
    """Deterministic whitespace tokenizer used ONLY in cu04 synthetic CPU tests."""

    tokenizer_kind: str = "synthetic_whitespace"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        s = str(text or "")
        return s.split() if s.strip() else []

    def decode(self, ids: Sequence[Any], skip_special_tokens: bool = True) -> str:
        return " ".join(str(x) for x in ids)


def _encode_no_special(tokenizer: Any, text: str) -> list[Any]:
    return list(tokenizer.encode(str(text or ""), add_special_tokens=False))


def _decode_no_special(tokenizer: Any, ids: Sequence[Any]) -> str:
    return str(tokenizer.decode(list(ids), skip_special_tokens=True))


def truncate_response_to_rulers(
    text: str,
    *,
    tokenizer: Any,
    finish_reason: Optional[str] = None,
    server_completion_tokens: Optional[int] = None,
    rulers: Sequence[int] = LENGTH_RULERS,
) -> dict[str, Any]:
    """Slice one generated response into exact token-length rulers without re-generating."""
    s = str(text or "")
    ids = _encode_no_special(tokenizer, s)
    tok_len = len(ids)
    sorted_rulers = tuple(sorted(int(r) for r in rulers))
    texts_by_ruler: dict[int, str] = {}
    unique_key_by_ruler: dict[int, str] = {}
    for r in sorted_rulers:
        if tok_len <= r:
            texts_by_ruler[r] = s
            unique_key_by_ruler[r] = "full"
        else:
            texts_by_ruler[r] = _decode_no_special(tokenizer, ids[:r])
            unique_key_by_ruler[r] = f"trunc_{r}"

    # Effective length check: prefer server count when available for hit_2048 reporting,
    # while slicing uses the exact tokenizer IDs of the decoded string.
    hit_2048 = (finish_reason == "length") or (tok_len >= LOCKED_MAX_TOKENS) or (
        server_completion_tokens is not None and int(server_completion_tokens) >= LOCKED_MAX_TOKENS
    )
    return {
        "tok_len": tok_len,
        "server_completion_tokens": (
            int(server_completion_tokens) if server_completion_tokens is not None else None
        ),
        "finish_reason": finish_reason,
        "gt_800": bool(tok_len > 800),
        "gt_1024": bool(tok_len > 1024),
        "hit_2048": bool(hit_2048),
        "texts_by_ruler": texts_by_ruler,
        "unique_key_by_ruler": unique_key_by_ruler,
        "has_boxed_by_ruler": {str(r): ("\\boxed{" in texts_by_ruler[r]) for r in sorted_rulers},
    }


def _extract_grade_fields(g: Any) -> tuple[bool, bool, bool]:
    """Return (correct, llm_called, technical_failure) from grader result object or mapping."""
    if isinstance(g, Mapping):
        return (
            bool(g.get("correct", False)),
            bool(g.get("llm_called", g.get("used_llm", False))),
            bool(g.get("technical_failure", g.get("tech_failed", False))),
        )
    return (
        bool(getattr(g, "correct", False)),
        bool(getattr(g, "llm_called", False)),
        bool(getattr(g, "technical_failure", False)),
    )


async def grade_response_all_rulers(
    *,
    grader: Any,
    problem_text: str,
    ground_truth: str,
    response_text: str,
    tokenizer: Any,
    finish_reason: Optional[str] = None,
    server_completion_tokens: Optional[int] = None,
    rulers: Sequence[int] = LENGTH_RULERS,
) -> dict[str, Any]:
    """Grade one response at all rulers, deduplicating identical text slices."""
    sliced = truncate_response_to_rulers(
        response_text,
        tokenizer=tokenizer,
        finish_reason=finish_reason,
        server_completion_tokens=server_completion_tokens,
        rulers=rulers,
    )
    sorted_rulers = tuple(sorted(int(r) for r in rulers))
    key_to_text: dict[str, str] = {}
    for r in sorted_rulers:
        k = sliced["unique_key_by_ruler"][r]
        if k not in key_to_text:
            key_to_text[k] = sliced["texts_by_ruler"][r]

    key_to_correct: dict[str, int] = {}
    key_to_tech_fail: dict[str, bool] = {}
    grader_calls = 0
    grader_failures = 0
    unique_grades = 0
    for k, txt in key_to_text.items():
        g = await grader.grade(problem_text, ground_truth, txt)
        is_ok, used_llm, tech_fail = _extract_grade_fields(g)
        unique_grades += 1
        if used_llm:
            grader_calls += 1
        if tech_fail:
            grader_failures += 1
        key_to_correct[k] = 1 if is_ok else 0
        key_to_tech_fail[k] = tech_fail

    correct_by_ruler = {str(r): int(key_to_correct[sliced["unique_key_by_ruler"][r]]) for r in sorted_rulers}
    tech_fail_by_ruler = {str(r): bool(key_to_tech_fail[sliced["unique_key_by_ruler"][r]]) for r in sorted_rulers}
    return {
        "tok_len": sliced["tok_len"],
        "server_completion_tokens": sliced["server_completion_tokens"],
        "finish_reason": sliced["finish_reason"],
        "gt_800": sliced["gt_800"],
        "gt_1024": sliced["gt_1024"],
        "hit_2048": sliced["hit_2048"],
        "has_boxed_by_ruler": sliced["has_boxed_by_ruler"],
        "correct_by_ruler": correct_by_ruler,
        "tech_fail_by_ruler": tech_fail_by_ruler,
        "unique_grades": unique_grades,
        "grader_calls": grader_calls,
        "grader_failures": grader_failures,
    }


async def call_student_batched_n_with_meta(
    client: Any,
    *,
    model: str,
    messages: Sequence[Mapping[str, str]],
    total_k: int,
    chunk_n: int = LOCKED_CHUNK_N,
    temperature: float = LOCKED_STUDENT_TEMP,
    max_tokens: int = LOCKED_MAX_TOKENS,
    semaphore: Optional[asyncio.Semaphore] = None,
    num_retries: int = 3,
    backoff_base: float = 2.0,
    backoff_cap: float = 30.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """T-039 n-merged student sampling that also captures finish_reason & completion_tokens.

    Failure accounting (Worker Rule #23 / deviations.md #7):
      - ``total_attempts`` is always ``total_k``.
      - If a merged chunk of size ``c`` fails after retries, ``failed_attempts += c``.
      - Never prints prompts, responses, or raw error bodies.
    """
    assert_messages_no_private_tags(messages, context="item131_student_batched")
    k = int(total_k)
    c_max = max(1, int(chunk_n))
    chunks: list[int] = []
    rem = k
    while rem > 0:
        c = min(rem, c_max)
        chunks.append(c)
        rem -= c

    async def _run_chunk(c: int) -> tuple[bool, int, list[dict[str, Any]], Optional[str]]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "n": c,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        last_err: Optional[str] = None
        for attempt in range(num_retries + 1):
            try:
                if semaphore is not None:
                    async with semaphore:
                        resp = await client.chat.completions.create(**kwargs)
                else:
                    resp = await client.chat.completions.create(**kwargs)
                choices = list(getattr(resp, "choices", None) or [])
                if len(choices) != c:
                    raise RuntimeError(f"Expected {c} choices, got {len(choices)}")
                usage = getattr(resp, "usage", None)
                usage_comp = getattr(usage, "completion_tokens", None) if usage is not None else None
                # When c == 1, usage.completion_tokens is exact for that choice; when c > 1,
                # vLLM usage reports the sum across choices unless per-choice token_ids exist.
                out_choices: list[dict[str, Any]] = []
                for ch in choices:
                    msg = getattr(ch, "message", None)
                    txt = str(getattr(msg, "content", "") or "")
                    fr = getattr(ch, "finish_reason", None)
                    per_tok = int(usage_comp) if (c == 1 and usage_comp is not None) else None
                    out_choices.append(
                        {
                            "text": txt,
                            "finish_reason": str(fr) if fr is not None else None,
                            "server_completion_tokens": per_tok,
                        }
                    )
                return True, c, out_choices, None
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt >= num_retries:
                    return False, c, [], last_err
                delay = min(backoff_cap, backoff_base * (2.0 ** attempt)) * (0.5 + random.random())
                await sleep_fn(delay)
        return False, c, [], last_err

    results = await asyncio.gather(*[_run_chunk(c) for c in chunks])
    items: list[dict[str, Any]] = []
    failed_attempts = 0
    error_types: list[str] = []
    for ok, c, ch_list, err in results:
        if ok:
            items.extend(ch_list)
        else:
            failed_attempts += c
            if err:
                error_types.append(err)
    return {
        "choices": items,
        "total_attempts": k,
        "failed_attempts": failed_attempts,
        "http_requests": len(chunks),
        "chunk_sizes": chunks,
        "error_types": error_types,
    }
