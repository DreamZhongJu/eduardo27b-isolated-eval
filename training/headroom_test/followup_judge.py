"""27B 5-field descriptive judge for T-038 (single call, 3 votes, per-field majority).

Fields extracted per dialogue:
  - solved_turn: int >= 1 (Student Turn index) or None (not solved)
  - followup: "YES" | "NO"
  - followup_type: "number_only" | "condition" | "none"
  - summary_request: "YES" | "NO"
  - student_summarized: "YES" | "NO"

Any field that fails to parse or lacks a majority across votes is recorded as
failed (None in field_failed=True), never silently coerced to "NO".
"""
from __future__ import annotations

import asyncio
from collections import Counter
import json
from typing import Any, Optional

from training.headroom_test.prompts import FOLLOWUP_JUDGE_PROMPT

_VLLM_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
FIVE_FIELDS = (
    "solved_turn",
    "followup",
    "followup_type",
    "summary_request",
    "student_summarized",
)
_SENTINEL_FAIL = "__PARSE_FAIL__"


def render_numbered_conversation(messages: list[dict[str, str]]) -> str:
    """Render conversation with explicit [Student Turn k] / [Teacher Turn m] tags."""
    lines: list[str] = []
    s_idx = 0
    t_idx = 0
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content") or ""
        if role == "system":
            continue
        if role == "assistant":
            t_idx += 1
            lines.append(f"[Teacher Turn {t_idx}]: {content}")
        else:
            s_idx += 1
            lines.append(f"[Student Turn {s_idx}]: {content}")
    return "\n".join(lines)


def _validate_field(field: str, val: Any) -> Any:
    if field == "solved_turn":
        if val is None:
            return None
        if isinstance(val, bool):
            return _SENTINEL_FAIL
        if isinstance(val, int) and val >= 1:
            return int(val)
        return _SENTINEL_FAIL
    if field in ("followup", "summary_request", "student_summarized"):
        if not isinstance(val, str):
            return _SENTINEL_FAIL
        up = val.strip().upper()
        return up if up in ("YES", "NO") else _SENTINEL_FAIL
    if field == "followup_type":
        if not isinstance(val, str):
            return _SENTINEL_FAIL
        low = val.strip().lower()
        return low if low in ("number_only", "condition", "none") else _SENTINEL_FAIL
    return _SENTINEL_FAIL


def parse_5field_judge_response(text: str) -> dict[str, Any]:
    """Parse 5-field JSON response strictly per field (missing/invalid -> _SENTINEL_FAIL)."""
    parsed_obj: Optional[dict[str, Any]] = None
    if text:
        cleaned = text.replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                obj = json.loads(cleaned[start:end])
                if isinstance(obj, dict):
                    parsed_obj = obj
            except Exception:
                parsed_obj = None

    if parsed_obj is None:
        return {f: _SENTINEL_FAIL for f in FIVE_FIELDS}

    out: dict[str, Any] = {}
    for f in FIVE_FIELDS:
        if f not in parsed_obj:
            out[f] = _SENTINEL_FAIL
        else:
            out[f] = _validate_field(f, parsed_obj[f])
    return out


def _majority_vote_field(valid_vals: list[Any]) -> tuple[Any, bool]:
    """Return (winner_or_None, failed_flag). Strict majority required."""
    if not valid_vals:
        return None, True
    counts = Counter(valid_vals)
    most = counts.most_common(2)
    top_val, top_cnt = most[0]
    if len(most) >= 2 and most[1][1] == top_cnt:
        return None, True
    return top_val, False


async def judge_dialogue_5fields(
    *,
    messages: list[dict[str, str]],
    problem: str,
    answer: str,
    client: Any,
    model: str,
    num_votes: int = 3,
    temperature: float = 0.6,
    max_tokens: int = 2048,
    retry_kwargs: Optional[dict[str, Any]] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Run ``num_votes`` 27B calls and majority-vote each of the 5 fields independently."""
    from eduardo.utils import call_openai_with_retries

    conv_str = render_numbered_conversation(messages)
    prompt = FOLLOWUP_JUDGE_PROMPT.format(
        problem=problem,
        answer=answer,
        conversation=conv_str,
    )
    rk = retry_kwargs or {"num_retries": 3, "backoff_base": 2.0, "backoff_cap": 30.0, "jitter": True}

    async def _once() -> Optional[str]:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=_VLLM_NO_THINKING,
        )
        return resp.choices[0].message.content or ""

    async def _one_vote() -> Optional[str]:
        return await call_openai_with_retries(
            _once,
            label="followup_5field_judge",
            use_fallback=True,
            fallback=None,
            semaphore=semaphore,
            **rk,
        )

    raw_list = await asyncio.gather(*[_one_vote() for _ in range(num_votes)])
    per_vote = [
        {f: _SENTINEL_FAIL for f in FIVE_FIELDS} if raw is None else parse_5field_judge_response(raw)
        for raw in raw_list
    ]

    result: dict[str, Any] = {
        "total_votes": num_votes,
        "tech_failed_votes": 0,
        "field_failed": {},
        "field_failed_votes": {},
    }
    for v in per_vote:
        if any(v[f] == _SENTINEL_FAIL for f in FIVE_FIELDS):
            result["tech_failed_votes"] += 1

    for f in FIVE_FIELDS:
        valid = [v[f] for v in per_vote if v[f] != _SENTINEL_FAIL]
        n_fail_votes = num_votes - len(valid)
        winner, failed = _majority_vote_field(valid)
        result[f] = winner
        result["field_failed"][f] = failed
        result["field_failed_votes"][f] = n_fail_votes

    result["any_field_failed"] = any(result["field_failed"].values())
    return result
