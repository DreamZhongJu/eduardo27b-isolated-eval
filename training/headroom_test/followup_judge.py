"""27B YES/NO judge for Route D post-solution condition-modification follow-up."""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Optional

from training.headroom_test.prompts import FOLLOWUP_JUDGE_PROMPT

_DECISION_RE = re.compile(r'"decision"\s*:\s*"?\s*(YES|NO)\b', re.IGNORECASE)
_VLLM_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def parse_followup_response(text: str) -> tuple[Optional[str], str]:
    """Parse ``{"reasoning": ..., "decision": "YES"|"NO"}``.

    Returns ``(decision, parse_mode)`` where ``decision`` is ``"YES"``, ``"NO"``,
    or ``None`` on parse failure.
    """
    if not text:
        return None, "empty"
    cleaned = text.replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            data = json.loads(cleaned[start:end])
            dec = str(data.get("decision", "")).strip().upper()
            if dec in ("YES", "NO"):
                return dec, "json"
        except Exception:
            pass
    matches = _DECISION_RE.findall(cleaned)
    if matches:
        return matches[-1].upper(), "regex"
    return None, "parse_failure"


async def judge_followup_majority(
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
    """Run ``num_votes`` 27B follow-up checks in parallel and majority-vote."""
    from eduardo.metrics import judge_quality as author_jq
    from eduardo.utils import call_openai_with_retries

    conv_str = author_jq._render_conversation(messages)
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
            label="followup_judge",
            use_fallback=True,
            fallback=None,
            semaphore=semaphore,
            **rk,
        )

    raw_list = await asyncio.gather(*[_one_vote() for _ in range(num_votes)])
    yes_votes = 0
    no_votes = 0
    tech_failed_votes = 0
    regex_recovered_votes = 0

    for raw in raw_list:
        if raw is None:
            tech_failed_votes += 1
            continue
        dec, mode = parse_followup_response(raw)
        if dec is None:
            tech_failed_votes += 1
        elif dec == "YES":
            yes_votes += 1
        else:
            no_votes += 1
        if mode == "regex":
            regex_recovered_votes += 1

    valid_votes = yes_votes + no_votes
    if valid_votes == 0:
        decision: Optional[str] = None
    elif yes_votes > no_votes:
        decision = "YES"
    else:
        decision = "NO"

    return {
        "decision": decision,
        "yes_votes": yes_votes,
        "no_votes": no_votes,
        "tech_failed_votes": tech_failed_votes,
        "regex_recovered_votes": regex_recovered_votes,
        "total_votes": num_votes,
    }
