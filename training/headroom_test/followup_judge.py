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
import re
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
FAILURE_CATEGORIES = (
    "api_empty",
    "truncated",
    "no_json",
    "json_error",
    "missing_field",
    "invalid_value",
)
_SENTINEL_FAIL = "__PARSE_FAIL__"
_INVALID_BACKSLASH_RE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])|\\(.|$)')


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


def _legacy_validate_field(field: str, val: Any) -> Any:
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


def _validate_field(field: str, val: Any) -> Any:
    if field == "solved_turn":
        if val is None:
            return None
        if isinstance(val, bool):
            return _SENTINEL_FAIL
        if isinstance(val, int) and val >= 1:
            return int(val)
        if isinstance(val, str):
            s = val.strip()
            if s.lower() == "null":
                return None
            if s.isdigit():
                n = int(s)
                return n if n >= 1 else _SENTINEL_FAIL
        return _SENTINEL_FAIL
    return _legacy_validate_field(field, val)


def legacy_parse_5field_judge_response(text: Optional[str]) -> dict[str, Any]:
    """Original kit-v6 strict 5-field JSON parser (retained for Step-0 replay parity)."""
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
            out[f] = _legacy_validate_field(f, parsed_obj[f])
    return out


def _escape_invalid_json_backslashes(raw: str) -> str:
    """Double only backslashes that do not form a valid JSON escape sequence."""
    def _repl(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            return m.group(0)
        tail = m.group(2) if m.group(2) is not None else ""
        return "\\\\" + tail

    return _INVALID_BACKSLASH_RE.sub(_repl, raw)


def _regex_extract_5fields(text: str) -> dict[str, Any]:
    """Extract the last JSON-like key/value occurrence per field via regex."""
    extracted: dict[str, Any] = {}
    for f in FIVE_FIELDS:
        pat = re.compile(
            rf'"{re.escape(f)}"\s*:\s*("[^"]*"|null|true|false|-?\d+)',
            re.IGNORECASE,
        )
        matches = pat.findall(text)
        if not matches:
            continue
        raw_val = matches[-1].strip()
        if raw_val.lower() == "null":
            extracted[f] = None
        elif raw_val.lower() == "true":
            extracted[f] = True
        elif raw_val.lower() == "false":
            extracted[f] = False
        elif raw_val.startswith('"') and raw_val.endswith('"'):
            try:
                extracted[f] = json.loads(raw_val)
            except Exception:
                extracted[f] = raw_val[1:-1]
        else:
            try:
                extracted[f] = int(raw_val)
            except Exception:
                extracted[f] = raw_val
    return extracted


def parse_5field_judge_detailed(
    text: Optional[str],
    *,
    finish_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Parse 5-field judge output with escape repair, regex fallback, and failure diagnosis."""
    if text is None or not str(text).strip():
        return {
            "fields": {f: _SENTINEL_FAIL for f in FIVE_FIELDS},
            "ok": False,
            "method": "failed",
            "fail_category": "api_empty",
            "missing_fields": list(FIVE_FIELDS),
            "invalid_fields": [],
        }

    if str(finish_reason or "").strip().lower() == "length":
        return {
            "fields": {f: _SENTINEL_FAIL for f in FIVE_FIELDS},
            "ok": False,
            "method": "failed",
            "fail_category": "truncated",
            "missing_fields": list(FIVE_FIELDS),
            "invalid_fields": [],
        }

    cleaned = str(text).replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    has_braces = start >= 0 and end > start
    parsed_obj: Optional[dict[str, Any]] = None
    method = "failed"

    if has_braces:
        snippet = cleaned[start:end]
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                parsed_obj = obj
                method = "json"
        except Exception:
            repaired = _escape_invalid_json_backslashes(snippet)
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    parsed_obj = obj
                    method = "backslash_json"
            except Exception:
                parsed_obj = None

    if parsed_obj is None:
        rx_obj = _regex_extract_5fields(cleaned)
        if rx_obj:
            parsed_obj = rx_obj
            method = "regex"

    if parsed_obj is None:
        return {
            "fields": {f: _SENTINEL_FAIL for f in FIVE_FIELDS},
            "ok": False,
            "method": "failed",
            "fail_category": "json_error" if has_braces else "no_json",
            "missing_fields": list(FIVE_FIELDS),
            "invalid_fields": [],
        }

    out: dict[str, Any] = {}
    missing_fields: list[str] = []
    invalid_fields: list[str] = []
    for f in FIVE_FIELDS:
        if f not in parsed_obj:
            out[f] = _SENTINEL_FAIL
            missing_fields.append(f)
        else:
            v = _validate_field(f, parsed_obj[f])
            out[f] = v
            if v == _SENTINEL_FAIL:
                invalid_fields.append(f)

    ok = not missing_fields and not invalid_fields
    fail_category: Optional[str] = None
    if not ok:
        if method == "regex" and has_braces:
            fail_category = "missing_field" if missing_fields else "invalid_value"
        elif missing_fields:
            fail_category = "missing_field"
        else:
            fail_category = "invalid_value"

    return {
        "fields": out,
        "ok": ok,
        "method": method if ok else ("failed" if method == "failed" else method),
        "fail_category": fail_category,
        "missing_fields": missing_fields,
        "invalid_fields": invalid_fields,
    }


def parse_5field_judge_response(
    text: Optional[str],
    *,
    finish_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Parse 5-field JSON response with escape repair & regex fallback per field."""
    return parse_5field_judge_detailed(text, finish_reason=finish_reason)["fields"]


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
    return_raw_votes: bool = False,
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

    async def _once() -> tuple[Optional[str], Optional[str]]:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=_VLLM_NO_THINKING,
        )
        choice = resp.choices[0]
        return (choice.message.content or "", getattr(choice, "finish_reason", None))

    async def _one_vote() -> tuple[Optional[str], Optional[str]]:
        return await call_openai_with_retries(
            _once,
            label="followup_5field_judge",
            use_fallback=True,
            fallback=(None, None),
            semaphore=semaphore,
            **rk,
        )

    raw_list = await asyncio.gather(*[_one_vote() for _ in range(num_votes)])
    details = [
        parse_5field_judge_detailed(raw_txt, finish_reason=fin)
        for raw_txt, fin in raw_list
    ]
    per_vote = [d["fields"] for d in details]

    fail_cats = {c: 0 for c in FAILURE_CATEGORIES}
    missing_field_counts = {f: 0 for f in FIVE_FIELDS}
    invalid_field_counts = {f: 0 for f in FIVE_FIELDS}
    raw_failures: list[dict[str, Any]] = []

    result: dict[str, Any] = {
        "total_votes": num_votes,
        "tech_failed_votes": 0,
        "field_failed": {},
        "field_failed_votes": {},
        "failure_categories": fail_cats,
        "missing_field_counts": missing_field_counts,
        "invalid_value_field_counts": invalid_field_counts,
        "raw_failed_votes": raw_failures,
    }
    for v_idx, ((raw_txt, fin), d) in enumerate(zip(raw_list, details)):
        if not d["ok"]:
            result["tech_failed_votes"] += 1
            cat = d["fail_category"] or "json_error"
            fail_cats[cat] = fail_cats.get(cat, 0) + 1
            for mf in d["missing_fields"]:
                missing_field_counts[mf] = missing_field_counts.get(mf, 0) + 1
            for ivf in d["invalid_fields"]:
                invalid_field_counts[ivf] = invalid_field_counts.get(ivf, 0) + 1
            raw_failures.append(
                {
                    "vote_idx": v_idx,
                    "finish_reason": fin,
                    "fail_category": cat,
                    "missing_fields": d["missing_fields"],
                    "invalid_fields": d["invalid_fields"],
                    "raw_response": raw_txt,
                }
            )

    for f in FIVE_FIELDS:
        valid = [v[f] for v in per_vote if v[f] != _SENTINEL_FAIL]
        n_fail_votes = num_votes - len(valid)
        winner, failed = _majority_vote_field(valid)
        result[f] = winner
        result["field_failed"][f] = failed
        result["field_failed_votes"][f] = n_fail_votes

    result["any_field_failed"] = any(result["field_failed"].values())
    if return_raw_votes:
        result["raw_votes"] = [
            {"vote_idx": i, "raw_response": rt, "finish_reason": fin}
            for i, (rt, fin) in enumerate(raw_list)
        ]
    return result
