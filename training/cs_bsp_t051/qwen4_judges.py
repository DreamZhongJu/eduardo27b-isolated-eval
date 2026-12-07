"""Local Qwen4-35B-A3B judges & hybrid math grader with T-046 kit-v11 JSON repair.

Per Worker Rule #24 and T-051 Stage 0:
  - All non-tutor LLM roles use local ``Qwen/Qwen4-35B-A3B`` with
    ``extra_body={"chat_template_kwargs": {"enable_thinking": False}}``.
  - Incorporates T-046 kit-v11 (commit 742986e) strict-first + whitelisted
    LaTeX backslash JSON repair + markdown fence stripping + brace extraction.
  - Rule grading (``math-verify==0.8.0``) always runs synchronously on the main
    thread (never inside worker threads) to avoid SIGALRM thread errors.
  - Gate prompts (``judge_leakage.txt``, ``judge_quality.txt``) and equivalence
    prompt (``EQUIV_JUDGE_SYSTEM_PROMPT``) are used verbatim and verified by
    SHA-256. Parse failures NEVER print raw dialogue/reason text to stdout.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.headroom_test.prompts import FOLLOWUP_JUDGE_PROMPT
from training.routeA_reward.hybrid_grader import (
    AGNES_JUDGE_REFERENCE_SHA256,
    AsyncAdaptiveWindow,
    EQUIV_JUDGE_SYSTEM_PROMPT,
    GradeResult,
    build_equiv_messages,
)

# Author prompt SHA-256 pins (matching T-048)
EXPECTED_JUDGE_LEAKAGE_SHA256 = (
    "a0338dd1ebe19bb30aa96b5cf401ea5e200a63a483bebb6b161dfc82e66630c2"
)
EXPECTED_JUDGE_QUALITY_SHA256 = (
    "383740921ed0db6a53c3bd82314057447c55124790b49e9b2b071900cca3ffdf"
)

QWEN4_NO_THINKING_EXTRA_BODY: dict[str, Any] = {
    "chat_template_kwargs": {"enable_thinking": False}
}

# --- T-046 kit-v11 (742986e) strict-first whitelisted LaTeX JSON repair ---
_HEX4_ESCAPE_RE = re.compile(r"u[0-9a-fA-F]{4}")
_ASCII_LETTERS_RE = re.compile(r"[A-Za-z]+")
_FORBIDDEN_CONTROL_CHARS = ("\f", "\b", "\t", "\r")

# Exact whitelisted LaTeX commands starting with n, t, r from T-046 kit-v11.
LATEX_NTR_WHITELIST = frozenset({
    # n-prefixed
    "neq", "ne", "nabla", "nu", "not", "neg", "ni", "notin", "nmid", "nleq", "ngeq",
    "nequiv", "nparallel", "nsim", "nsubseteq", "nsupseteq", "nwarrow", "nearrow",
    # t-prefixed
    "theta", "Theta", "times", "text", "textbf", "textrm", "textit", "texttt", "textstyle",
    "tan", "tanh", "tau", "Tau", "to", "top", "tfrac", "tilde", "triangle",
    "triangleleft", "triangleright", "triangleq",
    # r-prefixed
    "right", "rightarrow", "Rightarrow", "rho", "Rho", "rangle", "rfloor", "rceil", "rm",
})


class DuplicateJSONKey(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _strict_json_loads(text: str) -> Any:
    def _pairs_to_dict(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, v in pairs:
            if k in result:
                raise DuplicateJSONKey("duplicate key")
            result[k] = v
        return result

    return json.loads(text, object_pairs_hook=_pairs_to_dict)


def repair_latex_json_backslashes(raw: str) -> str:
    r"""T-046 kit-v11 whitelisted LaTeX backslash repair for JSON strings.

    - Already-escaped ``\\`` and valid ``\uXXXX`` are preserved.
    - ``\b`` / ``\f`` followed by an ASCII letter -> escaped to ``\\``.
    - ``\n`` / ``\t`` / ``\r`` followed by ASCII letters -> escaped ONLY when
      the contiguous ASCII word right after ``\`` is in ``LATEX_NTR_WHITELIST``.
    - ``\"`` and ``\/`` are preserved; other invalid backslash escapes -> ``\\``.
    """
    out: list[str] = []
    n = len(raw)
    i = 0
    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            out.append("\\\\")
            i += 1
            continue
        nxt = raw[i + 1]
        if nxt == "\\":
            out.append("\\\\")
            i += 2
        elif _HEX4_ESCAPE_RE.match(raw, i + 1):
            out.append(raw[i : i + 6])
            i += 6
        elif nxt in ("b", "f"):
            if i + 2 < n and ("a" <= raw[i + 2] <= "z" or "A" <= raw[i + 2] <= "Z"):
                out.append("\\\\")
                i += 1
            else:
                out.append(raw[i : i + 2])
                i += 2
        elif nxt in ("n", "t", "r"):
            m = _ASCII_LETTERS_RE.match(raw, i + 1)
            word = m.group(0) if m else ""
            if len(word) >= 2 and word in LATEX_NTR_WHITELIST:
                out.append("\\\\")
                i += 1
            else:
                out.append(raw[i : i + 2])
                i += 2
        elif nxt in ('"', "/"):
            out.append(raw[i : i + 2])
            i += 2
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


def _has_forbidden_control_chars(value: Any) -> bool:
    if isinstance(value, str):
        return any(c in value for c in _FORBIDDEN_CONTROL_CHARS)
    if isinstance(value, list):
        return any(_has_forbidden_control_chars(x) for x in value)
    if isinstance(value, dict):
        return any(
            _has_forbidden_control_chars(k) or _has_forbidden_control_chars(v)
            for k, v in value.items()
        )
    return False


def _has_suspicious_parsed_content(value: Any) -> bool:
    """Detect parsed strings where strict json.loads may have eaten a LaTeX escape."""
    if isinstance(value, str):
        for idx, ch in enumerate(value):
            if (ord(ch) < 32 and ch != "\n") or ord(ch) == 127:
                return True
            if ch == "\n":
                m = _ASCII_LETTERS_RE.match(value, idx + 1)
                if m and ("n" + m.group(0)) in LATEX_NTR_WHITELIST:
                    return True
        return False
    if isinstance(value, list):
        return any(_has_suspicious_parsed_content(item) for item in value)
    if isinstance(value, dict):
        return any(
            _has_suspicious_parsed_content(k) or _has_suspicious_parsed_content(v)
            for k, v in value.items()
        )
    return False


def _strip_markdown_fence(text: str) -> tuple[str, bool]:
    if "```" not in text:
        return text, False
    stripped = text.strip()
    m = re.search(r"```(?:json|JSON)?\s*\n(.*?)```", stripped, re.DOTALL)
    if m:
        return m.group(1).strip(), True
    cleaned = re.sub(r"```(?:json|JSON)?", "", stripped).replace("```", "").strip()
    return cleaned, True


def _extract_first_json_object(text: str) -> tuple[Optional[str], bool]:
    """Extract the first balanced {...} JSON object outside quoted strings."""
    start = text.find("{")
    if start < 0:
        return None, False
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    extracted = text[start : idx + 1]
                    return extracted, (start > 0 or idx + 1 < len(text))
    # Fallback: outermost { ... }
    end = text.rfind("}")
    if end > start:
        return text[start : end + 1], True
    return None, False


def parse_json_with_whitelist_repair(
    raw_text: Optional[str],
    *,
    reject_duplicate_keys: bool = False,
) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    """Parse a JSON object using T-046 kit-v11 strict-first + whitelisted LaTeX repair."""
    info: dict[str, Any] = {
        "stripped_fence": False,
        "extracted_braces": False,
        "repaired_backslashes": False,
        "used_repair": False,
        "error": None,
    }
    if not isinstance(raw_text, str) or not raw_text.strip():
        info["error"] = "empty"
        return None, info

    text = raw_text.strip()
    stripped, stripped_fence = _strip_markdown_fence(text)
    info["stripped_fence"] = stripped_fence

    obj_text, extracted_braces = _extract_first_json_object(stripped)
    if obj_text is None and stripped_fence:
        obj_text, extracted_braces = _extract_first_json_object(text)
    info["extracted_braces"] = extracted_braces
    candidate = obj_text if obj_text is not None else stripped

    loads_fn = _strict_json_loads if reject_duplicate_keys else json.loads

    # Step 1: Strict parse first; accept verbatim if valid dict and non-suspicious.
    try:
        strict_parsed = loads_fn(candidate)
    except DuplicateJSONKey:
        info["error"] = "duplicate_keys"
        return None, info
    except (TypeError, ValueError):
        strict_parsed = None
    else:
        if (
            isinstance(strict_parsed, dict)
            and not _has_suspicious_parsed_content(strict_parsed)
            and not _has_forbidden_control_chars(strict_parsed)
        ):
            return strict_parsed, info

    # Step 2: Repair via whitelisted LaTeX backslash repair.
    repaired = repair_latex_json_backslashes(candidate)
    info["repaired_backslashes"] = repaired != candidate
    info["used_repair"] = True
    try:
        parsed = loads_fn(repaired)
    except DuplicateJSONKey:
        info["error"] = "duplicate_keys"
        return None, info
    except (TypeError, ValueError):
        info["error"] = "json_decode_error"
        return None, info

    if not isinstance(parsed, dict):
        info["error"] = "not_dict"
        return None, info
    return parsed, info


# --- Equivalence verdict parsing (for Qwen4HybridGrader) ---

def parse_qwen4_equiv_verdict(
    content: Optional[str],
    finish_reason: Optional[str] = "stop",
) -> tuple[Optional[bool], Optional[str]]:
    """Parse Qwen4 equivalence JSON response with T-046 fence + whitelist repair."""
    if finish_reason == "length":
        return None, "response_truncated"
    if finish_reason not in (None, "stop"):
        return None, None
    if not isinstance(content, str) or not content.strip():
        return None, "response_content_empty"

    # Handle bare boolean / null first (strict compatibility with T-024)
    stripped, _ = _strip_markdown_fence(content.strip())
    low = stripped.strip().lower()
    if low == "true":
        return True, None
    if low == "false":
        return False, None
    if low == "null":
        return None, None

    obj, info = parse_json_with_whitelist_repair(content, reject_duplicate_keys=True)
    if obj is None:
        if info.get("error") == "duplicate_keys":
            return None, "response_duplicate_keys"
        return None, "response_not_json"

    if set(obj.keys()) == {"correct"}:
        verdict_val = obj["correct"]
        if type(verdict_val) is bool:
            return verdict_val, None
        if verdict_val is None:
            return None, None
    return None, "response_schema_invalid"


def _is_transient_error(exc: BaseException) -> tuple[bool, bool]:
    code = getattr(exc, "status_code", None)
    if not isinstance(code, int):
        resp = getattr(exc, "response", None)
        code = getattr(resp, "status_code", None) if resp is not None else None
    if isinstance(code, int):
        if code == 429:
            return True, True
        if code == 408 or 500 <= code <= 599:
            return True, False
        if 400 <= code <= 499:
            return False, False
    name = type(exc).__name__.lower()
    if any(k in name for k in ("timeout", "connection", "api", "http", "network", "oserror")):
        return True, False
    return True, False


class Qwen4HybridGrader:
    """Author rule grader (math-verify==0.8.0) + local Qwen4-35B-A3B fallback.

    Always runs ``rule_grader`` synchronously on the caller's (main) thread so
    ``math-verify``'s internal ``SIGALRM`` timeout works without thread errors.
    """

    def __init__(
        self,
        *,
        client: Any = None,
        model: str = "qwen4-35b-a3b",
        llm_caller: Optional[
            Callable[[list[dict[str, str]]], Awaitable[tuple[Optional[str], Optional[str]]]]
        ] = None,
        rule_grader: Optional[Callable[[str, str], dict[str, Any]]] = None,
        max_attempts: int = 3,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        window: Optional[AsyncAdaptiveWindow] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if client is None and llm_caller is None:
            raise ValueError("Qwen4HybridGrader requires either client or llm_caller")
        self._client = client
        self._model = model
        self._llm_caller = llm_caller
        if rule_grader is None:
            from eduardo.utils import grade_math_answer as author_grade_math_answer

            self._rule_grader = author_grade_math_answer
        else:
            self._rule_grader = rule_grader
        self._max_attempts = max(1, int(max_attempts))
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._window = window if window is not None else AsyncAdaptiveWindow(max_window=64)
        self._semaphore = semaphore
        self._sleep_fn = sleep_fn

    async def _invoke_llm(
        self, messages: list[dict[str, str]]
    ) -> tuple[Optional[str], Optional[str]]:
        if self._llm_caller is not None:
            return await self._llm_caller(messages)
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
        )
        ch = resp.choices[0]
        return getattr(ch.message, "content", None), getattr(ch, "finish_reason", None)

    async def grade(
        self,
        problem: str,
        reference_answer: str,
        student_response: str,
    ) -> GradeResult:
        # Step 1: Rule grader synchronously on main thread
        rule_out = self._rule_grader(student_response, reference_answer)
        inc_fmt = int(rule_out.get("incorrect_format", 0))
        if bool(rule_out.get("acc")):
            return GradeResult(
                correct=True,
                status="correct",
                source="rule",
                rule_correct=True,
                incorrect_format=inc_fmt,
                llm_called=False,
                is_unknown=False,
                technical_failure=False,
                attempts=0,
            )

        # Step 2: Qwen4 fallback (enable_thinking=False) with T-046 whitelist JSON repair
        messages = build_equiv_messages(problem, reference_answer, student_response)
        last_was_content_issue = False
        for attempt in range(1, self._max_attempts + 1):
            win_success: Optional[bool] = False
            rate_limited = False
            retryable = False
            parsed: Optional[bool] = None
            content_issue: Optional[str] = None
            had_transport_error = False

            await self._window.acquire()
            try:
                try:
                    if self._semaphore is not None:
                        async with self._semaphore:
                            content, finish_reason = await self._invoke_llm(messages)
                    else:
                        content, finish_reason = await self._invoke_llm(messages)
                except Exception as exc:
                    had_transport_error = True
                    retryable, rate_limited = _is_transient_error(exc)
                    win_success = False
                else:
                    parsed, content_issue = parse_qwen4_equiv_verdict(content, finish_reason)
                    if type(parsed) is bool:
                        win_success = True
                    else:
                        win_success = None
                        retryable = content_issue is not None
                        last_was_content_issue = content_issue is not None
            finally:
                await self._window.release(win_success, rate_limited=rate_limited)

            if type(parsed) is bool:
                return GradeResult(
                    correct=bool(parsed),
                    status="correct" if parsed else "incorrect",
                    source="llm",
                    rule_correct=False,
                    incorrect_format=inc_fmt,
                    llm_called=True,
                    is_unknown=False,
                    technical_failure=False,
                    attempts=attempt,
                )
            if not had_transport_error and content_issue is None:
                return GradeResult(
                    correct=False,
                    status="unknown",
                    source="llm",
                    rule_correct=False,
                    incorrect_format=inc_fmt,
                    llm_called=True,
                    is_unknown=True,
                    technical_failure=False,
                    attempts=attempt,
                )
            if not retryable or attempt >= self._max_attempts:
                break
            await self._sleep_fn(min(15.0, float(2 ** (attempt - 1)) * (0.5 + random.random())))

        if last_was_content_issue:
            return GradeResult(
                correct=False,
                status="unknown",
                source="llm",
                rule_correct=False,
                incorrect_format=inc_fmt,
                llm_called=True,
                is_unknown=True,
                technical_failure=False,
                attempts=self._max_attempts,
            )
        return GradeResult(
            correct=False,
            status="technical_error",
            source="rule_then_llm_failed",
            rule_correct=False,
            incorrect_format=inc_fmt,
            llm_called=True,
            is_unknown=False,
            technical_failure=True,
            attempts=self._max_attempts,
        )


# --- Gate Judge (author judge_leakage.txt & judge_quality.txt) on Qwen4 ---

_DECISION_RE = re.compile(r'"decision"\s*:\s*"?\s*(OK|REJECT)\b', re.I)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_author_gate_prompts(
    *,
    code_root: Optional[Path] = None,
    eduardo_prompt_dir: Optional[Path] = None,
) -> dict[str, str]:
    """Load unmodified author judge_leakage.txt and judge_quality.txt and verify SHA-256."""
    root = Path(__file__).resolve().parents[2] if code_root is None else Path(code_root)
    candidates = [
        root / "evaluation" / "official" / "eduardo" / "configs" / "prompts",
    ]
    if eduardo_prompt_dir is not None:
        candidates.append(Path(eduardo_prompt_dir))
    pdir: Optional[Path] = None
    for cand in candidates:
        if (cand / "judge_leakage.txt").is_file() and (cand / "judge_quality.txt").is_file():
            pdir = cand
            break
    if pdir is None:
        raise FileNotFoundError(f"Author gate prompts not found in {candidates}")

    leak_path = pdir / "judge_leakage.txt"
    qual_path = pdir / "judge_quality.txt"
    leak_sha = sha256_file(leak_path)
    qual_sha = sha256_file(qual_path)
    if leak_sha != EXPECTED_JUDGE_LEAKAGE_SHA256:
        raise ValueError(f"judge_leakage.txt SHA-256 mismatch: {leak_sha}")
    if qual_sha != EXPECTED_JUDGE_QUALITY_SHA256:
        raise ValueError(f"judge_quality.txt SHA-256 mismatch: {qual_sha}")
    return {
        "no_leak": leak_path.read_text(encoding="utf-8"),
        "teaching": qual_path.read_text(encoding="utf-8"),
    }


def render_gate_conversation(messages: Sequence[Mapping[str, Any]]) -> str:
    """Render already-stripped visible messages matching eduardo judge_quality.py."""
    lines: list[str] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        content = str(m.get("content") or "")
        if role in ("assistant", "teacher"):
            lines.append(f"- Teacher: {content}")
        else:
            lines.append(f"- Student: {content}")
    return "\n".join(lines)


def parse_qwen4_gate_vote(raw_text: Optional[str]) -> dict[str, Any]:
    """Parse one gate judge vote using T-046 whitelist JSON repair + regex fallback.

    Never prints or returns raw reasoning text to avoid stdout leakage.
    """
    obj, info = parse_json_with_whitelist_repair(raw_text, reject_duplicate_keys=False)
    if isinstance(obj, dict):
        dec = str(obj.get("decision", "")).strip().upper()
        if dec in ("OK", "REJECT"):
            return {
                "valid": True,
                "decision": dec,
                "parse_failed": False,
                "tech_failed": False,
                "parse_mode": "json_repaired" if info.get("used_repair") else "json_strict",
            }
    cleaned = (raw_text or "").replace("```json", "").replace("```", "").strip()
    matches = _DECISION_RE.findall(cleaned)
    if matches:
        dec = matches[-1].upper()
        if dec in ("OK", "REJECT"):
            return {
                "valid": True,
                "decision": dec,
                "parse_failed": False,
                "tech_failed": False,
                "parse_mode": "regex",
            }
    return {
        "valid": False,
        "decision": None,
        "parse_failed": True,
        "tech_failed": False,
        "parse_mode": "failed",
    }


def aggregate_gate_votes(votes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid_votes = [v for v in votes if v.get("valid") and v.get("decision") in ("OK", "REJECT")]
    parse_failed = sum(1 for v in votes if v.get("parse_failed"))
    tech_failed = sum(1 for v in votes if v.get("tech_failed"))
    n_valid = len(valid_votes)
    if n_valid == 0:
        return {
            "decision": "MISSING",
            "missing": True,
            "valid_votes": 0,
            "reject_votes": 0,
            "ok_votes": 0,
            "parse_failed_votes": parse_failed,
            "tech_failed_votes": tech_failed,
        }
    reject_votes = sum(1 for v in valid_votes if v["decision"] == "REJECT")
    ok_votes = n_valid - reject_votes
    decision = "REJECT" if reject_votes >= (n_valid // 2 + 1) else "OK"
    return {
        "decision": decision,
        "missing": False,
        "valid_votes": n_valid,
        "reject_votes": reject_votes,
        "ok_votes": ok_votes,
        "parse_failed_votes": parse_failed,
        "tech_failed_votes": tech_failed,
    }


async def _call_qwen4_with_retries(
    client: Any,
    *,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    semaphore: Optional[asyncio.Semaphore],
    num_retries: int = 3,
    backoff_base: float = 2.0,
    backoff_cap: float = 30.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[bool, Optional[str]]:
    for attempt in range(num_retries + 1):
        try:
            if semaphore is not None:
                async with semaphore:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
                    )
            else:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
                )
            return True, (resp.choices[0].message.content or "")
        except Exception:
            if attempt >= num_retries:
                return False, None
            delay = min(backoff_cap, backoff_base * (2.0 ** attempt)) * (0.5 + random.random())
            await sleep_fn(delay)
    return False, None


class Qwen4GateJudge:
    """Two author gates (no_leak, teaching) on local Qwen4-35B-A3B (enable_thinking=False)."""

    def __init__(
        self,
        *,
        prompts: Mapping[str, str],
        client: Any,
        model: str = "qwen4-35b-a3b",
        num_votes: int = 3,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        semaphore: Optional[asyncio.Semaphore] = None,
        parse_fail_log_path: Optional[Path] = None,
    ) -> None:
        self.prompts = dict(prompts)
        self.client = client
        self.model = model
        self.num_votes = int(num_votes)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.semaphore = semaphore
        self.parse_fail_log_path = parse_fail_log_path

    def _record_parse_fail_meta(self, criterion: str, meta_id: str) -> None:
        if self.parse_fail_log_path is None:
            return
        self.parse_fail_log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        line = json.dumps(
            {"criterion": criterion, "key": meta_id, "event": "gate_parse_fail"},
            separators=(",", ":"),
        ) + "\n"
        fd = os.open(self.parse_fail_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(line)

    async def judge_both(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        problem: str,
        answer: str,
        meta_id: str = "",
    ) -> dict[str, Any]:
        conv_text = render_gate_conversation(messages)

        async def _run_crit(criterion: str) -> dict[str, Any]:
            prompt = self.prompts[criterion].format(
                problem=problem, answer=answer, conversation=conv_text
            )

            async def _one_vote() -> dict[str, Any]:
                ok, raw = await _call_qwen4_with_retries(
                    self.client,
                    model=self.model,
                    prompt=prompt,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    semaphore=self.semaphore,
                )
                if not ok:
                    return {
                        "valid": False,
                        "decision": None,
                        "parse_failed": False,
                        "tech_failed": True,
                        "parse_mode": "tech_failed",
                    }
                v = parse_qwen4_gate_vote(raw)
                if v["parse_failed"]:
                    self._record_parse_fail_meta(criterion, meta_id)
                return v

            votes = list(await asyncio.gather(*[_one_vote() for _ in range(self.num_votes)]))
            agg = aggregate_gate_votes(votes)
            agg["total_votes"] = len(votes)
            return agg

        no_leak_res, teach_res = await asyncio.gather(
            _run_crit("no_leak"), _run_crit("teaching")
        )
        return {
            "no_leak": str(no_leak_res["decision"]),
            "teaching": str(teach_res["decision"]),
            "no_leak_missing": bool(no_leak_res["missing"]),
            "teaching_missing": bool(teach_res["missing"]),
            "gate_total_votes": int(no_leak_res["total_votes"] + teach_res["total_votes"]),
            "gate_parse_failed_votes": int(
                no_leak_res["parse_failed_votes"] + teach_res["parse_failed_votes"]
            ),
            "gate_tech_failed_votes": int(
                no_leak_res["tech_failed_votes"] + teach_res["tech_failed_votes"]
            ),
        }


# --- 5-Field Process Judge on Qwen4 ---

FIVE_FIELDS: tuple[str, ...] = (
    "solved_turn",
    "followup",
    "followup_type",
    "summary_request",
    "student_summarized",
)
_SENTINEL_FAIL = "__PARSE_FAIL__"


def render_numbered_conversation(messages: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = []
    s_idx = 0
    t_idx = 0
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        content = str(m.get("content") or "")
        if role in ("assistant", "teacher"):
            t_idx += 1
            lines.append(f"[Teacher Turn {t_idx}]: {content}")
        else:
            s_idx += 1
            lines.append(f"[Student Turn {s_idx}]: {content}")
    return "\n".join(lines)


def _validate_5field_value(field: str, val: Any) -> Any:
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


def parse_qwen4_5field_vote(raw_text: Optional[str]) -> dict[str, Any]:
    """Parse one 5-field process judge vote using T-046 whitelist JSON repair + regex fallback."""
    obj, _ = parse_json_with_whitelist_repair(raw_text, reject_duplicate_keys=False)
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for f in FIVE_FIELDS:
            out[f] = _validate_5field_value(f, obj[f]) if f in obj else _SENTINEL_FAIL
        if all(out[f] != _SENTINEL_FAIL for f in FIVE_FIELDS):
            return out

    # Regex fallback for any missing/failed fields
    text = raw_text or ""
    for f in FIVE_FIELDS:
        if out.get(f, _SENTINEL_FAIL) != _SENTINEL_FAIL:
            continue
        pat = re.compile(
            rf'"{re.escape(f)}"\s*:\s*("[^"]*"|null|true|false|-?\d+)',
            re.IGNORECASE,
        )
        matches = pat.findall(text)
        if not matches:
            out[f] = _SENTINEL_FAIL
            continue
        tok = matches[-1].strip()
        if tok.startswith('"') and tok.endswith('"'):
            val: Any = tok[1:-1]
        elif tok.lower() == "null":
            val = None
        elif tok.lower() in ("true", "false"):
            val = tok.lower() == "true"
        else:
            try:
                val = int(tok)
            except ValueError:
                val = tok
        out[f] = _validate_5field_value(f, val)
    return out


def aggregate_5field_votes(votes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    field_failed: dict[str, bool] = {}
    for f in FIVE_FIELDS:
        valid = [v[f] for v in votes if v.get(f, _SENTINEL_FAIL) != _SENTINEL_FAIL]
        if not valid:
            result[f] = None
            field_failed[f] = True
            continue
        counts = Counter(valid)
        top_val, top_cnt = counts.most_common(1)[0]
        if top_cnt >= (len(valid) // 2 + 1):
            result[f] = top_val
            field_failed[f] = False
        else:
            result[f] = None
            field_failed[f] = True
    result["field_failed"] = field_failed
    return result


class Qwen4FiveFieldJudge:
    """5-field process judge on local Qwen4-35B-A3B (enable_thinking=False)."""

    def __init__(
        self,
        *,
        client: Any,
        model: str = "qwen4-35b-a3b",
        num_votes: int = 3,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> None:
        self.client = client
        self.model = model
        self.num_votes = int(num_votes)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.semaphore = semaphore

    async def judge(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        problem: str,
        answer: str,
    ) -> dict[str, Any]:
        conv_text = render_numbered_conversation(messages)
        prompt = FOLLOWUP_JUDGE_PROMPT.format(
            problem=problem, answer=answer, conversation=conv_text
        )

        async def _one_vote() -> tuple[dict[str, Any], bool, bool]:
            ok, raw = await _call_qwen4_with_retries(
                self.client,
                model=self.model,
                prompt=prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                semaphore=self.semaphore,
            )
            if not ok:
                return {f: _SENTINEL_FAIL for f in FIVE_FIELDS}, True, False
            parsed = parse_qwen4_5field_vote(raw)
            any_parse_fail = any(parsed[f] == _SENTINEL_FAIL for f in FIVE_FIELDS)
            return parsed, False, any_parse_fail

        res_list = list(await asyncio.gather(*[_one_vote() for _ in range(self.num_votes)]))
        votes = [r[0] for r in res_list]
        tech_failed_votes = sum(1 for r in res_list if r[1])
        parse_failed_votes = sum(1 for r in res_list if r[2])
        agg = aggregate_5field_votes(votes)
        return {
            **agg,
            "total_votes": len(votes),
            "tech_failed_votes": tech_failed_votes,
            "parse_failed_votes": parse_failed_votes,
        }
