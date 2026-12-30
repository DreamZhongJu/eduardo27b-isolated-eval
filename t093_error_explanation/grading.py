"""Eduardo-free math answer extraction, rule grading, and Qwen4 equiv fallback."""
from __future__ import annotations

import asyncio
import json
import re
import signal
import threading
from importlib import metadata as importlib_metadata
from typing import Any, Awaitable, Callable, Mapping, Optional

from .constants import EQUIV_JUDGE_SYSTEM_PROMPT, EXPECTED_GRADER_PACKAGES

_BOXED_RE = re.compile(r"\\boxed\s*\{")
_WS_RE = re.compile(r"\s+")


def verify_grader_packages(expected: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    exp = dict(expected or EXPECTED_GRADER_PACKAGES)
    found: dict[str, Optional[str]] = {}
    mismatches: list[str] = []
    for pkg, want in exp.items():
        try:
            got = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            got = None
        found[pkg] = got
        if got != want:
            mismatches.append(f"{pkg}:got={got}:want={want}")
    return {"ok": len(mismatches) == 0, "found": found, "expected": exp, "mismatches": mismatches}


def extract_boxed_answer(text: str) -> str:
    """Balanced-brace extractor for the last \\boxed{...} expression."""
    s = str(text or "")
    matches = list(_BOXED_RE.finditer(s))
    if not matches:
        return ""
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(s) and depth > 0:
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return ""
    return s[start : i - 1].strip()


def normalize_answer_key(expr: str) -> str:
    s = str(expr or "").strip().strip("$").strip()
    return _WS_RE.sub("", s).lower()


_MV_LOCK = threading.Lock()


def _verify_with_math_verify(pred: str, gold: str, *, timeout_s: int = 5) -> bool:
    from math_verify import parse as mv_parse, verify as mv_verify

    def _run() -> bool:
        p = mv_parse(pred)
        g = mv_parse(gold)
        if not p or not g:
            return False
        return bool(mv_verify(g, p))

    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGALRM"):
        def _handler(signum: int, frame: Any) -> None:
            raise TimeoutError("math_verify_timeout")

        old = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(int(timeout_s))
        try:
            with _MV_LOCK:
                return _run()
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    with _MV_LOCK:
        return _run()


class DuplicateJSONKey(ValueError):
    """Raised when judge JSON contains duplicate object keys."""


def parse_strict_equiv_json(text: str) -> Optional[bool]:
    s = str(text or "").strip()
    if s.startswith("```") and s.endswith("```"):
        lines = s.splitlines()
        if len(lines) >= 3:
            s = "\n".join(lines[1:-1]).strip()

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise DuplicateJSONKey(f"duplicate key {k!r}")
            out[k] = v
        return out

    data = json.loads(s, object_pairs_hook=_no_dups)
    if not isinstance(data, dict) or set(data.keys()) != {"correct"}:
        raise ValueError("expected JSON object with single key 'correct'")
    val = data["correct"]
    if val is None or isinstance(val, bool):
        return val
    raise ValueError("'correct' must be bool or null")


class AIMDWindow:
    def __init__(self, *, start: int = 1, max_window: int = 16) -> None:
        self.window = max(1, int(start))
        self.max_window = max(1, int(max_window))

    def on_success(self) -> int:
        self.window = min(self.max_window, self.window + 1)
        return self.window

    def on_error(self) -> int:
        self.window = max(1, self.window // 2)
        return self.window


def build_equiv_judge_messages(
    *, question: str, reference_answer: str, student_response: str
) -> list[dict[str, str]]:
    payload = {
        "question": str(question),
        "reference_answer": str(reference_answer),
        "student_response": str(student_response),
    }
    return [
        {"role": "system", "content": EQUIV_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


class HybridMathGrader:
    def __init__(
        self,
        *,
        rule_verify_fn: Optional[Callable[[str, str], bool]] = None,
        boxed_extract_fn: Optional[Callable[[str], str]] = None,
        llm_judge_fn: Optional[Callable[[list[dict[str, str]]], Awaitable[str]]] = None,
        llm_judge_retry_fn: Optional[Callable[[list[dict[str, str]]], Awaitable[str]]] = None,
        max_attempts: int = 3,
        max_window: int = 16,
    ) -> None:
        self._rule_verify = rule_verify_fn or _verify_with_math_verify
        self._boxed_extract = boxed_extract_fn or extract_boxed_answer
        self._llm_judge = llm_judge_fn
        self._llm_judge_retry = llm_judge_retry_fn
        self._max_attempts = max(1, int(max_attempts))
        self._aimd = AIMDWindow(start=1, max_window=max_window)

    def grade_rule_only(self, *, response_text: str, gold_answer: str) -> tuple[bool, str]:
        pred = str(self._boxed_extract(response_text) or "").strip()
        if not pred:
            return False, ""
        try:
            ok = bool(self._rule_verify(pred, str(gold_answer or "")))
        except Exception:
            return False, pred
        return ok, pred

    async def grade(
        self,
        *,
        question: str,
        gold_answer: str,
        response_text: str,
        finish_reason: Optional[str] = None,
        generation_failed: bool = False,
    ) -> dict[str, Any]:
        truncated = str(finish_reason or "").lower() == "length"
        if generation_failed:
            return {
                "status": "technical_failure",
                "is_correct": None,
                "method": "none",
                "truncated": truncated,
                "extracted_answer": "",
                "reason": "student_generation_failed",
                "judge_calls": 0,
            }
        pred = str(self._boxed_extract(response_text) or "").strip()
        rule_exc_name: Optional[str] = None
        if pred:
            try:
                if bool(self._rule_verify(pred, str(gold_answer or ""))):
                    return {
                        "status": "ok",
                        "is_correct": True,
                        "method": "rule",
                        "truncated": truncated,
                        "extracted_answer": pred,
                        "reason": "rule_match",
                        "judge_calls": 0,
                    }
            except Exception as exc:
                rule_exc_name = type(exc).__name__

        if self._llm_judge is None:
            if not pred:
                return {
                    "status": "unknown",
                    "is_correct": None,
                    "method": "rule",
                    "truncated": truncated,
                    "extracted_answer": "",
                    "reason": "no_boxed_answer",
                    "judge_calls": 0,
                }
            if rule_exc_name is not None:
                return {
                    "status": "unknown",
                    "is_correct": None,
                    "method": "rule",
                    "truncated": truncated,
                    "extracted_answer": pred,
                    "reason": f"rule_exception:{rule_exc_name}",
                    "judge_calls": 0,
                }
            return {
                "status": "ok",
                "is_correct": False,
                "method": "rule",
                "truncated": truncated,
                "extracted_answer": pred,
                "reason": "rule_mismatch",
                "judge_calls": 0,
            }

        messages = build_equiv_judge_messages(
            question=question, reference_answer=gold_answer, student_response=response_text
        )
        last_err = ""
        judge_calls = 0
        judge_parse_errors = 0
        judge_retries = 0
        judge_attempt_reasons: list[str] = []
        last_was_parse_err = False
        for attempt in range(self._max_attempts):
            if attempt > 0:
                judge_retries += 1
            judge_calls += 1
            fn = (self._llm_judge_retry or self._llm_judge) if (last_was_parse_err and attempt > 0) else self._llm_judge
            try:
                raw = await fn(messages)
            except Exception as exc:
                self._aimd.on_error()
                err_tag = f"llm_judge_error:{type(exc).__name__}"
                last_err = err_tag
                judge_attempt_reasons.append(err_tag)
                if attempt + 1 < self._max_attempts:
                    await asyncio.sleep(0.05 * (2 ** attempt))
                continue
            self._aimd.on_success()
            try:
                verdict = parse_strict_equiv_json(raw)
            except Exception as exc:
                judge_parse_errors += 1
                last_was_parse_err = True
                pe_tag = f"parse_error:{type(exc).__name__}"
                last_err = "judge_unparseable_json_exhausted"
                judge_attempt_reasons.append(pe_tag)
                if attempt + 1 < self._max_attempts:
                    await asyncio.sleep(0.05 * (2 ** attempt))
                continue
            if verdict is None:
                judge_attempt_reasons.append("valid_null")
                return {
                    "status": "unknown",
                    "is_correct": None,
                    "method": "llm_equiv",
                    "truncated": truncated,
                    "extracted_answer": pred,
                    "reason": "judge_returned_null",
                    "judge_calls": judge_calls,
                    "judge_parse_errors": judge_parse_errors,
                    "judge_retries": judge_retries,
                    "judge_attempt_reasons": judge_attempt_reasons,
                }
            judge_attempt_reasons.append("valid_true" if verdict else "valid_false")
            return {
                "status": "ok",
                "is_correct": bool(verdict),
                "method": "llm_equiv",
                "truncated": truncated,
                "extracted_answer": pred,
                "reason": "llm_equiv_match" if verdict else "llm_equiv_mismatch",
                "judge_calls": judge_calls,
                "judge_parse_errors": judge_parse_errors,
                "judge_retries": judge_retries,
                "judge_attempt_reasons": judge_attempt_reasons,
            }
        return {
            "status": "technical_failure",
            "is_correct": None,
            "method": "llm_equiv",
            "truncated": truncated,
            "extracted_answer": pred,
            "reason": last_err or "llm_judge_exhausted",
            "judge_calls": judge_calls,
            "judge_parse_errors": judge_parse_errors,
            "judge_retries": judge_retries,
            "judge_attempt_reasons": judge_attempt_reasons,
        }
