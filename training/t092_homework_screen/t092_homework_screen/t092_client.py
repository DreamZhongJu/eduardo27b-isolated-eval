"""Model clients for T-092: local Qwen4 OpenAI-compatible judge, supplement solver, and CPU mocks."""

from __future__ import annotations

import json
import re
import signal
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from t092_homework_screen.t092_core import (
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MAX_PARSE_RETRIES_PER_VOTE,
    MAX_TOKENS,
    ParsedVote,
    VOTES_PER_PAIR,
    aggregate_votes,
    assert_no_score_keys_in_judge_payload,
    is_answer_only_solution,
    parse_judge_vote,
)


def extract_last_boxed(text: str) -> Optional[str]:
    """Brace-balanced extraction of the last \\boxed{...} expression (handles nested braces)."""
    s = str(text or "")
    idx = s.rfind("\\boxed")
    if idx < 0:
        return None
    brace_pos = s.find("{", idx + len("\\boxed"))
    if brace_pos < 0:
        return None
    depth = 0
    for i in range(brace_pos, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[brace_pos + 1 : i].strip()
    return None


def _default_answer_extract(text: str) -> str:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _wrap_math_expr(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    if "\\boxed{" in s:
        return s
    if s.startswith("$") and s.endswith("$"):
        return s
    return f"${s}$"


def verify_answer_detailed(
    solution_text: str,
    known_answer: str,
    *,
    require_math_verify: bool = False,
    timeout_s: int = 5,
) -> Tuple[str, str]:
    """Check solution final answer against known answer on the MAIN THREAD.

    Returns (status, error_detail) where status in:
      - 'match': mathematically equivalent
      - 'mismatch': parsed cleanly and mathematically NOT equivalent
      - 'parse_empty': math-verify parsed empty result
      - 'verifier_error': library/thread/timeout exception (NEVER silently treated as mismatch!)
    """
    if not str(solution_text or "").strip() or str(known_answer or "").strip() == "":
        return "mismatch", "empty_input"
    pred_raw = _default_answer_extract(solution_text)
    gold_raw = _default_answer_extract(known_answer)
    if not pred_raw or not gold_raw:
        return "mismatch", "empty_extract"
    try:
        from math_verify import parse as mv_parse, verify as mv_verify  # type: ignore
    except ImportError:
        if require_math_verify:
            return "verifier_error", "math_verify_0_8_0_required_but_missing"
        pred_s = re.sub(r"\s+", "", pred_raw).lower().rstrip(".")
        gold_s = re.sub(r"\s+", "", gold_raw).lower().rstrip(".")
        return ("match", "") if (pred_s and gold_s and pred_s == gold_s) else ("mismatch", "")

    if threading.current_thread() is not threading.main_thread():
        return "verifier_error", "math_verify_called_outside_main_thread"

    use_alarm = hasattr(signal, "SIGALRM") and timeout_s > 0
    old_handler = None
    try:
        if use_alarm:
            def _on_timeout(_sig: int, _frame: Any) -> None:
                raise TimeoutError("math_verify_timeout")
            old_handler = signal.signal(signal.SIGALRM, _on_timeout)
            signal.alarm(int(timeout_s))
        gold = mv_parse(_wrap_math_expr(gold_raw))
        pred = mv_parse(_wrap_math_expr(pred_raw))
        if not gold or not pred:
            return "parse_empty", "mv_parse_empty"
        return ("match", "") if bool(mv_verify(gold, pred)) else ("mismatch", "")
    except Exception as exc:
        return "verifier_error", f"{type(exc).__name__}:{str(exc)[:80]}"
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


def default_answer_equiv(solution_text: str, known_answer: str, *, require_math_verify: bool = False, timeout_s: int = 5) -> bool:
    """Boolean wrapper over verify_answer_detailed that RAISES on verifier_error (never fakes False)."""
    st, detail = verify_answer_detailed(
        solution_text,
        known_answer,
        require_math_verify=require_math_verify,
        timeout_s=timeout_s,
    )
    if st == "verifier_error":
        raise RuntimeError(f"math_verify_error:{detail}")
    return st == "match"


class VLLMChatClient:
    """Minimal stdlib HTTP client for local vLLM OpenAI-compatible endpoints."""

    def __init__(
        self,
        base_urls: Sequence[str],
        *,
        model: str = "qwen4-35b-a3b",
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        max_tokens: int = MAX_TOKENS,
        enable_thinking: bool = False,
        timeout_s: int = 180,
    ) -> None:
        if not base_urls:
            raise ValueError("at_least_one_base_url_required")
        self.base_urls = [u.rstrip("/") for u in base_urls]
        self.model = model
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.enable_thinking = bool(enable_thinking)
        self.timeout_s = int(timeout_s)
        self._rr = 0
        self._rr_lock = threading.Lock()

    def _next_url(self) -> str:
        with self._rr_lock:
            url = self.base_urls[self._rr % len(self.base_urls)]
            self._rr += 1
        return f"{url}/v1/chat/completions"

    def build_payload(self, prompt: str, *, seed: Optional[int] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": str(prompt)}],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if seed is not None:
            payload["seed"] = int(seed)
        assert_no_score_keys_in_judge_payload(payload)
        return payload

    def complete(self, prompt: str, *, seed: Optional[int] = None) -> str:
        url = self._next_url()
        payload = self.build_payload(prompt, seed=seed)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("empty_choices_from_vllm")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if content is None:
            raise RuntimeError("empty_content_from_vllm")
        return str(content)


class JudgeRunner:
    """Runs 3-vote judging with at-most-1 parse-failure retry per vote."""

    def __init__(
        self,
        complete_fn: Callable[[str, Optional[int]], str],
        *,
        votes_per_pair: int = VOTES_PER_PAIR,
        max_parse_retries: int = MAX_PARSE_RETRIES_PER_VOTE,
        concurrency: int = 1,
    ) -> None:
        self.complete_fn = complete_fn
        self.votes_per_pair = int(votes_per_pair)
        self.max_parse_retries = int(max_parse_retries)
        self.concurrency = max(1, int(concurrency))

    def _run_one_vote(self, prompt: str, *, base_seed: int, v_idx: int) -> Dict[str, Any]:
        calls = 0
        tech_failures = 0
        parse_failures = 0
        retries = 0
        attempt = 0
        last_vote: Optional[ParsedVote] = None
        reasons: List[str] = []
        while attempt <= self.max_parse_retries:
            if attempt > 0:
                retries += 1
            calls += 1
            seed = base_seed + v_idx * 1009 + attempt * 9176
            try:
                raw = self.complete_fn(prompt, seed=seed)
            except Exception:
                tech_failures += 1
                last_vote = None
                reasons.append("tech_failure")
                break
            pv = parse_judge_vote(raw)
            if pv.parse_ok:
                last_vote = pv
                reasons.append(pv.reason)
                break
            parse_failures += 1
            last_vote = pv
            reasons.append(pv.reason)
            attempt += 1
        return {
            "v_idx": v_idx,
            "vote": last_vote,
            "calls": calls,
            "tech_failures": tech_failures,
            "parse_failures": parse_failures,
            "retries": retries,
            "reasons": reasons,
        }

    def judge_pair(self, prompt: str, *, base_seed: int = 42) -> Dict[str, Any]:
        if self.concurrency > 1 and self.votes_per_pair > 1:
            workers = min(self.concurrency, self.votes_per_pair)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(self._run_one_vote, prompt, base_seed=base_seed, v_idx=i) for i in range(self.votes_per_pair)]
                results = sorted((f.result() for f in as_completed(futs)), key=lambda r: r["v_idx"])
        else:
            results = [self._run_one_vote(prompt, base_seed=base_seed, v_idx=i) for i in range(self.votes_per_pair)]

        calls = sum(r["calls"] for r in results)
        tech_failures = sum(r["tech_failures"] for r in results)
        parse_failures = sum(r["parse_failures"] for r in results)
        retries = sum(r["retries"] for r in results)
        vote_reasons = [rs for r in results for rs in r["reasons"]]
        parsed_votes = [r["vote"] for r in results if r["vote"] is not None]

        agg = aggregate_votes(parsed_votes)
        if tech_failures > 0 and agg["final_label"] is None:
            agg["status"] = "failed"
        return {
            **agg,
            "calls": calls,
            "tech_failures": tech_failures,
            "parse_failures": parse_failures,
            "retries": retries,
            "vote_reasons": vote_reasons,
            "vote_labels": [v.label if v.valid else None for v in parsed_votes],
        }


def verify_solution_on_main_thread(
    *,
    solution: str,
    known_answer: Optional[str],
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    require_math_verify: bool = False,
) -> Dict[str, Any]:
    """Verify an already-generated solution strictly on the main thread.

    Distinguishes (Inbox #20 & #24):
      - 'verified': mathematically equivalent and not answer-only
      - 'answer_only': empty or answer-only string without derivation steps
      - 'parse_empty': math-verify could not parse pred/gold (NOT labeled math mismatch!)
      - 'unverified': parsed cleanly and mathematically NOT equivalent (tech_failures=0)
      - 'verifier_error': library/thread/timeout exception (tech_failures=1)
      - 'missing_known_answer': no known answer provided
    """
    if known_answer is None or str(known_answer).strip() == "":
        return {"status": "missing_known_answer", "solution": "", "tech_failures": 0, "error_detail": ""}
    sol = str(solution or "").strip()
    if is_answer_only_solution(sol, known_answer):
        return {"status": "answer_only", "solution": "", "tech_failures": 0, "error_detail": ""}
    if verify_fn is None:
        st, detail = verify_answer_detailed(sol, str(known_answer), require_math_verify=require_math_verify)
        if st == "match":
            return {"status": "verified", "solution": sol, "tech_failures": 0, "error_detail": ""}
        if st == "parse_empty":
            return {"status": "parse_empty", "solution": "", "tech_failures": 0, "error_detail": detail}
        if st == "verifier_error":
            return {"status": "verifier_error", "solution": "", "tech_failures": 1, "error_detail": detail}
        return {"status": "unverified", "solution": "", "tech_failures": 0, "error_detail": ""}
    try:
        res = verify_fn(sol, str(known_answer))
    except Exception as exc:
        return {
            "status": "verifier_error",
            "solution": "",
            "tech_failures": 1,
            "error_detail": f"{type(exc).__name__}:{str(exc)[:80]}",
        }
    if isinstance(res, str):
        if res == "match":
            return {"status": "verified", "solution": sol, "tech_failures": 0, "error_detail": ""}
        if res == "parse_empty":
            return {"status": "parse_empty", "solution": "", "tech_failures": 0, "error_detail": "mv_parse_empty"}
        if res == "verifier_error":
            return {"status": "verifier_error", "solution": "", "tech_failures": 1, "error_detail": "verifier_error"}
        return {"status": "unverified", "solution": "", "tech_failures": 0, "error_detail": ""}
    if not bool(res):
        return {"status": "unverified", "solution": "", "tech_failures": 0, "error_detail": ""}
    return {"status": "verified", "solution": sol, "tech_failures": 0, "error_detail": ""}


def supplement_solve_one(
    *,
    problem_text: str,
    known_answer: Optional[str],
    solver_fn: Callable[[str], str],
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    require_math_verify: bool = False,
) -> Dict[str, Any]:
    """Generate a step-by-step solution locally and verify against known answer.

    Returns dict with status in ('verified', 'answer_only', 'unverified', 'verifier_error',
    'missing_known_answer', 'solver_failed').
    """
    if known_answer is None or str(known_answer).strip() == "":
        return {"status": "missing_known_answer", "solution": "", "calls": 0, "tech_failures": 0, "error_detail": ""}
    prompt = (
        "Solve the following math problem step by step. Show every key step clearly, "
        "and put the final answer in \\boxed{...}.\n\n"
        f"[PROBLEM]\n{problem_text.strip()}"
    )
    try:
        sol = str(solver_fn(prompt) or "").strip()
    except Exception as exc:
        return {
            "status": "solver_failed",
            "solution": "",
            "calls": 1,
            "tech_failures": 1,
            "error_detail": f"{type(exc).__name__}:{str(exc)[:80]}",
        }
    v = verify_solution_on_main_thread(solution=sol, known_answer=known_answer, verify_fn=verify_fn, require_math_verify=require_math_verify)
    return {**v, "calls": 1}


class MockJudgeClient:
    """Deterministic scriptable judge client for CPU synthetic tests and dry-runs."""

    def __init__(self, script_fn: Callable[[str, Optional[int], int], str]) -> None:
        self.script_fn = script_fn
        self._call_count = 0

    def __call__(self, prompt: str, *, seed: Optional[int] = None) -> str:
        idx = self._call_count
        self._call_count += 1
        return self.script_fn(prompt, seed, idx)
