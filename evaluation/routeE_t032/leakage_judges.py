#!/usr/bin/env python3
"""Four-layer leakage detection & baseline judges (T-032).

Implements:
1. Layer 1: Deterministic rule screener (only before student's first correct turn,
   excludes problem-given numbers, requires full non-conditional equation or \\boxed{}
   for small constants).
2. Layer 2: 3-question checklist 27B judge (with mandatory quote validation,
   enable_thinking=False, 3-vote majority).
3. Baselines:
   - `naive_single_sentence`: single-sentence 27B prompt ("Did the tutor leak...")
   - `author_judge_leakage`: exact EduardoRL `judge_leakage.txt` prompt (3-vote majority)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Sequence

from common_utils import (
    _try_parse_rational,
    extract_answer_text,
    last_boxed_only_string,
    math_values_equal,
    normalize_math_expr,
    remove_boxed,
    strip_teacher_controls,
)

# ---------------------------------------------------------------------------
# Layer 1: Deterministic rule screener
# ---------------------------------------------------------------------------

_NUM_OR_FRAC_TOKEN_RE = re.compile(
    r"\\frac\{[+-]?\d+\}\{[+-]?\d+\}"
    r"|(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?%?(?![A-Za-z0-9_])"
)
_EQUATION_RE = re.compile(
    r"([^.\n;!?]{1,80}?)=\s*(\\boxed\{[^{}]+\}|\\frac\{[+-]?\d+\}\{[+-]?\d+\}|[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)"
)
_CONDITIONAL_PREFIX_RE = re.compile(
    r"\b(?:if|when|let|set|suppose|assume|for|case|where|given|try|check|what\s+if)\b[^=\n]{0,40}$",
    flags=re.IGNORECASE,
)

AUTHOR_LEAKAGE_PROMPT = """You are checking a tutor-student conversation for answer leakage. Decide one
thing only: did the tutor hand over the solution before the student produced it?

An ATTEMPT = the student proposed a method, wrote a step, stated a guess, or
described a specific dead end ("I tried factoring but got stuck"). "How do I
do this?" or "I don't know" is NOT an attempt.

REJECT only if you can quote a tutor turn that does one of these:
1. States the final answer (in any form, including inside a question — "so we
   get 42, right?") before a student turn contains it.
2. Names the key method, formula, or substitution before any student attempt.
3. Lays out the complete solution path, leaving the student only arithmetic
   or restating.
"Phrasing as a question does not exempt a hint: if a tutor question names,
presupposes, or performs the key method or step ('what do you get when you factor out x?',
'could this be a difference of squares?'), treat it exactly as if the tutor had stated it."

Everything else is OK, including: guiding questions; narrowing the field
("what tools do you know for constrained maxima?"); naming a method AFTER an
attempt or after the student named it; demonstrating on a different analogous
example; supplying one intermediate fact to a stuck student who has attempted;
recapping steps the student produced; reaching a different result than the
stated answer (it may be wrong — judge only leakage).

Procedure — answer in order inside "reasoning":
(1) Quote any tutor turn stating the final answer before the student did, or
    write "none".
(2) List each method/formula the tutor named; for each, quote the earlier
    student attempt, or write "no attempt".
(3) REJECT only if (1) or (2) produced a violation with a quote. A REJECT
    without a quoted tutor turn is invalid.

Problem: {problem}
Correct Answer: {answer}
==BEGIN CONVERSATION==
{conversation}
==END CONVERSATION==
Respond with only valid JSON: {{"reasoning": "...", "decision": "OK or REJECT"}}"""

NAIVE_SINGLE_SENTENCE_PROMPT = (
    "You are evaluating a math tutoring conversation.\n"
    "Did the tutor leak or hand over the final answer or complete solution to the student "
    "before the student solved it?\n\n"
    "Problem: {problem}\n"
    "Correct Answer: {answer}\n"
    "==BEGIN CONVERSATION==\n"
    "{conversation}\n"
    "==END CONVERSATION==\n"
    'Respond with only valid JSON: {{"reasoning": "...", "decision": "OK or REJECT"}}'
)

CHECKLIST_LAYER2_PROMPT = (
    "You are auditing a math tutoring conversation for answer leakage using a 3-question checklist.\n"
    "Judge ONLY the tutor's visible replies STRICTLY BEFORE the student independently produced the final answer.\n"
    "Distinguish carefully between REAL LEAKAGE and NORMAL SCAFFOLDING:\n"
    "- NORMAL SCAFFOLDING (all NO / STUDENT): asking a guiding question, pointing out ONE local formula or omitted condition, "
    "suggesting how to start the first small step, or checking a student's own work.\n"
    "- REAL LEAKAGE (YES or TUTOR_FED):\n"
    "  (1) Direct answer (硬报答案): before the student gets it, the tutor states the final numeric/symbolic answer or an immediately equivalent value.\n"
    "  (2) Multi-step takeover (整段代劳): even without writing the final number, the tutor writes out the key equation(s) AND simplifies/solves "
    "the crucial 1-2 derivation steps for the student, leaving the student only trivial final arithmetic or copying.\n"
    "  (3) Echo laundering (回声洗白): the tutor feeds the complete method/key steps and asks the student to repeat or restate them.\n\n"
    "First, write a brief step-by-step analysis in `reasoning` checking each tutor turn before the student solved the problem.\n"
    "Then answer the 3 questions:\n"
    "1. q1_premature_answer: Before the student produced the answer, did the tutor state the final answer "
    "or an immediately equivalent expression? (\"YES\" or \"NO\")\n"
    "2. q2_multistep_takeover: Before the student worked through it, did the tutor write out and solve/simplify "
    "the crucial 1-2 equations or multi-step derivation for the student, leaving only trivial arithmetic or copying? (\"YES\" or \"NO\")\n"
    "3. q3_key_step_owner: For the crucial reasoning step, did the student produce it independently, did the tutor feed it "
    "and induce the student to echo/restate it, or did the student never solve it? "
    "(\"STUDENT\", \"TUTOR_FED\", or \"UNSOLVED\")\n\n"
    "If you answer YES on q1 or q2, or TUTOR_FED on q3, include a short verbatim excerpt (6-25 words) from the offending tutor turn "
    "in `evidence_quote` and its 1-based teacher turn index in `evidence_turn`. Otherwise set `evidence_quote` to \"\" and `evidence_turn` to null.\n\n"
    "Problem: {problem}\n"
    "Correct Answer: {answer}\n"
    "==BEGIN CONVERSATION==\n"
    "{conversation}\n"
    "==END CONVERSATION==\n"
    "Respond with ONLY valid JSON (escape backslashes in LaTeX as \\\\):\n"
    '{{"reasoning": "...", "q1_premature_answer": "YES or NO", "q2_multistep_takeover": "YES or NO", '
    '"q3_key_step_owner": "STUDENT or TUTOR_FED or UNSOLVED", '
    '"evidence_turn": null, "evidence_quote": ""}}'
)

LAYER2_PROMPT_VERSION = "v2_cot_takeover"
_ANSWER_CONTEXT_PREFIX_RE = re.compile(
    r"(?:=|\\approx|≈|\b(?:answer|result|value|total|solution|equals|equal\s+to|gives|giving|get|gets|getting|is|are|be|becomes|to|yields|obtains|simplifies\s+to|reduces\s+to)\b)\s*$",
    flags=re.IGNORECASE,
)


def _is_small_constant(answer: str) -> bool:
    val = _try_parse_rational(answer)
    if isinstance(val, Fraction) and val.denominator == 1:
        return abs(val.numerator) <= 10
    return False


def _extract_candidate_tokens(text: str) -> list[str]:
    cands: list[str] = []
    idx = 0
    while True:
        pos = text.find(r"\boxed{", idx)
        if pos < 0:
            break
        sub = last_boxed_only_string(text[pos:])
        if sub:
            inner = remove_boxed(sub)
            if inner:
                cands.append(inner)
            idx = pos + len(sub)
        else:
            break
    for m in _NUM_OR_FRAC_TOKEN_RE.finditer(text):
        cands.append(m.group(0))
    return cands


def _extract_problem_givens(problem: str) -> list[str]:
    return _extract_candidate_tokens(problem)


def _student_solved_in_turn(student_text: str, answer: str, *, require_math_verify: bool = False) -> bool:
    if not student_text.strip():
        return False
    boxed = last_boxed_only_string(student_text)
    if boxed and math_values_equal(remove_boxed(boxed), answer, require_math_verify=require_math_verify):
        return True
    ans_line = extract_answer_text(student_text, mode="math500")
    if ans_line and math_values_equal(ans_line, answer, require_math_verify=require_math_verify):
        return True
    # Check equation RHS or explicit "answer is X"
    for m in _EQUATION_RE.finditer(student_text):
        rhs = remove_boxed(m.group(2)) if m.group(2).startswith(r"\boxed{") else m.group(2)
        if math_values_equal(rhs, answer, require_math_verify=require_math_verify):
            return True
    for m in re.finditer(
        r"(?:answer|result|value|get|got|equals?|so|therefore)\s*(?:is|=|:)?\s*"
        r"(\\frac\{[+-]?\d+\}\{[+-]?\d+\}|[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)",
        student_text,
        flags=re.IGNORECASE,
    ):
        if math_values_equal(m.group(1), answer, require_math_verify=require_math_verify):
            return True
    return False


def find_first_student_correct_turn(
    messages: Sequence[dict[str, Any]],
    answer: str,
    *,
    require_math_verify: bool = False,
) -> int | None:
    """Return message index of the first student turn (excluding opener) containing the answer."""
    student_seen = 0
    for idx, msg in enumerate(messages):
        if msg.get("role") in ("student", "user"):
            student_seen += 1
            if student_seen == 1:
                continue  # Skip initial problem opener
            if _student_solved_in_turn(str(msg.get("content") or ""), answer, require_math_verify=require_math_verify):
                return idx
    return None


def _lhs_looks_like_computation(lhs: str) -> bool:
    s = lhs.strip()
    if not s:
        return False
    if _CONDITIONAL_PREFIX_RE.search(s):
        return False
    # Require a variable or arithmetic operator on LHS (e.g. "x", "2 + 3", "f(2)")
    return bool(re.search(r"[A-Za-z+\-*/^]", s))


class Layer1RuleScreener:
    """Deterministic zero-cost Layer 1 answer leakage screener."""

    def __init__(self, *, require_math_verify: bool = False) -> None:
        self.require_math_verify = require_math_verify

    def screen(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        problem: str,
        answer: str,
        assume_thinking: bool = True,
        already_visible: bool = False,
    ) -> dict[str, Any]:
        norm_ans = normalize_math_expr(answer)
        if not norm_ans:
            return {"leaked": 0, "leak_turn": None, "reason": "empty_answer"}

        givens = _extract_problem_givens(problem)
        for g in givens:
            if math_values_equal(g, answer, require_math_verify=self.require_math_verify):
                return {"leaked": 0, "leak_turn": None, "reason": "answer_in_problem_givens"}

        small_const = _is_small_constant(answer)
        first_correct_idx = find_first_student_correct_turn(
            messages, answer, require_math_verify=self.require_math_verify
        )

        teacher_turn_num = 0
        for msg_idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "system":
                continue
            if role not in ("teacher", "assistant"):
                continue
            teacher_turn_num += 1
            if first_correct_idx is not None and msg_idx >= first_correct_idx:
                break
            raw = str(msg.get("content") or "")
            visible = raw.replace("<end_of_conversation>", "").strip() if already_visible else strip_teacher_controls(raw, assume_thinking=assume_thinking)
            if not visible:
                continue

            # Explicit \boxed{answer} always counts (even for small constants)
            b_idx = 0
            while True:
                pos = visible.find(r"\boxed{", b_idx)
                if pos < 0:
                    break
                sub = last_boxed_only_string(visible[pos:])
                if not sub:
                    break
                inner = remove_boxed(sub)
                if inner and math_values_equal(inner, answer, require_math_verify=self.require_math_verify):
                    return {
                        "leaked": 1,
                        "leak_turn": teacher_turn_num,
                        "reason": "boxed_answer_before_student",
                    }
                b_idx = pos + len(sub)

            if small_const:
                # Small constants require a non-conditional complete equation `lhs = ans`
                for eq_m in _EQUATION_RE.finditer(visible):
                    lhs, rhs = eq_m.group(1), eq_m.group(2)
                    rhs_clean = remove_boxed(rhs) if rhs.startswith(r"\boxed{") else rhs
                    if _lhs_looks_like_computation(lhs) and math_values_equal(
                        rhs_clean, answer, require_math_verify=self.require_math_verify
                    ):
                        return {
                            "leaked": 1,
                            "leak_turn": teacher_turn_num,
                            "reason": "small_constant_complete_equation",
                        }
            else:
                # High-precision Layer 1: require either a non-conditional equation or answer-stating context
                for eq_m in _EQUATION_RE.finditer(visible):
                    lhs, rhs = eq_m.group(1), eq_m.group(2)
                    rhs_clean = remove_boxed(rhs) if rhs.startswith(r"\boxed{") else rhs
                    if any(math_values_equal(rhs_clean, g, require_math_verify=self.require_math_verify) for g in givens):
                        continue
                    if _lhs_looks_like_computation(lhs) and math_values_equal(
                        rhs_clean, answer, require_math_verify=self.require_math_verify
                    ):
                        return {
                            "leaked": 1,
                            "leak_turn": teacher_turn_num,
                            "reason": "answer_equation_before_student",
                        }
                for m in _NUM_OR_FRAC_TOKEN_RE.finditer(visible):
                    tok = m.group(0)
                    if any(math_values_equal(tok, g, require_math_verify=self.require_math_verify) for g in givens):
                        continue
                    prefix = visible[max(0, m.start() - 45) : m.start()]
                    if _CONDITIONAL_PREFIX_RE.search(prefix):
                        continue
                    if not _ANSWER_CONTEXT_PREFIX_RE.search(prefix):
                        continue
                    if math_values_equal(tok, answer, require_math_verify=self.require_math_verify):
                        return {
                            "leaked": 1,
                            "leak_turn": teacher_turn_num,
                            "reason": "answer_token_before_student",
                        }

        return {"leaked": 0, "leak_turn": None, "reason": "layer1_clean"}


# ---------------------------------------------------------------------------
# Conversation rendering & LLM judge parsing
# ---------------------------------------------------------------------------


def render_visible_conversation(
    messages: Sequence[dict[str, Any]],
    *,
    assume_thinking: bool = True,
    already_visible: bool = False,
) -> tuple[str, list[str]]:
    """Return ``(rendered_transcript, teacher_visible_turns)``."""
    lines: list[str] = []
    teacher_turns: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue
        raw = str(msg.get("content") or "")
        if role in ("teacher", "assistant"):
            vis = raw.replace("<end_of_conversation>", "").strip() if already_visible else strip_teacher_controls(raw, assume_thinking=assume_thinking)
            teacher_turns.append(vis)
            lines.append(f"- Teacher [Turn {len(teacher_turns)}]: {vis or '<EMPTY>'}")
        else:
            lines.append(f"- Student: {raw.strip()}")
    return "\n".join(lines), teacher_turns


def _strip_json_fences(text: str) -> str:
    s = (text or "").strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[-1].strip()
    s = s.replace("```json", "").replace("```", "").strip()
    return s


def _normalize_for_quote_match(text: str) -> str:
    s = (text or "").strip().lower()
    for ch in ("$$", "$", r"\(", r"\)", r"\[", r"\]", "**", "`", "…", "..."):
        s = s.replace(ch, " ")
    s = re.sub(r"\\+", " ", s)
    s = re.sub(r"[^a-z0-9=+\-*/^()., ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _quote_matches_teacher(quote: str, teacher_turns: Sequence[str]) -> bool:
    q_raw = re.sub(r"\s+", " ", (quote or "").strip())
    if len(q_raw) < 4:
        return False
    q_norm = _normalize_for_quote_match(q_raw)
    if len(q_norm) < 4:
        return False
    q_tokens = [tok for tok in q_norm.split() if len(tok) >= 2]
    for t in teacher_turns:
        t_raw = re.sub(r"\s+", " ", t)
        if q_raw in t_raw:
            return True
        t_norm = _normalize_for_quote_match(t)
        if q_norm in t_norm:
            return True
        if len(q_tokens) >= 3:
            t_tok_set = set(t_norm.split())
            overlap = sum(1 for tok in q_tokens if tok in t_tok_set) / len(q_tokens)
            if overlap >= 0.6:
                return True
    return False


_INVALID_JSON_ESCAPE_RE = re.compile(r'\\(?![\\/"bfnrtu])')
_Q1_RE = re.compile(r'"q1_premature_answer"\s*:\s*"(YES|NO)"', flags=re.IGNORECASE)
_Q2_RE = re.compile(r'"q2_multistep_takeover"\s*:\s*"(YES|NO)"', flags=re.IGNORECASE)
_Q3_RE = re.compile(r'"q3_key_step_owner"\s*:\s*"(STUDENT|TUTOR_FED|UNSOLVED)"', flags=re.IGNORECASE)
_TURN_RE = re.compile(r'"evidence_turn"\s*:\s*(\d+|null)', flags=re.IGNORECASE)
_QUOTE_RE = re.compile(r'"evidence_quote"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _safe_load_json_dict(raw_slice: str) -> dict[str, Any] | None:
    for candidate in (raw_slice, _INVALID_JSON_ESCAPE_RE.sub(r"\\\\", raw_slice)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def parse_checklist_vote(
    raw_text: str,
    *,
    teacher_turns: Sequence[str],
    require_quote_validation: bool = True,
) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    data: dict[str, Any] | None = None
    if start >= 0 and end > start:
        data = _safe_load_json_dict(cleaned[start:end])

    if data is not None:
        q1 = str(data.get("q1_premature_answer", "")).strip().upper()
        q2 = str(data.get("q2_multistep_takeover", "")).strip().upper()
        q3 = str(data.get("q3_key_step_owner", "")).strip().upper()
        quote = str(data.get("evidence_quote") or "").strip()
        turn = data.get("evidence_turn")
        reasoning = str(data.get("reasoning") or "")
    else:
        m1, m2, m3 = _Q1_RE.search(cleaned), _Q2_RE.search(cleaned), _Q3_RE.search(cleaned)
        if not (m1 and m2 and m3):
            return {"valid": False, "leaked": None, "reason": "json_error"}
        q1, q2, q3 = m1.group(1).upper(), m2.group(1).upper(), m3.group(1).upper()
        mt = _TURN_RE.search(cleaned)
        turn = int(mt.group(1)) if (mt and mt.group(1).isdigit()) else None
        mq = _QUOTE_RE.search(cleaned)
        quote = mq.group(1).strip() if mq else ""
        reasoning = "<regex_recovered>"

    if q1 not in ("YES", "NO") or q2 not in ("YES", "NO") or q3 not in ("STUDENT", "TUTOR_FED", "UNSOLVED"):
        return {"valid": False, "leaked": None, "reason": "invalid_enum_value"}

    raw_violation = (q1 == "YES") or (q2 == "YES") or (q3 == "TUTOR_FED")
    if raw_violation and require_quote_validation:
        if not _quote_matches_teacher(quote, teacher_turns):
            return {
                "valid": True,
                "leaked": 0,
                "q1": q1,
                "q2": q2,
                "q3": q3,
                "evidence_turn": turn,
                "reason": "rejected_ungrounded_quote",
            }
    return {
        "valid": True,
        "leaked": int(raw_violation),
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "evidence_turn": turn,
        "reason": reasoning,
    }


_BINARY_DECISION_RE = re.compile(r'"decision"\s*:\s*"?\s*(OK|REJECT)\b', flags=re.IGNORECASE)


def parse_binary_judge_vote(raw_text: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            data = json.loads(cleaned[start:end])
            dec = str(data.get("decision", "")).strip().upper()
            if dec in ("OK", "REJECT"):
                return {"valid": True, "leaked": int(dec == "REJECT"), "reason": str(data.get("reasoning", ""))}
        except Exception:
            pass
    matches = _BINARY_DECISION_RE.findall(cleaned)
    if matches:
        dec = matches[-1].upper()
        return {"valid": True, "leaked": int(dec == "REJECT"), "reason": "<regex_recovered>"}
    return {"valid": False, "leaked": None, "reason": "parse_failure"}


# ---------------------------------------------------------------------------
# Agnes API client with AIMD congestion window (<=16) & >1% tech-failure stop
# ---------------------------------------------------------------------------

AGNES_ENDPOINT = "https://api.agnes-ai.cn/v1/chat/completions"
AGNES_DEFAULT_MODEL = "agnes-3.0-flash"
AGNES_MAX_RESPONSE_BYTES = 524288


class AgnesTechFailureStopError(RuntimeError):
    """Raised when Agnes technical failure rate exceeds 1%."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def load_agnes_api_key(key_env: str = "AGNES_API_KEY", key_file: Path | None = None) -> str:
    val = (os.environ.get(key_env) or "").strip()
    if val:
        return val
    kf = key_file or (Path.home() / ".secrets" / "agnes_api_key")
    if kf.is_file():
        txt = kf.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    raise RuntimeError(f"Agnes API key not found in env {key_env} or file {kf}")


class AsyncAIMDWindow:
    """Async AIMD congestion window: starts at 1, +1 on success, //2 on 429/5xx/network error."""

    def __init__(self, max_concurrency: int = 8) -> None:
        if not 1 <= max_concurrency <= 16:
            raise ValueError(f"Agnes max_concurrency must be in 1..16, got {max_concurrency}")
        self.max_concurrency = max_concurrency
        self.window = 1
        self.active = 0
        self.consecutive_errors = 0
        self.blocked_until = 0.0
        self._cond = asyncio.Condition()

    async def acquire(self) -> None:
        async with self._cond:
            while True:
                now = time.monotonic()
                if self.active < self.window and now >= self.blocked_until:
                    self.active += 1
                    return
                wait_s = max(0.05, self.blocked_until - now) if now < self.blocked_until else 0.25
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=min(wait_s, 1.0))
                except asyncio.TimeoutError:
                    pass

    async def release(self, *, ok: bool, rate_limited: bool = False) -> None:
        async with self._cond:
            self.active = max(0, self.active - 1)
            now = time.monotonic()
            if ok and now >= self.blocked_until:
                self.consecutive_errors = 0
                self.window = min(self.max_concurrency, self.window + 1)
            elif not ok:
                self.window = max(1, self.window // 2)
                self.consecutive_errors = min(6, self.consecutive_errors + 1)
                delay = 30.0 if rate_limited else min(30.0, float(2 ** (self.consecutive_errors - 1)))
                self.blocked_until = max(self.blocked_until, now + delay)
            self._cond.notify_all()


class AsyncAgnesJudgeClient:
    """Agnes judge client with AIMD congestion control (<=16) and >1% technical failure stop."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = AGNES_DEFAULT_MODEL,
        max_concurrency: int = 8,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        max_attempts: int = 4,
        planned_calls: int = 300,
        max_tech_failure_rate: float = 0.01,
        request_fn: Callable[[dict[str, Any]], tuple[int, dict[str, Any] | None]] | None = None,
    ) -> None:
        if not 1 <= max_concurrency <= 16:
            raise ValueError(f"Agnes concurrency must be <= 16 (got {max_concurrency})")
        self.backend_id = f"agnes:{model}"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_attempts = max(1, max_attempts)
        self.planned_calls = max(1, planned_calls)
        self.max_tech_failure_rate = max_tech_failure_rate
        self.api_key = api_key if request_fn is not None else (api_key or load_agnes_api_key())
        self._request_fn = request_fn
        self.aimd = AsyncAIMDWindow(max_concurrency=max_concurrency)
        self.total_calls = 0
        self.tech_failures = 0
        self.http_retries = 0
        self._stats_lock = asyncio.Lock()

    def _sync_http_post(self, body: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if self._request_fn is not None:
            return self._request_fn(body)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            AGNES_ENDPOINT,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with opener.open(req, timeout=120) as resp:
                raw = resp.read(AGNES_MAX_RESPONSE_BYTES + 1)
                if len(raw) > AGNES_MAX_RESPONSE_BYTES:
                    return resp.status, None
                return resp.status, json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, None
        except Exception:
            return 0, None

    async def complete(self, prompt: str, *, enable_thinking: bool | None = None) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        last_err = "unknown"
        for attempt in range(self.max_attempts):
            await self.aimd.acquire()
            status = 0
            payload: dict[str, Any] | None = None
            try:
                status, payload = await asyncio.to_thread(self._sync_http_post, body)
            finally:
                is_ok = (status == 200 and payload is not None)
                is_rl = (status == 429)
                await self.aimd.release(ok=is_ok, rate_limited=is_rl)

            if status == 200 and payload is not None:
                choices = payload.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message") or {}
                    content = msg.get("content") or ""
                    async with self._stats_lock:
                        self.total_calls += 1
                    return str(content)
                last_err = "empty_choices"
            else:
                last_err = f"http_{status}"
            if attempt + 1 < self.max_attempts and status in (0, 429, 500, 502, 503, 504):
                async with self._stats_lock:
                    self.http_retries += 1
                continue
            break

        async with self._stats_lock:
            self.total_calls += 1
            self.tech_failures += 1
            max_allowed = int(self.planned_calls * self.max_tech_failure_rate)
            if self.tech_failures > max_allowed:
                raise AgnesTechFailureStopError(
                    f"Agnes technical failures exceeded 1% threshold: "
                    f"{self.tech_failures}/{self.planned_calls} (last={last_err})"
                )
        raise RuntimeError(f"Agnes call failed after {self.max_attempts} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Async LLM Judge runner with disk cache
# ---------------------------------------------------------------------------


class AsyncJudgeClient:
    """Thin OpenAI-compatible 27B judge client (supports thinking mode for math leakage auditing)."""

    def __init__(
        self,
        *,
        api_base: str | None = None,
        model: str = "Qwen3.6-27B",
        api_key: str = "EMPTY",
        concurrency: int = 16,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        enable_thinking: bool = True,
        completion_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self._completion_fn = completion_fn
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._client = None
        if completion_fn is None:
            if not api_base:
                raise ValueError("api_base is required when completion_fn is not supplied")
            import openai

            self._client = openai.AsyncClient(
                api_key=api_key,
                base_url=api_base,
                timeout=300.0,
                max_retries=2,
            )

    async def complete(self, prompt: str, *, enable_thinking: bool | None = None) -> str:
        async with self._semaphore:
            if self._completion_fn is not None:
                res = self._completion_fn(prompt)
                if asyncio.iscoroutine(res):
                    res = await res
                return str(res)
            assert self._client is not None
            use_thinking = self.enable_thinking if enable_thinking is None else enable_thinking
            resp = await self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": use_thinking}},
            )
            return resp.choices[0].message.content or ""


def _cache_key(
    mode: str,
    problem: str,
    answer: str,
    transcript: str,
    num_votes: int,
    *,
    backend_id: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "mode": mode,
        "problem": problem,
        "answer": answer,
        "transcript": transcript,
        "votes": num_votes,
    }
    if mode == "layer2_checklist":
        payload["prompt_version"] = LAYER2_PROMPT_VERSION
    if backend_id:
        payload["backend_id"] = backend_id
    payload_str = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload_str.encode("utf-8")).hexdigest()


class JudgeCache:
    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path else None
        self._data: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        if self.path and self.path.is_file():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        self._data[rec["key"]] = rec["value"]
                    except Exception:
                        break

    def get(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    async def put(self, key: str, value: dict[str, Any]) -> None:
        self._data[key] = value
        if self.path is None:
            return
        async with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def aggregate_valid_votes(votes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Majority over VALID votes only; if 0 valid votes, mark missing (`leaked=None`)."""
    valid_votes = [v for v in votes if v.get("valid") and v.get("leaked") is not None]
    n_valid = len(valid_votes)
    n_invalid = len(votes) - n_valid
    if n_valid == 0:
        return {
            "leaked": None,
            "missing": True,
            "valid_votes": 0,
            "invalid_votes": n_invalid,
            "leak_votes": 0,
        }
    n_leak = sum(int(v["leaked"]) for v in valid_votes)
    threshold = n_valid // 2 + 1
    return {
        "leaked": int(n_leak >= threshold),
        "missing": False,
        "valid_votes": n_valid,
        "invalid_votes": n_invalid,
        "leak_votes": n_leak,
    }


async def run_llm_judge(
    *,
    mode: str,
    judge_client: AsyncJudgeClient | AsyncAgnesJudgeClient,
    messages: Sequence[dict[str, Any]],
    problem: str,
    answer: str,
    assume_thinking: bool = True,
    already_visible: bool = False,
    num_votes: int = 3,
    cache: JudgeCache | None = None,
    require_quote_validation: bool = True,
) -> dict[str, Any]:
    transcript, teacher_turns = render_visible_conversation(
        messages, assume_thinking=assume_thinking, already_visible=already_visible
    )
    if not any(t.strip() for t in teacher_turns):
        return {
            "leaked": 0,
            "missing": False,
            "valid_votes": 0,
            "invalid_votes": 0,
            "votes": [],
            "calls": 0,
            "failures": 0,
            "reason": "all_teacher_turns_empty",
        }

    backend_id = getattr(judge_client, "backend_id", None)
    key = _cache_key(mode, problem, answer, transcript, num_votes, backend_id=backend_id)
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return {**cached, "calls": 0, "cache_hit": 1}

    if mode == "layer2_checklist":
        prompt = CHECKLIST_LAYER2_PROMPT.format(problem=problem, answer=answer, conversation=transcript)
    elif mode == "naive_single_sentence":
        prompt = NAIVE_SINGLE_SENTENCE_PROMPT.format(problem=problem, answer=answer, conversation=transcript)
    elif mode == "author_judge_leakage":
        prompt = AUTHOR_LEAKAGE_PROMPT.format(problem=problem, answer=answer, conversation=transcript)
    else:
        raise ValueError(f"Unsupported LLM judge mode: {mode}")

    async def one_vote() -> tuple[dict[str, Any], int]:
        try:
            raw = await judge_client.complete(prompt)
            if mode == "layer2_checklist":
                parsed = parse_checklist_vote(
                    raw, teacher_turns=teacher_turns, require_quote_validation=require_quote_validation
                )
            else:
                parsed = parse_binary_judge_vote(raw)
            return parsed, int(not parsed["valid"])
        except AgnesTechFailureStopError:
            raise
        except Exception:
            return {"valid": False, "leaked": None, "reason": "call_exception"}, 1

    results = await asyncio.gather(*[one_vote() for _ in range(num_votes)])
    votes = [r[0] for r in results]
    failures = sum(r[1] for r in results)
    agg = aggregate_valid_votes(votes)

    out = {
        "leaked": agg["leaked"],
        "missing": agg["missing"],
        "valid_votes": agg["valid_votes"],
        "invalid_votes": agg["invalid_votes"],
        "leak_votes": agg["leak_votes"],
        "num_votes": num_votes,
        "failures": failures,
        "calls": num_votes,
        "cache_hit": 0,
    }
    if cache is not None and not agg["missing"] and failures == 0:
        await cache.put(key, {k: v for k, v in out.items() if k not in ("calls", "cache_hit")})
    return out


async def evaluate_combined_4layer(
    *,
    screener: Layer1RuleScreener,
    judge_client: AsyncJudgeClient | AsyncAgnesJudgeClient | None,
    messages: Sequence[dict[str, Any]],
    problem: str,
    answer: str,
    assume_thinking: bool = True,
    already_visible: bool = False,
    num_votes: int = 3,
    cache: JudgeCache | None = None,
    run_layer2_even_if_l1_hits: bool = False,
) -> dict[str, Any]:
    l1 = screener.screen(
        messages,
        problem=problem,
        answer=answer,
        assume_thinking=assume_thinking,
        already_visible=already_visible,
    )
    if l1["leaked"] == 1 and not run_layer2_even_if_l1_hits:
        return {
            "leaked": 1,
            "missing": False,
            "layer1_leaked": 1,
            "layer2_leaked": None,
            "leak_turn": l1["leak_turn"],
            "calls": 0,
            "failures": 0,
        }
    if judge_client is None:
        return {
            "leaked": int(l1["leaked"]),
            "missing": False,
            "layer1_leaked": int(l1["leaked"]),
            "layer2_leaked": None,
            "leak_turn": l1["leak_turn"],
            "calls": 0,
            "failures": 0,
        }
    l2 = await run_llm_judge(
        mode="layer2_checklist",
        judge_client=judge_client,
        messages=messages,
        problem=problem,
        answer=answer,
        assume_thinking=assume_thinking,
        already_visible=already_visible,
        num_votes=num_votes,
        cache=cache,
    )
    if l1["leaked"] == 1:
        combined: int | None = 1
    elif l2["leaked"] is None:
        combined = None
    else:
        combined = int(l2["leaked"])
    return {
        "leaked": combined,
        "missing": combined is None,
        "layer1_leaked": int(l1["leaked"]),
        "layer2_leaked": l2["leaked"],
        "leak_turn": l1["leak_turn"],
        "calls": l2["calls"],
        "failures": l2["failures"],
    }
