"""Strict anti-leakage guards, v2 two-part parsing, and message builders.

Enforces stop condition #2 from T-093:
  - Teacher MUST NOT see any homework problem, homework solution, homework answer,
    or student homework attempt.
  - Student MUST NOT see teacher <diagnosis> or any <think>...</think> text.
All checks inspect the FINAL serialized messages list, not just field names.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Optional, Sequence

from .constants import (
    BASELINE_ARM,
    FORBIDDEN_PATH_TOKENS,
    MIN_EXPLANATION_TOKEN_CAP,
    STUDENT_EXAMPLE_SYSTEM_PROMPT,
    STUDENT_HOMEWORK_SYSTEM_PROMPT,
    TEACHER_NOTE_HEADER,
    TEACHER_PROMPT_TEMPLATE_V2,
)

_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_DIAG_OPEN_RE = re.compile(r"<diagnosis>", re.IGNORECASE)
_DIAG_CLOSE_RE = re.compile(r"</diagnosis>", re.IGNORECASE)
_EXPL_OPEN_RE = re.compile(r"<explanation>", re.IGNORECASE)
_EXPL_CLOSE_RE = re.compile(r"</explanation>", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:/\-]{1,96}$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+")


class IsolationViolationError(RuntimeError):
    """Raised immediately on any teacher/student/test-set isolation violation."""


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", str(text or "")).strip()


def assert_not_test_set_path(path: Any) -> None:
    s = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in s:
            raise IsolationViolationError(f"forbidden test-set token {tok!r} in path/id")


def assert_paths_safe(paths: Iterable[Any]) -> None:
    for p in paths:
        assert_not_test_set_path(p)


def assert_no_text_leak(
    obj: Any,
    *,
    allow_labels: Iterable[str] = (),
    forbidden_texts: Iterable[str] = (),
    _path: str = "root",
) -> None:
    """Ensure summaries/reports carry only ids, labels, numbers, and counts."""
    allowed = frozenset(str(x) for x in allow_labels)
    forbidden = tuple(_norm_ws(x) for x in forbidden_texts if len(_norm_ws(x)) >= 12)
    stack: list[tuple[Any, str]] = [(obj, _path)]
    while stack:
        cur, path = stack.pop()
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                stack.append((v, f"{path}.{k}"))
        elif isinstance(cur, (list, tuple)):
            for i, v in enumerate(cur):
                stack.append((v, f"{path}[{i}]"))
        elif isinstance(cur, str):
            norm = _norm_ws(cur)
            if not norm:
                continue
            for ft in forbidden:
                if ft in norm:
                    raise IsolationViolationError(f"forbidden text leaked in summary at {path}")
            if cur in allowed or _SAFE_TOKEN_RE.match(cur):
                continue
            raise IsolationViolationError(f"free-form prose rejected in summary at {path}")


def strip_thinking(
    raw_content: Optional[str],
    *,
    reasoning_content: Optional[str] = None,
) -> tuple[str, str, bool]:
    """Separate (visible_text, thinking_text, unterminated_thinking).

    Handles both vLLM ``reasoning_content`` and inline ``<think>...</think>``.
    """
    raw = str(raw_content or "")
    rc = str(reasoning_content or "").strip()
    thinking_parts: list[str] = []
    if rc:
        thinking_parts.append(rc)

    has_open = bool(_THINK_OPEN_RE.search(raw))
    has_close = bool(_THINK_CLOSE_RE.search(raw))
    if has_open and not has_close:
        idx = _THINK_OPEN_RE.search(raw).start()
        thinking_parts.append(raw[idx + len("<think>") :].strip())
        visible = raw[:idx].strip()
        return visible, "\n".join(p for p in thinking_parts if p), True
    if has_close and not has_open:
        m_close = _THINK_CLOSE_RE.search(raw)
        thinking_parts.append(raw[: m_close.start()].strip())
        visible = raw[m_close.end() :].strip()
        if _THINK_OPEN_RE.search(visible) or _THINK_CLOSE_RE.search(visible):
            return "", "\n".join(p for p in thinking_parts if p), True
        return visible, "\n".join(p for p in thinking_parts if p), False

    for m in _THINK_BLOCK_RE.finditer(raw):
        inner = m.group(0)[len("<think>") : -len("</think>")].strip()
        if inner:
            thinking_parts.append(inner)
    visible = _THINK_BLOCK_RE.sub("", raw).strip()
    if _THINK_OPEN_RE.search(visible) or _THINK_CLOSE_RE.search(visible):
        return "", "\n".join(p for p in thinking_parts if p), True
    return visible, "\n".join(p for p in thinking_parts if p), False


LENGTH_HINT_SENTENCE_TEMPLATE = (
    "Keep the explanation under {W} words. Be brief: one or two sentences for each of the four points."
)


def explanation_token_cap(ref_visible_tokens: int) -> int:
    """v2 length cap: max(250, floor(ref_visible_tokens / 2))."""
    if ref_visible_tokens < 0:
        raise ValueError("ref_visible_tokens must be >= 0")
    return max(MIN_EXPLANATION_TOKEN_CAP, int(ref_visible_tokens) // 2)


def explanation_token_cap_for_mode(ref_visible_tokens: int, *, cap_mode: str = "default") -> int:
    """Item 71 cap modes:
      - default: max(250, floor(ref_visible_tokens / 2))
      - fallback_1x: max(400, ref_visible_tokens)
    """
    n = int(ref_visible_tokens)
    if n < 0:
        raise ValueError("ref_visible_tokens must be >= 0")
    mode = str(cap_mode or "default").strip().lower()
    if mode == "default":
        return max(MIN_EXPLANATION_TOKEN_CAP, n // 2)
    if mode == "fallback_1x":
        return max(400, n)
    raise ValueError(f"unsupported cap_mode={cap_mode!r}; expected 'default' or 'fallback_1x'")


def explanation_word_hint(token_cap: int) -> int:
    """Item 71: W = floor(0.6 * N) = (3 * N) // 5."""
    c = int(token_cap)
    if c < 0:
        raise ValueError("token_cap must be >= 0")
    return (3 * c) // 5


def format_wrong_attempts_block(attempts: Sequence[Mapping[str, Any]]) -> str:
    """Format 1-3 genuine student wrong attempts for teacher prompt."""
    if not attempts:
        raise ValueError("teacher prompt requires at least one genuine wrong attempt")
    blocks: list[str] = []
    for idx, att in enumerate(attempts, start=1):
        text = str(att.get("text") or "").strip()
        if not text:
            raise ValueError(f"selected wrong attempt {idx} has empty text")
        blocks.append(f"Attempt {idx}:\n{text}")
    return "\n\n".join(blocks)


def render_teacher_prompt_v2(
    *,
    example_problem: str,
    ref_solution_visible: str,
    wrong_attempts: Sequence[Mapping[str, Any]],
    length_hint_words: Optional[int] = None,
) -> str:
    """Render exact v2 teacher prompt with optional item 71 single-sentence length hint."""
    ex = str(example_problem or "").strip()
    sol = str(ref_solution_visible or "").strip()
    if not ex or not sol:
        raise ValueError("example_problem and ref_solution_visible must be non-empty")
    if _THINK_OPEN_RE.search(sol) or _THINK_CLOSE_RE.search(sol):
        raise IsolationViolationError("ref_solution_visible passed to teacher contains thinking tags")
    attempts_block = format_wrong_attempts_block(wrong_attempts)
    for marker in ("{solution}", "{attempts}"):
        if marker in ex:
            raise ValueError(f"example_problem contains unexpected placeholder {marker}")
    if "{attempts}" in sol:
        raise ValueError("ref_solution_visible contains unexpected placeholder {attempts}")
    tmpl = TEACHER_PROMPT_TEMPLATE_V2
    if length_hint_words is not None:
        w = int(length_hint_words)
        if w <= 0:
            raise ValueError(f"length_hint_words must be > 0, got {w}")
        anchor = "Do not repeat the rest of the solution. Do not write another problem.\n</explanation>"
        assert anchor in tmpl, "missing <explanation> anchor in TEACHER_PROMPT_TEMPLATE_V2"
        hint = LENGTH_HINT_SENTENCE_TEMPLATE.format(W=w)
        tmpl = tmpl.replace(
            anchor,
            f"Do not repeat the rest of the solution. Do not write another problem.\n{hint}\n</explanation>",
            1,
        )
    return (
        tmpl
        .replace("{example}", ex)
        .replace("{solution}", sol)
        .replace("{attempts}", attempts_block)
    )


def build_teacher_messages(
    *,
    example_problem: str,
    ref_solution_visible: str,
    wrong_attempts: Sequence[Mapping[str, Any]],
    length_hint_words: Optional[int] = None,
) -> list[dict[str, str]]:
    """Build final teacher messages (single user turn, v2 exact prompt)."""
    content = render_teacher_prompt_v2(
        example_problem=example_problem,
        ref_solution_visible=ref_solution_visible,
        wrong_attempts=wrong_attempts,
        length_hint_words=length_hint_words,
    )
    return [{"role": "user", "content": content}]


def _collect_final_messages_text(messages: Sequence[Mapping[str, Any]]) -> str:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        raise IsolationViolationError("messages must be a sequence of role/content mappings")
    parts: list[str] = []
    for m in messages:
        if not isinstance(m, Mapping):
            raise IsolationViolationError("each message must be a mapping")
        for k, v in m.items():
            if k not in ("role", "content"):
                raise IsolationViolationError(f"unexpected message key {k!r} in final payload")
            if not isinstance(v, str):
                raise IsolationViolationError(f"non-string message value for key {k!r}")
        parts.append(str(m.get("content") or ""))
    return "\n".join(parts)


def assert_teacher_isolation(
    messages: Sequence[Mapping[str, Any]],
    *,
    expected_example: str,
    expected_ref_solution: str,
    expected_wrong_attempts: Sequence[Mapping[str, Any]],
    forbidden_homework_texts: Iterable[str] = (),
    forbidden_homework_answers: Iterable[str] = (),
    length_hint_words: Optional[int] = None,
) -> None:
    """Verify the FINAL teacher messages payload leaks zero homework info."""
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise IsolationViolationError("teacher messages must be exactly one user message")
    joined = _collect_final_messages_text(messages)
    expected_content = render_teacher_prompt_v2(
        example_problem=expected_example,
        ref_solution_visible=expected_ref_solution,
        wrong_attempts=expected_wrong_attempts,
        length_hint_words=length_hint_words,
    )
    if joined != expected_content:
        raise IsolationViolationError("teacher final message does not match exact v2 template")

    norm_joined = _norm_ws(joined)
    norm_allowed = _norm_ws(
        " ".join(
            [
                str(expected_example or ""),
                str(expected_ref_solution or ""),
                " ".join(str(a.get("text") or "") for a in expected_wrong_attempts),
            ]
        )
    )
    for ft in forbidden_homework_texts:
        nft = _norm_ws(ft)
        if not nft:
            continue
        if len(nft) >= 12 and nft in norm_joined:
            raise IsolationViolationError("teacher final message contains forbidden homework text")
    for fa in forbidden_homework_answers:
        nfa = _norm_ws(fa)
        # Check long/unique non-trivial homework answers that don't already appear in allowed example inputs
        if len(nfa) >= 6 and nfa not in norm_allowed and nfa in norm_joined:
            raise IsolationViolationError("teacher final message contains forbidden homework answer")


def parse_teacher_two_part(
    raw_content: Optional[str],
    *,
    reasoning_content: Optional[str] = None,
) -> dict[str, Any]:
    """Strictly parse v2 teacher output into exactly <diagnosis> and <explanation>.

    Returns dict with keys:
      ok, reasons, diagnosis, explanation, unexpected_thinking, has_reasoning_content,
      sft_target
    """
    reasons: list[str] = []
    raw = str(raw_content or "")
    has_reasoning = bool(str(reasoning_content or "").strip())
    has_think_tag = bool(_THINK_OPEN_RE.search(raw) or _THINK_CLOSE_RE.search(raw))
    if has_reasoning:
        reasons.append("unexpected_reasoning_content")
    if has_think_tag:
        reasons.append("unexpected_thinking_tag")
    if not raw.strip():
        reasons.append("empty_output")
        return {
            "ok": False,
            "reasons": reasons,
            "diagnosis": "",
            "explanation": "",
            "unexpected_thinking": has_think_tag,
            "has_reasoning_content": has_reasoning,
            "sft_target": "",
        }

    # Reject duplicated tags
    diag_opens = list(_DIAG_OPEN_RE.finditer(raw))
    diag_closes = list(_DIAG_CLOSE_RE.finditer(raw))
    expl_opens = list(_EXPL_OPEN_RE.finditer(raw))
    expl_closes = list(_EXPL_CLOSE_RE.finditer(raw))

    if len(diag_opens) == 0 or len(diag_closes) == 0:
        reasons.append("missing_diagnosis_tag")
    elif len(diag_opens) != 1 or len(diag_closes) != 1:
        reasons.append("duplicate_diagnosis_tag")

    if len(expl_opens) == 0 or len(expl_closes) == 0:
        reasons.append("missing_explanation_tag")
    elif len(expl_opens) != 1 or len(expl_closes) != 1:
        reasons.append("duplicate_explanation_tag")

    diagnosis = ""
    explanation = ""
    if (
        len(diag_opens) == 1
        and len(diag_closes) == 1
        and len(expl_opens) == 1
        and len(expl_closes) == 1
    ):
        d_start, d_inner_start = diag_opens[0].start(), diag_opens[0].end()
        d_inner_end, d_end = diag_closes[0].start(), diag_closes[0].end()
        e_start, e_inner_start = expl_opens[0].start(), expl_opens[0].end()
        e_inner_end, e_end = expl_closes[0].start(), expl_closes[0].end()
        if not (d_start < d_inner_start <= d_inner_end < d_end <= e_start < e_inner_start <= e_inner_end < e_end):
            reasons.append("invalid_tag_order_or_nesting")
        else:
            diagnosis = raw[d_inner_start:d_inner_end].strip()
            explanation = raw[e_inner_start:e_inner_end].strip()
            if not diagnosis:
                reasons.append("empty_diagnosis")
            if not explanation:
                reasons.append("empty_explanation")
            if _THINK_OPEN_RE.search(explanation) or _THINK_CLOSE_RE.search(explanation):
                reasons.append("thinking_in_explanation")
            if _DIAG_OPEN_RE.search(explanation) or _DIAG_CLOSE_RE.search(explanation):
                reasons.append("diagnosis_tag_in_explanation")
            if _EXPL_OPEN_RE.search(diagnosis) or _EXPL_CLOSE_RE.search(diagnosis):
                reasons.append("explanation_tag_in_diagnosis")
            # Reject substantial stray prose outside the two tags
            prefix = raw[:d_start].strip()
            middle = raw[d_end:e_start].strip()
            suffix = raw[e_end:].strip()
            if prefix or middle or suffix:
                reasons.append("extra_text_outside_tags")

    sft_target = (
        f"<diagnosis>\n{diagnosis}\n</diagnosis>\n<explanation>\n{explanation}\n</explanation>"
        if (diagnosis and explanation and not reasons)
        else ""
    )
    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "diagnosis": diagnosis,
        "explanation": explanation,
        "unexpected_thinking": has_think_tag or has_reasoning,
        "has_reasoning_content": has_reasoning,
        "sft_target": sft_target,
    }


def validate_teacher_candidate(
    *,
    raw_content: Optional[str],
    ref_visible_tokens: Optional[int],
    count_tokens_fn: Any,
    reasoning_content: Optional[str] = None,
    technical_failure: bool = False,
    token_cap_override: Optional[int] = None,
) -> dict[str, Any]:
    """Validate a v2 teacher candidate.

    Explicitly enforces:
      - No technical failure
      - Exact <diagnosis> and <explanation> tags, both non-empty, no thinking
      - explanation token count <= max(250, floor(ref_visible_tokens / 2))
    Explicitly does NOT check:
      - full-solution rewrite, step preservation, 1.5x cap, or boxed final answer.
    """
    if technical_failure:
        return {
            "valid": False,
            "reasons": ["technical_failure"],
            "diagnosis": "",
            "explanation": "",
            "explanation_tokens": None,
            "token_cap": None,
            "sft_target": "",
            "technical_failure": True,
        }
    parsed = parse_teacher_two_part(raw_content, reasoning_content=reasoning_content)
    reasons = list(parsed["reasons"])
    exp_tokens: Optional[int] = None
    cap: Optional[int] = None
    if token_cap_override is not None:
        if int(token_cap_override) < 0:
            reasons.append("ref_token_count_unavailable")
        else:
            cap = int(token_cap_override)
    elif ref_visible_tokens is None or int(ref_visible_tokens) < 0:
        reasons.append("ref_token_count_unavailable")
    else:
        cap = explanation_token_cap(int(ref_visible_tokens))
    tok_failed = False
    if parsed["explanation"]:
        try:
            exp_tokens = int(count_tokens_fn(parsed["explanation"]))
        except Exception:
            reasons.append("explanation_token_count_unavailable")
            tok_failed = True
        else:
            if cap is not None and exp_tokens > cap:
                reasons.append("explanation_too_long")
    valid = len(reasons) == 0
    return {
        "valid": valid,
        "reasons": reasons,
        "diagnosis": parsed["diagnosis"],
        "explanation": parsed["explanation"],
        "explanation_tokens": exp_tokens,
        "token_cap": cap,
        "sft_target": parsed["sft_target"] if valid else "",
        "technical_failure": tok_failed,
    }


def build_student_example_messages(example_problem: str) -> list[dict[str, str]]:
    """Student independent example attempt messages (16 attempts, no solution, no homework)."""
    ex = str(example_problem or "").strip()
    if not ex:
        raise ValueError("example_problem must be non-empty")
    return [
        {"role": "system", "content": STUDENT_EXAMPLE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Problem:\n{ex}"},
    ]


def build_student_homework_messages(
    *,
    example_problem: str,
    ref_solution_visible: str,
    homework_problem: str,
    explanation: Optional[str] = None,
) -> list[dict[str, str]]:
    """Build exact student-facing homework prompt.

    Baseline (explanation=None):
      EXAMPLE + COMPLETE SOLUTION + NEW HOMEWORK PROBLEM
    With teacher note (explanation=<str>):
      EXACT SAME EXAMPLE + EXACT SAME COMPLETE SOLUTION
      + "Teacher's note on your mistakes\\n{explanation}\\n"
      + NEW HOMEWORK PROBLEM
    """
    ex = str(example_problem or "").strip()
    sol = str(ref_solution_visible or "").strip()
    hw = str(homework_problem or "").strip()
    if not ex or not sol or not hw:
        raise ValueError("example_problem, ref_solution_visible, and homework_problem must be non-empty")
    if _THINK_OPEN_RE.search(sol) or _THINK_CLOSE_RE.search(sol):
        raise IsolationViolationError("ref_solution_visible for student contains thinking tags")

    parts = [
        f"Example Problem:\n{ex}",
        f"Complete Solution:\n{sol}",
    ]
    if explanation is not None:
        exp = str(explanation).strip()
        if not exp:
            raise ValueError("explanation must be non-empty when provided")
        if _DIAG_OPEN_RE.search(exp) or _DIAG_CLOSE_RE.search(exp):
            raise IsolationViolationError("student explanation contains <diagnosis> tag")
        if _THINK_OPEN_RE.search(exp) or _THINK_CLOSE_RE.search(exp):
            raise IsolationViolationError("student explanation contains <think> tag")
        if _EXPL_OPEN_RE.search(exp) or _EXPL_CLOSE_RE.search(exp):
            raise IsolationViolationError("student explanation contains raw <explanation> tag")
        parts.append(f"{TEACHER_NOTE_HEADER}\n{exp}")
    parts.append(f"New Homework Problem:\n{hw}")
    return [
        {"role": "system", "content": STUDENT_HOMEWORK_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def assert_student_isolation(
    messages: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    example_problem: str,
    ref_solution_visible: str,
    homework_problem: str,
    explanation: Optional[str] = None,
    forbidden_diagnosis: Optional[str] = None,
    forbidden_thinking: Optional[str] = None,
    forbidden_homework_solution: Optional[str] = None,
    forbidden_homework_answer: Optional[str] = None,
) -> None:
    """Verify the FINAL student messages payload leaks ZERO diagnosis, thinking, or hw key."""
    if len(messages) != 2 or messages[0].get("role") != "system" or messages[1].get("role") != "user":
        raise IsolationViolationError("student messages must be [system, user]")
    joined = _collect_final_messages_text(messages)

    # Exact structural equality check against baseline / note template
    expected = build_student_homework_messages(
        example_problem=example_problem,
        ref_solution_visible=ref_solution_visible,
        homework_problem=homework_problem,
        explanation=None if arm == BASELINE_ARM else explanation,
    )
    if [dict(m) for m in messages] != expected:
        raise IsolationViolationError("student final messages do not match locked template")

    if arm == BASELINE_ARM and TEACHER_NOTE_HEADER in joined:
        raise IsolationViolationError("baseline student message must not include teacher note header")

    if arm != BASELINE_ARM:
        baseline = build_student_homework_messages(
            example_problem=example_problem,
            ref_solution_visible=ref_solution_visible,
            homework_problem=homework_problem,
            explanation=None,
        )
        note_block = f"\n\n{TEACHER_NOTE_HEADER}\n{str(explanation).strip()}"
        reconstructed = messages[1]["content"].replace(note_block, "", 1)
        if reconstructed != baseline[1]["content"]:
            raise IsolationViolationError("student message differs from baseline outside teacher note")

    # Tag bans
    for pat, label in (
        (_THINK_OPEN_RE, "<think>"),
        (_THINK_CLOSE_RE, "</think>"),
        (_DIAG_OPEN_RE, "<diagnosis>"),
        (_DIAG_CLOSE_RE, "</diagnosis>"),
        (_EXPL_OPEN_RE, "<explanation>"),
        (_EXPL_CLOSE_RE, "</explanation>"),
    ):
        if pat.search(joined):
            raise IsolationViolationError(f"student final message contains forbidden tag {label}")

    norm_joined = _norm_ws(joined)
    norm_base_allowed = _norm_ws(f"{example_problem} {ref_solution_visible} {homework_problem}")

    # Diagnosis text leak check (whole block AND unique diagnosis sentences)
    if forbidden_diagnosis:
        nd = _norm_ws(forbidden_diagnosis)
        if nd and len(nd) >= 8 and nd not in norm_base_allowed and nd in norm_joined:
            raise IsolationViolationError("student final message contains teacher diagnosis text")
        for sent in _SENTENCE_SPLIT_RE.split(str(forbidden_diagnosis)):
            ns = _norm_ws(sent)
            if len(ns) >= 18 and ns not in norm_base_allowed and ns in norm_joined:
                raise IsolationViolationError("student final message contains a teacher diagnosis sentence")

    # Thinking text leak check
    if forbidden_thinking:
        nt = _norm_ws(forbidden_thinking)
        if nt and len(nt) >= 8 and nt not in norm_base_allowed and nt in norm_joined:
            raise IsolationViolationError("student final message contains teacher thinking text")
        for sent in _SENTENCE_SPLIT_RE.split(str(forbidden_thinking)):
            ns = _norm_ws(sent)
            if len(ns) >= 18 and ns not in norm_base_allowed and ns in norm_joined:
                raise IsolationViolationError("student final message contains a teacher thinking sentence")

    # Homework solution / answer leak check
    if forbidden_homework_solution:
        nhs = _norm_ws(forbidden_homework_solution)
        if len(nhs) >= 12 and nhs not in norm_base_allowed and nhs in norm_joined:
            raise IsolationViolationError("student final message contains homework solution")
    if forbidden_homework_answer:
        nha = _norm_ws(forbidden_homework_answer)
        if len(nha) >= 6 and nha not in norm_base_allowed and nha in norm_joined:
            raise IsolationViolationError("student final message contains homework gold answer")
