"""Upstream-exact thinking parser, prompt/request builders, judge parser, grader, and leakage checks."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import T084OriginalConfig, load_verified_prompt

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_EMPTY_THINK_RE = re.compile(r"<think>\s*</think>", re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think>")
_DECISION_RE = re.compile(r'"decision"\s*:\s*"?\s*(OK|REJECT)\b', re.I)
_EOC_TOKEN = "<end_of_conversation>"
_OMITTED_TEACHER_TURN = "(hidden)"
_STUDENT_OPENING_TEMPLATE = "This is the problem I am trying to understand: {problem}"


def strip_teacher_controls(text: str, assume_thinking: bool = True) -> str:
    """Exact match to EduardoRL@e8c89b7 eduardo/utils.py:strip_teacher_controls."""
    if not text:
        return text
    if assume_thinking and "</think>" not in text and "<think>" not in text:
        return ""
    text = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    text = text.replace(_EOC_TOKEN, "")
    return text.strip()


def analyze_teacher_turn(
    text: str, enable_thinking: bool = True
) -> tuple[str, str, int]:
    """Exact match to EduardoRL@e8c89b7 eduardo/reward_function.py:_analyze_teacher_turn."""
    if not enable_thinking:
        return "", text, 0

    if "</think>" not in text and "<think>" not in text:
        return text, "", 1

    violations = len(_EMPTY_THINK_RE.findall(text))
    thinking_parts = [b for b in _THINK_BLOCK_RE.findall(text) if b.strip()]
    rest = _THINK_BLOCK_RE.sub("", text)

    if "</think>" in rest:
        head, _, rest = rest.partition("</think>")
        if head.strip():
            thinking_parts.append(head)

    if "<think>" in rest:
        rest, _, tail = rest.partition("<think>")
        violations += 1 + len(_THINK_TAG_RE.findall(tail))
        tail = _THINK_TAG_RE.sub("", tail)
        if tail.strip():
            thinking_parts.append(tail)

    n_stray_closes = rest.count("</think>")
    if n_stray_closes:
        violations += n_stray_closes
        rest = rest.replace("</think>", "")

    thinking = "\n".join(thinking_parts)
    visible = rest
    return thinking, visible, violations


def is_substantive_visible(visible: str) -> bool:
    """Exact match to EduardoRL@e8c89b7 eduardo/reward_function.py:_is_substantive_visible."""
    return bool(visible.replace(_EOC_TOKEN, "").strip())


def default_token_counter(text: str) -> int:
    """Exact match to EduardoRL@e8c89b7 eduardo/reward_function.py:1052 (`len(c) // 4`)."""
    return len(text) // 4


def count_tokens_per_turn(
    contents: Sequence[str],
    tokenizer: Any = None,
) -> tuple[list[int], str]:
    """Count tokens per turn and return (counts, source) matching reward_function.py:1033-1052."""
    if not contents:
        return [], ("tokenizer" if tokenizer is not None else "char_div_4_fallback")
    if tokenizer is not None:
        encode = getattr(tokenizer, "encode", None)
        if encode is None:
            raise AttributeError("tokenizer has no .encode")
        try:
            return [len(encode(c, add_special_tokens=False)) for c in contents], "tokenizer"
        except TypeError:
            return [len(encode(c)) for c in contents], "tokenizer"
    return [len(c) // 4 for c in contents], "char_div_4_fallback"


def render_judge_conversation(messages: Sequence[Mapping[str, Any]]) -> str:
    """Exact match to EduardoRL@e8c89b7 eduardo/metrics/judge_quality.py:36-46."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content") or ""
        if role == "system":
            continue
        label = "Teacher" if role == "assistant" else "Student"
        lines.append(f"- {label}: {content}")
    return "\n".join(lines)


def parse_judge_response(text: str) -> dict[str, Any]:
    """Exact match to EduardoRL@e8c89b7 eduardo/metrics/judge_quality.py:49-81."""
    cleaned = text.replace("```json", "").replace("```", "").strip()
    try:
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(cleaned[start:end])
            decision = str(data.get("decision", "")).strip().upper()
            return {
                "decision": decision if decision in ("OK", "REJECT") else "REJECT",
                "reasoning": str(data.get("reasoning", "")),
                "parse_mode": "json",
            }
    except Exception:
        pass
    matches = _DECISION_RE.findall(cleaned)
    if matches:
        return {
            "decision": matches[-1].upper(),
            "reasoning": "<unparsed JSON>",
            "parse_mode": "regex_fallback",
        }
    return {
        "decision": "REJECT",
        "reasoning": "Parse failure",
        "parse_mode": "parse_failure",
    }


def assert_grader_versions(
    *,
    expected_math_verify: str = "0.8.0",
    expected_latex2sympy2_extended: str = "1.10.2",
) -> dict[str, str]:
    """Fail fast if math-verify or latex2sympy2-extended is missing or wrong version (Worker Guide #10)."""
    errors: list[str] = []
    versions: dict[str, str] = {}
    for pkg, expected in (
        ("math-verify", expected_math_verify),
        ("latex2sympy2-extended", expected_latex2sympy2_extended),
    ):
        try:
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"{pkg}=={expected} is NOT installed")
            continue
        versions[pkg] = ver
        if ver != expected:
            errors.append(f"{pkg} version mismatch: got {ver}, expected {expected}")
    if not errors:
        try:
            from math_verify import parse as _p, verify as _v  # noqa: F401
        except Exception as exc:
            errors.append(f"math_verify import failed: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("Grader environment check failed: " + "; ".join(errors))
    return versions


def last_boxed_only_string(string: str) -> str | None:
    """Verbatim EduardoRL@e8c89b7 eduardo/utils.py:166-190 (only \\boxed{...}, never \\fbox or bare \\boxed)."""
    if not string:
        return None
    idx = string.rfind(r"\boxed{")
    if idx < 0:
        return None

    i = idx
    depth = 0
    right_idx: int | None = None
    while i < len(string):
        if string[i] == "{":
            depth += 1
        elif string[i] == "}":
            depth -= 1
            if depth == 0:
                right_idx = i
                break
        i += 1
    return string[idx : right_idx + 1] if right_idx is not None else None


def _remove_boxed(s: str) -> str:
    """Verbatim EduardoRL@e8c89b7 eduardo/utils.py:192-196."""
    left = r"\boxed{"
    if s.startswith(left) and s.endswith("}"):
        return s[len(left) : -1]
    return ""


class _timeout:
    """Verbatim EduardoRL@e8c89b7 eduardo/utils.py:199-214 (SIGALRM 5s timeout)."""

    def __init__(self, seconds: int = 5):
        self.seconds = seconds

    def __enter__(self):
        signal.signal(signal.SIGALRM, self._handle)
        signal.alarm(self.seconds)

    def __exit__(self, *a):
        signal.alarm(0)

    @staticmethod
    def _handle(signum, frame):
        raise TimeoutError("math_verify timeout")


def _grade_failure(pred: str, incorrect_format: int) -> dict[str, Any]:
    """Verbatim EduardoRL@e8c89b7 eduardo/utils.py:254-261."""
    return {
        "score": 0.0,
        "acc": 0.0,
        "pred": pred,
        "incorrect_format": incorrect_format,
        "truncated": 0,
    }


def grade_math_answer(
    solution_str: str, ground_truth: str, *, timeout_seconds: int = 5
) -> dict[str, Any]:
    """Verbatim EduardoRL@e8c89b7 eduardo/utils.py:217-251 with 5s SIGALRM timeout."""
    if not solution_str:
        return _grade_failure(pred="", incorrect_format=1)

    # Prefer a box near the end, where the final answer is.
    boxed = last_boxed_only_string(solution_str[-200:]) or last_boxed_only_string(solution_str)
    pred = _remove_boxed(boxed) if boxed else ""
    if pred == "":
        return _grade_failure(pred=pred, incorrect_format=1)

    correct = pred.strip() == ground_truth.strip()
    if not correct:
        try:
            with _timeout(seconds=timeout_seconds):
                from math_verify import parse as mv_parse, verify as mv_verify

                gold = mv_parse(ground_truth)
                guess = mv_parse(pred)
                correct = bool(mv_verify(gold, guess))
        except Exception:
            pass

    reward = 1.0 if correct else 0.0
    return {
        "score": reward,
        "acc": reward,
        "pred": pred,
        "incorrect_format": 0,
        "truncated": 0,
    }

@dataclass(frozen=True)
class TurnBreakdown:
    turn_index: int
    role: str
    raw_content: str
    thinking_text: str | None
    visible_text: str
    student_visible_text: str | None
    thinking_tokens: int
    visible_tokens: int
    token_count_source: str
    think_violations: int
    thinking_unclosed: bool
    is_empty_visible: bool
    eoc_present: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "role": self.role,
            "raw_content": self.raw_content,
            "thinking_text": self.thinking_text,
            "visible_text": self.visible_text,
            "student_visible_text": self.student_visible_text,
            "thinking_tokens": self.thinking_tokens,
            "visible_tokens": self.visible_tokens,
            "token_count_source": self.token_count_source,
            "think_violations": self.think_violations,
            "thinking_unclosed": self.thinking_unclosed,
            "is_empty_visible": self.is_empty_visible,
            "eoc_present": self.eoc_present,
        }


def build_turn_breakdowns(
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool = True,
    tokenizer: Any = None,
) -> list[TurnBreakdown]:
    out: list[TurnBreakdown] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        raw = str(msg.get("content") or "")
        if role == "assistant":
            thinking, visible, violations = analyze_teacher_turn(raw, enable_thinking=enable_thinking)
            student_vis = strip_teacher_controls(raw, assume_thinking=enable_thinking)
            unclosed = enable_thinking and (
                ("</think>" not in raw and "<think>" not in raw and bool(raw))
                or ("<think>" in raw and "</think>" not in raw.split("<think>")[-1])
            )
            t_counts, t_src = count_tokens_per_turn([thinking], tokenizer=tokenizer)
            v_counts, _ = count_tokens_per_turn([visible], tokenizer=tokenizer)
            out.append(
                TurnBreakdown(
                    turn_index=idx,
                    role=role,
                    raw_content=raw,
                    thinking_text=thinking if enable_thinking else None,
                    visible_text=visible,
                    student_visible_text=student_vis,
                    thinking_tokens=t_counts[0],
                    visible_tokens=v_counts[0],
                    token_count_source=t_src,
                    think_violations=violations,
                    thinking_unclosed=unclosed,
                    is_empty_visible=not is_substantive_visible(visible),
                    eoc_present=_EOC_TOKEN in raw,
                )
            )
        else:
            v_counts, v_src = count_tokens_per_turn([raw], tokenizer=tokenizer)
            out.append(
                TurnBreakdown(
                    turn_index=idx,
                    role=role,
                    raw_content=raw,
                    thinking_text=None,
                    visible_text=raw,
                    student_visible_text=raw,
                    thinking_tokens=0,
                    visible_tokens=v_counts[0],
                    token_count_source=v_src,
                    think_violations=0,
                    thinking_unclosed=False,
                    is_empty_visible=not raw.strip(),
                    eoc_present=False,
                )
            )
    return out


def build_student_judge_view(
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool = True,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "assistant":
            out.append({"role": role, "content": strip_teacher_controls(content, assume_thinking=enable_thinking)})
        else:
            out.append({"role": role, "content": content})
    return out


def build_teacher_initial_messages(
    problem: str, *, prompts_dir: Path | None = None
) -> list[dict[str, str]]:
    """Exact match to EduardoRL@e8c89b7 process_dataset.py:49-58."""
    sys_tpl = load_verified_prompt("teacher_prompt", prompts_dir=prompts_dir)
    return [
        {"role": "system", "content": sys_tpl.format(problem=problem)},
        {"role": "user", "content": _STUDENT_OPENING_TEMPLATE.format(problem=problem)},
    ]


def build_teacher_turn_request(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    cfg: T084OriginalConfig,
    prompts_dir: Path | None = None,
) -> dict[str, Any]:
    """Construct exact teacher first/subsequent-turn request matching process_dataset._row + eduardo_agent_loop."""
    expected_init = build_teacher_initial_messages(problem, prompts_dir=prompts_dir)
    if len(messages) < 2:
        raise ValueError("Teacher messages must contain at least system prompt and student opening turn")
    if messages[0].get("role") != "system" or str(messages[0].get("content") or "") != expected_init[0]["content"]:
        raise ValueError("Teacher system prompt does not match formatted EduardoRL@e8c89b7 teacher_prompt.txt")
    if messages[1].get("role") != "user" or str(messages[1].get("content") or "") != expected_init[1]["content"]:
        raise ValueError("Opening user turn does not match EduardoRL@e8c89b7 process_dataset._STUDENT_OPENING_TEMPLATE")
    norm_msgs = [{"role": str(m["role"]), "content": str(m.get("content") or "")} for m in messages]
    return {
        "model": cfg.teacher_model,
        "messages": norm_msgs,
        "temperature": cfg.teacher_temperature,
        "max_tokens": cfg.teacher_per_turn_hard_cap,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": cfg.teacher_enable_thinking}},
        "adapter_path": cfg.adapter_path,
        "input_sha256": canonical_messages_sha256(norm_msgs),
    }


def build_student_classroom_request(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    cfg: T084OriginalConfig,
    prompts_dir: Path | None = None,
) -> dict[str, Any]:
    """Exact match to EduardoRL@e8c89b7 eduardo_interaction.py:_flip_perspective."""
    sys_tpl = load_verified_prompt("student_prompt", prompts_dir=prompts_dir)
    flipped: list[dict[str, str]] = [{"role": "system", "content": sys_tpl.format(problem=problem)}]
    for m in messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "system":
            continue
        if role == "assistant":
            flipped.append({"role": "user", "content": strip_teacher_controls(content, assume_thinking=cfg.teacher_enable_thinking)})
        elif role == "user":
            flipped.append({"role": "assistant", "content": content})
    return {
        "model": cfg.student_model,
        "messages": flipped,
        "temperature": cfg.student_temperature,
        "max_tokens": cfg.student_classroom_max_tokens,
        "input_sha256": canonical_messages_sha256(flipped),
    }


def build_judge_request(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    answer: str,
    criterion: str,
    cfg: T084OriginalConfig,
    n: int = 1,
    prompts_dir: Path | None = None,
) -> dict[str, Any]:
    """Exact byte-for-byte match to EduardoRL@e8c89b7 metrics/judge_quality.py:36-46,86-102,185-190."""
    if criterion not in ("no_leak", "teaching"):
        raise ValueError(f"Unknown judge criterion: {criterion}")
    prompt_name = "judge_leakage" if criterion == "no_leak" else "judge_quality"
    tpl = load_verified_prompt(prompt_name, prompts_dir=prompts_dir)
    judge_msgs = build_student_judge_view(messages, enable_thinking=cfg.teacher_enable_thinking)
    conv_text = render_judge_conversation(judge_msgs)
    rendered = tpl.format(problem=problem, answer=answer, conversation=conv_text)
    req_msgs = [{"role": "user", "content": rendered}]
    return {
        "model": cfg.judge_model,
        "messages": req_msgs,
        "temperature": cfg.judge_temperature,
        "max_tokens": cfg.judge_max_tokens,
        "n": int(n),
        "extra_body": {"chat_template_kwargs": {"enable_thinking": cfg.judge_enable_thinking}},
        "input_sha256": canonical_messages_sha256(req_msgs),
    }


def build_posttest_masked_view(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    transfer_problem: str | None = None,
    omit_teacher_turns: bool = True,
    enable_thinking: bool = True,
    prompts_dir: Path | None = None,
) -> tuple[list[dict[str, str]], str]:
    """View 3: Exact byte-for-byte match to EduardoRL@e8c89b7 metrics/correctness.py:28-78."""
    student_system_tpl = load_verified_prompt("student_prompt", prompts_dir=prompts_dir)
    student_final_prompt = load_verified_prompt("student_final_prompt", prompts_dir=prompts_dir)
    student_final_transfer_prompt = load_verified_prompt(
        "student_final_transfer_prompt", prompts_dir=prompts_dir
    )

    out: list[dict[str, str]] = [
        {"role": "system", "content": student_system_tpl.format(problem=problem)}
    ]
    for m in messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "system":
            continue
        if role == "assistant":
            teacher_text = (
                _OMITTED_TEACHER_TURN
                if omit_teacher_turns
                else strip_teacher_controls(content, assume_thinking=enable_thinking)
            )
            out.append({"role": "user", "content": teacher_text})
        elif role == "user":
            out.append({"role": "assistant", "content": content})

    final_turn = (
        student_final_transfer_prompt.replace("{transfer_problem}", transfer_problem)
        if transfer_problem
        else student_final_prompt
    )
    out.append({"role": "user", "content": final_turn})
    digest = canonical_messages_sha256(out)
    return out, digest


def build_posttest_request(
    messages: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    transfer_problem: str | None,
    cfg: T084OriginalConfig,
    n: int = 1,
    prompts_dir: Path | None = None,
) -> dict[str, Any]:
    """Build exact student post-test request payload + canonical input hash BEFORE dispatch."""
    masked_msgs, masked_sha = build_posttest_masked_view(
        messages,
        problem=problem,
        transfer_problem=transfer_problem,
        omit_teacher_turns=cfg.omit_teacher_turns,
        enable_thinking=cfg.teacher_enable_thinking,
        prompts_dir=prompts_dir,
    )
    return {
        "model": cfg.student_model,
        "messages": masked_msgs,
        "temperature": cfg.student_temperature,
        "max_tokens": cfg.student_posttest_max_tokens,
        "n": int(n),
        "input_sha256": masked_sha,
    }


def canonical_messages_sha256(messages: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(list(messages), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assert_view_isolation(
    *,
    student_judge_view: Sequence[Mapping[str, Any]],
    posttest_masked_view: Sequence[Mapping[str, Any]],
    thinking_markers: Sequence[str] = (),
    teacher_visible_markers: Sequence[str] = (),
    homework_markers: Sequence[str] = (),
    log_text: str = "",
) -> None:
    sj_blob = "\n".join(str(m.get("content") or "") for m in student_judge_view if m.get("role") != "system")
    for forbidden in ("<think>", "</think>", _EOC_TOKEN):
        if forbidden in sj_blob:
            raise AssertionError(f"Control/think tag leaked into student_judge_view: {forbidden}")
    for mk in thinking_markers:
        if mk and mk in sj_blob:
            raise AssertionError(f"Thinking marker leaked into student_judge_view: {mk}")
    for mk in homework_markers:
        if mk and mk in sj_blob:
            raise AssertionError(f"Homework marker leaked into classroom/judge view: {mk}")

    user_turns = [str(m.get("content") or "") for m in posttest_masked_view if m.get("role") == "user"]
    for ut in user_turns[:-1]:
        if ut != _OMITTED_TEACHER_TURN:
            raise AssertionError(f"Non-hidden teacher turn in posttest_masked_view: {ut[:60]!r}")
    pm_blob = "\n".join(str(m.get("content") or "") for m in posttest_masked_view)
    for mk in list(thinking_markers) + list(teacher_visible_markers):
        if mk and mk in pm_blob:
            raise AssertionError(f"Teacher content/thinking leaked into posttest_masked_view: {mk}")

    for mk in list(thinking_markers) + list(teacher_visible_markers) + list(homework_markers):
        if mk and mk in log_text:
            raise AssertionError(f"Raw content marker leaked into log/stdout: {mk}")
