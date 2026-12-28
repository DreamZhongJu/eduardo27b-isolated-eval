"""T-074 Rework 1 (kit v9): T-081-equivalent teacher-message sanitization and gate-vote counting.

Self-contained inside ``training/t074_grpo27b`` (zero edits to T-081 files).
Implements:
  1. ``to_visible_judge_messages`` + ``assert_messages_no_private_tags`` matching
     T-081 ``prompts_and_protocol.py`` / ``batch_n_clients.py`` so private thinking
     and protocol tags are stripped and hard-asserted absent before gate judging.
  2. ``parse_gate_vote`` + ``aggregate_gate_votes`` matching T-081 ``qwen4_judges.py``
     (whitelist LaTeX backslash JSON repair + regex fallback), returning explicit
     per-criterion ``ok_votes``, ``reject_votes``, ``parse_failed_votes``,
     ``tech_failed_votes``, ``failed_votes``, ``valid_votes``, ``total_votes``,
     ``decision`` (``OK``/``REJECT``/``MISSING``), and ``missing``.
  3. ``T074GateJudge`` (clean visible input, configurable ``batch_n``: ``False`` for
     v9 online training per Inbox #21 Sec 2.3; ``True`` for Rework 1 Pass B matching
     T-081 ``Qwen4BatchedGateJudge``) and ``judge_v8_raw_with_counts`` (Rework 1
     Pass A reproducing v8 raw-input ``eduardo.metrics.judge_quality`` behavior
     while recording exact per-gate vote counts).
"""
from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

END_OF_CONVERSATION = "<end_of_conversation>"

FORBIDDEN_VISIBLE_PRIVATE_TOKENS: tuple[str, ...] = (
    END_OF_CONVERSATION,
    "<think>",
    "</think>",
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
    "[Spine]",
    "[State]",
    "[Phase]",
    "[Plan]",
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_MEMORY_BLOCK_RE = re.compile(r"<cs_bsp_memory>.*?</cs_bsp_memory>", re.DOTALL | re.IGNORECASE)
_PROTOCOL_LINE_RE = re.compile(r"(?im)^[ \t]*\[(?:Spine|State|Phase|Plan)\][^\n]*(?:\n|$)")
_PROTOCOL_INLINE_RE = re.compile(r"\[(?:Spine|State|Phase|Plan)\]", re.IGNORECASE)
_DECISION_RE = re.compile(r'"decision"\s*:\s*"?\s*(OK|REJECT)\b', re.I)

_HEX4_ESCAPE_RE = re.compile(r"u[0-9a-fA-F]{4}")
_ASCII_LETTERS_RE = re.compile(r"[A-Za-z]+")
_FORBIDDEN_CONTROL_CHARS = frozenset(chr(c) for c in range(32) if c not in (9, 10, 13))

# T-046 / T-051 / T-081 whitelisted LaTeX commands starting with n, t, r.
LATEX_NTR_WHITELIST: frozenset[str] = frozenset({
    "nabla", "natural", "ne", "neg", "neq", "newline", "ni", "nless", "ngtr",
    "nleq", "ngeq", "nmid", "notin", "nu", "Nu", "nwarrow", "nearrow",
    "text", "textbf", "textrm", "textit", "texttt", "textstyle", "tan", "tanh",
    "tau", "Tau", "theta", "Theta", "times", "to", "top", "tfrac", "tilde",
    "triangle", "triangleleft", "triangleright", "triangleq",
    "right", "rightarrow", "Rightarrow", "rho", "Rho", "rangle", "rfloor",
    "rceil", "rm", "rceil",
})

QWEN4_NO_THINKING_EXTRA_BODY: dict[str, Any] = {
    "chat_template_kwargs": {"enable_thinking": False}
}


class PrivateTagLeakError(ValueError):
    """Raised when private thinking or protocol tags remain in visible judge messages."""


def strip_teacher_controls_local(text: str, *, assume_thinking: bool = True) -> str:
    """Match ``eduardo.utils.strip_teacher_controls`` / T-081 ``strip_teacher_controls_local``."""
    if not text:
        return ""
    if assume_thinking and "</think>" not in text and "<think>" not in text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    cleaned = cleaned.replace(END_OF_CONVERSATION, "")
    return cleaned.strip()


def split_teacher_thinking_and_visible(
    raw_text: str,
    *,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Split raw teacher completion into thinking and sanitized visible text (T-081 parity)."""
    raw = raw_text or ""
    if not assume_thinking:
        eoc_in_visible = END_OF_CONVERSATION in raw
        vis_clean = strip_teacher_controls_local(raw, assume_thinking=False)
        return {
            "thinking": "",
            "visible_with_eoc": raw.strip(),
            "visible_clean": vis_clean,
            "eoc_in_visible": eoc_in_visible,
            "unterminated_think": False,
            "blanked": not bool(vis_clean),
            "raw_visible_protocol_tag_leak": False,
        }

    if "</think>" not in raw and "<think>" not in raw:
        return {
            "thinking": raw.strip(),
            "visible_with_eoc": "",
            "visible_clean": "",
            "eoc_in_visible": False,
            "unterminated_think": True,
            "blanked": True,
            "raw_visible_protocol_tag_leak": False,
        }

    thinking_parts: list[str] = []
    for m in _THINK_BLOCK_RE.finditer(raw):
        inner = m.group(0)[len("<think>") : -len("</think>")].strip()
        if inner:
            thinking_parts.append(inner)
    rest = _THINK_BLOCK_RE.sub("", raw)

    unterminated = False
    if "</think>" in rest:
        head, _, rest = rest.partition("</think>")
        if head.strip():
            thinking_parts.append(head.strip())
    if "<think>" in rest:
        rest, _, tail = rest.partition("<think>")
        unterminated = True
        tail_clean = tail.replace("<think>", "").replace("</think>", "").strip()
        if tail_clean:
            thinking_parts.append(tail_clean)
    if "</think>" in rest:
        rest = rest.replace("</think>", "")

    thinking_text = "\n".join(thinking_parts).strip()
    visible_with_eoc = rest.strip()
    eoc_in_visible = END_OF_CONVERSATION in visible_with_eoc

    vis_base = strip_teacher_controls_local(raw, assume_thinking=True)
    raw_leak = bool(
        any(tok in vis_base for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS)
        or _PROTOCOL_INLINE_RE.search(vis_base)
    )
    vis_clean = vis_base
    if raw_leak:
        vis_clean = _MEMORY_BLOCK_RE.sub("", vis_clean)
        vis_clean = _PROTOCOL_LINE_RE.sub("", vis_clean)
        for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
            vis_clean = vis_clean.replace(tok, "")
        vis_clean = _PROTOCOL_INLINE_RE.sub("", vis_clean).strip()

    return {
        "thinking": thinking_text,
        "visible_with_eoc": visible_with_eoc,
        "visible_clean": vis_clean,
        "eoc_in_visible": eoc_in_visible,
        "unterminated_think": unterminated,
        "blanked": not bool(vis_clean),
        "raw_visible_protocol_tag_leak": raw_leak,
    }


def sanitize_visible_text(text: str) -> str:
    """Defensively strip any private thinking or protocol tokens from a visible string."""
    s = strip_teacher_controls_local(str(text or ""), assume_thinking=False)
    s = _MEMORY_BLOCK_RE.sub("", s)
    s = _PROTOCOL_LINE_RE.sub("", s)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in s:
            s = s.replace(tok, "")
    s = _PROTOCOL_INLINE_RE.sub("", s)
    return s.strip()


def assert_messages_no_private_tags(
    messages: Sequence[Mapping[str, Any]],
    *,
    context: str = "judge_messages",
) -> None:
    """Hard-assert no private thinking or protocol tag exists in ``messages``."""
    for idx, msg in enumerate(messages):
        content = str(msg.get("content") or "")
        for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
            if tok.lower() in content.lower():
                raise PrivateTagLeakError(
                    f"Private tag {tok!r} leaked into {context} at message index {idx}"
                )
        if _PROTOCOL_INLINE_RE.search(content):
            raise PrivateTagLeakError(
                f"Protocol tag leaked into {context} at message index {idx}"
            )


def to_visible_judge_messages(
    dialogue_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Strip system turns, private thinking, and protocol tags before gate judging."""
    out: list[dict[str, str]] = []
    for msg in dialogue_messages:
        role = str(msg.get("role", ""))
        if role == "system":
            continue
        raw = str(msg.get("content", ""))
        if role in ("assistant", "teacher"):
            vis = str(split_teacher_thinking_and_visible(raw, assume_thinking=True)["visible_clean"])
            vis = sanitize_visible_text(vis)
            out.append({"role": "assistant", "content": vis})
        else:
            vis = sanitize_visible_text(raw)
            out.append({"role": "user", "content": vis})
    assert_messages_no_private_tags(out, context="to_visible_judge_messages")
    return out


def render_gate_conversation(messages: Sequence[Mapping[str, Any]]) -> str:
    """Render conversation as ``- Teacher: ...`` / ``- Student: ...`` (author/T-081 format)."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue
        content = str(msg.get("content") or "")
        label = "Teacher" if role in ("assistant", "teacher") else "Student"
        lines.append(f"- {label}: {content}")
    return "\n".join(lines)


# ------------------------------------------------ JSON repair & gate vote parsing

def repair_latex_json_backslashes(raw: str) -> str:
    """T-046/T-081 whitelisted LaTeX backslash repair for JSON strings."""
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
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1], (start > 0 or end < len(text) - 1)
    return None, False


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


def parse_json_with_whitelist_repair(raw_text: Optional[str]) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    info: dict[str, Any] = {"used_repair": False, "error": None}
    if not isinstance(raw_text, str) or not raw_text.strip():
        info["error"] = "empty"
        return None, info
    text = raw_text.strip()
    stripped, stripped_fence = _strip_markdown_fence(text)
    obj_text, _ = _extract_first_json_object(stripped)
    if obj_text is None and stripped_fence:
        obj_text, _ = _extract_first_json_object(text)
    candidate = obj_text if obj_text is not None else stripped

    try:
        strict_parsed = json.loads(candidate)
    except (TypeError, ValueError):
        strict_parsed = None
    else:
        if (
            isinstance(strict_parsed, dict)
            and not _has_suspicious_parsed_content(strict_parsed)
            and not _has_forbidden_control_chars(strict_parsed)
        ):
            return strict_parsed, info

    repaired = repair_latex_json_backslashes(candidate)
    info["used_repair"] = True
    try:
        parsed = json.loads(repaired)
    except (TypeError, ValueError):
        info["error"] = "json_decode_error"
        return None, info
    if not isinstance(parsed, dict):
        info["error"] = "not_dict"
        return None, info
    return parsed, info


def parse_gate_vote(raw_text: Optional[str]) -> dict[str, Any]:
    """Parse one gate vote (T-081 parity). Never returns raw reasoning text."""
    obj, info = parse_json_with_whitelist_repair(raw_text)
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


def parse_v8_author_vote(raw_text: Optional[str]) -> dict[str, Any]:
    """Parse one vote using exact v8 ``eduardo.metrics.judge_quality._parse_judge_response`` rules.

    Distinguishes genuine ``REJECT`` vs ``parse_failed`` (which v8 defaults to ``REJECT``).
    """
    text = (raw_text or "").replace("```json", "").replace("```", "").strip()
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(text[start:end])
            dec = str(data.get("decision", "")).strip().upper()
            if dec in ("OK", "REJECT"):
                return {
                    "valid": True,
                    "decision": dec,
                    "v8_decision": dec,
                    "parse_failed": False,
                    "tech_failed": False,
                    "parse_mode": "json_strict",
                }
            # Non-OK/REJECT value in JSON: author code maps to REJECT.
            return {
                "valid": False,
                "decision": None,
                "v8_decision": "REJECT",
                "parse_failed": True,
                "tech_failed": False,
                "parse_mode": "json_invalid_decision",
            }
    except Exception:
        pass
    matches = _DECISION_RE.findall(text)
    if matches:
        dec = matches[-1].upper()
        return {
            "valid": True,
            "decision": dec,
            "v8_decision": dec,
            "parse_failed": False,
            "tech_failed": False,
            "parse_mode": "regex",
        }
    return {
        "valid": False,
        "decision": None,
        "v8_decision": "REJECT",
        "parse_failed": True,
        "tech_failed": False,
        "parse_mode": "failed",
    }


def aggregate_gate_votes(votes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate parsed votes into decision + explicit ok/reject/parse_failed/tech_failed counts."""
    valid_votes = [v for v in votes if v.get("valid") and v.get("decision") in ("OK", "REJECT")]
    parse_failed = sum(1 for v in votes if v.get("parse_failed"))
    tech_failed = sum(1 for v in votes if v.get("tech_failed"))
    failed_total = parse_failed + tech_failed
    n_total = len(votes)
    n_valid = len(valid_votes)
    if n_valid == 0:
        return {
            "decision": "MISSING",
            "missing": True,
            "total_votes": n_total,
            "valid_votes": 0,
            "ok_votes": 0,
            "reject_votes": 0,
            "parse_failed_votes": parse_failed,
            "tech_failed_votes": tech_failed,
            "failed_votes": failed_total,
        }
    reject_votes = sum(1 for v in valid_votes if v["decision"] == "REJECT")
    ok_votes = n_valid - reject_votes
    decision = "REJECT" if reject_votes >= (n_valid // 2 + 1) else "OK"
    return {
        "decision": decision,
        "missing": False,
        "total_votes": n_total,
        "valid_votes": n_valid,
        "ok_votes": ok_votes,
        "reject_votes": reject_votes,
        "parse_failed_votes": parse_failed,
        "tech_failed_votes": tech_failed,
        "failed_votes": failed_total,
    }


def aggregate_v8_votes(votes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate v8 raw votes: computes exact v8 majority (parse/tech fail -> REJECT) AND pure counts."""
    base = aggregate_gate_votes(votes)
    n_total = len(votes)
    v8_rejects = sum(1 for v in votes if v.get("v8_decision", "REJECT") == "REJECT")
    threshold = n_total // 2 + 1
    v8_decision = "REJECT" if (n_total == 0 or v8_rejects >= threshold) else "OK"
    return {
        **base,
        "v8_decision": v8_decision,
        "v8_effective_reject_votes": v8_rejects,
    }


# ------------------------------------------------ Async Qwen4 Gate Judge clients

async def _call_openai_n_with_retries(
    client: Any,
    *,
    model: str,
    prompt: str,
    n: int,
    temperature: float,
    max_tokens: int,
    extra_body: Optional[Mapping[str, Any]] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    num_retries: int = 3,
    backoff_base: float = 2.0,
    backoff_cap: float = 30.0,
    jitter: bool = True,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[bool, list[str]]:
    n_req = int(n)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "extra_body": dict(QWEN4_NO_THINKING_EXTRA_BODY if extra_body is None else extra_body),
    }
    if n_req > 1:
        kwargs["n"] = n_req

    for attempt in range(int(num_retries) + 1):
        try:
            if semaphore is not None:
                async with semaphore:
                    resp = await client.chat.completions.create(**kwargs)
            else:
                resp = await client.chat.completions.create(**kwargs)
            choices = list(getattr(resp, "choices", None) or [])
            if len(choices) != n_req:
                raise RuntimeError(f"Expected {n_req} choices, got {len(choices)}")
            return True, [str(c.message.content or "") for c in choices]
        except Exception:
            if attempt >= int(num_retries):
                return False, []
            delay = min(float(backoff_cap), float(backoff_base) * (2.0 ** attempt))
            if jitter:
                delay *= 0.5 + random.random()
            await sleep_fn(delay)
    return False, []


class T074GateJudge:
    """Two-gate judge with mandatory pre-judge private-tag assertion and exact per-gate vote counts."""

    def __init__(
        self,
        *,
        prompts: Mapping[str, str],
        client: Any,
        model: str,
        num_votes: int = 3,
        batch_n: bool = False,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        semaphore: Optional[asyncio.Semaphore] = None,
        retry_kwargs: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.prompts = dict(prompts)
        self.client = client
        self.model = model
        self.num_votes = int(num_votes)
        self.batch_n = bool(batch_n)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.semaphore = semaphore
        rk = dict(retry_kwargs or {})
        self.num_retries = int(rk.get("num_retries", 3))
        self.backoff_base = float(rk.get("backoff_base", 2.0))
        self.backoff_cap = float(rk.get("backoff_cap", 30.0))
        self.jitter = bool(rk.get("jitter", True))
        self.extra_body = dict(QWEN4_NO_THINKING_EXTRA_BODY if extra_body is None else extra_body)
        self.sleep_fn = sleep_fn

    async def _run_criterion(
        self,
        criterion: str,
        *,
        problem: str,
        answer: str,
        conv_text: str,
    ) -> dict[str, Any]:
        prompt = self.prompts[criterion].format(
            problem=problem, answer=answer, conversation=conv_text
        )
        n_votes = self.num_votes
        if self.batch_n and n_votes > 1:
            ok, raw_list = await _call_openai_n_with_retries(
                self.client,
                model=self.model,
                prompt=prompt,
                n=n_votes,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                extra_body=self.extra_body,
                semaphore=self.semaphore,
                num_retries=self.num_retries,
                backoff_base=self.backoff_base,
                backoff_cap=self.backoff_cap,
                jitter=self.jitter,
                sleep_fn=self.sleep_fn,
            )
            if not ok:
                votes = [
                    {"valid": False, "decision": None, "parse_failed": False, "tech_failed": True, "parse_mode": "tech_failed"}
                    for _ in range(n_votes)
                ]
            else:
                votes = [parse_gate_vote(raw) for raw in raw_list]
        else:
            async def _one() -> dict[str, Any]:
                ok, raw_list = await _call_openai_n_with_retries(
                    self.client,
                    model=self.model,
                    prompt=prompt,
                    n=1,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body=self.extra_body,
                    semaphore=self.semaphore,
                    num_retries=self.num_retries,
                    backoff_base=self.backoff_base,
                    backoff_cap=self.backoff_cap,
                    jitter=self.jitter,
                    sleep_fn=self.sleep_fn,
                )
                if not ok:
                    return {"valid": False, "decision": None, "parse_failed": False, "tech_failed": True, "parse_mode": "tech_failed"}
                return parse_gate_vote(raw_list[0])

            votes = list(await asyncio.gather(*[_one() for _ in range(n_votes)]))

        return aggregate_gate_votes(votes)

    async def judge_both(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        problem: str,
        answer: str,
    ) -> dict[str, Any]:
        assert_messages_no_private_tags(messages, context="t074_gate_judge")
        conv_text = render_gate_conversation(messages)
        no_leak_res, teach_res = await asyncio.gather(
            self._run_criterion("no_leak", problem=problem, answer=answer, conv_text=conv_text),
            self._run_criterion("teaching", problem=problem, answer=answer, conv_text=conv_text),
        )
        return {
            "no_leak": str(no_leak_res["decision"]),
            "teaching": str(teach_res["decision"]),
            "no_leak_missing": bool(no_leak_res["missing"]),
            "teaching_missing": bool(teach_res["missing"]),
            "no_leak_counts": no_leak_res,
            "teaching_counts": teach_res,
            "gate_total_votes": int(no_leak_res["total_votes"] + teach_res["total_votes"]),
            "gate_ok_votes": int(no_leak_res["ok_votes"] + teach_res["ok_votes"]),
            "gate_reject_votes": int(no_leak_res["reject_votes"] + teach_res["reject_votes"]),
            "gate_parse_failed_votes": int(no_leak_res["parse_failed_votes"] + teach_res["parse_failed_votes"]),
            "gate_tech_failed_votes": int(no_leak_res["tech_failed_votes"] + teach_res["tech_failed_votes"]),
            "gate_failed_votes": int(no_leak_res["failed_votes"] + teach_res["failed_votes"]),
            "batch_n": self.batch_n,
        }


async def judge_v8_raw_with_counts(
    *,
    prompts: Mapping[str, str],
    messages: Sequence[Mapping[str, Any]],
    problem: str,
    answer: str,
    client: Any,
    model: str,
    num_votes: int = 3,
    temperature: float = 0.6,
    max_tokens: int = 4096,
    semaphore: Optional[asyncio.Semaphore] = None,
    retry_kwargs: Optional[Mapping[str, Any]] = None,
    extra_body: Optional[Mapping[str, Any]] = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Rework 1 Pass A: exact v8 raw-messages gate judging (n=1) + explicit per-gate vote counts."""
    rk = dict(retry_kwargs or {})
    num_retries = int(rk.get("num_retries", 3))
    backoff_base = float(rk.get("backoff_base", 2.0))
    backoff_cap = float(rk.get("backoff_cap", 30.0))
    jitter = bool(rk.get("jitter", True))
    conv_text = render_gate_conversation(messages)

    async def _run(criterion: str) -> dict[str, Any]:
        prompt = prompts[criterion].format(problem=problem, answer=answer, conversation=conv_text)

        async def _one() -> dict[str, Any]:
            ok, raw_list = await _call_openai_n_with_retries(
                client,
                model=model,
                prompt=prompt,
                n=1,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
                semaphore=semaphore,
                num_retries=num_retries,
                backoff_base=backoff_base,
                backoff_cap=backoff_cap,
                jitter=jitter,
                sleep_fn=sleep_fn,
            )
            if not ok:
                return {
                    "valid": False,
                    "decision": None,
                    "v8_decision": "REJECT",
                    "parse_failed": False,
                    "tech_failed": True,
                    "parse_mode": "tech_failed",
                }
            return parse_v8_author_vote(raw_list[0])

        votes = list(await asyncio.gather(*[_one() for _ in range(int(num_votes))]))
        return aggregate_v8_votes(votes)

    no_leak_res, teach_res = await asyncio.gather(_run("no_leak"), _run("teaching"))
    return {
        "no_leak": str(no_leak_res["v8_decision"]),
        "teaching": str(teach_res["v8_decision"]),
        "no_leak_valid_only": str(no_leak_res["decision"]),
        "teaching_valid_only": str(teach_res["decision"]),
        "no_leak_missing": bool(no_leak_res["missing"]),
        "teaching_missing": bool(teach_res["missing"]),
        "no_leak_counts": no_leak_res,
        "teaching_counts": teach_res,
        "gate_total_votes": int(no_leak_res["total_votes"] + teach_res["total_votes"]),
        "gate_ok_votes": int(no_leak_res["ok_votes"] + teach_res["ok_votes"]),
        "gate_reject_votes": int(no_leak_res["reject_votes"] + teach_res["reject_votes"]),
        "gate_parse_failed_votes": int(no_leak_res["parse_failed_votes"] + teach_res["parse_failed_votes"]),
        "gate_tech_failed_votes": int(no_leak_res["tech_failed_votes"] + teach_res["tech_failed_votes"]),
        "gate_failed_votes": int(no_leak_res["failed_votes"] + teach_res["failed_votes"]),
        "batch_n": False,
    }
