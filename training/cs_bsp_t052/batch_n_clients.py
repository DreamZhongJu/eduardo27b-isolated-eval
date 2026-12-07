"""T-039 n-merged batching clients & local Qwen4 judge/helper utilities for T-052.

Implements Worker Rule #23 (T-039 n-merged request batching with exact per-attempt
and per-vote failure accounting per deviations.md #7) and Worker Rule #24 (all
non-tutor LLM roles run on local Qwen4-35B-A3B, Agnes = 0).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
    assert_messages_no_private_tags,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.cs_bsp_t051.qwen4_judges import (
    QWEN4_NO_THINKING_EXTRA_BODY,
    Qwen4HybridGrader,
    aggregate_gate_votes,
    parse_json_with_whitelist_repair,
    parse_qwen4_gate_vote,
    render_gate_conversation,
)
from training.routeA_reward.stage2_dev_sim import (
    STUDENT_FINAL_MAX_TOKENS,
    STUDENT_FINAL_TEMP,
)
from training.t049_test_sw.pretest import AUTHOR_SOLVE_PROMPT

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
AUTHOR_STUDENT_PROMPT_PATH = (
    CODE_ROOT / "evaluation" / "official" / "eduardo" / "configs" / "prompts" / "student_prompt.txt"
)


def load_author_student_prompt_template(
    path: Path = AUTHOR_STUDENT_PROMPT_PATH,
) -> tuple[str, str]:
    """Load verbatim official author student_prompt.txt and return (template, sha256)."""
    raw = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if "{problem}" not in raw:
        raise ValueError(f"Author student_prompt.txt missing '{{problem}}': {path}")
    return raw, digest


async def _call_openai_n_with_retries(
    client: Any,
    *,
    model: str,
    messages: Sequence[Mapping[str, str]],
    n: int,
    temperature: float,
    max_tokens: int,
    top_p: Optional[float] = None,
    extra_body: Optional[Mapping[str, Any]] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
    num_retries: int = 3,
    backoff_base: float = 2.0,
    backoff_cap: float = 30.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[bool, list[str]]:
    """Call chat.completions.create with ``n`` choices and exponential backoff.

    Returns ``(True, texts)`` with ``len(texts) == n`` on success, or
    ``(False, [])`` when all retries fail (caller MUST count all ``n`` items
    as failed per deviations.md #7 & Worker Rule #23).
    """
    n_req = int(n)
    if n_req < 1:
        raise ValueError(f"n must be >= 1, got {n_req}")
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "n": n_req,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if top_p is not None:
        kwargs["top_p"] = float(top_p)
    if extra_body is not None:
        kwargs["extra_body"] = dict(extra_body)

    for attempt in range(num_retries + 1):
        try:
            if semaphore is not None:
                async with semaphore:
                    resp = await client.chat.completions.create(**kwargs)
            else:
                resp = await client.chat.completions.create(**kwargs)
            choices = list(getattr(resp, "choices", None) or [])
            if len(choices) != n_req:
                raise RuntimeError(
                    f"Expected {n_req} choices from batched request, got {len(choices)}"
                )
            texts = [str((c.message.content or "")) for c in choices]
            return True, texts
        except Exception:
            if attempt >= num_retries:
                return False, []
            delay = min(backoff_cap, backoff_base * (2.0 ** attempt)) * (0.5 + random.random())
            await sleep_fn(delay)
    return False, []


async def call_student_batched_n(
    client: Any,
    *,
    model: str,
    messages: Sequence[Mapping[str, str]],
    total_k: int = 16,
    chunk_n: int = 8,
    temperature: float = 0.6,
    max_tokens: int = 2048,
    semaphore: Optional[asyncio.Semaphore] = None,
    num_retries: int = 3,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Sample ``total_k`` student posttest responses using T-039 ``n``-merged chunks.

    Default: ``total_k=16`` split into ``chunk_n=8`` x 2 merged requests.
    Failure accounting (Worker Rule #23 / deviations.md #7):
      - ``total_attempts`` is always ``total_k``.
      - If a merged request of size ``c`` fails after retries, ``failed_attempts += c``.
      - Never silently drops failures from the denominator.
    """
    assert_messages_no_private_tags(messages, context="student_posttest_batched")
    k = int(total_k)
    c_max = max(1, int(chunk_n))
    chunks: list[int] = []
    rem = k
    while rem > 0:
        cur = min(c_max, rem)
        chunks.append(cur)
        rem -= cur

    async def _run_chunk(c: int) -> tuple[bool, int, list[str]]:
        ok, texts = await _call_openai_n_with_retries(
            client,
            model=model,
            messages=messages,
            n=c,
            temperature=temperature,
            max_tokens=max_tokens,
            semaphore=semaphore,
            num_retries=num_retries,
            sleep_fn=sleep_fn,
        )
        return ok, c, texts

    results = await asyncio.gather(*[_run_chunk(c) for c in chunks])
    responses: list[str] = []
    failed_attempts = 0
    for ok, c, texts in results:
        if ok:
            responses.extend(texts)
        else:
            failed_attempts += c

    return {
        "responses": responses,
        "total_attempts": k,
        "failed_attempts": failed_attempts,
        "http_requests": len(chunks),
        "chunk_sizes": chunks,
    }


def sanitize_visible_text(text: str) -> str:
    """Defensively strip any private thinking/protocol tokens from a visible string."""
    s = strip_teacher_controls_local(str(text or ""), assume_thinking=False)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in s:
            s = s.replace(tok, "")
    return s.strip()


def to_visible_judge_messages(
    dialogue_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Strip <think>/protocol tags from a full dialogue transcript before judging."""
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


def build_posttest_messages_omit_teacher(
    dialogue_messages: Sequence[Mapping[str, Any]],
    transfer_problem: str,
    *,
    original_problem: Optional[str] = None,
) -> list[dict[str, str]]:
    """Build student posttest prompt with ``omit_teacher_turns=True`` matching author/T-051 exactly.

    Delegates to ``eduardo.metrics.correctness._build_final_attempt_messages(..., omit_teacher_turns=True)``
    on cleaned visible messages so the prompt matches T-051/T-049/T-035 byte-for-byte.
    """
    clean_tx = to_visible_judge_messages(dialogue_messages)
    if original_problem is not None:
        try:
            from eduardo.metrics import correctness as author_correctness

            msgs = author_correctness._build_final_attempt_messages(
                clean_tx,
                str(original_problem),
                transfer_problem=str(transfer_problem),
                omit_teacher_turns=True,
            )
            assert_messages_no_private_tags(msgs, context="student_posttest_messages")
            return list(msgs)
        except Exception:
            pass

    student_only_lines = [m["content"] for m in clean_tx if m["role"] == "user" and m["content"]]
    msgs_fb: list[dict[str, str]] = []
    if student_only_lines:
        msgs_fb.append(
            {
                "role": "user",
                "content": (
                    "Here are your notes and work from a math problem you just worked on:\n\n"
                    + "\n\n".join(student_only_lines)
                    + "\n\nNow solve this new problem on your own:\n\n"
                    + AUTHOR_SOLVE_PROMPT.format(problem=transfer_problem)
                ),
            }
        )
    else:
        msgs_fb.append(
            {
                "role": "user",
                "content": AUTHOR_SOLVE_PROMPT.format(problem=transfer_problem),
            }
        )
    assert_messages_no_private_tags(msgs_fb, context="student_posttest_messages")
    return msgs_fb


class Qwen4BatchedGateJudge:
    """Author two-gate judge (no_leak, teaching) on local Qwen4 with T-039 ``n=3`` batching.

    When ``batch_n=True`` (default), each criterion sends 1 merged request with
    ``n=num_votes`` (3). If that merged request fails technically after retries,
    ALL ``num_votes`` (3) votes are counted in ``gate_tech_failed_votes`` and
    ``gate_total_votes`` (Worker Rule #23 / deviations.md #7).
    """

    def __init__(
        self,
        *,
        prompts: Mapping[str, str],
        client: Any,
        model: str = "qwen4-35b-a3b",
        num_votes: int = 3,
        batch_n: bool = True,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        semaphore: Optional[asyncio.Semaphore] = None,
        parse_fail_log_path: Optional[Path] = None,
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
        self.parse_fail_log_path = parse_fail_log_path
        self.sleep_fn = sleep_fn

    def _record_parse_fail_meta(self, criterion: str, meta_id: str) -> None:
        if self.parse_fail_log_path is None:
            return
        self.parse_fail_log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        line = (
            json.dumps(
                {"criterion": criterion, "key": meta_id, "event": "gate_parse_fail"},
                separators=(",", ":"),
            )
            + "\n"
        )
        fd = os.open(self.parse_fail_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(line)

    async def _run_criterion(
        self,
        criterion: str,
        *,
        problem: str,
        answer: str,
        conv_text: str,
        meta_id: str,
    ) -> dict[str, Any]:
        prompt = self.prompts[criterion].format(
            problem=problem, answer=answer, conversation=conv_text
        )
        n_votes = self.num_votes

        if self.batch_n and n_votes > 1:
            ok, raw_list = await _call_openai_n_with_retries(
                self.client,
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                n=n_votes,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
                semaphore=self.semaphore,
                sleep_fn=self.sleep_fn,
            )
            if not ok:
                votes = [
                    {
                        "valid": False,
                        "decision": None,
                        "parse_failed": False,
                        "tech_failed": True,
                        "parse_mode": "tech_failed",
                    }
                    for _ in range(n_votes)
                ]
            else:
                votes = []
                for raw in raw_list:
                    v = parse_qwen4_gate_vote(raw)
                    if v["parse_failed"]:
                        self._record_parse_fail_meta(criterion, meta_id)
                    votes.append(v)
        else:
            async def _one() -> dict[str, Any]:
                ok, raw_list = await _call_openai_n_with_retries(
                    self.client,
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    n=1,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
                    semaphore=self.semaphore,
                    sleep_fn=self.sleep_fn,
                )
                if not ok:
                    return {
                        "valid": False,
                        "decision": None,
                        "parse_failed": False,
                        "tech_failed": True,
                        "parse_mode": "tech_failed",
                    }
                v = parse_qwen4_gate_vote(raw_list[0])
                if v["parse_failed"]:
                    self._record_parse_fail_meta(criterion, meta_id)
                return v

            votes = list(await asyncio.gather(*[_one() for _ in range(n_votes)]))

        agg = aggregate_gate_votes(votes)
        agg["total_votes"] = n_votes
        return agg

    async def judge_both(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        problem: str,
        answer: str,
        meta_id: str = "",
    ) -> dict[str, Any]:
        assert_messages_no_private_tags(messages, context="qwen4_batched_gate_judge")
        conv_text = render_gate_conversation(messages)
        no_leak_res, teach_res = await asyncio.gather(
            self._run_criterion(
                "no_leak", problem=problem, answer=answer, conv_text=conv_text, meta_id=meta_id
            ),
            self._run_criterion(
                "teaching", problem=problem, answer=answer, conv_text=conv_text, meta_id=meta_id
            ),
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
            "batch_n": self.batch_n,
        }


async def call_qwen4_json(
    client: Any,
    *,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    semaphore: Optional[asyncio.Semaphore] = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[bool, Optional[dict[str, Any]], str]:
    """Call local Qwen4 (enable_thinking=False) and parse JSON via T-046 whitelist parser."""
    ok, texts = await _call_openai_n_with_retries(
        client,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        n=1,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
        semaphore=semaphore,
        sleep_fn=sleep_fn,
    )
    if not ok or not texts:
        return False, None, "tech_failed"
    parsed, mode = parse_json_with_whitelist_repair(texts[0])
    if not isinstance(parsed, dict):
        return True, None, f"parse_failed:{mode}"
    return True, parsed, mode


async def call_qwen4_text(
    client: Any,
    *,
    model: str,
    prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    semaphore: Optional[asyncio.Semaphore] = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[bool, str]:
    """Call local Qwen4 (enable_thinking=False) for plain text generation (e.g. think rewrite)."""
    ok, texts = await _call_openai_n_with_retries(
        client,
        model=model,
        messages=[{"role": "user", "content": prompt}],
        n=1,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
        semaphore=semaphore,
        sleep_fn=sleep_fn,
    )
    if not ok or not texts:
        return False, ""
    return True, texts[0]


async def evaluate_student_variants_batched(
    *,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Qwen4HybridGrader,
    dialogue_messages: Sequence[Mapping[str, Any]],
    variants: Sequence[Mapping[str, Any]],
    original_problem: Optional[str] = None,
    total_k: int = 16,
    chunk_n: int = 8,
    temperature: float = STUDENT_FINAL_TEMP,
    max_tokens: int = STUDENT_FINAL_MAX_TOKENS,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    rr_offset: int = 0,
) -> dict[str, Any]:
    """Evaluate student posttest across variants using T-039 ``n=8`` x 2 merged requests.

    Returns aggregate stats + per-variant ``post_rate`` and exact ``calls``/``failures``.
    """
    if not student_clients:
        raise ValueError("student_clients must be non-empty")

    async def _eval_one_variant(idx: int, v: Mapping[str, Any]) -> dict[str, Any]:
        client = student_clients[(rr_offset + idx) % len(student_clients)]
        msgs = build_posttest_messages_omit_teacher(
            dialogue_messages, str(v["problem"]), original_problem=original_problem
        )
        res = await call_student_batched_n(
            client,
            model=student_model,
            messages=msgs,
            total_k=total_k,
            chunk_n=chunk_n,
            temperature=temperature,
            max_tokens=max_tokens,
            semaphore=student_semaphore,
        )
        gt = str(v["answer"])
        v_prob = str(v["problem"])
        n_correct = 0
        grader_calls = 0
        grader_failures = 0
        for resp_text in res["responses"]:
            g = await grader.grade(v_prob, gt, resp_text)
            used_llm = bool(getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False))
            tech_fail = bool(getattr(g, "technical_failure", g.get("tech_failed", False) if isinstance(g, Mapping) else False))
            is_ok = bool(getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False))
            if used_llm:
                grader_calls += 1
            if tech_fail:
                grader_failures += 1
            if is_ok:
                n_correct += 1

        n_scored = len(res["responses"])
        post_rate = (n_correct / n_scored) if n_scored > 0 else 0.0
        p_pre = v.get("p_pre")
        if p_pre is None and v.get("n_correct_hybrid") is not None:
            p_pre = float(v["n_correct_hybrid"]) / float(v.get("n_scored", 16))
        delta = (post_rate - float(p_pre)) if p_pre is not None else None
        return {
            "variant_id": str(v.get("variant_id", f"v{idx}")),
            "n_correct": n_correct,
            "n_scored": n_scored,
            "post_rate": post_rate,
            "p_pre": float(p_pre) if p_pre is not None else None,
            "delta_transfer": delta,
            "student_attempts": int(res["total_attempts"]),
            "student_failed": int(res["failed_attempts"]),
            "grader_calls": grader_calls,
            "grader_failures": grader_failures,
        }

    per_var = list(
        await asyncio.gather(*[_eval_one_variant(i, v) for i, v in enumerate(variants)])
    )
    deltas = [x["delta_transfer"] for x in per_var if x["delta_transfer"] is not None]
    mean_delta = (sum(deltas) / len(deltas)) if deltas else None
    mean_post = (
        sum(x["post_rate"] for x in per_var) / len(per_var) if per_var else 0.0
    )
    return {
        "variants": per_var,
        "mean_post_rate": mean_post,
        "mean_delta_transfer": mean_delta,
        "student_attempts": sum(x["student_attempts"] for x in per_var),
        "student_failed": sum(x["student_failed"] for x in per_var),
        "grader_calls": sum(x["grader_calls"] for x in per_var),
        "grader_failures": sum(x["grader_failures"] for x in per_var),
    }
