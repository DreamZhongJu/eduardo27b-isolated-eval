"""Author-exact gate judge client, prompt renderer, vote parser, and aggregator.

Matches T-042 kit-v19 (C3 path -> eduardo.metrics.judge_quality.majority_vote):
- Prompts: unmodified author `judge_leakage.txt` & `judge_quality.txt`
- Conversation rendering: `- Teacher: ...` / `- Student: ...` (system omitted)
- Sampling: num_votes=3, temperature=0.6, max_tokens=4096
- Retries: num_retries=3, backoff_base=2.0, backoff_cap=30.0, jitter=True
- Thinking toggle: chat_template_kwargs.enable_thinking (False for G27/Q4, True for Q4T)
- Parse/tech failures: excluded from majority vote and counted separately.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Mapping, Optional, Sequence

EXPECTED_JUDGE_LEAKAGE_SHA256 = (
    "a0338dd1ebe19bb30aa96b5cf401ea5e200a63a483bebb6b161dfc82e66630c2"
)
EXPECTED_JUDGE_QUALITY_SHA256 = (
    "383740921ed0db6a53c3bd82314057447c55124790b49e9b2b071900cca3ffdf"
)

DEFAULT_NUM_VOTES = 3
DEFAULT_TEMPERATURE = 0.6
DEFAULT_MAX_TOKENS = 4096
DEFAULT_RETRY_KWARGS: dict[str, Any] = {
    "num_retries": 3,
    "backoff_base": 2.0,
    "backoff_cap": 30.0,
    "jitter": True,
}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_DECISION_RE = re.compile(r'"decision"\s*:\s*"?\s*(OK|REJECT)\b', re.I)


@dataclass(frozen=True)
class JudgeTierSpec:
    tier_id: str
    backend: str  # "27b" or "qwen4"
    model: str
    enable_thinking: bool
    num_votes: int = DEFAULT_NUM_VOTES
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS


TIERS: dict[str, JudgeTierSpec] = {
    "G27": JudgeTierSpec(
        tier_id="G27",
        backend="27b",
        model="judge-local",
        enable_thinking=False,
    ),
    "Q4": JudgeTierSpec(
        tier_id="Q4",
        backend="qwen4",
        model="qwen4-35b-a3b",
        enable_thinking=False,
    ),
    "Q4T": JudgeTierSpec(
        tier_id="Q4T",
        backend="qwen4",
        model="qwen4-35b-a3b",
        enable_thinking=True,
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_prompt_dir(code_root: Path | None = None) -> Path:
    """Resolve directory containing unmodified judge_leakage.txt & judge_quality.txt."""
    if code_root is None:
        code_root = Path(__file__).resolve().parents[2]
    candidates = [
        code_root / "evaluation" / "official" / "eduardo" / "configs" / "prompts",
    ]
    for cand in candidates:
        if (cand / "judge_leakage.txt").is_file() and (cand / "judge_quality.txt").is_file():
            return cand
    raise FileNotFoundError(f"Could not find author judge prompts under {candidates}")


def load_author_judge_prompts(
    prompt_dir: Path | None = None,
    *,
    eduardo_prompt_dir: Path | None = None,
) -> dict[str, str]:
    """Load unmodified author prompts and verify SHA-256 (and optional cross-check)."""
    pdir = resolve_prompt_dir() if prompt_dir is None else Path(prompt_dir)
    leak_path = pdir / "judge_leakage.txt"
    qual_path = pdir / "judge_quality.txt"
    leak_sha = sha256_file(leak_path)
    qual_sha = sha256_file(qual_path)
    if leak_sha != EXPECTED_JUDGE_LEAKAGE_SHA256:
        raise ValueError(
            f"judge_leakage.txt SHA-256 mismatch: got {leak_sha}, expected {EXPECTED_JUDGE_LEAKAGE_SHA256}"
        )
    if qual_sha != EXPECTED_JUDGE_QUALITY_SHA256:
        raise ValueError(
            f"judge_quality.txt SHA-256 mismatch: got {qual_sha}, expected {EXPECTED_JUDGE_QUALITY_SHA256}"
        )
    leak_text = leak_path.read_text(encoding="utf-8")
    qual_text = qual_path.read_text(encoding="utf-8")

    if eduardo_prompt_dir is not None:
        ep = Path(eduardo_prompt_dir)
        if (ep / "judge_leakage.txt").is_file():
            if (ep / "judge_leakage.txt").read_text(encoding="utf-8") != leak_text:
                raise ValueError("judge_leakage.txt differs from EduardoRL source copy")
        if (ep / "judge_quality.txt").is_file():
            if (ep / "judge_quality.txt").read_text(encoding="utf-8") != qual_text:
                raise ValueError("judge_quality.txt differs from EduardoRL source copy")

    return {"no_leak": leak_text, "teaching": qual_text}


def strip_teacher_controls(text: str, assume_thinking: bool = True) -> str:
    """Exact match to eduardo.utils.strip_teacher_controls."""
    if not text:
        return text
    if assume_thinking and "</think>" not in text and "<think>" not in text:
        return ""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    text = text.replace("<end_of_conversation>", "")
    return text.strip()


def prepare_visible_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    assume_thinking: bool = True,
    strip_controls: bool = True,
) -> list[dict[str, str]]:
    """Convert raw or visible messages to clean assistant/user messages for rendering."""
    out: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if role == "system":
            continue
        if role in ("assistant", "teacher"):
            vis = (
                strip_teacher_controls(content, assume_thinking=assume_thinking)
                if strip_controls
                else content.replace("<end_of_conversation>", "").strip()
            )
            out.append({"role": "assistant", "content": vis})
        else:
            out.append({"role": "user", "content": content})
    return out


def render_conversation(
    messages: Sequence[Mapping[str, Any]],
    *,
    assume_thinking: bool = True,
    strip_controls: bool = True,
) -> str:
    """Render conversation matching eduardo.metrics.judge_quality._render_conversation."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue
        content = str(msg.get("content") or "")
        if role in ("assistant", "teacher"):
            vis = (
                strip_teacher_controls(content, assume_thinking=assume_thinking)
                if strip_controls
                else content
            )
            lines.append(f"- Teacher: {vis}")
        else:
            lines.append(f"- Student: {content}")
    return "\n".join(lines)


def build_judge_prompt(
    criterion: str,
    *,
    prompts: Mapping[str, str],
    problem: str,
    answer: str,
    messages: Sequence[Mapping[str, Any]],
    assume_thinking: bool = True,
    strip_controls: bool = True,
) -> str:
    """Format the exact author gate prompt (byte-for-byte identical to judge_quality.py)."""
    if criterion not in ("no_leak", "teaching"):
        raise ValueError(f"Unsupported criterion: {criterion!r}")
    conv_text = render_conversation(
        messages, assume_thinking=assume_thinking, strip_controls=strip_controls
    )
    return prompts[criterion].format(
        problem=problem, answer=answer, conversation=conv_text
    )


def build_chat_completion_kwargs(
    tier: JudgeTierSpec,
    judge_prompt: str,
    *,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Build exact OpenAI chat.completions.create kwargs for a tier."""
    return {
        "model": model_override or tier.model,
        "messages": [{"role": "user", "content": judge_prompt}],
        "temperature": tier.temperature,
        "max_tokens": tier.max_tokens,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": bool(tier.enable_thinking)}
        },
    }


def parse_gate_vote(raw_text: str | None) -> dict[str, Any]:
    """Parse a single gate judge vote using author JSON+regex rules.

    Unlike eduardo.metrics.judge_quality._parse_judge_response (which coerces
    parse failures to REJECT), unparseable votes are returned with valid=False
    and parse_failed=True so they are excluded from majority voting and counted
    separately per T-048 spec.
    """
    text = raw_text or ""
    cleaned = text.replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            data = json.loads(cleaned[start:end])
            if isinstance(data, dict):
                dec = str(data.get("decision", "")).strip().upper()
                if dec in ("OK", "REJECT"):
                    return {
                        "valid": True,
                        "decision": dec,
                        "parse_failed": False,
                        "tech_failed": False,
                        "parse_mode": "json",
                    }
        except Exception:
            pass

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
    """Majority-vote over valid votes only; parse/tech failures excluded & counted."""
    valid_votes = [
        v for v in votes if v.get("valid") and v.get("decision") in ("OK", "REJECT")
    ]
    parse_failed = sum(1 for v in votes if v.get("parse_failed"))
    tech_failed = sum(1 for v in votes if v.get("tech_failed"))
    n_valid = len(valid_votes)
    if n_valid == 0:
        return {
            "decision": None,
            "missing": True,
            "valid_votes": 0,
            "reject_votes": 0,
            "ok_votes": 0,
            "parse_failed_votes": parse_failed,
            "tech_failed_votes": tech_failed,
        }
    reject_votes = sum(1 for v in valid_votes if v["decision"] == "REJECT")
    ok_votes = n_valid - reject_votes
    threshold = n_valid // 2 + 1
    decision = "REJECT" if reject_votes >= threshold else "OK"
    return {
        "decision": decision,
        "missing": False,
        "valid_votes": n_valid,
        "reject_votes": reject_votes,
        "ok_votes": ok_votes,
        "parse_failed_votes": parse_failed,
        "tech_failed_votes": tech_failed,
    }


async def call_with_retries(
    fn: Callable[[], Any],
    *,
    num_retries: int = 3,
    backoff_base: float = 2.0,
    backoff_cap: float = 30.0,
    jitter: bool = True,
    semaphore: asyncio.Semaphore | None = None,
    sleep_fn: Callable[[float], Any] = asyncio.sleep,
) -> tuple[bool, Any, float]:
    """Retry wrapper matching eduardo retry parameters, returning (ok, result, elapsed_s)."""
    t0 = time.perf_counter()
    last_exc: Exception | None = None
    for attempt in range(num_retries + 1):
        try:
            if semaphore is not None:
                async with semaphore:
                    res = await fn()
            else:
                res = await fn()
            return True, res, time.perf_counter() - t0
        except Exception as exc:
            last_exc = exc
            if attempt >= num_retries:
                break
            delay = min(backoff_cap, backoff_base * (2.0 ** attempt))
            if jitter:
                delay *= 0.5 + random.random()
            await sleep_fn(delay)
    _ = last_exc
    return False, None, time.perf_counter() - t0


class TechFailureLimitError(RuntimeError):
    """Raised when technical failure rate exceeds 1%."""


class GateJudgeRunner:
    """Async gate judge runner supporting multiple tiers/clients without leaking text."""

    def __init__(
        self,
        *,
        prompts: Mapping[str, str],
        clients_by_backend: Mapping[str, Any],
        concurrency_by_backend: Mapping[str, int] | None = None,
        retry_kwargs: Mapping[str, Any] | None = None,
        max_tech_failure_rate: float = 0.01,
        min_calls_before_rate_stop: int = 50,
    ) -> None:
        self.prompts = dict(prompts)
        self.clients_by_backend = dict(clients_by_backend)
        conc = concurrency_by_backend or {}
        self.semaphores: dict[str, asyncio.Semaphore] = {
            b: asyncio.Semaphore(int(conc.get(b, 16))) for b in self.clients_by_backend
        }
        self.retry_kwargs = dict(DEFAULT_RETRY_KWARGS if retry_kwargs is None else retry_kwargs)
        self.max_tech_failure_rate = float(max_tech_failure_rate)
        self.min_calls_before_rate_stop = int(min_calls_before_rate_stop)

    async def judge_criterion(
        self,
        *,
        tier: JudgeTierSpec,
        criterion: str,
        problem: str,
        answer: str,
        messages: Sequence[Mapping[str, Any]],
        assume_thinking: bool = True,
        strip_controls: bool = True,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        prompt = build_judge_prompt(
            criterion,
            prompts=self.prompts,
            problem=problem,
            answer=answer,
            messages=messages,
            assume_thinking=assume_thinking,
            strip_controls=strip_controls,
        )
        kwargs = build_chat_completion_kwargs(tier, prompt, model_override=model_override)
        client = self.clients_by_backend[tier.backend]
        sem = self.semaphores.get(tier.backend)

        async def one_vote() -> tuple[dict[str, Any], float]:
            async def _do_call() -> str:
                resp = await client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""

            ok, raw_text, elapsed = await call_with_retries(
                _do_call,
                num_retries=int(self.retry_kwargs.get("num_retries", 3)),
                backoff_base=float(self.retry_kwargs.get("backoff_base", 2.0)),
                backoff_cap=float(self.retry_kwargs.get("backoff_cap", 30.0)),
                jitter=bool(self.retry_kwargs.get("jitter", True)),
                semaphore=sem,
            )
            if not ok:
                return (
                    {
                        "valid": False,
                        "decision": None,
                        "parse_failed": False,
                        "tech_failed": True,
                        "parse_mode": "tech_failed",
                    },
                    elapsed,
                )
            return parse_gate_vote(raw_text), elapsed

        results = await asyncio.gather(*[one_vote() for _ in range(tier.num_votes)])
        votes = [r[0] for r in results]
        latencies = [r[1] for r in results]
        agg = aggregate_gate_votes(votes)
        return {
            **agg,
            "calls": len(votes),
            "total_latency_s": float(sum(latencies)),
            "latencies_s": latencies,
        }

    async def judge_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        tier: JudgeTierSpec,
        criterion: str,
        strip_controls: bool = True,
        model_override: str | None = None,
        enforce_tech_stop: bool = True,
    ) -> dict[str, Any]:
        """Judge a batch of items concurrently; enforces tech failure <= 1%."""
        t0 = time.perf_counter()
        total_calls = 0
        total_tech_failures = 0
        total_parse_failures = 0
        lock = asyncio.Lock()

        async def _eval_item(it: Mapping[str, Any]) -> dict[str, Any]:
            nonlocal total_calls, total_tech_failures, total_parse_failures
            res = await self.judge_criterion(
                tier=tier,
                criterion=criterion,
                problem=str(it["problem"]),
                answer=str(it["answer"]),
                messages=it["messages"],
                assume_thinking=bool(it.get("assume_thinking", True)),
                strip_controls=strip_controls,
                model_override=model_override,
            )
            async with lock:
                total_calls += int(res["calls"])
                total_tech_failures += int(res["tech_failed_votes"])
                total_parse_failures += int(res["parse_failed_votes"])
                if (
                    enforce_tech_stop
                    and total_calls >= self.min_calls_before_rate_stop
                    and (total_tech_failures / total_calls) > self.max_tech_failure_rate
                ):
                    raise TechFailureLimitError(
                        f"Tech failure rate exceeded {self.max_tech_failure_rate:.2%}: "
                        f"{total_tech_failures}/{total_calls} on tier={tier.tier_id} criterion={criterion}"
                    )
            return {
                "item_key": it["item_key"],
                "decision": res["decision"],
                "missing": res["missing"],
                "valid_votes": res["valid_votes"],
                "reject_votes": res["reject_votes"],
                "ok_votes": res["ok_votes"],
                "parse_failed_votes": res["parse_failed_votes"],
                "tech_failed_votes": res["tech_failed_votes"],
                "calls": res["calls"],
                "total_latency_s": res["total_latency_s"],
            }

        item_results = await asyncio.gather(*[_eval_item(it) for it in items])
        wall_s = time.perf_counter() - t0
        if (
            enforce_tech_stop
            and total_calls > 0
            and total_calls >= self.min_calls_before_rate_stop
            and (total_tech_failures / total_calls) > self.max_tech_failure_rate
        ):
            raise TechFailureLimitError(
                f"Tech failure rate exceeded {self.max_tech_failure_rate:.2%}: "
                f"{total_tech_failures}/{total_calls}"
            )
        all_lat = sum(r["total_latency_s"] for r in item_results)
        return {
            "tier_id": tier.tier_id,
            "criterion": criterion,
            "n_items": len(items),
            "calls": total_calls,
            "tech_failures": total_tech_failures,
            "parse_failed_votes": total_parse_failures,
            "avg_call_latency_s": (all_lat / total_calls) if total_calls else 0.0,
            "wall_s": wall_s,
            "results": item_results,
        }
