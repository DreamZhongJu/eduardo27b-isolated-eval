"""T-060 Qwen4 calls: spine generation + answer check, per-turn progress labels.

The chat backend and the grade function are injected, so the unit tests run without a server,
without ``openai`` and without math-verify. Every record written here stays on Pro 5000 (0600).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.t060_student_graph import student_graph as sg

QWEN4_MODEL = "qwen4-35b-a3b"
# spine: thinking on (the final answer must match the gold answer); labels: thinking off as the
# T-046 / T-048 judges. vLLM's qwen4 reasoning parser keeps the thinking out of ``content``.
SPINE_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384, "thinking": True}
LABEL_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 512, "thinking": False}
LABEL_RETRY_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 512, "thinking": False}
SPINE_SEED0 = 6000
LABEL_RETRY_SEED = 6100

ChatFn = Callable[[str, Mapping[str, Any], Optional[int]], Awaitable[str]]
GradeFn = Callable[[str, str], bool]


def make_openai_chat(base_url: str, model: str = QWEN4_MODEL, timeout: float = 900.0) -> ChatFn:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=0)

    async def chat(prompt: str, sampling: Mapping[str, Any], seed: Optional[int]) -> str:
        kw: dict[str, Any] = {}
        if seed is not None:
            kw["seed"] = int(seed)
        r = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=float(sampling["temperature"]),
            top_p=float(sampling["top_p"]),
            max_tokens=int(sampling["max_tokens"]),
            extra_body={"chat_template_kwargs": {"enable_thinking": bool(sampling["thinking"])}},
            **kw,
        )
        return r.choices[0].message.content or ""

    return chat


def author_grade_fn() -> GradeFn:
    """Author ``eduardo.utils.grade_math_answer``: last \\boxed{} vs gold, exact match then math-verify."""
    from eduardo.utils import grade_math_answer

    def grade(text: str, gold: str) -> bool:
        return float(grade_math_answer(text, gold).get("score", 0.0)) >= 1.0

    return grade


# ------------------------------------------------------------------ private JSONL (0600, append, resumable)

def read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not Path(p).is_file():
        return []
    with Path(p).open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def append_jsonl(p: Path, rec: Mapping[str, Any]) -> None:
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.chmod(p, 0o600)


# ------------------------------------------------------------------ spine

async def gen_spine(chat: ChatFn, tmpl: str, problem: str, gold: str, grade: GradeFn) -> dict[str, Any]:
    """Up to SPINE_MAX_TRIES calls; outcome per try in {ok, api_error, unparsable, wrong_answer}."""
    prompt = sg.render_spine_prompt(tmpl, problem)
    outcomes: list[str] = []
    for attempt in range(sg.SPINE_MAX_TRIES):
        try:
            text = await chat(prompt, SPINE_SAMPLING, SPINE_SEED0 + attempt)
        except Exception:
            outcomes.append("api_error")
            continue
        sp = sg.parse_spine(text)
        if sp is None:
            outcomes.append("unparsable")
            continue
        if not grade(sp["final"], gold):
            outcomes.append("wrong_answer")
            continue
        outcomes.append("ok")
        return {"spine": sp, "outcomes": outcomes}
    return {"spine": None, "outcomes": outcomes}


async def run_spines(chat, tmpl, problems: Sequence[Mapping[str, str]], grade, path: Path, *,
                     prompt_sha: str, concurrency: int) -> dict[str, Optional[dict[str, Any]]]:
    """problems: [{source_id, problem, answer}] -> {source_id: spine or None}; resumes from ``path``."""
    done = {}
    for r in read_jsonl(path):
        if r.get("spine_prompt_sha256") != prompt_sha:
            raise sg.PromptHashError("existing spines.jsonl was written with a different spine prompt")
        done[str(r["source_id"])] = r
    sem = asyncio.Semaphore(int(concurrency))
    lock = asyncio.Lock()

    async def one(p):
        async with sem:
            res = await gen_spine(chat, tmpl, p["problem"], p["answer"], grade)
        rec = {"source_id": p["source_id"], "spine_prompt_sha256": prompt_sha, **res}
        async with lock:
            append_jsonl(path, rec)
            done[p["source_id"]] = rec

    await asyncio.gather(*[one(p) for p in problems if p["source_id"] not in done])
    return {sid: r for sid, r in done.items()}


# ------------------------------------------------------------------ per-turn labels

async def label_turn(chat: ChatFn, tmpl: str, problem: str, steps: Sequence[str], turns: Sequence[str]) -> dict[str, Any]:
    """First call greedy, one retry sampled; outcome per call in {ok, api_error, invalid}."""
    prompt = sg.render_label_prompt(tmpl, problem, steps, turns)
    outcomes: list[str] = []
    for attempt in range(sg.LABEL_MAX_ATTEMPTS):
        sampling, seed = (LABEL_SAMPLING, None) if attempt == 0 else (LABEL_RETRY_SAMPLING, LABEL_RETRY_SEED)
        try:
            text = await chat(prompt, sampling, seed)
        except Exception:
            outcomes.append("api_error")
            continue
        lab = sg.parse_label(text, len(steps))
        if lab is None:
            outcomes.append("invalid")
            continue
        outcomes.append("ok")
        return {"label": [lab[0], lab[1]], "outcomes": outcomes}
    return {"label": None, "outcomes": outcomes}


def label_key(split: str, sid: str, didx: int, turn: int) -> str:
    return f"{split}|{sid}|{didx}|{turn}"


async def run_labels(chat, tmpl, jobs: Sequence[Mapping[str, Any]], path: Path, *,
                     prompt_sha: str, concurrency: int) -> dict[str, dict[str, Any]]:
    """jobs: [{key, problem, steps, turns}] (turns = student turns 1..t) -> {key: record}."""
    done = {}
    for r in read_jsonl(path):
        if r.get("label_prompt_sha256") != prompt_sha:
            raise sg.PromptHashError("existing labels.jsonl was written with a different label prompt")
        done[r["key"]] = r
    sem = asyncio.Semaphore(int(concurrency))
    lock = asyncio.Lock()

    async def one(j):
        async with sem:
            res = await label_turn(chat, tmpl, j["problem"], j["steps"], j["turns"])
        rec = {"key": j["key"], "label_prompt_sha256": prompt_sha, **res}
        async with lock:
            append_jsonl(path, rec)
            done[j["key"]] = rec

    await asyncio.gather(*[one(j) for j in jobs if j["key"] not in done])
    return done
