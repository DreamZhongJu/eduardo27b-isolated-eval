"""T-061 reward: A-2 reward plus the binary CONSOLIDATED term, and the step-advantage payload.

Switch ``off`` delegates to ``route_a_reward_func`` with the same arguments and returns its dict
unchanged, so the pre-port A-2 + kit v12 path is untouched by construction. ``arm_b`` adds
``beta_bin * 1[reached CONSOLIDATED]``; ``arm_g`` adds the same and also carries the per-step
ladder payload the advantage hook needs.

The returned ``t061_*`` fields are numbers only, so verl can stack them per batch; the step list
is packed into one fixed-width int array (``graph_advantage.encode_segment``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.t060_student_graph import qwen4_calls as qc
from training.t060_student_graph import student_graph as sg
from training.t061_graph_rl import graph_advantage as ga
from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl.online_labels import build_rollout_segment

SWITCH_OFF, ARM_B, ARM_G = "off", "arm_b", "arm_g"
MODES = (SWITCH_OFF, ARM_B, ARM_G)

_spines: dict[str, dict[str, Optional[list[str]]]] = {}


def sanitize_source_id(raw: Any) -> str:
    # Mirrors routeA_reward.reward_function._sanitize_source_id; the spine file is keyed the same way.
    return "".join(
        ch for ch in str(raw or "").strip() if ch.isascii() and ch.isprintable() and not ch.isspace()
    )[:128]


def load_spines(path: Path) -> dict[str, Optional[list[str]]]:
    key = str(Path(path).resolve())
    if key in _spines:
        return _spines[key]
    if not Path(path).is_file():
        raise RuntimeError(f"T-061 spine file missing: {path} (Stage 1 writes it)")
    out: dict[str, Optional[list[str]]] = {}
    for rec in qc.read_jsonl(Path(path)):
        if rec.get("spine_prompt_sha256") != sg.PROMPT_SHA256["spine_prompt.txt"]:
            raise sg.PromptHashError("spine file was written with a different spine prompt")
        sp = rec.get("spine")
        out[str(rec["source_id"])] = None if sp is None else list(sp["steps"])
    if not out:
        raise RuntimeError(f"T-061 spine file is empty: {path}")
    _spines[key] = out
    return out


def _chat_backend(kwargs: Mapping[str, Any]) -> qc.ChatFn:
    injected = kwargs.get("t061_chat_fn")
    if injected is not None:
        return injected
    from eduardo.utils import get_async_openai_client

    base = str(kwargs.get("t061_label_api_base") or kwargs["judge_api_base"])
    client = get_async_openai_client(base, str(kwargs.get("judge_api_key_env", "SERVING_API_KEY")))
    model = str(kwargs.get("judge_model", qc.QWEN4_MODEL))

    async def chat(prompt: str, sampling: Mapping[str, Any], seed: Optional[int]) -> str:
        kw: dict[str, Any] = {"seed": int(seed)} if seed is not None else {}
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


def _grade_backend(kwargs: Mapping[str, Any]) -> qc.GradeFn:
    injected = kwargs.get("t061_grade_fn")
    return injected if injected is not None else qc.author_grade_fn()


def _zero_payload() -> dict[str, Any]:
    return {
        "t061_n_steps": 0,
        "t061_steps": [0] * ga.MAX_STEPS,
        "t061_overflow": 0,
        "t061_teach_rej": 0,
        "t061_no_spine": 0,
        "t061_label_fail": 0,
        "t061_no_student_turn": 0,
        "t061_n_label_calls": 0,
        "t061_reached_consolidated": 0,
        "t061_big_k": 0,
    }


async def _augment(
    base: dict[str, Any], *, kwargs: Mapping[str, Any], messages: Any, extra_info: Any
) -> dict[str, Any]:
    extra = dict(extra_info or {})
    problem = str(extra.get("problem") or extra.get("source_problem") or "")
    gold = str(extra.get("answer") or extra.get("source_answer") or "")
    if not problem or not gold:
        raise RuntimeError("T-061 reward needs extra_info['problem'] and extra_info['answer']")
    msgs = messages or extra.get("messages") or []
    sid = sanitize_source_id(extra.get("source_id"))
    if not sid:
        raise RuntimeError("T-061 reward needs extra_info['source_id']")

    spines = load_spines(kwargs.get("t061_spine_jsonl") or hp.SPINE_JSONL)
    label_tmpl = sg.prompt_text(
        "label_prompt.txt",
        prompt_dir=Path(kwargs.get("t061_prompt_dir") or Path(sg.__file__).resolve().parent),
    )
    out = await build_rollout_segment(
        chat=_chat_backend(kwargs),
        grade=_grade_backend(kwargs),
        label_tmpl=label_tmpl,
        spine_steps=spines.get(sid),
        problem=problem,
        gold=gold,
        messages=msgs,
        source_id=sid,
        dialogue_idx=-1,
        judge_teaching=str(base.get("judge_teaching") or "OK"),
        judge_no_leak=str(base.get("judge_no_leak") or "OK"),
        label_concurrency=int(kwargs.get("t061_label_concurrency", 4)),
    )
    seg, stats = out["seg"], out["stats"]
    tutor_before = out["tutor_before"]

    payload = _zero_payload()
    for src, dst in (("teach_rej", "t061_teach_rej"), ("no_spine", "t061_no_spine"),
                     ("label_fail", "t061_label_fail"), ("no_student_turn", "t061_no_student_turn"),
                     ("n_label_calls", "t061_n_label_calls"),
                     ("reached_consolidated", "t061_reached_consolidated")):
        payload[dst] = int(stats.get(src, 0))
    payload["t061_big_k"] = int(seg.get("K") or 0)
    payload["t061_reached_consolidated"] = int(bool(seg.get("reached_consolidated")))
    steps = [(int(tutor_before[t]), a, b) for t, a, b in seg.get("steps") or []
             if 0 <= t < len(tutor_before)]
    if steps:
        try:
            payload["t061_steps"] = ga.encode_segment(steps)
            payload["t061_n_steps"] = len(steps)
        except ga.SegmentTooLong:
            payload["t061_overflow"] = 1

    beta = float(kwargs.get("t061_beta_bin", hp.T061["beta_bin"]))
    res = dict(base)
    res["score"] = float(base["score"]) + beta * payload["t061_reached_consolidated"]
    res.update(payload)
    return res


async def t061_reward_func(
    data_source: str,
    solution_str: Any = None,
    ground_truth: Optional[str] = None,
    extra_info: Optional[dict[str, Any]] = None,
    *,
    messages: Optional[list[dict]] = None,
    tokenizer: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    from training.routeA_reward.reward_function import route_a_reward_func

    mode = str(kwargs.get("t061_mode", SWITCH_OFF))
    if mode not in MODES:
        raise ValueError(f"t061_mode must be one of {MODES}, got {mode!r}")
    base = await route_a_reward_func(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        messages=messages,
        tokenizer=tokenizer,
        **kwargs,
    )
    if mode == SWITCH_OFF:
        return base
    res = await _augment(base, kwargs=kwargs, messages=messages, extra_info=extra_info)
    mode_id = MODES.index(mode)
    res["t061_mode"] = mode_id
    sidecar = str(kwargs.get("t061_label_jsonl") or "").strip()
    if sidecar:
        row = {k: v for k, v in res.items() if k.startswith("t061_")}
        row.update({"source_id": sanitize_source_id((extra_info or {}).get("source_id")),
                    "split": str((extra_info or {}).get("split") or "unknown")})
        Path(sidecar).parent.mkdir(parents=True, exist_ok=True)
        qc.append_jsonl(Path(sidecar), row)
    return res
