"""Author-style prompt rendering shared by the T-053 eval rollout and the SFT builder.

Single source of truth (收件箱 T-053 第 3 条 C): the Dev-100 evaluation loop and the SFT example
builder both call ``render_teacher_prompt``, so a training prompt is token-identical to the prompt
the same arm sees at evaluation time. Whether old ``<think>`` blocks survive in the history is
decided by each model's own chat template -- we never splice generated text ourselves.

Author references (``math-transfer-sol30-api-v2``):
  * ``eval/run_middleturn_eval.py`` ``_render_teacher_prompts`` (l. 383-395): every turn re-renders
    the whole ``conv.teacher_view()`` with ``apply_chat_template(..., add_generation_prompt=True,
    enable_thinking=...)``; ``preserve_thinking`` is never passed.
  * ``LocalVLLMTeacher.count_tokens`` (l. 521):
    ``sum(len(tokenizer.encode(m["content"])) for m in conv.messages)`` -- message contents only,
    no system prompt and no template wrappers.
  * ``eval/run_env_test_eval.py`` ``_has_think_prefill`` (l. 86) / ``resolve_assume_thinking``:
    ``assume_thinking`` is derived from whether the rendered prompt carries a ``<think>`` prefill.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional, Sequence

SENTINEL_SYSTEM = "__T053_SENTINEL_SYSTEM__"
SENTINEL_OPENING = "__T053_SENTINEL_OPENING__"
SENTINEL_THINK = "__T053_SENTINEL_THINK_{i}__"
SENTINEL_VISIBLE = "__T053_SENTINEL_VISIBLE_{i}__"
SENTINEL_REPLY = "__T053_SENTINEL_REPLY_{i}__"
SENTINEL_PAD = "__T053_SENTINEL_PAD__"
THINK_PREFILL_WINDOW = 200
# The author prefill check only looks at the last THINK_PREFILL_WINDOW characters, so probe messages
# are padded far beyond that window -- otherwise a short synthetic turn would make the window reach
# back into the previous assistant message and report a false positive.
_PAD_REPEATS = 24


def teacher_view(system_prompt: str, transcript: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Author ``Conversation.teacher_view``: system + role-mapped messages, raw contents."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": str(system_prompt)}]
    for m in transcript:
        role = str(m.get("role"))
        msgs.append(
            {
                "role": "assistant" if role == "assistant" else "user",
                "content": str(m.get("content") or ""),
            }
        )
    return msgs


def render_teacher_prompt(
    tokenizer: Any,
    system_prompt: str,
    transcript: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool = True,
    preserve_thinking: bool = False,
) -> str:
    """Re-render the whole conversation exactly like the author eval loop does per turn.

    ``preserve_thinking`` is the template's own switch for keeping history ``<think>`` blocks.
    It is only forwarded when True, so the default path stays byte-identical to the author script.
    """
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": enable_thinking,
    }
    if preserve_thinking:
        kwargs["preserve_thinking"] = True
    return str(tokenizer.apply_chat_template(teacher_view(system_prompt, transcript), **kwargs))


def prompt_has_think_prefill(rendered: str) -> bool:
    """Author ``_has_think_prefill``: look only at the tail of the rendered prompt."""
    return "<think>" in (rendered or "")[-THINK_PREFILL_WINDOW:]


def prompt_expects_think_open(rendered: str) -> bool:
    """True when the generation prefix already opened ``<think>`` (training completion must not)."""
    return (rendered or "").rstrip().endswith("<think>")


def resolve_assume_thinking(rendered: str, forced: Optional[bool] = None) -> bool:
    if forced is not None:
        return bool(forced)
    return prompt_has_think_prefill(rendered)


def count_conversation_tokens(tokenizer: Any, transcript: Sequence[Mapping[str, str]]) -> int:
    """Author ``count_tokens``: content tokens of every message, system prompt excluded."""
    return sum(len(tokenizer.encode(str(m.get("content") or ""))) for m in transcript)


def visible_only(content: str) -> str:
    """Drop the ``<think>`` body of one assistant message (measurement-only history mode)."""
    from training.cs_bsp_t053.inventory_cli import split_turn

    _think, vis = split_turn(content or "")
    return vis if vis is not None else str(content or "")


def synthetic_probe_transcript(n_turns: int = 3, *, close_only: bool = False) -> list[dict[str, str]]:
    """Sentinel-only conversation ending on a student reply (next tutor turn is generated).

    ``close_only`` stores each tutor turn the way the eval loop archives it: the continuation after
    the prefilled ``<think>``, i.e. ``thinking</think>visible`` with no opening tag.
    """
    pad = SENTINEL_PAD * _PAD_REPEATS
    tr: list[dict[str, str]] = [{"role": "user", "content": f"{SENTINEL_OPENING}{pad}"}]
    for i in range(1, int(n_turns) + 1):
        open_tag = "" if close_only else "<think>"
        tr.append(
            {
                "role": "assistant",
                "content": (
                    f"{open_tag}{SENTINEL_THINK.format(i=i)}</think>\n\n"
                    f"{SENTINEL_VISIBLE.format(i=i)}{pad}"
                ),
            }
        )
        tr.append({"role": "user", "content": f"{SENTINEL_REPLY.format(i=i)}{pad}"})
    return tr


def _system_header(rendered_with_system: str) -> str:
    idx = rendered_with_system.find(SENTINEL_SYSTEM)
    if idx <= 0:
        return ""
    opener = rendered_with_system[:idx]
    lines = opener.split("\n")
    return (lines[-2] + "\n") if len(lines) >= 2 else opener


def probe_three_turn_template(
    tokenizer: Any,
    *,
    n_turns: int = 3,
) -> dict[str, Any]:
    """Boolean-only probe of one tokenizer's template on a synthetic n-turn teacher_view.

    Returns booleans, counts and hashes only -- never the rendered text.
    """
    transcript = synthetic_probe_transcript(n_turns)
    rendered = render_teacher_prompt(tokenizer, SENTINEL_SYSTEM, transcript, enable_thinking=True)
    rendered_no_think = render_teacher_prompt(
        tokenizer, SENTINEL_SYSTEM, transcript, enable_thinking=False
    )
    msgs_no_sys = [m for m in teacher_view(SENTINEL_SYSTEM, transcript) if m["role"] != "system"]
    rendered_no_sys = str(
        tokenizer.apply_chat_template(
            msgs_no_sys, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
    )

    kept = [SENTINEL_THINK.format(i=i) in rendered for i in range(1, int(n_turns) + 1)]
    header = _system_header(rendered)
    n_sys_blocks = rendered.count(header) if header.strip() else 0
    return {
        "n_history_teacher_turns": int(n_turns),
        "history_think_kept_per_turn": [bool(k) for k in kept],
        "history_think_kept_all": bool(all(kept)),
        "gen_prefix_has_think_open": bool(prompt_has_think_prefill(rendered)),
        "prompt_expects_think_open": bool(prompt_expects_think_open(rendered)),
        "enable_thinking_changes_render": bool(rendered != rendered_no_think),
        "system_header_detected": bool(header.strip()),
        "system_blocks_with_our_system": int(n_sys_blocks),
        "default_system_injected_with_our_system": bool(n_sys_blocks > 1),
        "default_system_injected_when_absent": bool(header.strip() and header in rendered_no_sys),
        "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "rendered_chars": len(rendered),
        "rendered_tokens": len(tokenizer.encode(rendered, add_special_tokens=False)),
        "conversation_tokens": count_conversation_tokens(tokenizer, transcript),
    }


def compare_template_probes(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """Boolean-only comparison of two template probes."""
    keys = (
        "history_think_kept_all",
        "gen_prefix_has_think_open",
        "prompt_expects_think_open",
        "enable_thinking_changes_render",
        "default_system_injected_with_our_system",
        "default_system_injected_when_absent",
    )
    diffs = sorted(k for k in keys if bool(a.get(k)) != bool(b.get(k)))
    return {
        "compared_fields": list(keys),
        "differing_fields": diffs,
        "templates_behave_the_same": not diffs,
        "history_think_kept_a": bool(a.get("history_think_kept_all")),
        "history_think_kept_b": bool(b.get("history_think_kept_all")),
    }
