"""Causal-order <think> normalization and per-turn SFT dataset builder for T-052.

Key guarantees (T-052 Redlines #2 & #3):
  1. Loads verbatim 21-line author ``teacher_prompt.txt`` (zero <cs_bsp_protocol>,
     zero <cs_bsp_memory>) for every SFT training example's ``system`` message.
  2. Reorders / compresses each selected tutor turn's ``<think>...</think>`` into
     strict autoregressive causal order:
       [<=250-word local derivation/verification]
       [Spine] 1) ... -> 2) ... -> 3) ...
       [State] turn=<t>/10 | step=<k>/<K> | diag=<...> | conf=<VERIFIED|UNCERTAIN>
       [Phase] <PHASE_1_ALIGN | PHASE_2_SYNTHESIZE | PHASE_3_CLOSE>
       [Plan] <one-line action matching visible reply>
     WITHOUT altering the verified visible tutor reply.
  3. Renders each turn using Qwen3.5's native ``apply_chat_template(..., enable_thinking=True)``
     with historical ``<think>`` stripped, and computes exact token-level loss masks where
     ``labels != -100`` covers ONLY the target assistant turn's
     ``<think>...</think>visible_reply<eos>``.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    assert_messages_no_private_tags,
    assert_no_private_tags,
    extract_cs_bsp_status_lines,
    parse_cs_bsp_thinking_tags,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.cs_bsp_t052.batch_n_clients import call_qwen4_text

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
AUTHOR_TEACHER_PROMPT_PATH = (
    CODE_ROOT / "evaluation" / "official" / "eduardo" / "configs" / "prompts" / "teacher_prompt.txt"
)

_LEAKED_STATUS_LINE_RE = re.compile(
    r"(?im)^[ \t]*\[(?:Spine|State|Phase|Plan)\][^\n]*(?:\n|$)"
)
_CAUSAL_TAIL_RE = re.compile(
    r"\[Spine\]\s*[^\n]+\n"
    r"\[State\]\s*[^\n]+\n"
    r"\[Phase\]\s*(?:PHASE_1_ALIGN|PHASE_2_SYNTHESIZE|PHASE_3_CLOSE)\s*\n"
    r"\[Plan\]\s*[^\n]+\s*$",
    re.IGNORECASE,
)

THINK_NORMALIZE_PROMPT = (
    "You are a data formatter converting a math tutor's private thinking into a compact, "
    "strictly structured causal-order reasoning trace.\n"
    "Do NOT change or rewrite the tutor's visible reply. Only produce the cleaned private thinking body "
    "(do NOT include <think> or </think> tags).\n\n"
    "Problem:\n{problem}\n\n"
    "Visible Conversation History Before This Turn:\n{history_text}\n\n"
    "Original Tutor Private Thinking (turn {turn_num}/10):\n{raw_think}\n\n"
    "Tutor Visible Reply (FIXED, must match your [Plan]):\n{visible_reply}\n\n"
    "Output format (STRICT — follow exact order):\n"
    "1. First write 100-220 words of concise local algebraic/pedagogical reasoning: "
    "for Turn 1 derive the 2-3 step canonical solution spine; for Turn 2+ verify the student's "
    "latest step against the spine.\n"
    "2. Then end with EXACTLY these 4 lines as the very last 4 lines (nothing after [Plan]):\n"
    "[Spine] 1) <core setup/equation> -> 2) <key transformation> -> 3) <verified result>\n"
    "[State] turn={turn_num}/10 | step=<k>/<K> | diag=<NO_ATTEMPT|OFF_SPINE|CONCEPT_GAP|CALC_SLIP|SOLVED_RAW|CONSOLIDATED> | conf=<VERIFIED|UNCERTAIN>\n"
    "[Phase] <PHASE_1_ALIGN | PHASE_2_SYNTHESIZE | PHASE_3_CLOSE>\n"
    "[Plan] <one-line pedagogical action matching the visible reply>"
)


def load_author_teacher_prompt_template(
    path: Path = AUTHOR_TEACHER_PROMPT_PATH,
) -> tuple[str, str]:
    """Load verbatim 21-line author teacher_prompt.txt and return (template, sha256)."""
    raw = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    # Sanity check: must contain {problem} and must NOT contain CS-BSP tags
    if "{problem}" not in raw:
        raise ValueError(f"Author teacher_prompt.txt missing '{{problem}}': {path}")
    for forbidden in ("<cs_bsp_protocol>", "<cs_bsp_memory>"):
        if forbidden in raw:
            raise ValueError(f"Author teacher_prompt.txt contaminated with {forbidden}")
    return raw, digest


def strip_leaked_protocol_lines_from_visible(visible_text: str) -> str:
    """Remove any accidental [Spine]/[State]/[Phase]/[Plan] lines leaked outside </think>."""
    cleaned = _LEAKED_STATUS_LINE_RE.sub("", visible_text or "")
    return cleaned.strip()


def approx_token_count(text: str, tokenizer: Any = None) -> int:
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    # Conservative fallback (~1.3 tokens per whitespace word)
    words = (text or "").split()
    return int(len(words) * 1.35)


def is_causal_think_compliant(
    think_body: str,
    *,
    max_tokens: int = 450,
    tokenizer: Any = None,
) -> tuple[bool, dict[str, Any]]:
    """Check whether ``think_body`` has all 4 canonical lines at the very end and <= max_tokens."""
    body = (think_body or "").strip()
    if not body:
        return False, {"reason": "empty", "tokens": 0}
    n_tok = approx_token_count(body, tokenizer=tokenizer)
    tags = parse_cs_bsp_thinking_tags(body)
    has_tail = bool(_CAUSAL_TAIL_RE.search(body))
    all_lines = extract_cs_bsp_status_lines(body)
    has_all_4 = all(all_lines.get(k) for k in ("spine", "state", "phase", "plan"))
    ok = (
        has_tail
        and has_all_4
        and bool(tags.get("state_parsed"))
        and bool(tags.get("phase_parsed"))
        and (n_tok <= int(max_tokens))
    )
    return ok, {
        "tokens": n_tok,
        "has_tail": has_tail,
        "has_all_4": has_all_4,
        "phase": tags.get("phase"),
        "diag": tags.get("diag"),
        "conf": tags.get("conf"),
    }


def _strip_outer_think_tags(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^<think>\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*</think>$", "", s, flags=re.IGNORECASE)
    return s.strip()


def _fallback_deterministic_causal_think(
    raw_think: str,
    *,
    turn_num: int,
    visible_reply: str,
    has_eoc: bool,
    prior_spine: Optional[str] = None,
    max_tokens: int = 450,
    tokenizer: Any = None,
) -> str:
    """Deterministic fallback that guarantees canonical 4 status lines at end AND <= max_tokens."""
    lines = extract_cs_bsp_status_lines(raw_think or "")
    body_no_tags = _LEAKED_STATUS_LINE_RE.sub("", _strip_outer_think_tags(raw_think or "")).strip()
    if not body_no_tags:
        body_no_tags = "Verify the student's current progress and guide the next algebraic step."

    spine = (lines.get("spine") or prior_spine or "1) Set up key relation -> 2) Simplify -> 3) Verify answer").strip()
    if len(spine) > 180:
        spine = spine[:177].rstrip() + "..."
    if has_eoc:
        phase = "PHASE_3_CLOSE"
        diag = "CONSOLIDATED"
    elif "\\boxed{" in (visible_reply or "") or "3-part" in (visible_reply or "").lower() or "blueprint" in (visible_reply or "").lower():
        phase = "PHASE_2_SYNTHESIZE"
        diag = "SOLVED_RAW"
    else:
        phase = (lines.get("phase") or "PHASE_1_ALIGN").strip().upper()
        if phase not in ("PHASE_1_ALIGN", "PHASE_2_SYNTHESIZE", "PHASE_3_CLOSE"):
            phase = "PHASE_1_ALIGN"
        diag = "OFF_SPINE" if turn_num > 1 else "NO_ATTEMPT"

    state = lines.get("state")
    if not state or not parse_cs_bsp_thinking_tags(f"[State] {state}").get("state_parsed"):
        state = f"turn={turn_num}/10 | step=1/3 | diag={diag} | conf=VERIFIED"
    else:
        state = state.strip()
        if len(state) > 120:
            state = f"turn={turn_num}/10 | step=1/3 | diag={diag} | conf=VERIFIED"

    plan = (lines.get("plan") or "Guide the student cleanly along the solution spine.").strip()
    if len(plan) > 140:
        plan = plan[:137].rstrip() + "..."

    tail = (
        f"[Spine] {spine}\n"
        f"[State] {state}\n"
        f"[Phase] {phase}\n"
        f"[Plan] {plan}"
    )
    tail_tok = approx_token_count(tail, tokenizer=tokenizer)
    budget = max(32, int(max_tokens) - tail_tok - 8)

    # Trim body precisely so body + tail <= max_tokens
    if tokenizer is not None:
        try:
            body_ids = tokenizer.encode(body_no_tags, add_special_tokens=False)
            if len(body_ids) > budget:
                body_no_tags = tokenizer.decode(body_ids[:budget], skip_special_tokens=True).strip()
        except Exception:
            words = body_no_tags.split()
            max_w = max(20, int(budget * 0.65))
            if len(words) > max_w:
                body_no_tags = " ".join(words[:max_w])
    else:
        words = body_no_tags.split()
        max_w = max(20, int(budget * 0.65))
        if len(words) > max_w:
            body_no_tags = " ".join(words[:max_w])

    if not body_no_tags:
        body_no_tags = "Check student progress and select the next step."
    return f"{body_no_tags}\n{tail}"


async def normalize_dialogue_thinks_async(
    dialogue: Mapping[str, Any],
    *,
    qwen4_client: Any,
    qwen4_model: str = "qwen4-35b-a3b",
    max_think_tokens: int = 450,
    tokenizer: Any = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """Normalize every tutor turn's ``<think>`` in a dialogue into causal order.

    Never modifies the visible reply (except stripping accidental leaked protocol tags).
    Returns a new dialogue dict with ``normalized_turns`` and stats.
    """
    problem = str(dialogue["problem"])
    raw_msgs = list(dialogue.get("messages") or [])
    history_visible: list[dict[str, str]] = []
    normalized_turns: list[dict[str, Any]] = []
    tutor_turn_idx = 0
    prior_spine: Optional[str] = None
    rewritten_count = 0
    qwen4_calls = 0
    qwen4_failures = 0

    for msg in raw_msgs:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        if role == "system":
            continue
        if role == "user":
            vis_u = strip_teacher_controls_local(content, assume_thinking=False)
            history_visible.append({"role": "user", "content": vis_u})
            continue
        if role != "assistant":
            continue

        tutor_turn_idx += 1
        has_eoc = END_OF_CONVERSATION in content
        split = split_teacher_thinking_and_visible(content, assume_thinking=True)
        think_raw = str(split["thinking"])
        vis_raw = str(split["visible_clean"])
        vis_clean = strip_leaked_protocol_lines_from_visible(vis_raw)
        if has_eoc and END_OF_CONVERSATION not in vis_clean:
            vis_clean = f"{vis_clean}\n{END_OF_CONVERSATION}" if vis_clean else END_OF_CONVERSATION

        think_body = _strip_outer_think_tags(think_raw)
        ok_existing, _info = is_causal_think_compliant(
            think_body, max_tokens=max_think_tokens, tokenizer=tokenizer
        )
        final_think = think_body
        was_rewritten = False

        if not ok_existing:
            hist_str = "\n".join(
                f"[{'Tutor' if h['role'] == 'assistant' else 'Student'}]: {h['content']}"
                for h in history_visible
            )
            prompt = THINK_NORMALIZE_PROMPT.format(
                problem=problem,
                history_text=hist_str if hist_str else "(Turn 1: student has not spoken yet)",
                turn_num=tutor_turn_idx,
                raw_think=think_body[:3500],
                visible_reply=vis_clean,
            )
            qwen4_calls += 1
            ok_call, out_txt = await call_qwen4_text(
                qwen4_client,
                model=qwen4_model,
                prompt=prompt,
                temperature=0.2,
                max_tokens=768,
                semaphore=semaphore,
            )
            if ok_call and out_txt.strip():
                cand = _strip_outer_think_tags(out_txt)
                ok_cand, _ = is_causal_think_compliant(
                    cand, max_tokens=max_think_tokens, tokenizer=tokenizer
                )
                if ok_cand:
                    final_think = cand
                else:
                    final_think = _fallback_deterministic_causal_think(
                        cand,
                        turn_num=tutor_turn_idx,
                        visible_reply=vis_clean,
                        has_eoc=has_eoc,
                        prior_spine=prior_spine,
                        max_tokens=max_think_tokens,
                        tokenizer=tokenizer,
                    )
            else:
                qwen4_failures += 1
                final_think = _fallback_deterministic_causal_think(
                    think_body,
                    turn_num=tutor_turn_idx,
                    visible_reply=vis_clean,
                    has_eoc=has_eoc,
                    prior_spine=prior_spine,
                    max_tokens=max_think_tokens,
                    tokenizer=tokenizer,
                )
            was_rewritten = True
            rewritten_count += 1

        parsed_lines = extract_cs_bsp_status_lines(final_think)
        if parsed_lines.get("spine"):
            prior_spine = parsed_lines["spine"]

        ok_final, final_info = is_causal_think_compliant(
            final_think, max_tokens=max_think_tokens, tokenizer=tokenizer
        )
        normalized_turns.append(
            {
                "turn_num": tutor_turn_idx,
                "history_visible": [dict(h) for h in history_visible],
                "think_body": final_think,
                "visible_reply": vis_clean,
                "was_rewritten": was_rewritten,
                "causal_compliant": ok_final,
                "think_tokens": final_info.get("tokens", 0),
                "phase": final_info.get("phase"),
            }
        )
        # Historical assistant turn stores ONLY visible reply (without <end_of_conversation>)
        hist_vis_no_eoc = vis_clean.replace(END_OF_CONVERSATION, "").strip()
        history_visible.append({"role": "assistant", "content": hist_vis_no_eoc})

    return {
        "source_id": str(dialogue["source_id"]),
        "dialogue_idx": int(dialogue.get("dialogue_idx", 0)),
        "problem": problem,
        "difficulty_bucket": str(dialogue.get("difficulty_bucket", "unknown")),
        "normalized_turns": normalized_turns,
        "n_turns": len(normalized_turns),
        "n_rewritten": rewritten_count,
        "all_causal_compliant": bool(
            normalized_turns and all(t["causal_compliant"] for t in normalized_turns)
        ),
        "qwen4_calls": qwen4_calls,
        "qwen4_failures": qwen4_failures,
    }


def format_keep_think_assistant_content(think_body: str, visible_clean: str) -> str:
    """Canonical historical assistant turn content for ``preserve_thinking=True`` (shared by SFT v3 & Eval v3).

    Stripping the leading ``<think>...</think>\\n\\n`` block recovers ``visible_clean`` byte-for-byte.
    """
    clean_think = str(think_body or "").replace("<think>", "").replace("</think>", "").strip()
    return f"<think>\n{clean_think}\n</think>\n\n{visible_clean}"


def strip_formatted_keep_think_to_visible(formatted_content: str) -> str:
    """Inverse of ``format_keep_think_assistant_content``: returns the exact visible portion."""
    raw = str(formatted_content or "")
    if "</think>" not in raw:
        return raw
    after = raw.split("</think>", 1)[1]
    if after.startswith("\n\n"):
        return after[2:]
    if after.startswith("\n"):
        return after[1:]
    return after


def build_keep_think_history_from_turns(
    turns: Sequence[Mapping[str, Any]],
    turn_idx: int,
) -> list[dict[str, str]]:
    """Build v3 ``preserve_thinking=True`` history for ``turns[turn_idx]``.

    Uses the EXACT byte-identical v2 historical visible text stored in
    ``turns[turn_idx]['history_visible']`` and prepends ``<think>...</think>``
    containing each prior turn's normalized ``think_body``.
    """
    hist_v2 = turns[turn_idx].get("history_visible") or []
    out: list[dict[str, str]] = []
    asst_k = 0
    for msg in hist_v2:
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        if role == "assistant":
            if asst_k >= turn_idx:
                raise AssertionError(
                    f"Historical assistant index {asst_k} >= turn_idx {turn_idx}"
                )
            prior_think = str(turns[asst_k].get("think_body") or "")
            out.append(
                {
                    "role": "assistant",
                    "content": format_keep_think_assistant_content(prior_think, content),
                }
            )
            asst_k += 1
        else:
            out.append({"role": role, "content": content})
    if asst_k != turn_idx:
        raise AssertionError(
            f"Expected {turn_idx} historical assistant turn(s) before turn {turn_idx + 1}, got {asst_k}"
        )
    return out


def render_sft_turn_and_mask(
    *,
    problem: str,
    history_visible: Sequence[Mapping[str, str]],
    think_body: str,
    visible_reply: str,
    teacher_prompt_template: str,
    tokenizer: Any,
    max_seq_length: int = 8192,
    preserve_thinking: bool = False,
) -> dict[str, Any]:
    """Render one per-turn SFT example using native ``apply_chat_template(..., enable_thinking=True)``.

    Hard invariants:
      - ``system`` is byte-identical to ``teacher_prompt_template.format(problem=problem)``
        (author 21-line prompt, zero ``<cs_bsp_protocol>``, zero ``<cs_bsp_memory>``).
      - When ``preserve_thinking=False`` (v1/v2): historical turns contain ZERO ``<think>``
        or private tags.
      - When ``preserve_thinking=True`` (v3): historical ``user`` turns contain ZERO private tags,
        historical ``assistant`` turns carry ``<think>...</think>\\n\\n<visible>`` whose visible
        part contains ZERO private tags, and ``preserve_thinking=True`` is explicitly passed to
        ``tokenizer.apply_chat_template``.
      - ``labels[:prompt_len] == -100`` and ``labels[prompt_len:] == input_ids[prompt_len:]``
        covering ONLY ``<think>...</think>...visible_reply<eos>``.
    """
    system_content = teacher_prompt_template.format(problem=problem)
    for forbidden in ("<cs_bsp_protocol>", "<cs_bsp_memory>"):
        if forbidden in system_content:
            raise AssertionError(f"Forbidden tag {forbidden} in SFT system prompt")

    if preserve_thinking:
        for idx, h in enumerate(history_visible):
            role = str(h.get("role") or "")
            content = str(h.get("content") or "")
            if role == "assistant":
                if not content.startswith("<think>\n") or "</think>" not in content:
                    raise AssertionError(
                        f"v3 keep-think assistant history[{idx}] missing <think>...</think> wrapper"
                    )
                vis_part = strip_formatted_keep_think_to_visible(content)
                assert_no_private_tags(
                    vis_part, context=f"sft_v3_history_assistant[{idx}]_visible"
                )
            else:
                assert_no_private_tags(content, context=f"sft_v3_history_{role}[{idx}]")
    else:
        assert_messages_no_private_tags(history_visible, context="sft_history_visible")

    prefix_messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
    for h in history_visible:
        prefix_messages.append({"role": str(h["role"]), "content": str(h["content"])})

    target_assistant_content = format_keep_think_assistant_content(
        think_body, visible_reply.strip()
    )
    full_messages = prefix_messages + [{"role": "assistant", "content": target_assistant_content}]

    tmpl_kwargs: dict[str, Any] = {"enable_thinking": True}
    if preserve_thinking:
        tmpl_kwargs["preserve_thinking"] = True

    prompt_gen = tokenizer.apply_chat_template(
        prefix_messages,
        tokenize=False,
        add_generation_prompt=True,
        **tmpl_kwargs,
    )
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
        **tmpl_kwargs,
    )

    # Qwen3.5/3.6 template with add_generation_prompt=True, enable_thinking=True appends
    # '<|im_start|>assistant\n<think>\n'. Strip the trailing '<think>\n' so loss starts at '<think>'.
    if prompt_gen.endswith("<think>\n"):
        prompt_header = prompt_gen[: -len("<think>\n")]
    elif prompt_gen.endswith("<think>"):
        prompt_header = prompt_gen[: -len("<think>")]
    else:
        prompt_header = prompt_gen

    if not full_text.startswith(prompt_header):
        raise AssertionError(
            "Chat template mismatch: full_text does not start with prompt_header"
        )

    target_text = full_text[len(prompt_header) :]
    if not target_text.startswith("<think>"):
        raise AssertionError(
            f"Target span must start with '<think>', got prefix: {target_text[:32]!r}"
        )

    prompt_ids = tokenizer.encode(prompt_header, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    # Handle potential BPE boundary merge at the exact seam between prompt_header and '<think>'
    if full_ids[: len(prompt_ids)] != prompt_ids:
        target_ids = tokenizer.encode(target_text, add_special_tokens=False)
        full_ids = list(prompt_ids) + list(target_ids)

    prompt_len = len(prompt_ids)
    truncated = len(full_ids) > int(max_seq_length)
    if truncated:
        full_ids = full_ids[: int(max_seq_length)]

    labels = [-100] * min(prompt_len, len(full_ids)) + list(full_ids[prompt_len:])
    if len(labels) != len(full_ids):
        raise AssertionError("labels length mismatch with input_ids")

    return {
        "input_ids": full_ids,
        "labels": labels,
        "prompt_len": prompt_len,
        "seq_len": len(full_ids),
        "target_len": max(0, len(full_ids) - prompt_len),
        "truncated": truncated,
        "system_content": system_content,
        "prompt_header": prompt_header,
        "prompt_gen": prompt_gen,
        "target_text": target_text,
        "preserve_thinking": bool(preserve_thinking),
    }


def build_sft_dataset_splits(
    normalized_dialogues: Sequence[Mapping[str, Any]],
    *,
    teacher_prompt_template: str,
    tokenizer: Any,
    max_seq_length: int = 8192,
    val_problem_ratio: float = 0.05,
    seed: int = 42,
    out_dir: Optional[Path] = None,
    preserve_thinking: bool = False,
) -> dict[str, Any]:
    """Build train/val per-turn SFT JSONL splits (grouped strictly by source_id)."""
    source_ids = sorted({str(d["source_id"]) for d in normalized_dialogues})
    rng = random.Random(int(seed))
    rng.shuffle(source_ids)
    n_val = max(1, int(round(len(source_ids) * float(val_problem_ratio)))) if len(source_ids) > 1 else 0
    val_sids = set(source_ids[:n_val])

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seq_lens: list[int] = []
    truncation_count = 0

    for d in normalized_dialogues:
        sid = str(d["source_id"])
        d_idx = int(d.get("dialogue_idx", 0))
        prob = str(d["problem"])
        is_val = sid in val_sids
        turns = list(d.get("normalized_turns") or [])
        for t_idx, t in enumerate(turns):
            hist_for_turn = (
                build_keep_think_history_from_turns(turns, t_idx)
                if preserve_thinking
                else t["history_visible"]
            )
            rendered = render_sft_turn_and_mask(
                problem=prob,
                history_visible=hist_for_turn,
                think_body=t["think_body"],
                visible_reply=t["visible_reply"],
                teacher_prompt_template=teacher_prompt_template,
                tokenizer=tokenizer,
                max_seq_length=max_seq_length,
                preserve_thinking=preserve_thinking,
            )
            seq_lens.append(int(rendered["seq_len"]))
            if rendered["truncated"]:
                truncation_count += 1
            row = {
                "source_id": sid,
                "dialogue_idx": d_idx,
                "turn_num": int(t["turn_num"]),
                "input_ids": rendered["input_ids"],
                "labels": rendered["labels"],
                "prompt_len": int(rendered["prompt_len"]),
                "seq_len": int(rendered["seq_len"]),
            }
            if is_val:
                val_rows.append(row)
            else:
                train_rows.append(row)

    def _pct(vals: list[int], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
        return float(s[idx])

    if out_dir is not None:
        out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name, rows in (("train_sft.jsonl", train_rows), ("val_sft.jsonl", val_rows)):
            p = out_dir / name
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")

    return {
        "n_dialogues": len(normalized_dialogues),
        "n_unique_sources": len(source_ids),
        "n_val_sources": len(val_sids),
        "n_train_turns": len(train_rows),
        "n_val_turns": len(val_rows),
        "truncation_count": truncation_count,
        "seq_len_p50": _pct(seq_lens, 0.50),
        "seq_len_p90": _pct(seq_lens, 0.90),
        "seq_len_max": max(seq_lens) if seq_lens else 0,
        "preserve_thinking": bool(preserve_thinking),
        "max_seq_length": int(max_seq_length),
    }
