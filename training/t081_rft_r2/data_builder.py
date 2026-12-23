"""T-081 SFT example builder for R2-sel and R2-rand (supervises current tutor turn ONLY).

Reuses T-053 ``author_render.render_teacher_prompt``, ``prompt_expects_think_open``,
``sft_data_27b.split_train_val``, and ``lossless_state_tail.build_sft_turn`` read-only,
aligned with T-077 Stage 1/2 data-rendering and supervision checks.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.author_render import (
    prompt_expects_think_open,
    render_teacher_prompt,
)
from training.cs_bsp_t053.inventory_cli import split_turn
from training.cs_bsp_t053.lossless_state_tail import (
    DEFAULT_MISSING_TAIL_POLICY,
    PHASES,
    build_sft_turn,
)
from training.cs_bsp_t053.sft_data_27b import split_train_val
from training.t081_rft_r2.config import (
    LOCKED_TEACHER_PROMPT_SHA256,
    load_author_teacher_prompt_template_local,
)


def build_supervision_labels(
    prompt_ids: Sequence[int],
    full_ids: Sequence[int],
) -> list[int]:
    """Return token-level SFT labels where prompt tokens are masked (-100) and ONLY the current
    tutor turn completion tokens are supervised.

    Raises ValueError on any prefix mismatch or empty completion.
    """
    p_len = len(prompt_ids)
    f_len = len(full_ids)
    if p_len == 0:
        raise ValueError("empty prompt_ids")
    if f_len <= p_len:
        raise ValueError(f"empty completion: len(full_ids)={f_len} <= len(prompt_ids)={p_len}")
    if list(full_ids[:p_len]) != list(prompt_ids):
        raise ValueError("prefix_violation: full_ids[:len(prompt_ids)] != prompt_ids")
    labels = [-100] * p_len + list(full_ids[p_len:])
    if any(x == -100 for x in labels[p_len:]):
        raise ValueError("unexpected -100 inside supervised completion span")
    return labels


def build_turn_sft_examples(
    rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    teacher_prompt_tmpl: Optional[str] = None,
    missing_tail_policy: str = DEFAULT_MISSING_TAIL_POLICY,
    history_think: str = "keep",
    max_seq_len: int = 14080,
    eos_text: Optional[str] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build per-turn SFT examples supervising ONLY the current tutor turn."""
    if history_think != "keep":
        raise ValueError(f"T-081 requires history_think='keep', got {history_think!r}")

    if teacher_prompt_tmpl is None:
        tmpl, tmpl_sha = load_author_teacher_prompt_template_local()
        if tmpl_sha != LOCKED_TEACHER_PROMPT_SHA256:
            raise ValueError(f"teacher_prompt_sha256 mismatch: {tmpl_sha}")
    else:
        tmpl = teacher_prompt_tmpl

    eos = eos_text if eos_text is not None else str(getattr(tokenizer, "eos_token", "") or "")
    stats: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    total_supervised_tokens = 0
    total_prompt_tokens = 0

    for rec in rows:
        sid = str(rec["source_id"])
        prob_text = str(rec.get("problem") or "")
        teacher_sys = tmpl.format(problem=prob_text)
        msgs = rec.get("messages") or []
        asst_indices = [
            i for i, m in enumerate(msgs) if str(m.get("role", "")).lower() == "assistant"
        ]
        if not asst_indices:
            stats["segments_no_assistant_turns"] += 1
            continue

        targets_by_idx: dict[int, str] = {}
        seg_examples: list[dict[str, Any]] = []
        seg_ok = True

        for pos, mi in enumerate(asst_indices):
            raw_content = str(msgs[mi].get("content") or "")
            think, vis = split_turn(raw_content)
            if not think.strip():
                stats["turns_rejected_no_think"] += 1
                seg_ok = False
                break
            phase = (
                PHASES[2]
                if pos == len(asst_indices) - 1
                else (PHASES[0] if pos == 0 else PHASES[1])
            )
            out = build_sft_turn(
                think_body=think,
                visible_clean=vis,
                turn_num=pos + 1,
                phase=phase,
                tokenizer=tokenizer,
                missing_tail_policy=missing_tail_policy,
            )
            if not out["ok"]:
                stats["turns_rejected_" + str(out["reason"])] += 1
                seg_ok = False
                break
            targets_by_idx[mi] = out["completion"]

            history: list[dict[str, str]] = []
            for hi, m in enumerate(msgs[:mi]):
                role = str(m.get("role", ""))
                content = str(m.get("content") or "")
                if role == "assistant":
                    content = targets_by_idx.get(hi, content)
                history.append({"role": role, "content": content})

            prompt_text = render_teacher_prompt(
                tokenizer,
                teacher_sys,
                history,
                enable_thinking=True,
                preserve_thinking=True,
            )
            completion_text = str(out["completion"])
            if not prompt_expects_think_open(prompt_text):
                completion_text = "<think>\n" + completion_text
                stats["examples_think_open_added"] += 1
            completion_text = completion_text + eos

            p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            f_ids = tokenizer.encode(prompt_text + completion_text, add_special_tokens=False)
            try:
                labels = build_supervision_labels(p_ids, f_ids)
            except ValueError as exc:
                stats["examples_rejected_" + str(exc).split(":", 1)[0]] += 1
                continue

            if len(f_ids) > int(max_seq_len):
                stats["examples_rejected_too_long"] += 1
                continue

            n_sup = sum(1 for x in labels if x != -100)
            seg_examples.append(
                {
                    "source_id": sid,
                    "dialogue_idx": int(rec.get("dialogue_idx", -1)),
                    "turn_num": pos + 1,
                    "prompt_text": prompt_text,
                    "completion_text": completion_text,
                    "n_prompt_tokens": len(p_ids),
                    "n_supervised_tokens": n_sup,
                    "n_total_tokens": len(f_ids),
                    "tail_action": str(out["tail_action"]),
                }
            )
            stats["examples_built"] += 1
            total_supervised_tokens += n_sup
            total_prompt_tokens += len(p_ids)

        if seg_ok and seg_examples:
            stats["segments_with_examples"] += 1
            examples.extend(seg_examples)

    out_stats = {
        **dict(sorted(stats.items())),
        "n_examples": len(examples),
        "n_problems": len({e["source_id"] for e in examples}),
        "total_prompt_tokens": total_prompt_tokens,
        "total_supervised_tokens": total_supervised_tokens,
        "mean_supervised_tokens_per_turn": round(
            total_supervised_tokens / len(examples), 2
        )
        if examples
        else 0.0,
        "history_think": history_think,
        "max_seq_len": int(max_seq_len),
    }
    return examples, out_stats


def build_paired_r2_sft_splits(
    r2_sel_rows: Sequence[Mapping[str, Any]],
    r2_rand_rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    val_share: float = 0.05,
    seed: int = 42,
    max_seq_len: int = 14080,
    teacher_prompt_tmpl: Optional[str] = None,
) -> dict[str, Any]:
    """Build train/val turn-level SFT splits for both R2-sel and R2-rand and report token gap."""
    sel_ex, sel_stats = build_turn_sft_examples(
        r2_sel_rows,
        tokenizer=tokenizer,
        teacher_prompt_tmpl=teacher_prompt_tmpl,
        max_seq_len=max_seq_len,
    )
    rand_ex, rand_stats = build_turn_sft_examples(
        r2_rand_rows,
        tokenizer=tokenizer,
        teacher_prompt_tmpl=teacher_prompt_tmpl,
        max_seq_len=max_seq_len,
    )
    sel_train, sel_val = split_train_val(sel_ex, val_share=val_share, seed=seed)
    rand_train, rand_val = split_train_val(rand_ex, val_share=val_share, seed=seed)

    sel_sup = sel_stats["total_supervised_tokens"]
    rand_sup = rand_stats["total_supervised_tokens"]
    sup_diff = sel_sup - rand_sup
    sup_rel_pct = round((sup_diff / rand_sup) * 100.0, 2) if rand_sup > 0 else 0.0

    return {
        "r2_sel": {"train": sel_train, "val": sel_val, "stats": sel_stats},
        "r2_rand": {"train": rand_train, "val": rand_val, "stats": rand_stats},
        "comparison": {
            "r2_sel_examples": len(sel_ex),
            "r2_rand_examples": len(rand_ex),
            "r2_sel_supervised_tokens": sel_sup,
            "r2_rand_supervised_tokens": rand_sup,
            "supervised_token_diff": sup_diff,
            "supervised_token_diff_pct": sup_rel_pct,
        },
    }
