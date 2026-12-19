"""T-077 dual-path A7/B3 SFT data builder and automated diff auditor (CPU only, 0 GPU).

Guarantees:
  1. Reproduces T-053 A7 filtering, normalization, rendering, tokenization, and problem-level
     train/val split verbatim (fixed landed keys, never mid-loop counters).
  2. Builds B3 strictly from the frozen A7 landed segments/turns by removing only protocol-defined
     [Spine]/[State]/[Phase]/[Plan] lines from tutor private reasoning (<think>) in BOTH the
     current supervised target and all prior assistant turns in the prompt history.
  3. Never re-filters, re-splits, drops, or truncates after state removal.
  4. Audits 1:1 key alignment, non-state content hash equality, zero state residuals in B3 target
     and history, supervised/prompt/total token shifts, and exact A7 3-epoch step-plan replay.
  5. Outputs aggregate counts and SHA-256 hashes only (zero plaintext in logs or summaries).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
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
from training.cs_bsp_t053.pairs_inventory import is_mid_hard, load_jsonl
from training.cs_bsp_t053.sft_data_27b import (
    DEFAULT_HISTORY_THINK,
    _eligible_segment,
    _pct,
    split_train_val,
    write_jsonl,
)
from training.cs_bsp_t053.sft_smoke_27b import build_input_and_labels
from training.cs_bsp_t053.sft_train_27b import build_epoch_step_plan
from training.t077_state_sft.state_strip import (
    classify_state_presence,
    format_completion_from_think_and_visible,
    non_state_think_hash,
    sha256_text,
    split_completion_think_visible,
    strip_state_lines_from_think,
)

# Frozen T-053 expected real-data reference counts (from 组织/结果/T-053_阶段1.md & T-077 card)
T053_EXPECTED_FROZEN_COUNTS = {
    "segments_total": 1800,
    "source_problems_total": 900,
    "segments_with_examples": 1226,
    "problems_covered": 722,
    "n_landed_examples": 7110,
    "n_train_examples": 6763,
    "n_val_examples": 347,
    "expected_total_opt_steps": 530,
    "expected_warmup_steps": 53,
}


def example_key(ex: Mapping[str, Any]) -> tuple[str, int, int]:
    return (str(ex["source_id"]), int(ex["dialogue_idx"]), int(ex["turn_num"]))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_keys(examples: Sequence[Mapping[str, Any]]) -> str:
    payload = "\n".join(f"{k[0]}|{k[1]}|{k[2]}" for k in (example_key(e) for e in examples))
    return sha256_text(payload)


def _render_and_tokenize(
    *,
    tokenizer: Any,
    teacher_sys: str,
    history: Sequence[Mapping[str, str]],
    raw_completion: str,
    eos: str,
) -> dict[str, Any]:
    prompt_text = render_teacher_prompt(
        tokenizer,
        teacher_sys,
        list(history),
        enable_thinking=True,
        preserve_thinking=True,
    )
    completion_text = raw_completion
    think_open_added = False
    if not prompt_expects_think_open(prompt_text):
        completion_text = "<think>\n" + completion_text
        think_open_added = True
    completion_text = completion_text + eos
    p_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    f_ids = list(tokenizer.encode(prompt_text + completion_text, add_special_tokens=False))
    prefix_ok = f_ids[: len(p_ids)] == p_ids
    n_sup = max(0, len(f_ids) - len(p_ids)) if prefix_ok else 0
    return {
        "prompt_text": prompt_text,
        "completion_text": completion_text,
        "n_prompt_tokens": len(p_ids),
        "n_total_tokens": len(f_ids),
        "n_supervised_tokens": n_sup,
        "prefix_ok": prefix_ok,
        "think_open_added": think_open_added,
    }


def build_a7_and_b3_examples(
    rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    teacher_prompt_tmpl: str,
    missing_tail_policy: str = DEFAULT_MISSING_TAIL_POLICY,
    history_think: str = DEFAULT_HISTORY_THINK,
    max_seq_len: int = 14080,
    eos_text: Optional[str] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reproduce A7 exactly per T-053 and derive paired B3 examples without re-filtering.

    Returns ``(a7_examples, b3_examples, build_meta)`` with guaranteed 1:1 index alignment.
    """
    if history_think != "keep":
        raise ValueError(f"T-077 requires history_think='keep', got {history_think!r}")

    eos = eos_text if eos_text is not None else str(getattr(tokenizer, "eos_token", "") or "")
    stats: Counter = Counter()
    a7_examples: list[dict[str, Any]] = []
    b3_examples: list[dict[str, Any]] = []
    source_problems: set[str] = set()
    problems_covered: set[str] = set()
    bucket_of: dict[str, str] = {}

    for rec in rows:
        stats["segments_total"] += 1
        sid = str(rec["source_id"])
        source_problems.add(sid)
        bucket_of[sid] = str(rec.get("difficulty_bucket", ""))
        if not _eligible_segment(rec):
            stats["segments_rejected_segment_filter"] += 1
            continue
        msgs = list(rec.get("messages") or [])
        asst_idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        if not asst_idx:
            stats["segments_rejected_no_assistant"] += 1
            continue

        teacher_sys = teacher_prompt_tmpl.format(problem=str(rec["problem"]))
        seg_ok = True
        seg_a7: list[dict[str, Any]] = []
        seg_b3: list[dict[str, Any]] = []
        a7_targets_by_idx: dict[int, str] = {}
        b3_targets_by_idx: dict[int, str] = {}
        turn_meta_by_idx: dict[int, dict[str, Any]] = {}

        for pos, mi in enumerate(asst_idx):
            stats["turns_seen"] += 1
            think, vis = split_turn(str(msgs[mi].get("content") or ""))
            if think is None:
                stats["turns_rejected_no_think"] += 1
                seg_ok = False
                break
            phase = PHASES[2] if pos == len(asst_idx) - 1 else (PHASES[0] if pos == 0 else PHASES[1])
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
            stats["turns_tail_" + str(out["tail_action"])] += 1

            a7_comp_raw = out["completion"]
            a7_think, a7_vis = split_completion_think_visible(a7_comp_raw, eos_text="")
            a7_targets_by_idx[mi] = a7_comp_raw

            # B3 transformation on this tutor turn's think body (strictly from A7 turn)
            strip_res = strip_state_lines_from_think(a7_think)
            b3_comp_raw = format_completion_from_think_and_visible(strip_res["think"], a7_vis)
            b3_targets_by_idx[mi] = b3_comp_raw
            turn_meta_by_idx[mi] = {
                "a7_think": a7_think,
                "a7_vis": a7_vis,
                "b3_think": strip_res["think"],
                "b3_vis": a7_vis,
                "strip_res": strip_res,
            }

            # Build A7 & B3 histories (verbatim T-053 sft_data_27b logic)
            a7_history: list[dict[str, str]] = []
            b3_history: list[dict[str, str]] = []
            hist_asst_audit: list[dict[str, Any]] = []
            student_msgs_a7: list[str] = []
            student_msgs_b3: list[str] = []

            for hi, m in enumerate(msgs[:mi]):
                role = str(m.get("role"))
                content = str(m.get("content") or "")
                if role == "assistant":
                    a7_c = a7_targets_by_idx.get(hi, content)
                    b3_c = b3_targets_by_idx.get(hi, content)
                    a7_history.append({"role": role, "content": a7_c})
                    b3_history.append({"role": role, "content": b3_c})
                    if hi in turn_meta_by_idx:
                        tm = turn_meta_by_idx[hi]
                        hist_asst_audit.append(
                            {
                                "a7_non_state_hash": non_state_think_hash(tm["a7_think"]),
                                "b3_non_state_hash": non_state_think_hash(tm["b3_think"]),
                                "a7_vis_hash": sha256_text(tm["a7_vis"]),
                                "b3_vis_hash": sha256_text(tm["b3_vis"]),
                                "a7_state_lines": tm["strip_res"]["presence_before"]["total_lines"],
                                "b3_residual_lines": tm["strip_res"]["residual_after"]["total_lines"],
                            }
                        )
                else:
                    a7_history.append({"role": role, "content": content})
                    b3_history.append({"role": role, "content": content})
                    student_msgs_a7.append(content)
                    student_msgs_b3.append(content)

            a7_rt = _render_and_tokenize(
                tokenizer=tokenizer,
                teacher_sys=teacher_sys,
                history=a7_history,
                raw_completion=a7_comp_raw,
                eos=eos,
            )
            if a7_rt["think_open_added"]:
                stats["examples_think_open_added"] += 1
            if not a7_rt["prefix_ok"]:
                stats["examples_rejected_prefix_violation"] += 1
                continue
            if a7_rt["n_total_tokens"] > int(max_seq_len):
                stats["examples_rejected_too_long"] += 1
                continue

            # Frozen A7 turn accepted -> render & tokenize B3 WITHOUT re-filtering/dropping!
            b3_rt = _render_and_tokenize(
                tokenizer=tokenizer,
                teacher_sys=teacher_sys,
                history=b3_history,
                raw_completion=b3_comp_raw,
                eos=eos,
            )

            common_key = {
                "source_id": sid,
                "dialogue_idx": int(rec.get("dialogue_idx", -1)),
                "turn_num": pos + 1,
                "tail_action": str(out["tail_action"]),
            }
            a7_ex = {
                **common_key,
                "prompt_text": a7_rt["prompt_text"],
                "completion_text": a7_rt["completion_text"],
                "n_prompt_tokens": a7_rt["n_prompt_tokens"],
                "n_total_tokens": a7_rt["n_total_tokens"],
                "n_supervised_tokens": a7_rt["n_supervised_tokens"],
                "sys_hash": sha256_text(teacher_sys),
                "student_hash": sha256_text("\n\x1f\n".join(student_msgs_a7)),
                "non_state_think_hash": non_state_think_hash(a7_think),
                "visible_hash": sha256_text(a7_vis),
                "target_state_category": strip_res["presence_before"]["category"],
                "target_state_lines": strip_res["presence_before"]["total_lines"],
                "history_state_lines": sum(h["a7_state_lines"] for h in hist_asst_audit),
                "history_audit": hist_asst_audit,
            }
            b3_ex = {
                **common_key,
                "prompt_text": b3_rt["prompt_text"],
                "completion_text": b3_rt["completion_text"],
                "n_prompt_tokens": b3_rt["n_prompt_tokens"],
                "n_total_tokens": b3_rt["n_total_tokens"],
                "n_supervised_tokens": b3_rt["n_supervised_tokens"],
                "a7_n_total_tokens": a7_rt["n_total_tokens"],
                "b3_prefix_ok": b3_rt["prefix_ok"],
                "b3_empty_think_after_strip": strip_res["empty_after_strip"],
                "b3_target_changed": strip_res["changed"],
                "b3_history_changed": b3_rt["prompt_text"] != a7_rt["prompt_text"],
                "b3_target_residual_lines": strip_res["residual_after"]["total_lines"],
                "b3_history_residual_lines": sum(h["b3_residual_lines"] for h in hist_asst_audit),
                "sys_hash": sha256_text(teacher_sys),
                "student_hash": sha256_text("\n\x1f\n".join(student_msgs_b3)),
                "non_state_think_hash": non_state_think_hash(strip_res["think"]),
                "visible_hash": sha256_text(a7_vis),
                "target_state_category_before": strip_res["presence_before"]["category"],
                "history_audit": hist_asst_audit,
            }
            seg_a7.append(a7_ex)
            seg_b3.append(b3_ex)
            stats["examples_built_midloop"] += 1

        if seg_ok and seg_a7:
            stats["segments_with_examples"] += 1
            a7_examples.extend(seg_a7)
            b3_examples.extend(seg_b3)
            problems_covered.add(sid)

    mid = {s for s in problems_covered if is_mid_hard(bucket_of.get(s, ""))}
    meta = {
        **dict(stats),
        "source_problems_total": len(source_problems),
        "problems_covered": len(problems_covered),
        "problems_covered_mid_hard": len(mid),
        "mid_hard_share": (len(mid) / len(problems_covered)) if problems_covered else 0.0,
        "n_landed_examples": len(a7_examples),
        "missing_tail_policy": missing_tail_policy,
        "history_think": history_think,
        "max_seq_len": int(max_seq_len),
    }
    return a7_examples, b3_examples, meta


def _token_summary(vals: Sequence[int]) -> dict[str, Any]:
    srt = sorted(int(v) for v in vals)
    total = int(sum(srt))
    return {
        "total": total,
        "mean": round(total / len(srt), 2) if srt else 0.0,
        "p50": _pct(srt, 50.0),
        "p90": _pct(srt, 90.0),
        "max": int(srt[-1]) if srt else 0,
    }


def build_epoch_step_plan_with_length_key(
    examples: Sequence[Mapping[str, Any]],
    *,
    length_key: str = "n_total_tokens",
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    seed: int = 42,
    epoch: int = 0,
) -> list[list[list[list[int]]]]:
    """Invoke T-053 ``build_epoch_step_plan`` using a chosen length field (e.g. ``a7_n_total_tokens``)."""
    proxy = [{"n_total_tokens": int(e[length_key])} for e in examples]
    return build_epoch_step_plan(
        proxy,
        world_size=world_size,
        global_batch_size=global_batch_size,
        max_tokens_per_micro=max_tokens_per_micro,
        max_micro_bs=max_micro_bs,
        seed=seed,
        epoch=epoch,
    )


def audit_step_plan_replay(
    a7_train: Sequence[Mapping[str, Any]],
    b3_train: Sequence[Mapping[str, Any]],
    *,
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    seed: int = 42,
    epochs: int = 3,
    warmup_ratio: float = 0.10,
) -> dict[str, Any]:
    """Verify exact 3-epoch batching & optimizer-step replay when B3 buckets by A7 lengths."""
    if len(a7_train) < world_size or len(b3_train) < world_size:
        return {
            "skipped": True,
            "reason": f"n_train={len(a7_train)} < world_size={world_size}",
        }
    a7_per_epoch: list[int] = []
    b3_replay_per_epoch: list[int] = []
    b3_own_per_epoch: list[int] = []
    exact_match_all = True
    max_b3_micro_tokens = 0
    b3_micro_over_cap = 0

    for ep in range(int(epochs)):
        p_a7 = build_epoch_step_plan_with_length_key(
            a7_train,
            length_key="n_total_tokens",
            world_size=world_size,
            global_batch_size=global_batch_size,
            max_tokens_per_micro=max_tokens_per_micro,
            max_micro_bs=max_micro_bs,
            seed=seed,
            epoch=ep,
        )
        p_b3_replay = build_epoch_step_plan_with_length_key(
            b3_train,
            length_key="a7_n_total_tokens",
            world_size=world_size,
            global_batch_size=global_batch_size,
            max_tokens_per_micro=max_tokens_per_micro,
            max_micro_bs=max_micro_bs,
            seed=seed,
            epoch=ep,
        )
        p_b3_own = build_epoch_step_plan_with_length_key(
            b3_train,
            length_key="n_total_tokens",
            world_size=world_size,
            global_batch_size=global_batch_size,
            max_tokens_per_micro=max_tokens_per_micro,
            max_micro_bs=max_micro_bs,
            seed=seed,
            epoch=ep,
        )
        a7_per_epoch.append(len(p_a7))
        b3_replay_per_epoch.append(len(p_b3_replay))
        b3_own_per_epoch.append(len(p_b3_own))
        if p_a7 != p_b3_replay:
            exact_match_all = False
        for step in p_b3_replay:
            for micro in step:
                for rk_indices in micro:
                    if not rk_indices:
                        continue
                    worst = max(int(b3_train[idx]["n_total_tokens"]) for idx in rk_indices)
                    mtok = worst * len(rk_indices)
                    if mtok > max_b3_micro_tokens:
                        max_b3_micro_tokens = mtok
                    if mtok > max_tokens_per_micro and len(rk_indices) > 1:
                        b3_micro_over_cap += 1

    total_a7 = sum(a7_per_epoch)
    total_b3_replay = sum(b3_replay_per_epoch)
    total_b3_own = sum(b3_own_per_epoch)
    warmup_a7 = max(1, int(round(total_a7 * float(warmup_ratio))))
    warmup_b3_replay = max(1, int(round(total_b3_replay * float(warmup_ratio))))
    return {
        "skipped": False,
        "world_size": world_size,
        "global_batch_size": global_batch_size,
        "max_tokens_per_micro": max_tokens_per_micro,
        "max_micro_bs": max_micro_bs,
        "seed": seed,
        "epochs": epochs,
        "a7_per_epoch_steps": a7_per_epoch,
        "b3_replay_per_epoch_steps": b3_replay_per_epoch,
        "b3_own_length_per_epoch_steps": b3_own_per_epoch,
        "a7_total_opt_steps": total_a7,
        "a7_warmup_steps": warmup_a7,
        "b3_replay_total_opt_steps": total_b3_replay,
        "b3_replay_warmup_steps": warmup_b3_replay,
        "b3_own_length_total_opt_steps": total_b3_own,
        "plan_exact_match_a7": exact_match_all,
        "max_b3_micro_tokens_under_replay": max_b3_micro_tokens,
        "b3_micro_over_cap_count": b3_micro_over_cap,
    }


def audit_a7_vs_b3(
    a7_train: Sequence[Mapping[str, Any]],
    a7_val: Sequence[Mapping[str, Any]],
    b3_train: Sequence[Mapping[str, Any]],
    b3_val: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    max_seq_len: int = 14080,
    eos_text: str = "",
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    seed: int = 42,
    epochs: int = 3,
    dev100_source_ids: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Run comprehensive automated diff checks across train & val splits."""
    a7_all = list(a7_train) + list(a7_val)
    b3_all = list(b3_train) + list(b3_val)

    a7_train_keys = [example_key(e) for e in a7_train]
    b3_train_keys = [example_key(e) for e in b3_train]
    a7_val_keys = [example_key(e) for e in a7_val]
    b3_val_keys = [example_key(e) for e in b3_val]

    train_key_mismatches = int(a7_train_keys != b3_train_keys)
    val_key_mismatches = int(a7_val_keys != b3_val_keys)
    duplicate_keys = len(a7_all) - len(set(a7_train_keys + a7_val_keys))

    a7_train_sids = {str(e["source_id"]) for e in a7_train}
    a7_val_sids = {str(e["source_id"]) for e in a7_val}
    b3_train_sids = {str(e["source_id"]) for e in b3_train}
    b3_val_sids = {str(e["source_id"]) for e in b3_val}
    split_problem_mismatches = int(a7_train_sids != b3_train_sids or a7_val_sids != b3_val_sids)
    train_val_problem_overlap = len(a7_train_sids & a7_val_sids) + len(b3_train_sids & b3_val_sids)
    dev100_overlap = (
        len((a7_train_sids | a7_val_sids) & set(dev100_source_ids))
        if dev100_source_ids is not None
        else None
    )

    non_state_think_mismatches = 0
    visible_reply_mismatches = 0
    student_msg_mismatches = 0
    system_prompt_mismatches = 0
    history_non_state_mismatches = 0
    b3_target_state_residuals = 0
    b3_history_state_residuals = 0
    b3_prefix_violations = 0
    b3_over_max_seq_len = 0
    b3_empty_think_after_strip = 0
    b3_longer_than_a7 = 0
    b3_mask_check_failures = 0

    n_orig_no_state_target = 0
    n_orig_partial_state_target = 0
    n_orig_full_state_target = 0
    n_orig_no_state_any = 0
    n_changed_target = 0
    n_changed_history = 0
    n_changed_any = 0

    for a7, b3 in zip(a7_all, b3_all):
        if a7["non_state_think_hash"] != b3["non_state_think_hash"]:
            non_state_think_mismatches += 1
        if a7["visible_hash"] != b3["visible_hash"]:
            visible_reply_mismatches += 1
        if a7["student_hash"] != b3["student_hash"]:
            student_msg_mismatches += 1
        if a7["sys_hash"] != b3["sys_hash"]:
            system_prompt_mismatches += 1

        b3_th, b3_vis = split_completion_think_visible(b3["completion_text"], eos_text=eos_text)
        a7_th, a7_vis = split_completion_think_visible(a7["completion_text"], eos_text=eos_text)
        if non_state_think_hash(a7_th) != non_state_think_hash(b3_th):
            non_state_think_mismatches += 1
        if sha256_text(a7_vis) != sha256_text(b3_vis):
            visible_reply_mismatches += 1
        if classify_state_presence(b3_th)["total_lines"] > 0:
            b3_target_state_residuals += 1
        if int(b3.get("b3_target_residual_lines", 0)) > 0:
            b3_target_state_residuals += 1
        if int(b3.get("b3_history_residual_lines", 0)) > 0:
            b3_history_state_residuals += 1
        if classify_state_presence(b3["prompt_text"])["total_lines"] > 0:
            b3_history_state_residuals += 1

        for ha in b3.get("history_audit") or []:
            if ha["a7_non_state_hash"] != ha["b3_non_state_hash"] or ha["a7_vis_hash"] != ha["b3_vis_hash"]:
                history_non_state_mismatches += 1

        if not b3.get("b3_prefix_ok", True):
            b3_prefix_violations += 1
        if int(b3["n_total_tokens"]) > int(max_seq_len):
            b3_over_max_seq_len += 1
        if b3.get("b3_empty_think_after_strip", False):
            b3_empty_think_after_strip += 1
        if int(b3["n_total_tokens"]) > int(a7["n_total_tokens"]):
            b3_longer_than_a7 += 1

        if tokenizer is not None:
            try:
                f_ids, labels = build_input_and_labels(tokenizer, b3["prompt_text"], b3["completion_text"])
                n_prompt = int(b3["n_prompt_tokens"])
                if (
                    len(f_ids) != int(b3["n_total_tokens"])
                    or any(x != -100 for x in labels[:n_prompt])
                    or any(x == -100 for x in labels[n_prompt:])
                ):
                    b3_mask_check_failures += 1
            except Exception:
                b3_mask_check_failures += 1

        cat = str(a7.get("target_state_category", "none"))
        if cat == "none":
            n_orig_no_state_target += 1
        elif cat == "partial":
            n_orig_partial_state_target += 1
        else:
            n_orig_full_state_target += 1

        if int(a7.get("target_state_lines", 0)) == 0 and int(a7.get("history_state_lines", 0)) == 0:
            n_orig_no_state_any += 1
        t_chg = bool(b3.get("b3_target_changed", False))
        h_chg = bool(b3.get("b3_history_changed", False))
        if t_chg:
            n_changed_target += 1
        if h_chg:
            n_changed_history += 1
        if t_chg or h_chg:
            n_changed_any += 1

    a7_sup = _token_summary([e["n_supervised_tokens"] for e in a7_all])
    b3_sup = _token_summary([e["n_supervised_tokens"] for e in b3_all])
    a7_train_sup = _token_summary([e["n_supervised_tokens"] for e in a7_train])
    b3_train_sup = _token_summary([e["n_supervised_tokens"] for e in b3_train])
    a7_val_sup = _token_summary([e["n_supervised_tokens"] for e in a7_val])
    b3_val_sup = _token_summary([e["n_supervised_tokens"] for e in b3_val])
    a7_tot = _token_summary([e["n_total_tokens"] for e in a7_all])
    b3_tot = _token_summary([e["n_total_tokens"] for e in b3_all])
    a7_prm = _token_summary([e["n_prompt_tokens"] for e in a7_all])
    b3_prm = _token_summary([e["n_prompt_tokens"] for e in b3_all])

    sup_delta = b3_sup["total"] - a7_sup["total"]
    sup_delta_pct = round(100.0 * sup_delta / max(1, a7_sup["total"]), 4)
    prm_delta = b3_prm["total"] - a7_prm["total"]
    prm_delta_pct = round(100.0 * prm_delta / max(1, a7_prm["total"]), 4)

    step_plan = audit_step_plan_replay(
        a7_train,
        b3_train,
        world_size=world_size,
        global_batch_size=global_batch_size,
        max_tokens_per_micro=max_tokens_per_micro,
        max_micro_bs=max_micro_bs,
        seed=seed,
        epochs=epochs,
    )

    hard_checks = {
        "key_alignment_ok": (train_key_mismatches == 0 and val_key_mismatches == 0 and duplicate_keys == 0),
        "split_parity_ok": (split_problem_mismatches == 0 and train_val_problem_overlap == 0),
        "non_state_content_ok": (
            non_state_think_mismatches == 0
            and visible_reply_mismatches == 0
            and student_msg_mismatches == 0
            and system_prompt_mismatches == 0
            and history_non_state_mismatches == 0
        ),
        "zero_state_residuals_ok": (b3_target_state_residuals == 0 and b3_history_state_residuals == 0),
        "zero_prefix_and_trunc_ok": (
            b3_prefix_violations == 0 and b3_over_max_seq_len == 0 and b3_mask_check_failures == 0
        ),
        "dev100_anti_leak_ok": (dev100_overlap is None or dev100_overlap == 0),
        "step_plan_replay_ok": (
            bool(step_plan.get("skipped"))
            or (
                bool(step_plan.get("plan_exact_match_a7"))
                and int(step_plan.get("b3_micro_over_cap_count", 0)) == 0
            )
        ),
    }

    return {
        "audit_pass": all(hard_checks.values()),
        "hard_checks": hard_checks,
        "counts": {
            "n_a7_train": len(a7_train),
            "n_a7_val": len(a7_val),
            "n_b3_train": len(b3_train),
            "n_b3_val": len(b3_val),
            "n_train_problems": len(a7_train_sids),
            "n_val_problems": len(a7_val_sids),
            "train_key_mismatches": train_key_mismatches,
            "val_key_mismatches": val_key_mismatches,
            "duplicate_keys": duplicate_keys,
            "split_problem_mismatches": split_problem_mismatches,
            "train_val_problem_overlap": train_val_problem_overlap,
            "dev100_overlap": dev100_overlap,
            "non_state_think_mismatches": non_state_think_mismatches,
            "visible_reply_mismatches": visible_reply_mismatches,
            "student_msg_mismatches": student_msg_mismatches,
            "system_prompt_mismatches": system_prompt_mismatches,
            "history_non_state_mismatches": history_non_state_mismatches,
            "b3_target_state_residuals": b3_target_state_residuals,
            "b3_history_state_residuals": b3_history_state_residuals,
            "b3_prefix_violations": b3_prefix_violations,
            "b3_over_max_seq_len": b3_over_max_seq_len,
            "b3_mask_check_failures": b3_mask_check_failures,
            "b3_empty_think_after_strip": b3_empty_think_after_strip,
            "b3_longer_than_a7": b3_longer_than_a7,
        },
        "state_breakdown": {
            "target_originally_no_state": n_orig_no_state_target,
            "target_originally_partial_state": n_orig_partial_state_target,
            "target_originally_full_state": n_orig_full_state_target,
            "both_target_and_history_originally_no_state": n_orig_no_state_any,
            "actually_changed_target": n_changed_target,
            "actually_changed_history": n_changed_history,
            "actually_changed_any": n_changed_any,
        },
        "tokens": {
            "a7_supervised_all": a7_sup,
            "b3_supervised_all": b3_sup,
            "a7_supervised_train": a7_train_sup,
            "b3_supervised_train": b3_train_sup,
            "a7_supervised_val": a7_val_sup,
            "b3_supervised_val": b3_val_sup,
            "supervised_delta_tokens": sup_delta,
            "supervised_delta_pct": sup_delta_pct,
            "a7_prompt_all": a7_prm,
            "b3_prompt_all": b3_prm,
            "prompt_delta_tokens": prm_delta,
            "prompt_delta_pct": prm_delta_pct,
            "a7_total_all": a7_tot,
            "b3_total_all": b3_tot,
        },
        "step_plan_replay": step_plan,
        "key_hashes": {
            "a7_train_keys_sha256": sha256_keys(a7_train),
            "b3_train_keys_sha256": sha256_keys(b3_train),
            "a7_val_keys_sha256": sha256_keys(a7_val),
            "b3_val_keys_sha256": sha256_keys(b3_val),
        },
    }


def _strip_audit_fields_for_training(rows: Sequence[Mapping[str, Any]], *, is_b3: bool) -> list[dict[str, Any]]:
    keep = [
        "source_id",
        "dialogue_idx",
        "turn_num",
        "prompt_text",
        "completion_text",
        "n_prompt_tokens",
        "n_total_tokens",
        "n_supervised_tokens",
        "tail_action",
    ]
    if is_b3:
        keep.append("a7_n_total_tokens")
    return [{k: r[k] for k in keep if k in r} for r in rows]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-077 A7/B3 dual-path SFT data builder & diff auditor (CPU only)")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-audit-json", required=True)
    ap.add_argument("--dev100-val-parquet", default="")
    ap.add_argument("--missing-tail-policy", default=DEFAULT_MISSING_TAIL_POLICY)
    ap.add_argument("--max-seq-len", type=int, default=14080)
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--global-batch-size", type=int, default=32)
    ap.add_argument("--max-tokens-per-micro", type=int, default=9216)
    ap.add_argument("--max-micro-bs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--check-t053-frozen", action="store_true")
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer
    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template

    rows = load_jsonl(Path(a.train_jsonl))
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir, local_files_only=True, trust_remote_code=False)
    tmpl, _ = load_author_teacher_prompt_template()
    eos = str(getattr(tok, "eos_token", "") or "")

    a7_all, b3_all, meta = build_a7_and_b3_examples(
        rows,
        tokenizer=tok,
        teacher_prompt_tmpl=tmpl,
        missing_tail_policy=a.missing_tail_policy,
        history_think="keep",
        max_seq_len=int(a.max_seq_len),
        eos_text=eos,
    )
    a7_train, a7_val = split_train_val(a7_all, val_share=float(a.val_share), seed=int(a.seed))
    b3_train, b3_val = split_train_val(b3_all, val_share=float(a.val_share), seed=int(a.seed))

    dev100_sids: Optional[set[str]] = None
    if a.dev100_val_parquet:
        import pyarrow.parquet as pq

        tbl = pq.read_table(a.dev100_val_parquet)
        col = "source_id" if "source_id" in tbl.column_names else "id"
        dev100_sids = {str(x) for x in tbl[col].to_pylist()}

    audit = audit_a7_vs_b3(
        a7_train,
        a7_val,
        b3_train,
        b3_val,
        tokenizer=tok,
        max_seq_len=int(a.max_seq_len),
        eos_text=eos,
        world_size=int(a.world_size),
        global_batch_size=int(a.global_batch_size),
        max_tokens_per_micro=int(a.max_tokens_per_micro),
        max_micro_bs=int(a.max_micro_bs),
        seed=int(a.seed),
        epochs=int(a.epochs),
        dev100_source_ids=dev100_sids,
    )

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_a7_tr = out_dir / "a7_train.jsonl"
    p_a7_va = out_dir / "a7_val.jsonl"
    p_b3_tr = out_dir / "b3_train.jsonl"
    p_b3_va = out_dir / "b3_val.jsonl"

    write_jsonl(p_a7_tr, _strip_audit_fields_for_training(a7_train, is_b3=False))
    write_jsonl(p_a7_va, _strip_audit_fields_for_training(a7_val, is_b3=False))
    write_jsonl(p_b3_tr, _strip_audit_fields_for_training(b3_train, is_b3=True))
    write_jsonl(p_b3_va, _strip_audit_fields_for_training(b3_val, is_b3=True))

    if a.check_t053_frozen:
        actual_frozen = {
            "segments_total": int(meta["segments_total"]),
            "source_problems_total": int(meta["source_problems_total"]),
            "segments_with_examples": int(meta["segments_with_examples"]),
            "problems_covered": int(meta["problems_covered"]),
            "n_landed_examples": int(meta["n_landed_examples"]),
            "n_train_examples": len(a7_train),
            "n_val_examples": len(a7_val),
            "expected_total_opt_steps": int(audit["step_plan_replay"].get("a7_total_opt_steps", -1)),
            "expected_warmup_steps": int(audit["step_plan_replay"].get("a7_warmup_steps", -1)),
        }
        mismatches = {
            k: {"expected": v, "actual": actual_frozen[k]}
            for k, v in T053_EXPECTED_FROZEN_COUNTS.items()
            if actual_frozen[k] != v
        }
        frozen_match = {
            "checked": True,
            "all_match": len(mismatches) == 0,
            "mismatches": mismatches,
        }
    else:
        frozen_match = {"checked": False, "all_match": True, "mismatches": {}}

    summary = {
        "build_meta": meta,
        "audit": audit,
        "t053_frozen_match": frozen_match,
        "file_sha256": {
            "train_jsonl": sha256_file(Path(a.train_jsonl)),
            "a7_train_jsonl": sha256_file(p_a7_tr),
            "a7_val_jsonl": sha256_file(p_a7_va),
            "b3_train_jsonl": sha256_file(p_b3_tr),
            "b3_val_jsonl": sha256_file(p_b3_va),
        },
    }
    out_json = Path(a.out_audit_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_json, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    ok = bool(audit["audit_pass"]) and bool(frozen_match["all_match"])
    rc = 0 if ok else 2
    print(f"status: {'T077_DATA_AUDIT_PASS' if ok else 'T077_DATA_AUDIT_FAIL'}")
    print(f"rc: {rc}")
    print("calls: 0")
    print(f"failures: {0 if ok else 1}")
    print(f"landed_examples: {meta['n_landed_examples']} (train={len(a7_train)}, val={len(a7_val)})")
    print(f"problems_covered: {meta['problems_covered']} (segments={meta['segments_with_examples']})")
    print(f"audit_pass: {audit['audit_pass']}")
    print(f"t053_frozen_match: {frozen_match['all_match']}")
    print(f"supervised_tokens_a7: {audit['tokens']['a7_supervised_all']['total']}")
    print(f"supervised_tokens_b3: {audit['tokens']['b3_supervised_all']['total']}")
    print(f"supervised_delta_pct: {audit['tokens']['supervised_delta_pct']}")
    print(f"step_plan_a7_steps: {audit['step_plan_replay'].get('a7_total_opt_steps')}")
    print(f"step_plan_b3_replay_exact: {audit['step_plan_replay'].get('plan_exact_match_a7')}")
    print(f"b3_train_sha256: {summary['file_sha256']['b3_train_jsonl']}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
