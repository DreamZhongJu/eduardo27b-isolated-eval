"""Standalone read-only verifier for T-077 {a7,b3}_{train,val}.jsonl (Rework 2, Inbox #5).

Guarantees:
  - Does NOT import ``data_builder.py`` or ``state_strip.py`` and does NOT reuse any pre-recorded
    hashes or metadata from ``data_builder``.
  - Parses final rendered ``prompt_text`` and ``completion_text`` directly into chat messages.
  - Verifies historical empty-think rendering strictly against Qwen3.6's native template line 103:
    ``<think>\\n\\n</think>\\n\\n<visible>`` (TWO newlines; missing-one-newline is REJECTED).
  - When ``tokenizer`` / ``--tokenizer-dir`` is supplied, ALSO re-renders expected B3 history
    through T-053 ``render_teacher_prompt`` and checks ``build_input_and_labels`` (prefix, EOS,
    loss mask, token counts, zero truncation).
  - Reconciles old v2 counts (3,314 broad vs 3,313 exact ``fc7037a`` v2 vs 3,311 v3-keepends bug),
    separating empty-value tags, no-space non-empty tags, actual B3 residuals, and A7-derived vs
    B3-observed empty-think counts for both train and val.
  - Exits 0 iff all checks pass; exits 2 on ANY failure. Zero plaintext output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.author_render import render_teacher_prompt
from training.cs_bsp_t053.sft_data_27b import _pct
from training.cs_bsp_t053.sft_smoke_27b import build_input_and_labels
from training.cs_bsp_t053.sft_train_27b import build_epoch_step_plan

_IM_MSG_RE = re.compile(r"<\|im_start\|>([^\n]+)\n(.*?)<\|im_end\|>\n", re.DOTALL)
_TAGS_LOWER = ("[spine]", "[state]", "[phase]", "[plan]")
_ENGLISH_WORD_SUFFIXES = ("ment", "ments", "ning", "ned", "s", "ed", "ing", "er", "ers", "al")

# Exact fc7037a (v2) regexes (used strictly for old-v2 diagnostic cross-tab reconciliation)
_V2_EXACT_RES: dict[str, re.Pattern[str]] = {
    "spine": re.compile(r"(?im)^[ \t]*\[Spine\](?=[ \t:：]|$)[^\n]*(?:\n|$)"),
    "state": re.compile(r"(?im)^[ \t]*\[State\](?=[ \t:：]|$)[^\n]*(?:\n|$)"),
    "phase": re.compile(r"(?im)^[ \t]*\[Phase\](?=[ \t:：]|$)[^\n]*(?:\n|$)"),
    "plan": re.compile(r"(?im)^[ \t]*\[Plan\](?=[ \t:：]|$)[^\n]*(?:\n|$)"),
}


def _sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _key(rec: Mapping[str, Any]) -> tuple[str, int, int]:
    return (str(rec["source_id"]), int(rec["dialogue_idx"]), int(rec["turn_num"]))


def _parse_chat_prompt(prompt_text: str) -> tuple[list[tuple[str, str]], str]:
    msgs: list[tuple[str, str]] = []
    pos = 0
    for m in _IM_MSG_RE.finditer(prompt_text):
        if m.start() != pos:
            raise ValueError(f"unexpected gap between chat blocks at offset {pos}..{m.start()}")
        msgs.append((m.group(1), m.group(2)))
        pos = m.end()
    return msgs, prompt_text[pos:]


def _render_chat_prompt(msgs: Sequence[tuple[str, str]], trailing: str) -> str:
    return "".join(f"<|im_start|>{role}\n{content}<|im_end|>\n" for role, content in msgs) + trailing


def _split_think_visible_raw(text: str) -> tuple[Optional[str], str, str]:
    if "</think>" not in text:
        return None, "", text
    before, after = text.split("</think>", 1)
    opener = ""
    if before.startswith("<think>\n"):
        opener = "<think>\n"
        body = before[len("<think>\n") :]
    elif before.startswith("<think>"):
        opener = "<think>"
        body = before[len("<think>") :]
    else:
        body = before
    vis = after[2:] if after.startswith("\n\n") else after.lstrip("\n")
    return opener, body, vis


def _line_tag_broad(line_no_nl: str) -> Optional[str]:
    s = line_no_nl.lstrip(" \t")
    low = s.lower()
    for tag in _TAGS_LOWER:
        if low.startswith(tag):
            return tag[1:-1]
    return None


def _is_english_word_hack(line_no_nl: str, tag: str) -> bool:
    s = line_no_nl.lstrip(" \t")
    rest = s[len(tag) + 2 :]
    if not rest:
        return False
    m = re.match(r"^([a-z]+)(?:\b|$)", rest)
    if not m:
        return False
    word_tail = m.group(1)
    if word_tail in ("turn", "step", "diag", "conf"):
        return False
    return word_tail in _ENGLISH_WORD_SUFFIXES


def _independent_detect_and_strip_think(think_body: str) -> dict[str, Any]:
    """Independently classify and strip protocol lines from a private ``<think>`` body."""
    raw = think_body or ""
    lines_keep = raw.splitlines(keepends=True)
    broad_tags: set[str] = set()
    v2_exact_tags: set[str] = set()
    v3_buggy_tags: set[str] = set()
    empty_value_tags: list[str] = []
    nospace_nonempty_tags: list[str] = []

    for tag, rx in _V2_EXACT_RES.items():
        if rx.search(raw) is not None:
            v2_exact_tags.add(tag)

    for ln in lines_keep:
        ln_clean = ln.rstrip("\r\n")
        bt = _line_tag_broad(ln_clean)
        if bt is not None:
            s_clean = ln_clean.lstrip(" \t")
            rest_clean = s_clean[len(bt) + 2 :]
            if rest_clean.strip() == "":
                empty_value_tags.append(bt)
            elif rest_clean[0] not in (" ", "\t", ":", "："):
                if not _is_english_word_hack(ln_clean, bt):
                    nospace_nonempty_tags.append(bt)
            # Replicate v3's keepends=True check strictly for reconciling 3314/3313/3311
            s_raw = ln.lstrip(" \t")
            rest_raw = s_raw[len(bt) + 2 :]
            if rest_raw == "" or rest_raw[0] in (" ", "\t", ":", "："):
                v3_buggy_tags.add(bt)
            if not _is_english_word_hack(ln_clean, bt):
                broad_tags.add(bt)

    # For complete 4-tag T-053 blocks, all 4 line-start tags count as broad protocol tags
    raw_broad_all4 = all(
        any(_line_tag_broad(ln.rstrip("\r\n")) == t for ln in lines_keep)
        for t in ("spine", "state", "phase", "plan")
    )
    has_all4_broad = raw_broad_all4
    has_all4_v2_exact = len(v2_exact_tags) == 4
    has_all4_v3_buggy = len(v3_buggy_tags) == 4

    kept: list[str] = []
    removed_count = 0
    for ln in lines_keep:
        ln_clean = ln.rstrip("\r\n")
        bt = _line_tag_broad(ln_clean)
        if bt is not None:
            if has_all4_broad or not _is_english_word_hack(ln_clean, bt):
                removed_count += 1
                continue
        kept.append(ln)

    stripped = "".join(kept).strip()
    return {
        "stripped_think": stripped,
        "empty_after_strip": len(stripped) == 0,
        "removed_count": removed_count,
        "has_all4_broad": has_all4_broad,
        "has_all4_v2_exact": has_all4_v2_exact,
        "has_all4_v3_buggy": has_all4_v3_buggy,
        "n_broad_tags": 4 if has_all4_broad else len(broad_tags),
        "n_v2_exact_tags": len(v2_exact_tags),
        "empty_value_tags": empty_value_tags,
        "nospace_nonempty_tags": nospace_nonempty_tags,
    }


def _scan_private_residuals(think_body: str) -> int:
    """Independent residual scanner on B3 private ``<think>`` body ONLY (broad rule)."""
    count = 0
    for ln in (think_body or "").splitlines():
        bt = _line_tag_broad(ln)
        if bt is not None and not _is_english_word_hack(ln, bt):
            count += 1
    return count


def _expected_native_history_assistant_content(stripped_think: str, visible: str) -> str:
    """Exact Qwen3.6 native template line 103 output for a historical assistant turn.

    Line 103 of ``qwen36_27b_chat_template.jinja``:
        ``{{- '<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}``
    When ``reasoning_content == ''``, this produces ``<think>\\n\\n</think>\\n\\n<visible>`` (TWO newlines!).
    """
    return "<think>\n" + stripped_think + "\n</think>\n\n" + visible.strip()


def _expected_target_completion(opener: str, stripped_think: str, visible: str, eos: str) -> str:
    """Exact expected current supervised target completion (prompt already ends with ``<think>\\n``)."""
    vis = visible.strip()
    if not stripped_think:
        return opener + "</think>\n\n" + vis + eos
    return opener + stripped_think + "\n</think>\n\n" + vis + eos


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


def audit_split_independent(
    a7_rows: Sequence[Mapping[str, Any]],
    b3_rows: Sequence[Mapping[str, Any]],
    *,
    split_name: str,
    tokenizer: Any = None,
    eos_text: str = "<|im_end|>",
    max_seq_len: int = 14080,
) -> dict[str, Any]:
    c: Counter = Counter()
    crosstab: Counter = Counter()

    a7_keys = [_key(r) for r in a7_rows]
    b3_keys = [_key(r) for r in b3_rows]
    c["n_a7"] = len(a7_rows)
    c["n_b3"] = len(b3_rows)
    c["key_order_mismatch"] = int(a7_keys != b3_keys)
    c["duplicate_keys"] = len(a7_keys) - len(set(a7_keys))

    a7_sup_lens: list[int] = []
    b3_sup_lens: list[int] = []
    a7_prm_lens: list[int] = []
    b3_prm_lens: list[int] = []
    a7_tot_lens: list[int] = []
    b3_tot_lens: list[int] = []

    for a7, b3 in zip(a7_rows, b3_rows):
        if int(b3.get("a7_n_total_tokens", -1)) != int(a7.get("n_total_tokens", -2)):
            c["a7_length_field_mismatches"] += 1

        a7_p_len = int(a7.get("n_prompt_tokens", 0))
        a7_t_len = int(a7.get("n_total_tokens", 0))
        b3_p_len = int(b3.get("n_prompt_tokens", 0))
        b3_t_len = int(b3.get("n_total_tokens", 0))
        a7_prm_lens.append(a7_p_len)
        a7_tot_lens.append(a7_t_len)
        a7_sup_lens.append(max(0, a7_t_len - a7_p_len))
        b3_prm_lens.append(b3_p_len)
        b3_tot_lens.append(b3_t_len)
        b3_sup_lens.append(max(0, b3_t_len - b3_p_len))
        if b3_t_len > int(max_seq_len):
            c["b3_over_max_seq_len"] += 1

        # 1. Parse and audit rendered prompt_text
        try:
            a7_msgs, a7_tail = _parse_chat_prompt(str(a7["prompt_text"]))
            b3_msgs, b3_tail = _parse_chat_prompt(str(b3["prompt_text"]))
        except ValueError:
            c["boundary_mismatches"] += 1
            continue

        if a7_tail != b3_tail:
            c["boundary_mismatches"] += 1
        if len(a7_msgs) != len(b3_msgs):
            c["role_order_mismatches"] += 1
            continue

        expected_b3_msgs: list[tuple[str, str]] = []
        expected_b3_hist_for_tmpl: list[dict[str, str]] = []
        sys_msg_text = ""

        for (r_a, cnt_a), (r_b, cnt_b) in zip(a7_msgs, b3_msgs):
            if r_a != r_b:
                c["role_order_mismatches"] += 1
                expected_b3_msgs.append((r_a, cnt_a))
                continue
            if r_a == "system":
                sys_msg_text = cnt_a
                if cnt_a != cnt_b:
                    c["system_mismatches"] += 1
                expected_b3_msgs.append((r_a, cnt_a))
            elif r_a == "user":
                if cnt_a != cnt_b:
                    c["student_mismatches"] += 1
                expected_b3_msgs.append((r_a, cnt_a))
                expected_b3_hist_for_tmpl.append({"role": "user", "content": cnt_a})
            elif r_a == "assistant":
                op_a, th_a, vis_a = _split_think_visible_raw(cnt_a)
                op_b, th_b, vis_b = _split_think_visible_raw(cnt_b)
                if op_a is None or op_b is None or op_a != op_b:
                    c["boundary_mismatches"] += 1
                    expected_b3_msgs.append((r_a, cnt_a))
                    continue
                if vis_a != vis_b:
                    c["history_visible_mismatches"] += 1
                st_a = _independent_detect_and_strip_think(th_a)
                if st_a["stripped_think"] != th_b.strip():
                    c["history_non_state_mismatches"] += 1
                if st_a["empty_after_strip"]:
                    c["a7_derived_history_empty_think_turns"] += 1
                if th_b.strip() == "":
                    c["b3_observed_history_empty_think_turns"] += 1

                # Strict native Qwen3.6 line 103 check (empty think -> <think>\n\n</think>\n\n<vis>)
                exp_hist_cnt = _expected_native_history_assistant_content(st_a["stripped_think"], vis_a)
                if exp_hist_cnt != cnt_b:
                    c["history_render_mismatches"] += 1

                res_h = _scan_private_residuals(th_b)
                if res_h > 0:
                    c["b3_history_state_residuals"] += res_h
                    c["b3_history_turns_with_residuals"] += 1
                expected_b3_msgs.append((r_a, exp_hist_cnt))
                expected_b3_hist_for_tmpl.append(
                    {
                        "role": "assistant",
                        "content": (
                            st_a["stripped_think"] + "\n</think>\n\n" + vis_a.strip()
                            if st_a["stripped_think"]
                            else "</think>\n\n" + vis_a.strip()
                        ),
                    }
                )
            else:
                if cnt_a != cnt_b:
                    c["other_role_mismatches"] += 1
                expected_b3_msgs.append((r_a, cnt_a))
                expected_b3_hist_for_tmpl.append({"role": r_a, "content": cnt_a})

        expected_b3_prompt = _render_chat_prompt(expected_b3_msgs, a7_tail)
        if expected_b3_prompt != str(b3["prompt_text"]):
            c["full_prompt_byte_mismatches"] += 1

        if tokenizer is not None:
            native_re_prompt = render_teacher_prompt(
                tokenizer,
                sys_msg_text,
                expected_b3_hist_for_tmpl,
                enable_thinking=True,
                preserve_thinking=True,
            )
            if native_re_prompt != str(b3["prompt_text"]):
                c["native_template_rerender_mismatches"] += 1

        # 2. Parse and audit rendered completion_text
        comp_a = str(a7["completion_text"])
        comp_b = str(b3["completion_text"])
        eos_a = eos_text if (eos_text and comp_a.endswith(eos_text)) else ""
        eos_b = eos_text if (eos_text and comp_b.endswith(eos_text)) else ""
        if eos_a != eos_b or (eos_text and not eos_b):
            c["boundary_mismatches"] += 1
        body_a = comp_a[: -len(eos_a)] if eos_a else comp_a
        body_b = comp_b[: -len(eos_b)] if eos_b else comp_b

        op_ta, th_ta, vis_ta = _split_think_visible_raw(body_a)
        op_tb, th_tb, vis_tb = _split_think_visible_raw(body_b)
        if op_ta is None or op_tb is None or op_ta != op_tb:
            c["boundary_mismatches"] += 1
            continue
        if vis_ta != vis_tb:
            c["target_visible_mismatches"] += 1

        st_t = _independent_detect_and_strip_think(th_ta)
        if st_t["stripped_think"] != th_tb.strip():
            c["target_non_state_mismatches"] += 1
        if st_t["empty_after_strip"]:
            c["a7_derived_target_empty_think"] += 1
        if th_tb.strip() == "":
            c["b3_observed_target_empty_think"] += 1

        exp_comp_b = _expected_target_completion(op_ta, st_t["stripped_think"], vis_ta, eos_a)
        if exp_comp_b != comp_b:
            c["full_completion_byte_mismatches"] += 1

        res_t = _scan_private_residuals(th_tb)
        if res_t > 0:
            c["b3_target_state_residuals"] += res_t
            c["b3_target_examples_with_residuals"] += 1

        # 3. Independent tokenization / prefix / loss-mask check when tokenizer provided
        if tokenizer is not None:
            try:
                f_ids, labels = build_input_and_labels(tokenizer, str(b3["prompt_text"]), comp_b)
                p_ids = list(tokenizer.encode(str(b3["prompt_text"]), add_special_tokens=False))
                if (
                    len(p_ids) != b3_p_len
                    or len(f_ids) != b3_t_len
                    or len(f_ids) > int(max_seq_len)
                    or any(x != -100 for x in labels[: len(p_ids)])
                    or any(x == -100 for x in labels[len(p_ids) :])
                ):
                    c["b3_mask_or_prefix_failures"] += 1
            except Exception:
                c["b3_mask_or_prefix_failures"] += 1

        # 4. Exact tail_action x (broad / exact v2 / v3-buggy) cross-tabulation
        ta = str(a7.get("tail_action", "unknown"))
        cat_broad = "all4" if st_t["has_all4_broad"] else ("partial" if st_t["n_broad_tags"] > 0 else "none")
        cat_v2 = "all4" if st_t["has_all4_v2_exact"] else ("partial" if st_t["n_v2_exact_tags"] > 0 else "none")
        cat_v3b = "all4" if st_t["has_all4_v3_buggy"] else "not_all4"
        crosstab[f"{ta}|broad:{cat_broad}"] += 1
        crosstab[f"{ta}|v2_exact:{cat_v2}"] += 1
        crosstab[f"{ta}|v3_buggy:{cat_v3b}"] += 1
        if st_t["has_all4_broad"] and not st_t["has_all4_v2_exact"]:
            c["a7_broad_all4_missed_by_v2_exact"] += 1
        if st_t["has_all4_v2_exact"] and not st_t["has_all4_v3_buggy"]:
            c["a7_v2_exact_all4_missed_by_v3_keepends_bug"] += 1
        if st_t["empty_value_tags"]:
            c["a7_turns_with_empty_value_tag"] += 1
        if st_t["nospace_nonempty_tags"]:
            c["a7_turns_with_nospace_nonempty_tag"] += 1

    zero_keys = (
        "key_order_mismatch",
        "duplicate_keys",
        "a7_length_field_mismatches",
        "role_order_mismatches",
        "system_mismatches",
        "student_mismatches",
        "history_visible_mismatches",
        "history_non_state_mismatches",
        "history_render_mismatches",
        "target_visible_mismatches",
        "target_non_state_mismatches",
        "boundary_mismatches",
        "other_role_mismatches",
        "full_prompt_byte_mismatches",
        "full_completion_byte_mismatches",
        "native_template_rerender_mismatches",
        "b3_history_state_residuals",
        "b3_target_state_residuals",
        "b3_over_max_seq_len",
        "b3_mask_or_prefix_failures",
    )
    split_pass = all(c.get(k, 0) == 0 for k in zero_keys)
    n_tot = max(1, len(a7_rows))
    a7_sup_sum = _token_summary(a7_sup_lens)
    b3_sup_sum = _token_summary(b3_sup_lens)
    sup_delta = b3_sup_sum["total"] - a7_sup_sum["total"]
    return {
        "split": split_name,
        "pass": split_pass,
        "counts": {
            k: int(c.get(k, 0))
            for k in (
                "n_a7",
                "n_b3",
                *zero_keys,
                "b3_history_turns_with_residuals",
                "b3_target_examples_with_residuals",
                "a7_derived_target_empty_think",
                "b3_observed_target_empty_think",
                "a7_derived_history_empty_think_turns",
                "b3_observed_history_empty_think_turns",
                "a7_broad_all4_missed_by_v2_exact",
                "a7_v2_exact_all4_missed_by_v3_keepends_bug",
                "a7_turns_with_empty_value_tag",
                "a7_turns_with_nospace_nonempty_tag",
            )
        },
        "empty_think_summary": {
            "denominator": len(a7_rows),
            "a7_derived_count": int(c.get("a7_derived_target_empty_think", 0)),
            "a7_derived_rate": round(c.get("a7_derived_target_empty_think", 0) / n_tot, 6) if a7_rows else 0.0,
            "b3_observed_count": int(c.get("b3_observed_target_empty_think", 0)),
            "b3_observed_rate": round(c.get("b3_observed_target_empty_think", 0) / n_tot, 6) if a7_rows else 0.0,
        },
        "tokens": {
            "a7_supervised": a7_sup_sum,
            "b3_supervised": b3_sup_sum,
            "supervised_delta_tokens": sup_delta,
            "supervised_delta_pct": round(100.0 * sup_delta / max(1, a7_sup_sum["total"]), 4),
            "a7_prompt": _token_summary(a7_prm_lens),
            "b3_prompt": _token_summary(b3_prm_lens),
            "a7_total": _token_summary(a7_tot_lens),
            "b3_total": _token_summary(b3_tot_lens),
        },
        "a7_tail_action_crosstab": dict(sorted(crosstab.items())),
        "a7_keys_sha256": _sha256("\n".join(f"{k[0]}|{k[1]}|{k[2]}" for k in a7_keys)),
        "b3_keys_sha256": _sha256("\n".join(f"{k[0]}|{k[1]}|{k[2]}" for k in b3_keys)),
    }


def audit_epoch_key_replay(
    a7_train: Sequence[Mapping[str, Any]],
    b3_train: Sequence[Mapping[str, Any]],
    *,
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    seed: int = 42,
    epochs: int = 3,
) -> dict[str, Any]:
    if len(a7_train) < world_size:
        return {"skipped": True, "pass": True, "reason": f"n_train={len(a7_train)} < world_size={world_size}"}

    a7_proxy = [{"n_total_tokens": int(r["n_total_tokens"])} for r in a7_train]
    b3_proxy = [{"n_total_tokens": int(r["a7_n_total_tokens"])} for r in b3_train]
    epoch_reports: list[dict[str, Any]] = []
    all_ok = True

    for ep in range(int(epochs)):
        p_a7 = build_epoch_step_plan(
            a7_proxy,
            world_size=world_size,
            global_batch_size=global_batch_size,
            max_tokens_per_micro=max_tokens_per_micro,
            max_micro_bs=max_micro_bs,
            seed=seed,
            epoch=ep,
        )
        p_b3 = build_epoch_step_plan(
            b3_proxy,
            world_size=world_size,
            global_batch_size=global_batch_size,
            max_tokens_per_micro=max_tokens_per_micro,
            max_micro_bs=max_micro_bs,
            seed=seed,
            epoch=ep,
        )

        def _extract_keys(plan: Any, rows: Sequence[Mapping[str, Any]]) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]:
            used_idx: list[int] = []
            for step in plan:
                for micro in step:
                    for rk in micro:
                        used_idx.extend(rk)
            used_set = set(used_idx)
            leftover_idx = [i for i in range(len(rows)) if i not in used_set]
            return ([_key(rows[i]) for i in used_idx], [_key(rows[i]) for i in leftover_idx])

        a7_used, a7_left = _extract_keys(p_a7, a7_train)
        b3_used, b3_left = _extract_keys(p_b3, b3_train)
        a7_used_sha = _sha256("\n".join(f"{k[0]}|{k[1]}|{k[2]}" for k in a7_used))
        b3_used_sha = _sha256("\n".join(f"{k[0]}|{k[1]}|{k[2]}" for k in b3_used))
        a7_left_sha = _sha256("\n".join(f"{k[0]}|{k[1]}|{k[2]}" for k in a7_left))
        b3_left_sha = _sha256("\n".join(f"{k[0]}|{k[1]}|{k[2]}" for k in b3_left))
        dup_used = len(a7_used) - len(set(a7_used))
        ep_ok = (
            a7_used_sha == b3_used_sha
            and a7_left_sha == b3_left_sha
            and len(p_a7) == len(p_b3)
            and dup_used == 0
            and len(a7_used) + len(a7_left) == len(a7_train)
        )
        if not ep_ok:
            all_ok = False
        epoch_reports.append(
            {
                "epoch": ep + 1,
                "n_steps": len(p_a7),
                "n_used": len(a7_used),
                "n_leftover": len(a7_left),
                "n_duplicate_used": dup_used,
                "used_keys_match": a7_used_sha == b3_used_sha,
                "leftover_keys_match": a7_left_sha == b3_left_sha,
                "a7_used_keys_sha256": a7_used_sha,
                "b3_used_keys_sha256": b3_used_sha,
                "a7_leftover_keys_sha256": a7_left_sha,
                "b3_leftover_keys_sha256": b3_left_sha,
            }
        )

    tot = sum(e["n_steps"] for e in epoch_reports)
    return {
        "skipped": False,
        "pass": all_ok,
        "total_opt_steps": tot,
        "warmup_steps": max(1, int(round(tot * 0.10))) if tot > 0 else 0,
        "epochs": epoch_reports,
    }


def run_independent_audit(
    a7_train: Sequence[Mapping[str, Any]],
    a7_val: Sequence[Mapping[str, Any]],
    b3_train: Sequence[Mapping[str, Any]],
    b3_val: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    eos_text: str = "<|im_end|>",
    max_seq_len: int = 14080,
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    seed: int = 42,
    epochs: int = 3,
) -> dict[str, Any]:
    tr = audit_split_independent(
        a7_train,
        b3_train,
        split_name="train",
        tokenizer=tokenizer,
        eos_text=eos_text,
        max_seq_len=max_seq_len,
    )
    va = audit_split_independent(
        a7_val,
        b3_val,
        split_name="val",
        tokenizer=tokenizer,
        eos_text=eos_text,
        max_seq_len=max_seq_len,
    )
    replay = audit_epoch_key_replay(
        a7_train,
        b3_train,
        world_size=world_size,
        global_batch_size=global_batch_size,
        max_tokens_per_micro=max_tokens_per_micro,
        max_micro_bs=max_micro_bs,
        seed=seed,
        epochs=epochs,
    )
    train_sids = {str(r["source_id"]) for r in a7_train}
    val_sids = {str(r["source_id"]) for r in a7_val}
    tv_overlap = len(train_sids & val_sids)
    overall_pass = bool(tr["pass"] and va["pass"] and replay["pass"] and tv_overlap == 0)
    return {
        "audit_pass": overall_pass,
        "history_empty_think_rule": "Native Qwen3.6 template line 103: '<think>\\n\\n</think>\\n\\n<visible>' (TWO newlines).",
        "target_empty_think_rule": "Current supervised target (prompt ends with '<think>\\n'): '</think>\\n\\n<visible>' + EOS.",
        "train_val_problem_overlap": tv_overlap,
        "n_train_problems": len(train_sids),
        "n_val_problems": len(val_sids),
        "train": tr,
        "val": va,
        "epoch_key_replay": replay,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-077 independent read-only audit of {a7,b3}_{train,val}.jsonl")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--eos-text", default="<|im_end|>")
    ap.add_argument("--max-seq-len", type=int, default=14080)
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--global-batch-size", type=int, default=32)
    ap.add_argument("--max-tokens-per-micro", type=int, default=9216)
    ap.add_argument("--max-micro-bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--label", default="audit")
    a = ap.parse_args(argv)

    tok = None
    eos = str(a.eos_text)
    if a.tokenizer_dir:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer_dir, local_files_only=True, trust_remote_code=False)
        eos = str(getattr(tok, "eos_token", "") or eos)

    d = Path(a.data_dir)
    a7_tr = _load_jsonl(d / "a7_train.jsonl")
    a7_va = _load_jsonl(d / "a7_val.jsonl")
    b3_tr = _load_jsonl(d / "b3_train.jsonl")
    b3_va = _load_jsonl(d / "b3_val.jsonl")

    res = run_independent_audit(
        a7_tr,
        a7_va,
        b3_tr,
        b3_va,
        tokenizer=tok,
        eos_text=eos,
        max_seq_len=int(a.max_seq_len),
        world_size=int(a.world_size),
        global_batch_size=int(a.global_batch_size),
        max_tokens_per_micro=int(a.max_tokens_per_micro),
        max_micro_bs=int(a.max_micro_bs),
        seed=int(a.seed),
        epochs=int(a.epochs),
    )
    out = Path(a.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)

    ok = bool(res["audit_pass"])
    rc = 0 if ok else 2
    print(f"label: {a.label}")
    print(f"status: {'T077_INDEP_AUDIT_PASS' if ok else 'T077_INDEP_AUDIT_FAIL'}")
    print(f"rc: {rc}")
    print("calls: 0")
    print(f"failures: {0 if ok else 1}")
    print(f"train_pass: {res['train']['pass']} | val_pass: {res['val']['pass']} | replay_pass: {res['epoch_key_replay']['pass']}")
    print(
        f"b3_target_residuals: train={res['train']['counts']['b3_target_state_residuals']} "
        f"val={res['val']['counts']['b3_target_state_residuals']}"
    )
    print(
        f"b3_history_residuals: train={res['train']['counts']['b3_history_state_residuals']} "
        f"val={res['val']['counts']['b3_history_state_residuals']}"
    )
    print(
        f"empty_think_train: a7_derived={res['train']['empty_think_summary']['a7_derived_count']} "
        f"b3_observed={res['train']['empty_think_summary']['b3_observed_count']}/{res['train']['empty_think_summary']['denominator']}"
    )
    print(
        f"empty_think_val: a7_derived={res['val']['empty_think_summary']['a7_derived_count']} "
        f"b3_observed={res['val']['empty_think_summary']['b3_observed_count']}/{res['val']['empty_think_summary']['denominator']}"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
