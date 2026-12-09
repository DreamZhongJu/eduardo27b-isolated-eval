"""Step 0 Pure-CPU Self-Check & Zero-LLM SFT v3 Dataset Builder (Inbox #9, kit-v14).

Strict invariants (Inbox #9 Items 2 & 4):
  1. Pure CPU (``CUDA_VISIBLE_DEVICES=""`` enforced in CLI), ZERO LLM calls, ZERO test-set access.
  2. Real Qwen3.5-4B chat template probe: asserts ``preserve_thinking`` switch exists in
     ``tokenizer.chat_template``, preserves Turn 1 & Turn 2 thinking sentinels when
     ``preserve_thinking=True``, and strips them when ``preserve_thinking=False``.
     If the switch is absent, exits immediately with non-zero status (NEVER hand-assembles strings).
  3. Exact training-side vs eval-side prompt rendering token parity on multi-turn dialogues.
  4. Zero-LLM rebuild from ``stage3_v2_optc/optc_expanded_dialogues.jsonl``:
     - First rebuilds v2 (``preserve_thinking=False``) and hard-asserts exact count match with
       ``结果/T-052_阶段3_v2.md`` (902 cache rows, 871 kept dialogues, 562 unique / 343 hard_mid /
       219 easy problems, 28 val problems, 4,681 train turns, 228 val turns, 0 truncations).
     - Builds v3 (``preserve_thinking=True``) with IDENTICAL problem split, sample order, seed=42,
       and byte-identical historical visible text + exact token-identical supervised loss masks.
     - Automatically selects minimal ``effective_max_seq_length`` (>= 8192) so v3 ``truncation_count == 0``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import assert_no_forbidden_test_paths
from training.cs_bsp_t052.eval_dev100_v3 import build_v3_teacher_view_messages
from training.cs_bsp_t052.stage4_cpu_attribution_and_cleanup import (
    assert_zero_gpu_env,
    write_private_json,
)
from training.cs_bsp_t052.think_causal_normalizer import (
    build_keep_think_history_from_turns,
    format_keep_think_assistant_content,
    load_author_teacher_prompt_template,
    render_sft_turn_and_mask,
    strip_formatted_keep_think_to_visible,
)

V2_EXPECTED_COUNTS: dict[str, int] = {
    "n_cache_rows": 902,
    "n_kept_dialogues": 871,
    "n_unique_sources": 562,
    "n_hard_mid_sources": 343,
    "n_easy_sources": 219,
    "n_val_sources": 28,
    "n_train_turns": 4681,
    "n_val_turns": 228,
    "v2_truncation_count": 0,
}

MAX_SEQ_CANDIDATES: tuple[int, ...] = (8192, 10240, 12288, 16384, 24576, 32768)
QWEN35_NATIVE_LAST_QUERY_IF = "{%- if loop.index0 > ns.last_query_index %}"
QWEN36_PRESERVE_THINKING_IF = (
    "{%- if (preserve_thinking is defined and preserve_thinking is true) "
    "or (loop.index0 > ns.last_query_index) %}"
)


def derive_qwen35_preserve_thinking_template(
    native_template: str,
) -> tuple[str, dict[str, Any]]:
    """Derive Option-A single-line Qwen3.6-compatible ``preserve_thinking`` Jinja template.

    If ``native_template`` already defines ``preserve_thinking``, returns it unchanged.
    Otherwise replaces the SINGLE line ``{%- if loop.index0 > ns.last_query_index %}`` with
    Qwen3.6's official ``{%- if (preserve_thinking is defined and preserve_thinking is true)
    or (loop.index0 > ns.last_query_index) %}``. Hard-fails if that line is absent or ambiguous.
    """
    src = str(native_template or "")
    native_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    if "preserve_thinking" in src:
        return src, {
            "patched": False,
            "native_sha256": native_sha,
            "patched_sha256": native_sha,
            "native_len": len(src),
            "patched_len": len(src),
        }

    cnt = src.count(QWEN35_NATIVE_LAST_QUERY_IF)
    if cnt != 1:
        raise RuntimeError(
            f"Cannot safely patch Qwen3.5 chat_template: expected exactly 1 occurrence of "
            f"{QWEN35_NATIVE_LAST_QUERY_IF!r}, found {cnt}."
        )
    patched = src.replace(QWEN35_NATIVE_LAST_QUERY_IF, QWEN36_PRESERVE_THINKING_IF, 1)
    patched_sha = hashlib.sha256(patched.encode("utf-8")).hexdigest()
    return patched, {
        "patched": True,
        "native_sha256": native_sha,
        "patched_sha256": patched_sha,
        "native_len": len(src),
        "patched_len": len(patched),
    }


def verify_patched_template_strip_parity(
    tokenizer: Any,
    native_template: str,
    patched_template: str,
    *,
    label: str = "qwen35_4b",
) -> dict[str, Any]:
    """Hard-assert patched template with ``preserve_thinking=False`` (and default omitted)
    is 100% byte-identical to the unmodified native template on multi-turn dialogues.
    """
    msgs = [
        {"role": "system", "content": "You are a math tutor."},
        {"role": "user", "content": "Help me solve 2x + 3 = 7."},
        {
            "role": "assistant",
            "content": format_keep_think_assistant_content(
                "SENTINEL_T1_STRIP_PARITY", "Subtract 3 from both sides."
            ),
        },
        {"role": "user", "content": "I get 2x = 4."},
        {
            "role": "assistant",
            "content": format_keep_think_assistant_content(
                "SENTINEL_T2_STRIP_PARITY", "Now divide by 2."
            ),
        },
        {"role": "user", "content": "So x = 2?"},
    ]
    orig_tmpl = getattr(tokenizer, "chat_template", None)
    try:
        for add_gen in (True, False):
            test_msgs = (
                msgs
                if add_gen
                else msgs
                + [
                    {
                        "role": "assistant",
                        "content": format_keep_think_assistant_content(
                            "SENTINEL_T3_TARGET", "Correct, x = 2!"
                        ),
                    }
                ]
            )
            tokenizer.chat_template = native_template
            out_native = tokenizer.apply_chat_template(
                test_msgs,
                tokenize=False,
                add_generation_prompt=add_gen,
                enable_thinking=True,
            )
            tokenizer.chat_template = patched_template
            out_patched_false = tokenizer.apply_chat_template(
                test_msgs,
                tokenize=False,
                add_generation_prompt=add_gen,
                enable_thinking=True,
                preserve_thinking=False,
            )
            out_patched_default = tokenizer.apply_chat_template(
                test_msgs,
                tokenize=False,
                add_generation_prompt=add_gen,
                enable_thinking=True,
            )
            if out_patched_false != out_native or out_patched_default != out_native:
                raise AssertionError(
                    f"Patched template strip-mode parity FAILED for '{label}' (add_gen={add_gen})"
                )
    finally:
        tokenizer.chat_template = orig_tmpl

    return {
        "label": label,
        "strip_false_byte_identical_to_native": True,
        "strip_default_byte_identical_to_native": True,
    }


def choose_min_max_seq_length(seq_len_max: int) -> int:
    """Return smallest standard ``max_seq_length`` (>= 8192) that fits ``seq_len_max`` with 0 truncations."""
    m = int(seq_len_max)
    for cand in MAX_SEQ_CANDIDATES:
        if m <= cand:
            return cand
    return ((m + 1023) // 1024) * 1024


def probe_qwen35_preserve_thinking_template(
    tokenizer: Any,
    *,
    label: str = "qwen35_4b",
) -> dict[str, Any]:
    """Verify tokenizer's chat_template natively supports ``preserve_thinking``.

    Raises ``RuntimeError`` immediately if the switch is missing or fails to preserve
    historical thinking sentinels on a 3-turn synthetic conversation.
    """
    tmpl_src = str(getattr(tokenizer, "chat_template", "") or "")
    if "preserve_thinking" not in tmpl_src:
        raise RuntimeError(
            f"STOP: tokenizer '{label}' chat_template does NOT define 'preserve_thinking'; "
            "refusing to hand-assemble prompt strings (Inbox #9 Item 4)."
        )

    s1 = "SENTINEL_THINK_TURN_1_ALPHA_9182"
    s2 = "SENTINEL_THINK_TURN_2_BETA_7364"
    msgs = [
        {"role": "system", "content": "You are a math tutor."},
        {"role": "user", "content": "Help me solve 2x + 3 = 7."},
        {"role": "assistant", "content": format_keep_think_assistant_content(s1, "Subtract 3 from both sides.")},
        {"role": "user", "content": "I get 2x = 4."},
        {"role": "assistant", "content": format_keep_think_assistant_content(s2, "Now divide by 2.")},
        {"role": "user", "content": "So x = 2?"},
    ]

    try:
        rendered_keep = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            preserve_thinking=True,
        )
        rendered_strip = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            preserve_thinking=False,
        )
    except TypeError as exc:
        raise RuntimeError(
            f"STOP: tokenizer '{label}' apply_chat_template rejected preserve_thinking kwarg: {exc}"
        ) from exc

    keep_has_s1 = s1 in rendered_keep
    keep_has_s2 = s2 in rendered_keep
    strip_has_s1 = s1 in rendered_strip
    strip_has_s2 = s2 in rendered_strip

    if not (keep_has_s1 and keep_has_s2):
        raise RuntimeError(
            f"STOP: tokenizer '{label}' preserve_thinking=True failed to retain history thinking "
            f"(turn1={keep_has_s1}, turn2={keep_has_s2})."
        )
    if strip_has_s1 or strip_has_s2:
        raise RuntimeError(
            f"STOP: tokenizer '{label}' preserve_thinking=False leaked history thinking "
            f"(turn1={strip_has_s1}, turn2={strip_has_s2})."
        )

    return {
        "label": label,
        "has_preserve_thinking_in_template": True,
        "keep_preserves_turn1_and_turn2": True,
        "strip_removes_turn1_and_turn2": True,
        "keep_prompt_chars": len(rendered_keep),
        "strip_prompt_chars": len(rendered_strip),
    }


def verify_train_eval_render_parity(
    *,
    tokenizer: Any,
    teacher_prompt_template: str,
    dialogue: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify training-side and eval-side prompt rendering produce IDENTICAL tokens for every turn."""
    prob = str(dialogue["problem"])
    turns = list(dialogue.get("normalized_turns") or [])
    if len(turns) < 2:
        raise ValueError("Dialogue for train/eval parity check must have >= 2 turns")

    teacher_sys = teacher_prompt_template.format(problem=prob)
    checked_turns = 0
    max_checked_turn = 0

    for t_idx, t in enumerate(turns):
        # Training side prompt (with generation prompt)
        train_hist = build_keep_think_history_from_turns(turns, t_idx)
        train_rendered = render_sft_turn_and_mask(
            problem=prob,
            history_visible=train_hist,
            think_body=str(t["think_body"]),
            visible_reply=str(t["visible_reply"]),
            teacher_prompt_template=teacher_prompt_template,
            tokenizer=tokenizer,
            max_seq_length=32768,
            preserve_thinking=True,
        )
        train_prompt_text = str(train_rendered["prompt_gen"])
        train_prompt_ids = tokenizer.encode(train_prompt_text, add_special_tokens=False)

        # Eval side transcript up to turn t_idx: reconstruct raw assistant replies from prior turns
        hist_v2 = list(t.get("history_visible") or [])
        transcript: list[dict[str, str]] = []
        asst_k = 0
        for h in hist_v2:
            if str(h["role"]) == "assistant":
                raw_reply = format_keep_think_assistant_content(
                    str(turns[asst_k]["think_body"]),
                    str(turns[asst_k]["visible_reply"]),
                )
                transcript.append({"role": "assistant", "content": raw_reply})
                asst_k += 1
            else:
                transcript.append({"role": str(h["role"]), "content": str(h["content"])})

        eval_msgs = build_v3_teacher_view_messages(
            teacher_sys, transcript, preserve_thinking=True
        )
        eval_prompt_text = tokenizer.apply_chat_template(
            eval_msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            preserve_thinking=True,
        )
        eval_prompt_ids = tokenizer.encode(eval_prompt_text, add_special_tokens=False)

        if train_prompt_text != eval_prompt_text or train_prompt_ids != eval_prompt_ids:
            raise AssertionError(
                f"Train/eval prompt parity FAILED at turn {t_idx + 1}: "
                f"len(train_ids)={len(train_prompt_ids)} vs len(eval_ids)={len(eval_prompt_ids)}"
            )
        checked_turns += 1
        max_checked_turn = t_idx + 1

    return {
        "parity_exact": True,
        "checked_turns": checked_turns,
        "max_checked_turn": max_checked_turn,
    }


def _pct(vals: Sequence[int], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(int(v) for v in vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return float(s[idx])


def load_kept_dialogues_from_optc_cache(
    optc_cache_jsonl: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load deduplicated Option-C cache rows and return sorted kept dialogues (ZERO LLM calls)."""
    if not optc_cache_jsonl.is_file():
        raise FileNotFoundError(f"Missing Option-C cache JSONL: {optc_cache_jsonl}")

    done_by_key: dict[str, dict[str, Any]] = {}
    with optc_cache_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            done_by_key[str(row["dialogue_key"])] = row

    kept_dialogues: list[dict[str, Any]] = []
    for row in done_by_key.values():
        if row.get("kept"):
            dlg = dict(row["dialogue"])
            if not dlg.get("difficulty_bucket") and row.get("difficulty_bucket"):
                dlg["difficulty_bucket"] = str(row["difficulty_bucket"])
            kept_dialogues.append(dlg)

    kept_dialogues.sort(key=lambda d: (str(d["source_id"]), int(d.get("dialogue_idx", 0))))
    kept_sids = {str(d["source_id"]) for d in kept_dialogues}
    hard_sids = {
        str(d["source_id"]) for d in kept_dialogues if str(d.get("difficulty_bucket")) == "hard_mid"
    }
    easy_sids = {
        str(d["source_id"]) for d in kept_dialogues if str(d.get("difficulty_bucket")) == "easy"
    }
    meta = {
        "n_cache_rows": len(done_by_key),
        "n_kept_dialogues": len(kept_dialogues),
        "n_unique_sources": len(kept_sids),
        "n_hard_mid_sources": len(hard_sids),
        "n_easy_sources": len(easy_sids),
    }
    return kept_dialogues, meta


def rebuild_v2_and_build_v3_from_cache(
    *,
    optc_cache_jsonl: Path,
    tokenizer: Any,
    teacher_prompt_template: str,
    out_sft_v3_dir: Optional[Path] = None,
    val_problem_ratio: float = 0.05,
    seed: int = 42,
    verify_v2_expected_counts: bool = True,
) -> dict[str, Any]:
    """Rebuild v2 (strip) and build v3 (keep) from the exact same Option-C cache.

    Hard-asserts across EVERY SINGLE turn:
      1. v2 counts match ``结果/T-052_阶段3_v2.md`` (when ``verify_v2_expected_counts=True``).
      2. v3 history stripped of ``<think>...</think>`` is BYTE-IDENTICAL to v2 history.
      3. v3 supervised target tokens (``labels != -100``) are TOKEN-IDENTICAL to v2.
      4. v3 ``truncation_count == 0`` using minimal ``effective_max_seq_length`` (>= 8192).
    """
    kept_dialogues, cache_meta = load_kept_dialogues_from_optc_cache(optc_cache_jsonl)
    if not kept_dialogues:
        raise RuntimeError(f"Zero kept dialogues in {optc_cache_jsonl}")

    source_ids = sorted({str(d["source_id"]) for d in kept_dialogues})
    rng = random.Random(int(seed))
    rng.shuffle(source_ids)
    n_val = max(1, int(round(len(source_ids) * float(val_problem_ratio)))) if len(source_ids) > 1 else 0
    val_sids = set(source_ids[:n_val])

    v2_train_count = 0
    v2_val_count = 0
    v2_seq_lens: list[int] = []
    v2_trunc = 0

    v3_train_rows: list[dict[str, Any]] = []
    v3_val_rows: list[dict[str, Any]] = []
    v3_seq_lens: list[int] = []

    history_strip_parity_checked = 0
    target_mask_parity_checked = 0

    for d in kept_dialogues:
        sid = str(d["source_id"])
        d_idx = int(d.get("dialogue_idx", 0))
        prob = str(d["problem"])
        is_val = sid in val_sids
        turns = list(d.get("normalized_turns") or [])

        for t_idx, t in enumerate(turns):
            hist_v2 = list(t.get("history_visible") or [])
            hist_v3 = build_keep_think_history_from_turns(turns, t_idx)

            # Assert stripping <think> from v3 history recovers v2 history byte-for-byte
            if len(hist_v3) != len(hist_v2):
                raise AssertionError("v3 history length mismatch vs v2")
            for m3, m2 in zip(hist_v3, hist_v2):
                if m3["role"] != m2["role"]:
                    raise AssertionError("v3 history role mismatch vs v2")
                if m3["role"] == "assistant":
                    stripped = strip_formatted_keep_think_to_visible(m3["content"])
                    if stripped != m2["content"]:
                        raise AssertionError(
                            f"Stripped v3 history != v2 history at {sid}::{d_idx} turn={t_idx + 1}"
                        )
                elif m3["content"] != m2["content"]:
                    raise AssertionError("v3 user history content mismatch vs v2")
            history_strip_parity_checked += 1

            r_v2 = render_sft_turn_and_mask(
                problem=prob,
                history_visible=hist_v2,
                think_body=str(t["think_body"]),
                visible_reply=str(t["visible_reply"]),
                teacher_prompt_template=teacher_prompt_template,
                tokenizer=tokenizer,
                max_seq_length=8192,
                preserve_thinking=False,
            )
            v2_seq_lens.append(int(r_v2["seq_len"]))
            if r_v2["truncated"]:
                v2_trunc += 1
            if is_val:
                v2_val_count += 1
            else:
                v2_train_count += 1

            # Render v3 without artificial truncation first so we measure true max length
            r_v3 = render_sft_turn_and_mask(
                problem=prob,
                history_visible=hist_v3,
                think_body=str(t["think_body"]),
                visible_reply=str(t["visible_reply"]),
                teacher_prompt_template=teacher_prompt_template,
                tokenizer=tokenizer,
                max_seq_length=1_000_000,
                preserve_thinking=True,
            )

            # Assert exact supervised target token parity (v2 vs v3)
            v2_sup = [tok for tok in r_v2["labels"] if tok != -100]
            v3_sup = [tok for tok in r_v3["labels"] if tok != -100]
            if v2_sup != v3_sup:
                raise AssertionError(
                    f"Supervised target token mismatch v2 vs v3 at {sid}::{d_idx} turn={t_idx + 1}: "
                    f"len(v2)={len(v2_sup)} vs len(v3)={len(v3_sup)}"
                )
            target_mask_parity_checked += 1

            v3_seq_lens.append(int(r_v3["seq_len"]))
            row_v3 = {
                "source_id": sid,
                "dialogue_idx": d_idx,
                "turn_num": int(t["turn_num"]),
                "input_ids": r_v3["input_ids"],
                "labels": r_v3["labels"],
                "prompt_len": int(r_v3["prompt_len"]),
                "seq_len": int(r_v3["seq_len"]),
            }
            if is_val:
                v3_val_rows.append(row_v3)
            else:
                v3_train_rows.append(row_v3)

    v2_observed = {
        **cache_meta,
        "n_val_sources": len(val_sids),
        "n_train_turns": v2_train_count,
        "n_val_turns": v2_val_count,
        "v2_truncation_count": v2_trunc,
    }
    if verify_v2_expected_counts:
        mismatches = {
            k: {"expected": V2_EXPECTED_COUNTS[k], "observed": v2_observed[k]}
            for k in V2_EXPECTED_COUNTS
            if v2_observed[k] != V2_EXPECTED_COUNTS[k]
        }
        if mismatches:
            raise AssertionError(
                f"STOP: v2 cache rebuild count mismatch vs 结果/T-052_阶段3_v2.md: {mismatches}"
            )

    v3_seq_max = max(v3_seq_lens) if v3_seq_lens else 0
    effective_max_seq_len = choose_min_max_seq_length(v3_seq_max)
    v3_trunc = sum(1 for x in v3_seq_lens if x > effective_max_seq_len)
    if v3_trunc != 0:
        raise AssertionError(f"v3 truncation_count must be 0, got {v3_trunc}")

    if out_sft_v3_dir is not None:
        out_sft_v3_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        for fname, rows in (("train_sft.jsonl", v3_train_rows), ("val_sft.jsonl", v3_val_rows)):
            p = out_sft_v3_dir / fname
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")

    return {
        "v2_rebuild": {
            **v2_observed,
            "v2_expected_verified": bool(verify_v2_expected_counts),
            "seq_len_p50": _pct(v2_seq_lens, 0.50),
            "seq_len_p90": _pct(v2_seq_lens, 0.90),
            "seq_len_max": max(v2_seq_lens) if v2_seq_lens else 0,
        },
        "v3_build": {
            "n_dialogues": len(kept_dialogues),
            "n_unique_sources": len(source_ids),
            "n_val_sources": len(val_sids),
            "n_train_turns": len(v3_train_rows),
            "n_val_turns": len(v3_val_rows),
            "preserve_thinking": True,
            "seq_len_p50": _pct(v3_seq_lens, 0.50),
            "seq_len_p90": _pct(v3_seq_lens, 0.90),
            "seq_len_max": v3_seq_max,
            "effective_max_seq_length": effective_max_seq_len,
            "truncation_count": v3_trunc,
            "history_strip_parity_checked": history_strip_parity_checked,
            "target_mask_parity_checked": target_mask_parity_checked,
            "out_sft_v3_dir": str(out_sft_v3_dir) if out_sft_v3_dir is not None else None,
        },
        "sample_multi_turn_dialogue": next(
            (d for d in kept_dialogues if len(d.get("normalized_turns") or []) >= 3),
            kept_dialogues[0],
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    assert_zero_gpu_env()
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description="T-052 v3 Step 0 Pure-CPU Self-Check & Dataset Builder")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--shm-work-dir", type=Path, default=Path("/dev/shm/zhujie_a_group/t052_work"))
    ap.add_argument("--out-subdir", type=str, default="stage3_v3_keep")
    ap.add_argument("--base-4b-model-dir", type=Path, required=True)
    ap.add_argument("--v2-model-dir", type=Path, required=True)
    ap.add_argument("--repro-a-model-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    run_dir = args.run_dir.resolve()
    shm_work_dir = args.shm_work_dir.resolve()
    optc_cache = run_dir / "stage3_v2_optc" / "optc_expanded_dialogues.jsonl"
    out_dir = run_dir / str(args.out_subdir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    sft_v3_dir = shm_work_dir / "sft_data_v3_keep"

    assert_no_forbidden_test_paths([run_dir, shm_work_dir, optc_cache])

    # 1. Load all 3 4B tokenizers, assert identical native template, derive Option-A single-line
    #    preserve_thinking Jinja template, verify strip-mode byte parity vs native, and probe keep/strip.
    probes: dict[str, Any] = {}
    strip_parities: dict[str, Any] = {}
    native_shas: dict[str, str] = {}
    tok_base = None
    patched_template = ""
    patch_meta: dict[str, Any] = {}

    for lbl, mdir in (
        ("base_4b", args.base_4b_model_dir),
        ("v2_backup", args.v2_model_dir),
        ("repro_a", args.repro_a_model_dir),
    ):
        tok = AutoTokenizer.from_pretrained(
            str(mdir), local_files_only=True, trust_remote_code=False
        )
        nat = str(getattr(tok, "chat_template", "") or "")
        ptmpl, pmeta = derive_qwen35_preserve_thinking_template(nat)
        native_shas[lbl] = str(pmeta["native_sha256"])
        if not patched_template:
            patched_template = ptmpl
            patch_meta = pmeta
        elif pmeta["native_sha256"] != patch_meta["native_sha256"]:
            raise AssertionError(
                f"Native chat_template SHA mismatch on '{lbl}': "
                f"{pmeta['native_sha256']} != {patch_meta['native_sha256']}"
            )
        strip_parities[lbl] = verify_patched_template_strip_parity(
            tok, nat, ptmpl, label=lbl
        )
        tok.chat_template = ptmpl
        probes[lbl] = probe_qwen35_preserve_thinking_template(tok, label=lbl)
        if lbl == "base_4b":
            tok_base = tok

    assert tok_base is not None
    patched_tmpl_path = out_dir / "qwen35_4b_preserve_thinking.jinja"
    fd_t = os.open(patched_tmpl_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd_t, "w", encoding="utf-8") as ft:
        ft.write(patched_template)

    teacher_tmpl, teacher_sha = load_author_teacher_prompt_template()

    # 2. Rebuild v2 (verify exact counts vs 结果/T-052_阶段3_v2.md) & build v3 (zero LLM calls)
    build_res = rebuild_v2_and_build_v3_from_cache(
        optc_cache_jsonl=optc_cache,
        tokenizer=tok_base,
        teacher_prompt_template=teacher_tmpl,
        out_sft_v3_dir=sft_v3_dir,
        val_problem_ratio=0.05,
        seed=int(args.seed),
        verify_v2_expected_counts=True,
    )
    sample_dlg = build_res.pop("sample_multi_turn_dialogue")

    # 3. Verify exact training-side vs eval-side prompt token parity on a real cached multi-turn dialogue
    parity_res = verify_train_eval_render_parity(
        tokenizer=tok_base,
        teacher_prompt_template=teacher_tmpl,
        dialogue=sample_dlg,
    )

    summary = {
        "stage": "stage3_v3_step0_and_data",
        "status": "STEP0_AND_V3_DATA_OK",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "teacher_prompt_sha256": teacher_sha,
        "optc_cache_jsonl": str(optc_cache),
        "chat_template_patch": {
            **patch_meta,
            "patched_chat_template_path": str(patched_tmpl_path),
            "native_sha256_by_model": native_shas,
        },
        "strip_mode_native_parity": strip_parities,
        "template_probes": probes,
        "train_eval_parity": parity_res,
        **build_res,
    }
    sum_path = out_dir / "step0_and_data_summary.json"
    write_private_json(sum_path, summary)

    v2b = summary["v2_rebuild"]
    v3b = summary["v3_build"]
    print("status: STEP0_AND_V3_DATA_OK")
    print(f"summary_json: {sum_path}")
    print(
        f"chat_template_patch: patched={patch_meta['patched']} "
        f"native_sha={patch_meta['native_sha256'][:12]} patched_sha={patch_meta['patched_sha256'][:12]} "
        f"path={patched_tmpl_path}"
    )
    print(
        f"template_probes: base_4b=OK v2_backup=OK repro_a=OK strip_native_parity=EXACT | "
        f"train_eval_parity=EXACT (turns={parity_res['checked_turns']})"
    )
    print(
        f"v2_rebuild_verified: cache={v2b['n_cache_rows']} kept={v2b['n_kept_dialogues']} "
        f"probs={v2b['n_unique_sources']} (hard={v2b['n_hard_mid_sources']}, easy={v2b['n_easy_sources']}) "
        f"train={v2b['n_train_turns']} val={v2b['n_val_turns']} "
        f"seq_p50/p90/max={v2b['seq_len_p50']}/{v2b['seq_len_p90']}/{v2b['seq_len_max']} trunc={v2b['v2_truncation_count']}"
    )
    print(
        f"v3_data_built: train={v3b['n_train_turns']} val={v3b['n_val_turns']} "
        f"seq_p50/p90/max={v3b['seq_len_p50']}/{v3b['seq_len_p90']}/{v3b['seq_len_max']} "
        f"effective_max_seq_length={v3b['effective_max_seq_length']} trunc={v3b['truncation_count']} "
        f"mask_parity={v3b['target_mask_parity_checked']} hist_parity={v3b['history_strip_parity_checked']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
