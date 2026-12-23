"""T-081 Stage 2 SFT example builder & CLI (supervises current tutor turn ONLY).

Fixes (Inbox #7 Items 2, 10):
  - Safely rejects turns with missing think (``split_turn`` returning None) without crashing.
  - Hard-asserts after building both R2-sel and R2-rand splits that:
      (1) identical problem sets;
      (2) identical segment counts;
      (3) identical validation problem sets.
    Any mismatch raises AssertionError immediately.
  - Provides runnable CLI ``main()`` to generate frozen ``r2_sel_{train,val}.jsonl`` and
    ``r2_rand_{train,val}.jsonl`` directly from frozen dialogue JSONLs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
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
from training.cs_bsp_t053.sft_data_27b import split_train_val
from training.t081_rft_r2.config import (
    LOCKED_TEACHER_PROMPT_SHA256,
    load_author_teacher_prompt_template_local,
)


def build_supervision_labels(
    prompt_ids: Sequence[int],
    full_ids: Sequence[int],
) -> list[int]:
    """Mask prompt tokens (-100) and supervise ONLY current tutor turn completion tokens."""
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
    """Build per-turn SFT examples supervising ONLY the current tutor turn.
    Safely rejects segments containing any turn without think (never crashes on None).
    """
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
    segments_kept = 0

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
            if not (think or "").strip():
                stats["turns_rejected_no_think"] += 1
                seg_ok = False
                break
            if not (vis or "").strip():
                stats["turns_rejected_empty_visible"] += 1
                seg_ok = False
                break
            phase = (
                PHASES[2]
                if pos == len(asst_indices) - 1
                else (PHASES[0] if pos == 0 else PHASES[1])
            )
            out = build_sft_turn(
                think_body=str(think),
                visible_clean=str(vis),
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
                reason = str(exc).split(":", 1)[0]
                stats["examples_rejected_" + reason] += 1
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

        if seg_ok and seg_examples:
            segments_kept += 1
            stats["segments_with_examples"] += 1
            examples.extend(seg_examples)
            total_supervised_tokens += sum(e["n_supervised_tokens"] for e in seg_examples)
            total_prompt_tokens += sum(e["n_prompt_tokens"] for e in seg_examples)
        elif seg_ok and not seg_examples:
            stats["segments_dropped_zero_examples"] += 1

    dropped_prefix = int(stats.get("examples_rejected_prefix_violation", 0))
    dropped_too_long = int(stats.get("examples_rejected_too_long", 0))
    dropped_other = sum(
        int(v)
        for k, v in stats.items()
        if k.startswith("examples_rejected_")
        and k not in ("examples_rejected_prefix_violation", "examples_rejected_too_long")
    )
    dropped_total = dropped_prefix + dropped_too_long + dropped_other
    out_stats = {
        **dict(sorted(stats.items())),
        "n_segments_kept": segments_kept,
        "n_examples": len(examples),
        "n_problems": len({e["source_id"] for e in examples}),
        "examples_dropped_prefix_violation": dropped_prefix,
        "examples_dropped_too_long": dropped_too_long,
        "examples_dropped_other": dropped_other,
        "examples_dropped_total": dropped_total,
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
    """Build train/val turn-level SFT splits for R2-sel and R2-rand and hard-assert exact parity
    of problem sets, segment counts, and validation problem sets (Inbox #7 Item 10).
    """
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

    sel_probs = sorted({e["source_id"] for e in sel_ex})
    rand_probs = sorted({e["source_id"] for e in rand_ex})
    if sel_probs != rand_probs:
        raise AssertionError(
            f"R2-sel and R2-rand problem sets diverged after example building: "
            f"{len(sel_probs)} vs {len(rand_probs)}"
        )
    if sel_stats["n_segments_kept"] != rand_stats["n_segments_kept"]:
        raise AssertionError(
            f"R2-sel and R2-rand segment counts diverged: "
            f"{sel_stats['n_segments_kept']} vs {rand_stats['n_segments_kept']}"
        )

    sel_train, sel_val = split_train_val(sel_ex, val_share=val_share, seed=seed)
    rand_train, rand_val = split_train_val(rand_ex, val_share=val_share, seed=seed)

    sel_val_probs = sorted({e["source_id"] for e in sel_val})
    rand_val_probs = sorted({e["source_id"] for e in rand_val})
    if sel_val_probs != rand_val_probs:
        raise AssertionError(
            f"R2-sel and R2-rand validation problem sets diverged: "
            f"{len(sel_val_probs)} vs {len(rand_val_probs)}"
        )

    sel_sup = sel_stats["total_supervised_tokens"]
    rand_sup = rand_stats["total_supervised_tokens"]
    sup_diff = sel_sup - rand_sup
    sup_rel_pct = round((sup_diff / rand_sup) * 100.0, 2) if rand_sup > 0 else 0.0

    return {
        "r2_sel": {"train": sel_train, "val": sel_val, "stats": sel_stats},
        "r2_rand": {"train": rand_train, "val": rand_val, "stats": rand_stats},
        "comparison": {
            "n_problems": len(sel_probs),
            "n_segments": sel_stats["n_segments_kept"],
            "n_val_problems": len(sel_val_probs),
            "same_problems_segments_val_verified": True,
            "r2_sel_examples": len(sel_ex),
            "r2_rand_examples": len(rand_ex),
            "r2_sel_examples_dropped_total": int(sel_stats["examples_dropped_total"]),
            "r2_sel_examples_dropped_prefix_violation": int(sel_stats["examples_dropped_prefix_violation"]),
            "r2_sel_examples_dropped_too_long": int(sel_stats["examples_dropped_too_long"]),
            "r2_rand_examples_dropped_total": int(rand_stats["examples_dropped_total"]),
            "r2_rand_examples_dropped_prefix_violation": int(rand_stats["examples_dropped_prefix_violation"]),
            "r2_rand_examples_dropped_too_long": int(rand_stats["examples_dropped_too_long"]),
            "r2_sel_train_examples": len(sel_train),
            "r2_rand_train_examples": len(rand_train),
            "r2_sel_val_examples": len(sel_val),
            "r2_rand_val_examples": len(rand_val),
            "r2_sel_supervised_tokens": sel_sup,
            "r2_rand_supervised_tokens": rand_sup,
            "supervised_token_diff": sup_diff,
            "supervised_token_diff_pct": sup_rel_pct,
        },
    }


def _write_jsonl_0600(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_stage1_frozen_inputs(
    *,
    r2_sel_path: Path,
    r2_rand_path: Path,
    stage1_summary_json: Path,
    allow_smoke_input: bool = False,
) -> dict[str, Any]:
    """Verify Stage 2 frozen dialogue files match Stage 1 summary SHA-256 and refuse smoke inputs in formal mode."""
    sel_p = Path(r2_sel_path)
    rand_p = Path(r2_rand_path)
    sum_p = Path(stage1_summary_json)
    for label, p in (("r2_sel", sel_p), ("r2_rand", rand_p), ("stage1_summary", sum_p)):
        if not p.is_file():
            raise FileNotFoundError(f"STAGE2_INPUT_MISSING ({label}): {p}")
        if not allow_smoke_input and "stage1_smoke" in str(p).replace("\\", "/").lower():
            raise ValueError(f"STAGE2_REFUSED_SMOKE_INPUT ({label}): {p}")

    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    s1_mode = str(summary.get("mode") or "")
    if not allow_smoke_input and s1_mode != "full":
        raise ValueError(f"STAGE2_REFUSED_NON_FULL_STAGE1_SUMMARY: mode={s1_mode!r} ({sum_p})")

    actual_sel_sha = hashlib.sha256(sel_p.read_bytes()).hexdigest()
    actual_rand_sha = hashlib.sha256(rand_p.read_bytes()).hexdigest()
    exp_sel_sha = str(summary.get("r2_sel_dialogues_sha256") or "")
    exp_rand_sha = str(summary.get("r2_rand_dialogues_sha256") or "")
    if actual_sel_sha != exp_sel_sha:
        raise ValueError(
            f"STAGE2_FROZEN_SHA256_MISMATCH (r2_sel): actual={actual_sel_sha} expected={exp_sel_sha}"
        )
    if actual_rand_sha != exp_rand_sha:
        raise ValueError(
            f"STAGE2_FROZEN_SHA256_MISMATCH (r2_rand): actual={actual_rand_sha} expected={exp_rand_sha}"
        )
    return {
        "ok": True,
        "stage1_mode": s1_mode,
        "r2_sel_dialogues_sha256": actual_sel_sha,
        "r2_rand_dialogues_sha256": actual_rand_sha,
    }


def build_data_builder_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="T-081 Stage 2 CLI: build paired R2-sel & R2-rand turn-level SFT JSONL files"
    )
    ap.add_argument("--r2-sel-dialogues", required=True)
    ap.add_argument("--r2-rand-dialogues", required=True)
    ap.add_argument("--stage1-summary-json", default="")
    ap.add_argument("--allow-smoke-input", action="store_true")
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--max-seq-len", type=int, default=14080)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None, *, tokenizer: Optional[Any] = None) -> int:
    ap = build_data_builder_parser()
    args = ap.parse_args(argv)

    input_verification: Optional[dict[str, Any]] = None
    if args.stage1_summary_json:
        input_verification = verify_stage1_frozen_inputs(
            r2_sel_path=Path(args.r2_sel_dialogues),
            r2_rand_path=Path(args.r2_rand_dialogues),
            stage1_summary_json=Path(args.stage1_summary_json),
            allow_smoke_input=bool(args.allow_smoke_input),
        )
    elif not args.allow_smoke_input:
        for p in (args.r2_sel_dialogues, args.r2_rand_dialogues):
            if "stage1_smoke" in str(p).replace("\\", "/").lower():
                raise ValueError(f"STAGE2_REFUSED_SMOKE_INPUT: {p}")

    sel_rows = [
        json.loads(ln)
        for ln in Path(args.r2_sel_dialogues).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    rand_rows = [
        json.loads(ln)
        for ln in Path(args.r2_rand_dialogues).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_dir, local_files_only=True, trust_remote_code=False
        )

    splits = build_paired_r2_sft_splits(
        sel_rows,
        rand_rows,
        tokenizer=tokenizer,
        val_share=float(args.val_share),
        seed=int(args.seed),
        max_seq_len=int(args.max_seq_len),
    )

    out_dir = Path(args.out_dir)
    hashes = {
        "r2_sel_train_sha256": _write_jsonl_0600(out_dir / "r2_sel_train.jsonl", splits["r2_sel"]["train"]),
        "r2_sel_val_sha256": _write_jsonl_0600(out_dir / "r2_sel_val.jsonl", splits["r2_sel"]["val"]),
        "r2_rand_train_sha256": _write_jsonl_0600(out_dir / "r2_rand_train.jsonl", splits["r2_rand"]["train"]),
        "r2_rand_val_sha256": _write_jsonl_0600(out_dir / "r2_rand_val.jsonl", splits["r2_rand"]["val"]),
    }
    summary = {
        "input_verification": input_verification,
        "comparison": splits["comparison"],
        "r2_sel_stats": splits["r2_sel"]["stats"],
        "r2_rand_stats": splits["r2_rand"]["stats"],
        "file_sha256": hashes,
    }
    (out_dir / "stage2_sft_data_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("status: STAGE2_DATA_BUILD_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"n_problems: {splits['comparison']['n_problems']}")
    print(f"r2_sel_train_examples: {splits['comparison']['r2_sel_train_examples']}")
    print(f"r2_rand_train_examples: {splits['comparison']['r2_rand_train_examples']}")
    print(f"r2_sel_examples_dropped_total: {splits['comparison']['r2_sel_examples_dropped_total']}")
    print(f"r2_rand_examples_dropped_total: {splits['comparison']['r2_rand_examples_dropped_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
