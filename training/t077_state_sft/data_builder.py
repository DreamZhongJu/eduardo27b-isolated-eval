"""T-077 dual-path A7/B3 SFT data builder (Rework 1, Inbox #2/#3/#4, CPU only, 0 GPU).

Single-source-of-truth design:
  1. Invokes T-053's original ``sft_data_27b.build_examples`` and ``sft_data_27b.split_train_val``
     ONCE to produce the frozen A7 train/val sets.
  2. Derives B3 strictly by inheriting A7's ordered train/val examples and transforming ONLY
     assistant ``<think>...</think>`` private reasoning (both in prompt history and current target)
     via ``state_strip.strip_state_lines_from_think``, keeping system, user/student, visible tutor
     replies, chat boundaries, and EOS byte-identical. Never re-filters, re-splits, or truncates.
  3. Verifies the final rendered ``prompt_text`` / ``completion_text`` via the standalone
     ``independent_audit.run_independent_audit`` plus ``build_input_and_labels`` loss-mask checks
     and per-epoch used/leftover ordered key SHA-256 replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.lossless_state_tail import DEFAULT_MISSING_TAIL_POLICY
from training.cs_bsp_t053.pairs_inventory import load_jsonl
from training.cs_bsp_t053.sft_data_27b import (
    DEFAULT_HISTORY_THINK,
    _pct,
    build_examples as t053_build_examples,
    split_train_val as t053_split_train_val,
    write_jsonl,
)
from training.cs_bsp_t053.sft_smoke_27b import build_input_and_labels
from training.cs_bsp_t053.sft_train_27b import build_epoch_step_plan
from training.t077_state_sft.independent_audit import run_independent_audit
from training.t077_state_sft.state_strip import (
    format_completion_from_think_and_visible,
    sha256_text,
    strip_state_lines_from_think,
)

T053_EXPECTED_FROZEN_COUNTS = {
    "segments_total": 1800,
    "segments_with_examples": 1226,
    "problems_covered": 722,
    "n_landed_examples": 7110,
    "n_train_examples": 6763,
    "n_val_examples": 347,
    "expected_total_opt_steps": 530,
    "expected_warmup_steps": 53,
}

_CHAT_BLOCK_RE = re.compile(r"<\|im_start\|>([^\n]+)\n(.*?)<\|im_end\|>\n", re.DOTALL)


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


def _strip_assistant_content(content: str) -> tuple[str, dict[str, Any]]:
    """Strip protocol state lines from ONLY the private think portion of one assistant content."""
    if "</think>" not in content:
        raise ValueError("assistant content missing </think> boundary")
    before, after = content.split("</think>", 1)
    opener = ""
    if before.startswith("<think>\n"):
        opener = "<think>\n"
        think_body = before[len("<think>\n") :]
    elif before.startswith("<think>"):
        opener = "<think>"
        think_body = before[len("<think>") :]
    else:
        think_body = before
    visible = after[2:] if after.startswith("\n\n") else after.lstrip("\n")
    res = strip_state_lines_from_think(think_body)
    new_content = opener + format_completion_from_think_and_visible(res["think"], visible)
    return new_content, res


def _transform_prompt_a7_to_b3(prompt_text: str) -> str:
    """Transform rendered A7 prompt to B3 by stripping state ONLY in historical assistant <think>."""
    out_parts: list[str] = []
    pos = 0
    for m in _CHAT_BLOCK_RE.finditer(prompt_text):
        if m.start() != pos:
            raise ValueError(f"unexpected chat prompt gap at {pos}..{m.start()}")
        role, content = m.group(1), m.group(2)
        if role == "assistant":
            new_content, _ = _strip_assistant_content(content)
            out_parts.append(f"<|im_start|>{role}\n{new_content}<|im_end|>\n")
        else:
            out_parts.append(m.group(0))
        pos = m.end()
    out_parts.append(prompt_text[pos:])
    return "".join(out_parts)


def derive_b3_from_a7_examples(
    a7_examples: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    eos_text: str = "",
) -> list[dict[str, Any]]:
    """Derive B3 examples strictly from frozen A7 examples without re-filtering or reordering."""
    b3_examples: list[dict[str, Any]] = []
    for a7 in a7_examples:
        a7_prompt = str(a7["prompt_text"])
        a7_comp = str(a7["completion_text"])
        eos = eos_text if (eos_text and a7_comp.endswith(eos_text)) else ""
        comp_body = a7_comp[: -len(eos)] if eos else a7_comp

        b3_prompt = _transform_prompt_a7_to_b3(a7_prompt)
        b3_comp_body, strip_res = _strip_assistant_content(comp_body)
        b3_comp = b3_comp_body + eos

        p_ids = list(tokenizer.encode(b3_prompt, add_special_tokens=False))
        f_ids = list(tokenizer.encode(b3_prompt + b3_comp, add_special_tokens=False))
        prefix_ok = f_ids[: len(p_ids)] == p_ids
        n_sup = max(0, len(f_ids) - len(p_ids)) if prefix_ok else 0

        b3_examples.append(
            {
                "source_id": str(a7["source_id"]),
                "dialogue_idx": int(a7["dialogue_idx"]),
                "turn_num": int(a7["turn_num"]),
                "prompt_text": b3_prompt,
                "completion_text": b3_comp,
                "n_prompt_tokens": len(p_ids),
                "n_total_tokens": len(f_ids),
                "n_supervised_tokens": n_sup,
                "a7_n_total_tokens": int(a7["n_total_tokens"]),
                "tail_action": str(a7.get("tail_action", "")),
                "b3_prefix_ok": prefix_ok,
                "b3_empty_think_after_strip": bool(strip_res["empty_after_strip"]),
            }
        )
    return b3_examples


def build_a7_and_b3_splits(
    rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    teacher_prompt_tmpl: str,
    missing_tail_policy: str = DEFAULT_MISSING_TAIL_POLICY,
    history_think: str = DEFAULT_HISTORY_THINK,
    max_seq_len: int = 14080,
    val_share: float = 0.05,
    seed: int = 42,
    eos_text: Optional[str] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run T-053 ``build_examples`` + ``split_train_val`` ONCE, then derive B3 from A7."""
    if history_think != "keep":
        raise ValueError(f"T-077 requires history_think='keep', got {history_think!r}")
    eos = eos_text if eos_text is not None else str(getattr(tokenizer, "eos_token", "") or "")

    a7_all, t053_stats = t053_build_examples(
        rows,
        tokenizer=tokenizer,
        teacher_prompt_tmpl=teacher_prompt_tmpl,
        missing_tail_policy=missing_tail_policy,
        history_think=history_think,
        max_seq_len=int(max_seq_len),
        eos_text=eos,
    )
    for ex in a7_all:
        ex["n_supervised_tokens"] = int(ex["n_total_tokens"]) - int(ex["n_prompt_tokens"])

    a7_train, a7_val = t053_split_train_val(a7_all, val_share=float(val_share), seed=int(seed))
    b3_train = derive_b3_from_a7_examples(a7_train, tokenizer=tokenizer, eos_text=eos)
    b3_val = derive_b3_from_a7_examples(a7_val, tokenizer=tokenizer, eos_text=eos)

    meta = {
        **dict(t053_stats),
        "n_landed_examples": len(a7_all),
        "n_train_examples": len(a7_train),
        "n_val_examples": len(a7_val),
    }
    return a7_train, a7_val, b3_train, b3_val, meta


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


def audit_a7_vs_b3(
    a7_train: Sequence[Mapping[str, Any]],
    a7_val: Sequence[Mapping[str, Any]],
    b3_train: Sequence[Mapping[str, Any]],
    b3_val: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    max_seq_len: int = 14080,
    eos_text: str = "<|im_end|>",
    world_size: int = 8,
    global_batch_size: int = 32,
    max_tokens_per_micro: int = 9216,
    max_micro_bs: int = 4,
    seed: int = 42,
    epochs: int = 3,
) -> dict[str, Any]:
    """Run independent rendered-text audit + loss-mask & token-shift audit."""
    indep = run_independent_audit(
        a7_train,
        a7_val,
        b3_train,
        b3_val,
        eos_text=eos_text,
        world_size=world_size,
        global_batch_size=global_batch_size,
        max_tokens_per_micro=max_tokens_per_micro,
        max_micro_bs=max_micro_bs,
        seed=seed,
        epochs=epochs,
    )

    a7_all = list(a7_train) + list(a7_val)
    b3_all = list(b3_train) + list(b3_val)
    b3_prefix_violations = 0
    b3_over_max_seq_len = 0
    b3_mask_check_failures = 0
    b3_longer_than_a7 = 0

    for a7, b3 in zip(a7_all, b3_all):
        if not b3.get("b3_prefix_ok", True):
            b3_prefix_violations += 1
        if int(b3["n_total_tokens"]) > int(max_seq_len):
            b3_over_max_seq_len += 1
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

    a7_sup = _token_summary([int(e["n_supervised_tokens"]) for e in a7_all])
    b3_sup = _token_summary([int(e["n_supervised_tokens"]) for e in b3_all])
    a7_prm = _token_summary([int(e["n_prompt_tokens"]) for e in a7_all])
    b3_prm = _token_summary([int(e["n_prompt_tokens"]) for e in b3_all])
    a7_tot = _token_summary([int(e["n_total_tokens"]) for e in a7_all])
    b3_tot = _token_summary([int(e["n_total_tokens"]) for e in b3_all])

    sup_delta = b3_sup["total"] - a7_sup["total"]
    sup_delta_pct = round(100.0 * sup_delta / max(1, a7_sup["total"]), 4)
    prm_delta = b3_prm["total"] - a7_prm["total"]
    prm_delta_pct = round(100.0 * prm_delta / max(1, a7_prm["total"]), 4)

    mask_and_len_ok = (
        b3_prefix_violations == 0 and b3_over_max_seq_len == 0 and b3_mask_check_failures == 0
    )
    return {
        "audit_pass": bool(indep["audit_pass"] and mask_and_len_ok),
        "independent_audit": indep,
        "mask_and_length_checks": {
            "pass": mask_and_len_ok,
            "b3_prefix_violations": b3_prefix_violations,
            "b3_over_max_seq_len": b3_over_max_seq_len,
            "b3_mask_check_failures": b3_mask_check_failures,
            "b3_longer_than_a7": b3_longer_than_a7,
        },
        "tokens": {
            "a7_supervised_all": a7_sup,
            "b3_supervised_all": b3_sup,
            "supervised_delta_tokens": sup_delta,
            "supervised_delta_pct": sup_delta_pct,
            "a7_prompt_all": a7_prm,
            "b3_prompt_all": b3_prm,
            "prompt_delta_tokens": prm_delta,
            "prompt_delta_pct": prm_delta_pct,
            "a7_total_all": a7_tot,
            "b3_total_all": b3_tot,
        },
    }


def _strip_internal_fields(rows: Sequence[Mapping[str, Any]], *, is_b3: bool) -> list[dict[str, Any]]:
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
    ap = argparse.ArgumentParser(description="T-077 A7/B3 dual-path SFT data builder & auditor (CPU only)")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-audit-json", required=True)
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

    a7_train, a7_val, b3_train, b3_val, meta = build_a7_and_b3_splits(
        rows,
        tokenizer=tok,
        teacher_prompt_tmpl=tmpl,
        missing_tail_policy=a.missing_tail_policy,
        history_think="keep",
        max_seq_len=int(a.max_seq_len),
        val_share=float(a.val_share),
        seed=int(a.seed),
        eos_text=eos,
    )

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
    )

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_a7_tr = out_dir / "a7_train.jsonl"
    p_a7_va = out_dir / "a7_val.jsonl"
    p_b3_tr = out_dir / "b3_train.jsonl"
    p_b3_va = out_dir / "b3_val.jsonl"

    write_jsonl(p_a7_tr, _strip_internal_fields(a7_train, is_b3=False))
    write_jsonl(p_a7_va, _strip_internal_fields(a7_val, is_b3=False))
    write_jsonl(p_b3_tr, _strip_internal_fields(b3_train, is_b3=True))
    write_jsonl(p_b3_va, _strip_internal_fields(b3_val, is_b3=True))

    if a.check_t053_frozen:
        tot_steps = int(audit["independent_audit"]["epoch_key_replay"].get("total_opt_steps", -1))
        actual = {
            "segments_total": int(meta["segments_total"]),
            "segments_with_examples": int(meta["segments_with_examples"]),
            "problems_covered": int(meta["problems_covered"]),
            "n_landed_examples": int(meta["n_landed_examples"]),
            "n_train_examples": len(a7_train),
            "n_val_examples": len(a7_val),
            "expected_total_opt_steps": tot_steps,
            "expected_warmup_steps": max(1, int(round(tot_steps * 0.10))) if tot_steps > 0 else -1,
        }
        mismatches = {
            k: {"expected": v, "actual": actual[k]}
            for k, v in T053_EXPECTED_FROZEN_COUNTS.items()
            if actual[k] != v
        }
        frozen_match = {"checked": True, "all_match": len(mismatches) == 0, "mismatches": mismatches}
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
    print(f"audit_pass: {audit['audit_pass']} | t053_frozen_match: {frozen_match['all_match']}")
    print(f"b3_train_sha256: {summary['file_sha256']['b3_train_jsonl']}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
