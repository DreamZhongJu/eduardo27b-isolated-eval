#!/usr/bin/env python3
"""Read-only CPU audit for T-065 Inbox Item 7 (smoke posttest stats + T-063/T-064/T-056/T-053)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from training.t065_explainer_rl.t065_core import (
    assert_no_text_leak,
    assert_paths_safe,
    posttest_seed,
    read_jsonl,
)


def audit_smoke_posttest(posttest_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_var_count: dict[str, list[int]] = {}
    min_valid_per_var: Optional[int] = None
    min_attempts_per_var: Optional[int] = None
    max_abs_diff = 0.0
    seeds: list[int] = []
    n_valid_ctx = 0

    for r in posttest_rows:
        if not r.get("is_valid"):
            continue
        n_valid_ctx += 1
        sid = str(r["source_id"])
        s_idx = int(r["slot_idx"])
        arm = str(r.get("arm") or f"EX-{s_idx + 1}")
        self_out = list(r.get("self_outcomes") or [])
        auth = r.get("author")
        n_self = len(self_out)
        n_auth = 1 if isinstance(auth, Mapping) else 0
        vc = n_self + n_auth
        calls = int(r.get("student_calls") or 0)
        by_var_count.setdefault(str(vc), []).append(calls)

        # Check valid counts per variant
        s_valids = list(r.get("self_valid_counts") or [len(x) for x in self_out])
        for c in s_valids:
            ci = int(c)
            min_valid_per_var = ci if min_valid_per_var is None else min(min_valid_per_var, ci)
        for outs in self_out:
            lo = len(outs)
            min_attempts_per_var = lo if min_attempts_per_var is None else min(min_attempts_per_var, lo)
        if isinstance(auth, Mapping):
            av = int(r.get("author_valid_count") if r.get("author_valid_count") is not None else len(auth.get("outcomes") or []))
            min_valid_per_var = av if min_valid_per_var is None else min(min_valid_per_var, av)
            ao = len(auth.get("outcomes") or [])
            min_attempts_per_var = ao if min_attempts_per_var is None else min(min_attempts_per_var, ao)

        # Reconstruct seeds to verify uniqueness
        for v_idx, outs in enumerate(self_out):
            for a_idx in range(len(outs)):
                seeds.append(
                    posttest_seed(
                        stage="stage1",
                        line="self_built",
                        arm=arm,
                        sid=sid,
                        context_idx=s_idx,
                        variant_id=f"sb_{v_idx}",
                        attempt_idx=a_idx,
                    )
                )
        if isinstance(auth, Mapping):
            for a_idx in range(len(auth.get("outcomes") or [])):
                seeds.append(
                    posttest_seed(
                        stage="stage1",
                        line="author",
                        arm=arm,
                        sid=sid,
                        context_idx=s_idx,
                        variant_id="author_transfer",
                        attempt_idx=a_idx,
                    )
                )

        # Hand-calculate equal-weight per-variant reward
        var_accs: list[float] = []
        for outs in self_out:
            var_accs.append(sum(int(x) for x in outs) / float(len(outs)) if outs else 0.0)
        if isinstance(auth, Mapping):
            a_outs = list(auth.get("outcomes") or [])
            var_accs.append(sum(int(x) for x in a_outs) / float(len(a_outs)) if a_outs else 0.0)
        hand_r = (sum(var_accs) / float(len(var_accs))) if var_accs else 0.0
        rec_r = float(r.get("reward") or 0.0)
        max_abs_diff = max(max_abs_diff, abs(rec_r - hand_r))

    summary_by_vc = {
        vc: {
            "n_contexts": len(vals),
            "expected_calls_each": int(vc) * 8,
            "min_calls": min(vals),
            "max_calls": max(vals),
            "all_match_expected": all(v == int(vc) * 8 for v in vals),
        }
        for vc, vals in sorted(by_var_count.items())
    }
    return {
        "valid_contexts": n_valid_ctx,
        "by_variant_count": summary_by_vc,
        "min_valid_per_variant": min_valid_per_var,
        "min_attempts_per_variant": min_attempts_per_var,
        "total_seeds": len(seeds),
        "duplicate_seed_count": len(seeds) - len(set(seeds)),
        "reward_hand_calc_max_abs_diff": max_abs_diff,
    }


def audit_t063_explanations(
    rows: Sequence[Mapping[str, Any]],
    *,
    count_tokens: Callable[[str], int],
) -> dict[str, Any]:
    total_slots = 0
    has_close = 0
    thk_toks: list[int] = []
    vis_toks: list[int] = []
    for r in rows:
        for sl in r.get("slots") or []:
            vis = sl.get("visible")
            if vis is None:
                continue
            total_slots += 1
            s = str(vis)
            if "</think>" in s:
                has_close += 1
                head, tail = s.split("</think>", 1)
                thk_toks.append(int(count_tokens(head.strip())))
                vis_toks.append(int(count_tokens(tail.strip())))
            else:
                vis_toks.append(int(count_tokens(s.strip())))
    return {
        "total_slots": total_slots,
        "visible_has_close_think_count": has_close,
        "visible_has_close_think_ratio": (has_close / total_slots) if total_slots else 0.0,
        "split_think_tokens_median": (float(statistics.median(thk_toks)) if thk_toks else 0.0),
        "split_visible_tokens_median": (float(statistics.median(vis_toks)) if vis_toks else 0.0),
    }


def _collect_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in {"thinking", "reasoning_content", "ref_solution", "ground_truth_solution"}:
                continue
            yield from _collect_strings(v)
    elif isinstance(obj, (list, tuple)):
        for it in obj:
            yield from _collect_strings(it)


def audit_t064_posttest(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, dict[str, int]] = {}
    total_ex = 0
    has_close_ex = 0
    for r in rows:
        arm = str(r.get("arm") or "")
        if not arm.startswith("EX"):
            continue
        total_ex += 1
        bucket = by_arm.setdefault(arm, {"total": 0, "has_close_think": 0})
        bucket["total"] += 1
        ctx_fields = (
            r.get("context_messages")
            or r.get("messages")
            or r.get("student_messages")
            or r.get("visible")
            or r.get("explanation")
            or r.get("context")
            or ""
        )
        found = any("</think>" in s for s in _collect_strings(ctx_fields))
        if found:
            has_close_ex += 1
            bucket["has_close_think"] += 1
    return {
        "total_ex_contexts": total_ex,
        "has_close_think_count": has_close_ex,
        "has_close_think_ratio": (has_close_ex / total_ex) if total_ex else 0.0,
        "by_arm": {
            k: {**v, "ratio": (v["has_close_think"] / v["total"]) if v["total"] else 0.0}
            for k, v in sorted(by_arm.items())
        },
    }


def audit_dialogue_transcripts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_turns = 0
    tag_turns = 0
    for r in rows:
        turns = (
            r.get("dialogue")
            or r.get("turns")
            or r.get("messages")
            or r.get("history")
            or r.get("transcript")
            or []
        )
        if isinstance(turns, Mapping):
            turns = list(turns.values())
        for t in turns:
            if not isinstance(t, Mapping):
                continue
            role = str(t.get("role") or t.get("speaker") or "").lower()
            if role in {"assistant", "teacher", "tutor", "model"}:
                txt = str(t.get("visible") or t.get("content") or t.get("text") or "")
                total_turns += 1
                if "<think>" in txt or "</think>" in txt:
                    tag_turns += 1
            elif "teacher_visible" in t or "teacher_text" in t:
                txt = str(t.get("teacher_visible") or t.get("teacher_text") or "")
                total_turns += 1
                if "<think>" in txt or "</think>" in txt:
                    tag_turns += 1
    return {
        "total_teacher_turns": total_turns,
        "has_think_tag_turns": tag_turns,
        "has_think_tag_ratio": (tag_turns / total_turns) if total_turns else 0.0,
    }


def _make_tok_counter(tokenizer_dir: Optional[Path]) -> Callable[[str], int]:
    if tokenizer_dir is not None and tokenizer_dir.exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
        return lambda s: len(tok.encode(s, add_special_tokens=False))
    return lambda s: len(s.split())


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    base = Path(args.base_dir)
    assert_paths_safe([base])
    tok_dir = args.tokenizer_dir or (base / "weights" / "Qwen3.6-27B")
    count_tok = _make_tok_counter(tok_dir if tok_dir.exists() else None)

    smoke_pt = base / "runs" / "t065_explainer_rl_v1" / "smoke" / "posttest" / "posttest_300.jsonl"
    t063_exp = base / "runs" / "t063_example_homework_v1" / "explanations" / "explanations.jsonl"
    t064_pt = base / "runs" / "t064_same_batch_sft_v1" / "posttest" / "records.jsonl"
    t053_sft = base / "runs" / "t053_cs_bsp_27b_v1" / "stage3_eval" / "transcripts" / "dev100_27b_eval.jsonl"
    t056_candidates = sorted((base / "runs").glob("t056*/**/transcripts/*.jsonl"))
    if not t056_candidates:
        t056_candidates = sorted((base / "runs").glob("t056*/*.jsonl"))

    t056_rows: list[dict[str, Any]] = []
    for p in t056_candidates:
        t056_rows.extend(read_jsonl(p))

    out = {
        "status": "T065_AUDIT_RECORDS_OK",
        "rc": 0,
        "smoke_posttest_item3": audit_smoke_posttest(read_jsonl(smoke_pt)) if smoke_pt.is_file() else {"missing": True},
        "t063_explanations_item4": audit_t063_explanations(read_jsonl(t063_exp), count_tokens=count_tok) if t063_exp.is_file() else {"missing": True},
        "t064_posttest_item4": audit_t064_posttest(read_jsonl(t064_pt)) if t064_pt.is_file() else {"missing": True},
        "t053_dialogue_item4": audit_dialogue_transcripts(read_jsonl(t053_sft)) if t053_sft.is_file() else {"missing": True},
        "t056_dialogue_item4": {
            "files_found": len(t056_candidates),
            **(audit_dialogue_transcripts(t056_rows) if t056_rows else {"total_teacher_turns": 0, "has_think_tag_turns": 0, "has_think_tag_ratio": 0.0}),
        },
    }
    assert_no_text_leak(out)
    print("status: T065_AUDIT_RECORDS_OK", flush=True)
    print(json.dumps(out, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
