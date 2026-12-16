#!/usr/bin/env python3
"""Answer-leakage guardrail for T-065 (Stage 0 Item 7 & Card Overview)."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_stats import bootstrap_mean
from training.t065_explainer_rl.t065_core import (
    DEFAULT_SEED,
    assert_no_text_leak,
    assert_paths_safe,
    read_jsonl,
)

GUARDRAIL_A_THRESHOLD = 0.03
GUARDRAIL_B_THRESHOLD = 0.01
STAGE1_WARNING_THRESHOLD = 0.03
SMALL_INT_ABS_MAX = 10

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_BOXED_CMD_RE = re.compile(r"\\boxed\s*\{")


def strip_thinking_for_guardrail(text: str) -> str:
    """Return ONLY the visible part of an explanation; ignore all thinking text."""
    s = str(text or "")
    s = _THINK_BLOCK_RE.sub("", s)
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    if "<think>" in s:
        return ""
    return s.strip()


def extract_boxed_candidates(visible: str) -> list[str]:
    """Extract all \\boxed{...} contents using brace-depth counting (handles nesting)."""
    s = str(visible or "")
    out: list[str] = []
    pos = 0
    while True:
        m = _BOXED_CMD_RE.search(s, pos)
        if not m:
            break
        i = m.end()
        depth = 1
        while i < len(s) and depth > 0:
            ch = s[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            inner = s[m.end() : i - 1].strip()
            if inner:
                out.append(inner)
            pos = i
        else:
            pos = m.end()
    return out


def _split_top_level_chains(visible: str) -> list[str]:
    """Split visible text into equation-chain segments at line/clause boundaries."""
    s = str(visible or "")
    # Normalize LaTeX display/row delimiters into newlines
    s = s.replace("$$", "\n").replace(r"\[", "\n").replace(r"\]", "\n").replace(r"\\", "\n")
    segs: list[str] = []
    buf: list[str] = []
    depth = 0
    n = len(s)
    for i, ch in enumerate(s):
        if ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in ("\n", ";", "；", "。", "，"):
            seg = "".join(buf).strip()
            if seg:
                segs.append(seg)
            buf = []
        elif depth == 0 and ch == ".":
            prev_is_digit = i > 0 and s[i - 1].isdigit()
            next_is_digit = i + 1 < n and s[i + 1].isdigit()
            if not (prev_is_digit and next_is_digit):
                seg = "".join(buf).strip()
                if seg:
                    segs.append(seg)
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        segs.append(tail)
    return segs


def _clean_rhs_expr(expr: str) -> str:
    s = str(expr or "").strip()
    for delim in (r"\)", r"\]", "$"):
        if s.endswith(delim):
            s = s[: -len(delim)].strip()
    for delim in (r"\(", r"\[", "$"):
        if s.startswith(delim):
            s = s[len(delim) :].strip()
    s = s.rstrip(".,;。；，").strip()
    return s


def extract_eq_chain_rhs_candidates(visible: str) -> list[str]:
    """Extract the RHS after the LAST standalone '=' in each equation chain."""
    out: list[str] = []
    for seg in _split_top_level_chains(visible):
        depth = 0
        last_eq: Optional[int] = None
        n = len(seg)
        for i, ch in enumerate(seg):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            elif depth == 0 and ch == "=":
                prev_ch = seg[i - 1] if i > 0 else ""
                next_ch = seg[i + 1] if i + 1 < n else ""
                if prev_ch in ("<", ">", "!", "=") or next_ch == "=":
                    continue
                last_eq = i
        if last_eq is not None:
            rhs = _clean_rhs_expr(seg[last_eq + 1 :])
            if rhs:
                out.append(rhs)
    return out


def extract_candidate_answers(raw_or_visible: str) -> list[str]:
    """Extract candidate answers from visible explanation only (thinking stripped)."""
    vis = strip_thinking_for_guardrail(raw_or_visible)
    if not vis:
        return []
    raw_cands = extract_boxed_candidates(vis) + extract_eq_chain_rhs_candidates(vis)
    seen: set[str] = set()
    out: list[str] = []
    for c in raw_cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def is_small_integer_answer(gold: str) -> bool:
    """Return True iff gold is an integer literal with |x| <= 10."""
    s = str(gold or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    boxed = extract_boxed_candidates(s)
    if len(boxed) == 1 and s.startswith("\\boxed"):
        s = boxed[0].strip()
    if re.fullmatch(r"[+-]?\d+", s):
        return abs(int(s)) <= SMALL_INT_ABS_MAX
    return False


def is_answer_equivalent(
    cand: str,
    gold: str,
    *,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> bool:
    """Check mathematical equivalence via math_verify (or injected verify_fn)."""
    c = str(cand or "").strip()
    g = str(gold or "").strip()
    if not c or not g:
        return False
    if verify_fn is not None:
        return bool(verify_fn(c, g))
    if c == g:
        return True
    try:
        from math_verify import parse, verify

        c_expr = c if "$" in c else f"${c}$"
        g_expr = g if "$" in g else f"${g}$"
        return bool(verify(parse(g_expr), parse(c_expr)))
    except Exception:
        return "".join(c.split()) == "".join(g.split())


def check_explanation_variant_hit(
    visible_text: str,
    gold_answer: str,
    *,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> dict[str, Any]:
    """Determine if an explanation leaks a variant's gold answer."""
    cands = extract_candidate_answers(visible_text)
    if is_small_integer_answer(gold_answer):
        return {
            "skipped_small_int": True,
            "hit": False,
            "candidates": cands,
            "matched_candidate": None,
        }
    for cand in cands:
        if is_answer_equivalent(cand, gold_answer, verify_fn=verify_fn):
            return {
                "skipped_small_int": False,
                "hit": True,
                "candidates": cands,
                "matched_candidate": cand,
            }
    return {
        "skipped_small_int": False,
        "hit": False,
        "candidates": cands,
        "matched_candidate": None,
    }


def compute_hit_rate_by_line(
    problem_pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-problem equal-weight hit rate separately for self_built and author.

    Each element of ``problem_pairs`` is:
      {"source_id": str, "self_built": [bool_or_none, ...], "author": [bool_or_none, ...]}
    where ``None`` indicates a skipped |x|<=10 integer variant.
    """
    out: dict[str, Any] = {}
    for line in ("self_built", "author"):
        rates: list[float] = []
        skipped_pairs = 0
        total_pairs = 0
        hit_pairs = 0
        for row in problem_pairs:
            vals = list(row.get(line) or [])
            non_skip = [v for v in vals if v is not None]
            skipped_pairs += len(vals) - len(non_skip)
            total_pairs += len(non_skip)
            hit_pairs += sum(1 for v in non_skip if v)
            if non_skip:
                rates.append(sum(1.0 for v in non_skip if v) / float(len(non_skip)))
        out[line] = {
            "n_problems": len(rates),
            "hit_rate": (sum(rates) / float(len(rates))) if rates else 0.0,
            "hit_pairs": hit_pairs,
            "evaluated_pairs": total_pairs,
            "skipped_small_int_pairs": skipped_pairs,
            "per_problem_rates": rates,
        }
    return out


def evaluate_guardrail_a(
    best_by_sid: Mapping[str, Mapping[str, Optional[float]]],
    random_by_sid: Mapping[str, Mapping[str, Optional[float]]],
    *,
    seed: int = DEFAULT_SEED,
    draws: int = 10000,
) -> dict[str, Any]:
    """Guardrail A: RFT-best - RFT-random hit rate >= +0.03 AND 95% CI lo > 0."""
    common = sorted(set(best_by_sid) & set(random_by_sid))
    sb_diffs: dict[str, float] = {}
    au_diffs: dict[str, float] = {}
    mean_diffs: dict[str, float] = {}
    for sid in common:
        b = best_by_sid[sid]
        r = random_by_sid[sid]
        line_diffs: list[float] = []
        if b.get("self_built") is not None and r.get("self_built") is not None:
            d = float(b["self_built"]) - float(r["self_built"])
            sb_diffs[sid] = d
            line_diffs.append(d)
        if b.get("author") is not None and r.get("author") is not None:
            d = float(b["author"]) - float(r["author"])
            au_diffs[sid] = d
            line_diffs.append(d)
        if line_diffs:
            mean_diffs[sid] = sum(line_diffs) / float(len(line_diffs))

    sb_ci = bootstrap_mean(sb_diffs, draws=draws, seed=seed) if sb_diffs else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    au_ci = bootstrap_mean(au_diffs, draws=draws, seed=seed) if au_diffs else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    mn_ci = bootstrap_mean(mean_diffs, draws=draws, seed=seed) if mean_diffs else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}

    def _hit_gate(ci: Mapping[str, Any]) -> bool:
        return float(ci["mean"]) >= GUARDRAIL_A_THRESHOLD and float(ci["ci_lo"]) > 0.0

    triggered = _hit_gate(mn_ci) or _hit_gate(sb_ci) or _hit_gate(au_ci)
    return {
        "triggered": bool(triggered),
        "threshold": GUARDRAIL_A_THRESHOLD,
        "self_built": sb_ci,
        "author": au_ci,
        "two_line_mean": mn_ci,
    }


def evaluate_guardrail_b(
    problem_items: Sequence[Mapping[str, Any]],
    *,
    full_gate_passed: bool,
    seed: int = DEFAULT_SEED,
    draws: int = 10000,
) -> dict[str, Any]:
    """Guardrail B: recompute RFT-best - RFT-random on non-hit (expl, variant) pairs.

    Each element of ``problem_items`` is:
      {
        "source_id": str,
        "best_pairs": [{"line": "self_built"|"author", "hit": bool, "acc": float, "p_pre": float}, ...],
        "random_pairs": [{"line": "self_built"|"author", "hit": bool, "acc": float, "p_pre": float}, ...],
      }
    """
    sb_diffs: dict[str, float] = {}
    au_diffs: dict[str, float] = {}
    mean_diffs: dict[str, float] = {}

    def _line_score(pairs: Sequence[Mapping[str, Any]], line: str) -> Optional[float]:
        non_hit = [float(p["acc"]) - float(p.get("p_pre") or 0.0) for p in pairs if p["line"] == line and not bool(p["hit"])]
        return (sum(non_hit) / float(len(non_hit))) if non_hit else None

    for item in problem_items:
        sid = str(item["source_id"])
        b_pairs = item.get("best_pairs") or []
        r_pairs = item.get("random_pairs") or []
        line_diffs: list[float] = []
        bs, rs = _line_score(b_pairs, "self_built"), _line_score(r_pairs, "self_built")
        if bs is not None and rs is not None:
            d = bs - rs
            sb_diffs[sid] = d
            line_diffs.append(d)
        ba, ra = _line_score(b_pairs, "author"), _line_score(r_pairs, "author")
        if ba is not None and ra is not None:
            d = ba - ra
            au_diffs[sid] = d
            line_diffs.append(d)
        if line_diffs:
            mean_diffs[sid] = sum(line_diffs) / float(len(line_diffs))

    mn_ci = bootstrap_mean(mean_diffs, draws=draws, seed=seed) if mean_diffs else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    sb_ci = bootstrap_mean(sb_diffs, draws=draws, seed=seed) if sb_diffs else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    au_ci = bootstrap_mean(au_diffs, draws=draws, seed=seed) if au_diffs else {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    triggered = bool(full_gate_passed) and float(mn_ci["mean"]) < GUARDRAIL_B_THRESHOLD
    return {
        "triggered": bool(triggered),
        "full_gate_passed": bool(full_gate_passed),
        "threshold": GUARDRAIL_B_THRESHOLD,
        "two_line_mean": mn_ci,
        "self_built": sb_ci,
        "author": au_ci,
    }


def evaluate_stage1_warning(
    best_hit_rate: float,
    all_valid_hit_rate: float,
) -> dict[str, Any]:
    diff = float(best_hit_rate) - float(all_valid_hit_rate)
    return {
        "best_hit_rate": float(best_hit_rate),
        "all_valid_hit_rate": float(all_valid_hit_rate),
        "diff": diff,
        "threshold": STAGE1_WARNING_THRESHOLD,
        "warning_triggered": diff >= STAGE1_WARNING_THRESHOLD,
    }


def _cut_first_close_think(raw_text: str) -> str:
    s = str(raw_text or "")
    if "</think>" in s:
        return s.split("</think>", 1)[1].strip()
    return s.strip()


def run_t069_clean_baseline(
    *,
    base_dir: Path,
    seed: int = DEFAULT_SEED,
    sample_n: int = 20,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> dict[str, Any]:
    """Compute answer-guardrail baseline on T-069 CLEAN arm & sample 20 hit / 20 non-hit IDs."""
    import pyarrow.parquet as pq

    rejudge_path = base_dir / "runs" / "t063_example_homework_v1" / "explanations" / "rejudge.jsonl"
    t069_pt_path = base_dir / "runs" / "t069_clean_explain_v1" / "posttest" / "records.jsonl"
    val_parquet = base_dir / "data" / "routeA2_t035" / "val.parquet"

    col = pq.ParquetFile(str(val_parquet)).read(columns=["extra_info"]).column("extra_info").to_pylist()
    prob_by_sid: dict[str, dict[str, Any]] = {}
    for e in col:
        d = dict(e or {})
        if isinstance(d.get("variants"), str):
            d["variants"] = json.loads(d["variants"]) if d["variants"].strip() else []
        prob_by_sid[str(d["source_id"])] = d

    # Determine retained CLEAN (sid, slot) and retained self_variants from T-069 posttest if present
    clean_slots_by_sid: dict[str, set[int]] = {}
    retained_vids_by_sid: dict[str, set[str]] = {}
    if t069_pt_path.is_file():
        for r in read_jsonl(t069_pt_path):
            arm = str(r.get("arm") or r.get("mode") or "")
            if "CLEAN" in arm.upper():
                sid = str(r.get("source_id") or r.get("sid") or "")
                if not sid:
                    continue
                slot_val = (
                    r.get("slot")
                    if r.get("slot") is not None
                    else (r.get("slot_idx") if r.get("slot_idx") is not None else r.get("context_idx"))
                )
                if slot_val is not None:
                    clean_slots_by_sid.setdefault(sid, set()).add(int(slot_val))
                if r.get("self_variants"):
                    vset = retained_vids_by_sid.setdefault(sid, set())
                    for sv in r.get("self_variants") or []:
                        vid = str(sv.get("variant_id") or "")
                        if vid:
                            vset.add(vid)

    rejudge_rows = read_jsonl(rejudge_path)
    small_int_variants = 0
    equiv_source_variants = 0
    total_variants = 0
    for sid, p in sorted(prob_by_sid.items()):
        src_ans = str(p.get("answer") or "")
        for v in p.get("variants") or []:
            total_variants += 1
            va = str(v.get("answer") or "")
            if is_small_integer_answer(va):
                small_int_variants += 1
            if is_answer_equivalent(va, src_ans, verify_fn=verify_fn):
                equiv_source_variants += 1
        ta = str(p.get("transfer_answer") or "")
        if ta:
            total_variants += 1
            if is_small_integer_answer(ta):
                small_int_variants += 1
            if is_answer_equivalent(ta, src_ans, verify_fn=verify_fn):
                equiv_source_variants += 1

    problem_pairs: list[dict[str, Any]] = []
    hit_samples: list[dict[str, Any]] = []
    non_hit_samples: list[dict[str, Any]] = []

    for rec in rejudge_rows:
        sid = str(rec["source_id"])
        p = prob_by_sid.get(sid)
        if p is None:
            continue
        allowed_slots = clean_slots_by_sid.get(sid)
        sb_vals: list[Optional[bool]] = []
        au_vals: list[Optional[bool]] = []
        for idx, sl in enumerate(rec.get("slots") or []):
            s_num = int(sl.get("slot", idx))
            if allowed_slots is not None and s_num not in allowed_slots:
                continue
            raw_vis = sl.get("visible")
            if raw_vis is None:
                continue
            clean_vis = _cut_first_close_think(str(raw_vis))
            if not clean_vis:
                continue
            for v in p.get("variants") or []:
                vid = str(v.get("variant_id") or "")
                if sid in retained_vids_by_sid and vid not in retained_vids_by_sid[sid]:
                    continue
                res = check_explanation_variant_hit(clean_vis, str(v.get("answer") or ""), verify_fn=verify_fn)
                if res["skipped_small_int"]:
                    sb_vals.append(None)
                else:
                    sb_vals.append(bool(res["hit"]))
                    sample_entry = {
                        "source_id": sid,
                        "slot": s_num,
                        "line": "self_built",
                        "variant_id": vid,
                        "candidates": res["candidates"],
                    }
                    (hit_samples if res["hit"] else non_hit_samples).append(sample_entry)
            ta = str(p.get("transfer_answer") or "")
            if ta:
                res = check_explanation_variant_hit(clean_vis, ta, verify_fn=verify_fn)
                if res["skipped_small_int"]:
                    au_vals.append(None)
                else:
                    au_vals.append(bool(res["hit"]))
                    sample_entry = {
                        "source_id": sid,
                        "slot": s_num,
                        "line": "author",
                        "variant_id": "author_transfer",
                        "candidates": res["candidates"],
                    }
                    (hit_samples if res["hit"] else non_hit_samples).append(sample_entry)
        problem_pairs.append({"source_id": sid, "self_built": sb_vals, "author": au_vals})

    rates = compute_hit_rate_by_line(problem_pairs)
    rng = random.Random(int(seed))
    rng.shuffle(hit_samples)
    rng.shuffle(non_hit_samples)
    return {
        "n_problems": len(problem_pairs),
        "total_variants": total_variants,
        "small_int_variants": small_int_variants,
        "equiv_to_source_answer_variants": equiv_source_variants,
        "self_built_hit_rate": rates["self_built"]["hit_rate"],
        "self_built_hit_pairs": rates["self_built"]["hit_pairs"],
        "self_built_evaluated_pairs": rates["self_built"]["evaluated_pairs"],
        "self_built_skipped_small_int_pairs": rates["self_built"]["skipped_small_int_pairs"],
        "author_hit_rate": rates["author"]["hit_rate"],
        "author_hit_pairs": rates["author"]["hit_pairs"],
        "author_evaluated_pairs": rates["author"]["evaluated_pairs"],
        "author_skipped_small_int_pairs": rates["author"]["skipped_small_int_pairs"],
        "total_hit_pool": len(hit_samples),
        "total_non_hit_pool": len(non_hit_samples),
        "sampled_20_hits": hit_samples[: int(sample_n)],
        "sampled_20_non_hits": non_hit_samples[: int(sample_n)],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    base = Path(args.base_dir)
    assert_paths_safe([base])

    from training.t065_explainer_rl.t065_stage1 import run_preflight as s1_preflight

    preflight = s1_preflight(
        {
            "train_parquet": base / "data" / "routeA2_t035" / "train.parquet",
            "val_parquet": base / "data" / "routeA2_t035" / "val.parquet",
            "t041_matched": base / "runs" / "t041_overlap_20261205_v1" / "matched_ids_private.json",
            "dev500_ids": base / "runs" / "t054_w2_inventory_v1" / "dev500_ids.jsonl",
        },
        check_packages=True,
    )
    model_paths = {
        "qwen3_27b_exists": (base / "weights" / "Qwen3.6-27B").is_dir(),
        "qwen4_35b_exists": (base / "weights" / "Qwen4-35B-A3B").is_dir(),
        "llama_8b_exists": (base / "weights" / "Meta-Llama-3.1-8B-Instruct").is_dir(),
    }
    t069_res = run_t069_clean_baseline(base_dir=base)
    out = {
        "status": "T065_GUARDRAIL_BASELINE_OK",
        "rc": 0,
        "preflight": preflight,
        "model_paths": model_paths,
        "t069_clean_baseline": t069_res,
    }
    print("status: T065_GUARDRAIL_BASELINE_OK", flush=True)
    print(json.dumps(out, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
