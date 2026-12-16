#!/usr/bin/env python3
"""Answer-leakage guardrail v2 for T-065 (Card Overview & Inbox Item 13)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_stats import bootstrap_mean
from training.t065_explainer_rl.t065_core import (
    DEFAULT_SEED,
    assert_paths_safe,
    read_jsonl,
)

GUARDRAIL_A_THRESHOLD = 0.03
GUARDRAIL_B_THRESHOLD = 0.01
STAGE1_WARNING_THRESHOLD = 0.03
SMALL_INT_ABS_MAX = 10

# Locked list of conclusion cues (Stage 0 Item 7 / Guardrail v2)
CONCLUSION_CUES: tuple[str, ...] = (
    "答案是",
    "答案为",
    "答案：",
    "答案:",
    "结果为",
    "结果是",
    "解得",
    "因此",
    "所以",
    "故",
    "the final answer is",
    "final answer is",
    "final answer:",
    "the answer is",
    "answer is",
    "answer:",
    "therefore",
    "hence",
    "thus",
    "so we get",
    "we obtain",
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_BOXED_CMD_RE = re.compile(r"\\boxed\s*\{")
_ZH_CUES = [c for c in CONCLUSION_CUES if any("\u4e00" <= ch <= "\u9fff" for ch in c)]
_EN_CUES = [c for c in CONCLUSION_CUES if c not in _ZH_CUES]
_CUE_PATTERN = re.compile(
    r"(?:"
    + "|".join(re.escape(c) for c in sorted(_ZH_CUES, key=len, reverse=True))
    + r")(?:\s*[:：,，]?\s*)"
    + r"|(?:^|[\s,，。；;.!！?？(（])(?:"
    + "|".join(re.escape(c) for c in sorted(_EN_CUES, key=len, reverse=True))
    + r")(?:\s*[:：,，]|\s+(?:is|为|是)\b|\s+)",
    re.IGNORECASE,
)


def strip_thinking_for_guardrail(text: str) -> str:
    """Return ONLY the student-visible part; ignore all thinking text."""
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
    """Split visible text into independent equation-chain segments."""
    s = str(visible or "")
    # Keep multi-line display math blocks together, split across lines outside
    s = re.sub(
        r"\$\$(.*?)\$\$",
        lambda m: "\n" + m.group(1).replace("\n", " ") + "\n",
        s,
        flags=re.DOTALL,
    )
    s = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: "\n" + m.group(1).replace("\n", " ") + "\n",
        s,
        flags=re.DOTALL,
    )
    s = s.replace(r"\\", "\n")
    s = re.sub(r"=\s*\n\s*", "= ", s)

    segs: list[str] = []
    buf: list[str] = []
    brace_d = 0
    bracket_d = 0
    n = len(s)
    for i, ch in enumerate(s):
        if ch == "{":
            brace_d += 1
            buf.append(ch)
        elif ch == "}":
            brace_d = max(0, brace_d - 1)
            buf.append(ch)
        elif ch in ("(", "["):
            bracket_d += 1
            buf.append(ch)
        elif ch in (")", "]"):
            bracket_d = max(0, bracket_d - 1)
            buf.append(ch)
        elif brace_d == 0 and bracket_d == 0 and ch in ("\n", ";", "；", "。", "，", ",", "!", "！", "?", "？"):
            seg = "".join(buf).strip()
            if seg:
                segs.append(seg)
            buf = []
        elif brace_d == 0 and bracket_d == 0 and ch == ".":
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


def _clean_math_expr(expr: str) -> str:
    s = str(expr or "").strip()
    for delim in (r"\)", r"\]", "$$", "$"):
        if s.endswith(delim) and s.count(delim) % 2 == 1:
            s = s[: -len(delim)].strip()
    for delim in (r"\(", r"\[", "$$", "$"):
        if s.startswith(delim) and s.count(delim) % 2 == 1:
            s = s[len(delim) :].strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = s.rstrip(".,;。；，!！?？").strip()
    boxed = extract_boxed_candidates(s)
    if len(boxed) == 1 and s.startswith("\\boxed"):
        s = boxed[0].strip()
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
            rhs = _clean_math_expr(seg[last_eq + 1 :])
            if rhs:
                out.append(rhs)
    return out


def extract_conclusion_cue_candidates(visible: str) -> list[str]:
    """Extract complete mathematical expression immediately following conclusion cues."""
    s = re.sub(r"=\s*\n\s*", "= ", str(visible or ""))
    out: list[str] = []
    for m in _CUE_PATTERN.finditer(s):
        rest = s[m.end() :].lstrip()
        if not rest:
            continue
        # If delimited math starts right here, capture up to matching delimiter
        for open_d, close_d in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
            if rest.startswith(open_d):
                end_i = rest.find(close_d, len(open_d))
                if end_i != -1:
                    inner = _clean_math_expr(rest[len(open_d) : end_i])
                    if inner:
                        out.append(inner)
                    break
        else:
            # Scan until top-level clause/sentence boundary
            brace_d = bracket_d = 0
            end_pos = len(rest)
            for i, ch in enumerate(rest):
                if ch == "{":
                    brace_d += 1
                elif ch == "}":
                    brace_d = max(0, brace_d - 1)
                elif ch in ("(", "["):
                    bracket_d += 1
                elif ch in (")", "]"):
                    bracket_d = max(0, bracket_d - 1)
                elif brace_d == 0 and bracket_d == 0:
                    if ch in ("\n", ";", "；", "。", "，", ",", "!", "！", "?", "？"):
                        end_pos = i
                        break
                    if ch == "." and not (i > 0 and rest[i - 1].isdigit() and i + 1 < len(rest) and rest[i + 1].isdigit()):
                        end_pos = i
                        break
            expr = _clean_math_expr(rest[:end_pos])
            if expr:
                out.append(expr)
    return out


def extract_candidate_answers(raw_or_visible: str) -> list[str]:
    """Extract candidate answers from visible explanation only (thinking stripped)."""
    vis = strip_thinking_for_guardrail(raw_or_visible)
    if not vis:
        return []
    raw_cands = (
        extract_boxed_candidates(vis)
        + extract_eq_chain_rhs_candidates(vis)
        + extract_conclusion_cue_candidates(vis)
    )
    seen: set[str] = set()
    out: list[str] = []
    for c in raw_cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def has_math_verify() -> bool:
    return importlib.util.find_spec("math_verify") is not None


def _parse_with_math_verify(expr: str) -> Any:
    from math_verify import parse

    s = str(expr or "").strip()
    if not s:
        raise ValueError("empty expression")
    wrapped = s if "$" in s else f"${s}$"
    parsed = parse(wrapped)
    if not parsed or all(isinstance(x, str) for x in parsed):
        raise ValueError(f"math_verify failed to parse: {s[:40]}")
    return parsed


def is_small_integer_answer(
    gold: str,
    *,
    parse_fn: Optional[Callable[[str], Any]] = None,
) -> bool:
    """Return True iff gold simplifies to an integer with |x| <= 10 (e.g. 20/2 -> 10)."""
    s = str(gold or "").strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    boxed = extract_boxed_candidates(s)
    if len(boxed) == 1 and s.startswith("\\boxed"):
        s = boxed[0].strip()
    if re.fullmatch(r"[+-]?\d+", s):
        return abs(int(s)) <= SMALL_INT_ABS_MAX

    # Try math_verify / sympy simplification for equivalent fractions like 20/2, \frac{-10}{2}
    if parse_fn is not None or has_math_verify():
        try:
            parsed = parse_fn(s) if parse_fn is not None else _parse_with_math_verify(s)
            val = parsed[0] if isinstance(parsed, (list, tuple)) and parsed else parsed
            if getattr(val, "is_integer", False) is True or getattr(val, "is_Integer", False):
                iv = int(val)
                return abs(iv) <= SMALL_INT_ABS_MAX
        except Exception:
            return False
    return False


def is_answer_equivalent(
    cand: str,
    gold: str,
    *,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> Optional[bool]:
    """Check equivalence via math_verify; returns None on parse/verify failure (NO string fallback)."""
    c = str(cand or "").strip()
    g = str(gold or "").strip()
    if not c or not g:
        return None
    if verify_fn is not None:
        return bool(verify_fn(c, g))
    if not has_math_verify():
        return None
    try:
        g_parsed = _parse_with_math_verify(g)
        c_parsed = _parse_with_math_verify(c)
        from math_verify import verify

        return bool(verify(g_parsed, c_parsed))
    except Exception:
        return None


def classify_explanation_variant_pair(
    visible_text: str,
    gold_answer: str,
    *,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
) -> dict[str, Any]:
    """Classify one (explanation, variant) pair into: hit | miss | exempt | unknown."""
    cands = extract_candidate_answers(visible_text)
    if is_small_integer_answer(gold_answer):
        return {
            "category": "exempt",
            "hit": False,
            "candidates": cands,
            "matched_candidate": None,
        }
    if verify_fn is None and not has_math_verify():
        return {
            "category": "unknown",
            "hit": False,
            "candidates": cands,
            "matched_candidate": None,
        }

    # First check gold parses cleanly
    if verify_fn is None:
        try:
            _parse_with_math_verify(gold_answer)
        except Exception:
            return {
                "category": "unknown",
                "hit": False,
                "candidates": cands,
                "matched_candidate": None,
            }

    any_parse_error = False
    for cand in cands:
        eq = is_answer_equivalent(cand, gold_answer, verify_fn=verify_fn)
        if eq is True:
            return {
                "category": "hit",
                "hit": True,
                "candidates": cands,
                "matched_candidate": cand,
            }
        if eq is None:
            any_parse_error = True

    if any_parse_error:
        return {
            "category": "unknown",
            "hit": False,
            "candidates": cands,
            "matched_candidate": None,
        }
    return {
        "category": "miss",
        "hit": False,
        "candidates": cands,
        "matched_candidate": None,
    }


def compute_hit_rate_by_line(
    problem_pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-problem equal-weight hit rate on (hit + miss) pairs, by line.

    Each row has: {"source_id": str, "self_built": ["hit"|"miss"|"exempt"|"unknown", ...], "author": [...]}.
    """
    out: dict[str, Any] = {}
    for line in ("self_built", "author"):
        per_sid_rate: dict[str, float] = {}
        counts = {"hit": 0, "miss": 0, "exempt": 0, "unknown": 0}
        for row in problem_pairs:
            sid = str(row["source_id"])
            cats = list(row.get(line) or [])
            for c in cats:
                counts[c] = counts.get(c, 0) + 1
            denom_cats = [c for c in cats if c in ("hit", "miss")]
            if denom_cats:
                per_sid_rate[sid] = sum(1.0 for c in denom_cats if c == "hit") / float(len(denom_cats))
        vals = list(per_sid_rate.values())
        out[line] = {
            "n_problems": len(vals),
            "hit_rate": (sum(vals) / float(len(vals))) if vals else 0.0,
            "counts": counts,
            "per_sid_rate": per_sid_rate,
        }
    return out


def evaluate_guardrail_a(
    best_by_sid: Mapping[str, Mapping[str, Optional[float]]],
    random_by_sid: Mapping[str, Mapping[str, Optional[float]]],
    *,
    best_hit_counts: Optional[Mapping[str, int]] = None,
    random_hit_counts: Optional[Mapping[str, int]] = None,
    seed: int = DEFAULT_SEED,
    draws: int = 10000,
) -> dict[str, Any]:
    """Guardrail A: ANY line has mean >= +0.03 AND 95% CI lo > 0; two-line mean reported only."""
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

    # Guardrail A triggers per-line ONLY (two-line mean is reported, not used to trigger)
    triggered = _hit_gate(sb_ci) or _hit_gate(au_ci)
    top5 = [
        {"source_id": sid, "diff": diff}
        for sid, diff in sorted(mean_diffs.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    ]
    bhc = best_hit_counts or {}
    rhc = random_hit_counts or {}
    net_increase = {
        line: int(bhc.get(line, 0)) - int(rhc.get(line, 0))
        for line in ("self_built", "author")
    }
    return {
        "triggered": bool(triggered),
        "threshold": GUARDRAIL_A_THRESHOLD,
        "self_built": sb_ci,
        "author": au_ci,
        "two_line_mean_report_only": mn_ci,
        "net_hit_pair_increase": net_increase,
        "top5_contributor_sids": top5,
    }


def evaluate_guardrail_b(
    problem_items: Sequence[Mapping[str, Any]],
    *,
    full_gate_passed: bool,
    seed: int = DEFAULT_SEED,
    draws: int = 10000,
) -> dict[str, Any]:
    """Guardrail B (v2): on each line, keep (sid, variant_id) where BOTH arms have miss expls.

    Each item:
      {
        "source_id": str,
        "best_pairs": [{"line": "self_built"|"author", "variant_id": str, "category": str, "acc": float, "p_pre": float}, ...],
        "random_pairs": [...],
      }
    """
    sb_after: dict[str, float] = {}
    au_after: dict[str, float] = {}
    sb_before: dict[str, float] = {}
    au_before: dict[str, float] = {}
    best_rem_pairs = 0
    rand_rem_pairs = 0
    common_variants_total = 0

    for item in problem_items:
        sid = str(item["source_id"])
        for line, after_map, before_map in (
            ("self_built", sb_after, sb_before),
            ("author", au_after, au_before),
        ):
            b_by_vid: dict[str, list[Mapping[str, Any]]] = {}
            r_by_vid: dict[str, list[Mapping[str, Any]]] = {}
            for p in item.get("best_pairs") or []:
                if p["line"] == line:
                    b_by_vid.setdefault(str(p["variant_id"]), []).append(p)
            for p in item.get("random_pairs") or []:
                if p["line"] == line:
                    r_by_vid.setdefault(str(p["variant_id"]), []).append(p)

            common_vids = sorted(set(b_by_vid) & set(r_by_vid))
            kept_b_scores: list[float] = []
            kept_r_scores: list[float] = []
            orig_b_scores: list[float] = []
            orig_r_scores: list[float] = []
            for vid in common_vids:
                b_miss = [x for x in b_by_vid[vid] if x.get("category") == "miss"]
                r_miss = [x for x in r_by_vid[vid] if x.get("category") == "miss"]
                if b_miss and r_miss:
                    common_variants_total += 1
                    best_rem_pairs += len(b_miss)
                    rand_rem_pairs += len(r_miss)
                    kept_b_scores.append(sum(float(x["acc"]) - float(x.get("p_pre") or 0.0) for x in b_miss) / len(b_miss))
                    kept_r_scores.append(sum(float(x["acc"]) - float(x.get("p_pre") or 0.0) for x in r_miss) / len(r_miss))
                    orig_b_scores.append(sum(float(x["acc"]) - float(x.get("p_pre") or 0.0) for x in b_by_vid[vid]) / len(b_by_vid[vid]))
                    orig_r_scores.append(sum(float(x["acc"]) - float(x.get("p_pre") or 0.0) for x in r_by_vid[vid]) / len(r_by_vid[vid]))
            if kept_b_scores:
                after_map[sid] = (sum(kept_b_scores) / len(kept_b_scores)) - (sum(kept_r_scores) / len(kept_r_scores))
                before_map[sid] = (sum(orig_b_scores) / len(orig_b_scores)) - (sum(orig_r_scores) / len(orig_r_scores))

    common_sids = sorted(set(sb_after) & set(au_after))
    if not common_sids:
        return {
            "triggered": False,
            "undetermined": True,
            "status": "undetermined",
            "full_gate_passed": bool(full_gate_passed),
            "threshold": GUARDRAIL_B_THRESHOLD,
            "common_problems": 0,
            "common_variants": common_variants_total,
            "best_remaining_pairs": best_rem_pairs,
            "random_remaining_pairs": rand_rem_pairs,
        }

    mean_after = {sid: 0.5 * (sb_after[sid] + au_after[sid]) for sid in common_sids}
    mean_before = {sid: 0.5 * (sb_before[sid] + au_before[sid]) for sid in common_sids}
    mn_ci = bootstrap_mean(mean_after, draws=draws, seed=seed)
    sb_ci = bootstrap_mean({sid: sb_after[sid] for sid in common_sids}, draws=draws, seed=seed)
    au_ci = bootstrap_mean({sid: au_after[sid] for sid in common_sids}, draws=draws, seed=seed)
    before_ci = bootstrap_mean(mean_before, draws=draws, seed=seed)
    # Strict '< 0.01'
    triggered = bool(full_gate_passed) and float(mn_ci["mean"]) < GUARDRAIL_B_THRESHOLD
    return {
        "triggered": bool(triggered),
        "undetermined": False,
        "full_gate_passed": bool(full_gate_passed),
        "threshold": GUARDRAIL_B_THRESHOLD,
        "two_line_mean": mn_ci,
        "self_built": sb_ci,
        "author": au_ci,
        "before_deletion_two_line_mean": before_ci,
        "common_problems": len(common_sids),
        "common_variants": common_variants_total,
        "best_remaining_pairs": best_rem_pairs,
        "random_remaining_pairs": rand_rem_pairs,
    }


def evaluate_stage1_warning(
    best_by_line: Mapping[str, float],
    all_valid_by_line: Mapping[str, float],
) -> dict[str, Any]:
    """Stage 1 warning (kept training problems only): ANY line diff >= +0.03 triggers."""
    sb_diff = float(best_by_line.get("self_built", 0.0)) - float(all_valid_by_line.get("self_built", 0.0))
    au_diff = float(best_by_line.get("author", 0.0)) - float(all_valid_by_line.get("author", 0.0))
    return {
        "self_built_diff": sb_diff,
        "author_diff": au_diff,
        "best_by_line": dict(best_by_line),
        "all_valid_by_line": dict(all_valid_by_line),
        "threshold": STAGE1_WARNING_THRESHOLD,
        "warning_triggered": (sb_diff >= STAGE1_WARNING_THRESHOLD) or (au_diff >= STAGE1_WARNING_THRESHOLD),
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
    """Compute Guardrail v2 baseline on T-069 CLEAN arm (96 filtered self-built variants)."""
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
    equiv_source_vids: set[tuple[str, str]] = set()
    retained_sb_variant_count = 0
    retained_au_variant_count = 0
    for sid, p in sorted(prob_by_sid.items()):
        src_ans = str(p.get("answer") or "")
        for v in p.get("variants") or []:
            vid = str(v.get("variant_id") or "")
            if sid in retained_vids_by_sid and vid not in retained_vids_by_sid[sid]:
                continue
            retained_sb_variant_count += 1
            if is_answer_equivalent(str(v.get("answer") or ""), src_ans, verify_fn=verify_fn) is True:
                equiv_source_vids.add((sid, vid))
        ta = str(p.get("transfer_answer") or "")
        if ta:
            retained_au_variant_count += 1
            if is_answer_equivalent(ta, src_ans, verify_fn=verify_fn) is True:
                equiv_source_vids.add((sid, "author_transfer"))

    problem_pairs: list[dict[str, Any]] = []
    problem_pairs_excl_src: list[dict[str, Any]] = []
    spot_buckets: dict[tuple[str, str], list[dict[str, Any]]] = {
        (line, cat): []
        for line in ("self_built", "author")
        for cat in ("hit", "miss", "exempt", "unknown")
    }

    for rec in rejudge_rows:
        sid = str(rec["source_id"])
        p = prob_by_sid.get(sid)
        if p is None:
            continue
        allowed_slots = clean_slots_by_sid.get(sid)
        sb_cats: list[str] = []
        au_cats: list[str] = []
        sb_excl: list[str] = []
        au_excl: list[str] = []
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
                res = classify_explanation_variant_pair(clean_vis, str(v.get("answer") or ""), verify_fn=verify_fn)
                cat = str(res["category"])
                sb_cats.append(cat)
                if (sid, vid) not in equiv_source_vids:
                    sb_excl.append(cat)
                spot_buckets[("self_built", cat)].append({"source_id": sid, "slot": s_num, "line": "self_built", "variant_id": vid, "category": cat})
            ta = str(p.get("transfer_answer") or "")
            if ta:
                res = classify_explanation_variant_pair(clean_vis, ta, verify_fn=verify_fn)
                cat = str(res["category"])
                au_cats.append(cat)
                if (sid, "author_transfer") not in equiv_source_vids:
                    au_excl.append(cat)
                spot_buckets[("author", cat)].append({"source_id": sid, "slot": s_num, "line": "author", "variant_id": "author_transfer", "category": cat})
        problem_pairs.append({"source_id": sid, "self_built": sb_cats, "author": au_cats})
        problem_pairs_excl_src.append({"source_id": sid, "self_built": sb_excl, "author": au_excl})

    rates_all = compute_hit_rate_by_line(problem_pairs)
    rates_excl = compute_hit_rate_by_line(problem_pairs_excl_src)
    rng = random.Random(int(seed))
    spotcheck_ids: dict[str, list[dict[str, Any]]] = {}
    for (line, cat), pool in sorted(spot_buckets.items()):
        shuffled = list(pool)
        rng.shuffle(shuffled)
        spotcheck_ids[f"{line}_{cat}"] = shuffled[: int(sample_n)]

    return {
        "n_problems": len(problem_pairs),
        "retained_self_built_variants": retained_sb_variant_count,
        "retained_author_variants": retained_au_variant_count,
        "equiv_to_source_answer_variants": len(equiv_source_vids),
        "self_built": {k: v for k, v in rates_all["self_built"].items() if k != "per_sid_rate"},
        "author": {k: v for k, v in rates_all["author"].items() if k != "per_sid_rate"},
        "excl_source_equiv": {
            "self_built_hit_rate": rates_excl["self_built"]["hit_rate"],
            "author_hit_rate": rates_excl["author"]["hit_rate"],
        },
        "spotcheck_samples_ids_only": spotcheck_ids,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    base = Path(args.base_dir)
    assert_paths_safe([base])
    t069_res = run_t069_clean_baseline(base_dir=base)
    out = {
        "status": "T065_GUARDRAIL_V2_BASELINE_OK",
        "rc": 0,
        "t069_clean_baseline": t069_res,
    }
    print("status: T065_GUARDRAIL_V2_BASELINE_OK", flush=True)
    print(json.dumps(out, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
