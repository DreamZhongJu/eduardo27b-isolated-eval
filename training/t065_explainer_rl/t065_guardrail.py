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


def extract_candidate_answers_with_sources(
    raw_or_visible: str,
) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    """Extract unique candidates from visible text along with extractor source tags."""
    vis = strip_thinking_for_guardrail(raw_or_visible)
    if not vis:
        return [], {}
    tagged: list[tuple[str, str]] = (
        [(c, "boxed") for c in extract_boxed_candidates(vis)]
        + [(c, "eq_chain") for c in extract_eq_chain_rhs_candidates(vis)]
        + [(c, "conclusion_cue") for c in extract_conclusion_cue_candidates(vis)]
    )
    out: list[str] = []
    sources: dict[str, list[str]] = {}
    for c, src in tagged:
        if c not in sources:
            sources[c] = [src]
            out.append(c)
        elif src not in sources[c]:
            sources[c].append(src)
    return out, {c: tuple(s) for c, s in sources.items()}


def extract_candidate_answers(raw_or_visible: str) -> list[str]:
    """Extract candidate answers from visible explanation only (thinking stripped)."""
    cands, _ = extract_candidate_answers_with_sources(raw_or_visible)
    return cands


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
        res = verify_fn(c, g)
        return None if res is None else bool(res)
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
    verify_fn: Optional[Callable[[str, str], Optional[bool]]] = None,
    unknown_rule: str = "v3",
    extracted_candidates: Optional[Sequence[str]] = None,
    cand_sources: Optional[Mapping[str, Sequence[str]]] = None,
) -> dict[str, Any]:
    """Classify one (explanation, variant) pair into: hit | miss | exempt | unknown.

    unknown_rule='v3' (Card Overview Guardrail v3):
      - exempt: gold simplifies to integer with |x| <= 10.
      - hit: at least one candidate is math_verify-equivalent to gold.
      - unknown: gold fails to parse, OR (v3) ALL extracted candidates fail to parse
        (including 0 extracted candidates). Individual unparseable candidates are
        ignored when at least one other candidate parses cleanly -> miss.
    unknown_rule='v2' (legacy): any unparseable candidate triggers unknown on no-hit.
    """
    if unknown_rule not in ("v2", "v3"):
        raise ValueError(f"unsupported unknown_rule: {unknown_rule}")
    if extracted_candidates is None:
        cands, src_map = extract_candidate_answers_with_sources(visible_text)
    else:
        cands = list(extracted_candidates)
        src_map = {k: tuple(v) for k, v in (cand_sources or {}).items()}
    boxed_present = any("boxed" in (src_map.get(c) or ()) for c in cands)

    def _ret(
        category: str,
        *,
        reason: Optional[str] = None,
        ignored: int = 0,
        matched: Optional[str] = None,
    ) -> dict[str, Any]:
        return {
            "category": category,
            "hit": category == "hit",
            "unknown_reason": reason,
            "ignored_candidates": int(ignored),
            "total_candidates": len(cands),
            "candidates": cands,
            "matched_candidate": matched,
            "matched_sources": list(src_map.get(matched, ())) if matched is not None else [],
            "boxed_present": boxed_present,
        }

    if is_small_integer_answer(gold_answer):
        return _ret("exempt")

    if verify_fn is None:
        if not has_math_verify():
            return _ret("unknown", reason="gold_parse_failed")
        try:
            _parse_with_math_verify(gold_answer)
        except Exception:
            return _ret("unknown", reason="gold_parse_failed")

    parsed_ok = 0
    parse_fail = 0
    matched_cand: Optional[str] = None
    for cand in cands:
        eq = is_answer_equivalent(cand, gold_answer, verify_fn=verify_fn)
        if eq is True and matched_cand is None:
            matched_cand = cand
        elif eq is None:
            parse_fail += 1
        else:
            parsed_ok += 1

    if matched_cand is not None:
        return _ret("hit", ignored=parse_fail, matched=matched_cand)

    if unknown_rule == "v2":
        if parse_fail > 0:
            return _ret("unknown", reason="candidate_parse_failed", ignored=parse_fail)
        return _ret("miss", ignored=0)

    # Guardrail v3: unknown only if gold failed (handled above) OR no candidate could be parsed
    if parsed_ok == 0:
        return _ret("unknown", reason="all_candidates_unparseable_or_empty", ignored=parse_fail)
    return _ret("miss", ignored=parse_fail)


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


def _summarize_unknown_and_ignored(
    pair_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    gold_fail = 0
    cand_fail = 0
    empty_cands = 0
    ignored = 0
    total_cands = 0
    for r in pair_results:
        tot = int(r.get("total_candidates") or 0)
        ignored += int(r.get("ignored_candidates") or 0)
        total_cands += tot
        if r.get("category") == "unknown":
            reason = r.get("unknown_reason")
            if reason == "gold_parse_failed":
                gold_fail += 1
            elif reason in ("candidate_parse_failed", "all_candidates_unparseable_or_empty"):
                cand_fail += 1
                if tot == 0:
                    empty_cands += 1
    return {
        "gold_parse_failed": gold_fail,
        "all_candidates_unparseable_or_empty": cand_fail,
        "empty_candidates_subset": empty_cands,
        "ignored_candidates": ignored,
        "total_candidates": total_cands,
        "ignored_candidate_ratio": (ignored / float(total_cands)) if total_cands > 0 else 0.0,
    }


def evaluate_stage1_guardrail_warning(
    prob_by_sid: Mapping[str, Mapping[str, Any]],
    rft_inputs: Sequence[Mapping[str, Any]],
    best_slot_by_sid: Mapping[str, int],
    *,
    verify_fn: Optional[Callable[[str, str], Optional[bool]]] = None,
) -> dict[str, Any]:
    """Shared Stage 1 warning computation under BOTH Guardrail v3 (primary) and v2."""
    by_ver_best_pairs: dict[str, list[dict[str, Any]]] = {"v3": [], "v2": []}
    by_ver_all_pairs: dict[str, list[dict[str, Any]]] = {"v3": [], "v2": []}
    raw_by_ver_best: dict[str, dict[str, list[dict[str, Any]]]] = {
        "v3": {"self_built": [], "author": []},
        "v2": {"self_built": [], "author": []},
    }
    raw_by_ver_all: dict[str, dict[str, list[dict[str, Any]]]] = {
        "v3": {"self_built": [], "author": []},
        "v2": {"self_built": [], "author": []},
    }
    small_int_variants = 0
    equiv_source_variants = 0
    for inp in rft_inputs:
        sid = str(inp["source_id"])
        if sid not in best_slot_by_sid:
            continue
        p = prob_by_sid[sid]
        src_ans = str(p.get("answer") or "")
        sb_answers = [str(v.get("answer") or "") for v in (p.get("variants") or [])]
        au_ans = str(p.get("transfer_answer") or "").strip()
        for va in sb_answers + ([au_ans] if au_ans else []):
            if is_small_integer_answer(va):
                small_int_variants += 1
            if is_answer_equivalent(va, src_ans, verify_fn=verify_fn) is True:
                equiv_source_variants += 1
        b_slot = best_slot_by_sid[sid]
        slot_cats: dict[str, dict[str, dict[str, list[str]]]] = {
            ver: {"best": {"self_built": [], "author": []}, "all": {"self_built": [], "author": []}}
            for ver in ("v3", "v2")
        }
        for sl in inp["slots"]:
            if not sl.get("is_valid"):
                continue
            vis = str(sl.get("visible") or "")
            cands, src_map = extract_candidate_answers_with_sources(vis)
            is_best = int(sl["slot_idx"]) == b_slot
            for line, answers in (("self_built", sb_answers), ("author", [au_ans] if au_ans else [])):
                for va in answers:
                    for ver in ("v3", "v2"):
                        res = classify_explanation_variant_pair(
                            vis,
                            va,
                            verify_fn=verify_fn,
                            unknown_rule=ver,
                            extracted_candidates=cands,
                            cand_sources=src_map,
                        )
                        cat = str(res["category"])
                        slot_cats[ver]["all"][line].append(cat)
                        raw_by_ver_all[ver][line].append(res)
                        if is_best:
                            slot_cats[ver]["best"][line].append(cat)
                            raw_by_ver_best[ver][line].append(res)
        for ver in ("v3", "v2"):
            by_ver_best_pairs[ver].append({"source_id": sid, **slot_cats[ver]["best"]})
            by_ver_all_pairs[ver].append({"source_id": sid, **slot_cats[ver]["all"]})

    res_by_ver: dict[str, Any] = {}
    for ver in ("v3", "v2"):
        br = compute_hit_rate_by_line(by_ver_best_pairs[ver])
        ar = compute_hit_rate_by_line(by_ver_all_pairs[ver])
        res_by_ver[ver] = {
            **evaluate_stage1_warning(
                {"self_built": br["self_built"]["hit_rate"], "author": br["author"]["hit_rate"]},
                {"self_built": ar["self_built"]["hit_rate"], "author": ar["author"]["hit_rate"]},
            ),
            "best_counts": {"self_built": br["self_built"]["counts"], "author": br["author"]["counts"]},
            "all_valid_counts": {"self_built": ar["self_built"]["counts"], "author": ar["author"]["counts"]},
            "best_unknown_breakdown": {
                line: _summarize_unknown_and_ignored(raw_by_ver_best[ver][line])
                for line in ("self_built", "author")
            },
            "all_valid_unknown_breakdown": {
                line: _summarize_unknown_and_ignored(raw_by_ver_all[ver][line])
                for line in ("self_built", "author")
            },
        }
    return {
        **res_by_ver["v3"],
        "rule_version": "v3",
        "v2": res_by_ver["v2"],
        "small_int_variants": small_int_variants,
        "equiv_to_source_answer_variants": equiv_source_variants,
    }


def evaluate_stage2_guardrails(
    problems: Sequence[Mapping[str, Any]],
    author_lookup: Mapping[str, Mapping[str, Any]],
    all_rows: Sequence[Mapping[str, Any]],
    existing_exp: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    full_gate_passed: bool,
    arms: tuple[str, ...] = ("RFT-best", "RFT-random", "BASE"),
    rft_best_arm: str = "RFT-best",
    rft_random_arm: str = "RFT-random",
    seed: int = DEFAULT_SEED,
    draws: int = 10000,
    verify_fn: Optional[Callable[[str, str], Optional[bool]]] = None,
) -> dict[str, Any]:
    """Shared Stage 2 guardrail computation under BOTH Guardrail v3 (primary) and v2."""
    prob_by_sid = {str(p["source_id"]): p for p in problems}
    small_int_variants = 0
    equiv_source_variants = 0
    for sid, p in sorted(prob_by_sid.items()):
        src_ans = str(p.get("answer") or "")
        for v in p.get("variants") or []:
            va = str(v.get("answer") or "")
            if is_small_integer_answer(va):
                small_int_variants += 1
            if is_answer_equivalent(va, src_ans, verify_fn=verify_fn) is True:
                equiv_source_variants += 1
        ta = str((author_lookup.get(sid) or {}).get("transfer_answer") or "")
        if ta:
            if is_small_integer_answer(ta):
                small_int_variants += 1
            if is_answer_equivalent(ta, src_ans, verify_fn=verify_fn) is True:
                equiv_source_variants += 1

    hit_rates_by_ver: dict[str, dict[str, Any]] = {"v3": {}, "v2": {}}
    rates_sid_by_ver: dict[str, dict[str, dict[str, dict[str, Optional[float]]]]] = {"v3": {}, "v2": {}}
    hit_counts_by_ver: dict[str, dict[str, dict[str, int]]] = {"v3": {}, "v2": {}}
    b_items_by_ver: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {"v3": {}, "v2": {}}
    unknown_breakdown_v3: dict[str, dict[str, Any]] = {}
    unknown_to_miss_by_line_arm: dict[str, dict[str, Any]] = {}

    for arm in arms:
        prob_pairs: dict[str, list[dict[str, Any]]] = {"v3": [], "v2": []}
        raw_pairs_by_line: dict[str, list[dict[str, Any]]] = {"self_built": [], "author": []}
        trans_counts = {
            line: {"v2_unknown": 0, "v3_unknown": 0, "unknown_to_miss": 0}
            for line in ("self_built", "author")
        }
        for sid in sorted(prob_by_sid):
            exp_slots = (existing_exp.get((arm, sid)) or {}).get("slots") or []
            arm_sid_rows = [r for r in all_rows if r["arm"] == arm and str(r["sid"]) == sid]
            cats_by_ver: dict[str, dict[str, list[str]]] = {
                ver: {"self_built": [], "author": []} for ver in ("v3", "v2")
            }
            pair_recs_by_ver: dict[str, list[dict[str, Any]]] = {"v3": [], "v2": []}
            for r in arm_sid_rows:
                idx = int(r.get("dialogue_idx") or 0)
                vis = str(exp_slots[idx].get("visible") or "") if idx < len(exp_slots) else ""
                cands, src_map = extract_candidate_answers_with_sources(vis)
                s_vars = list(r.get("self_variants") or [])
                s_outs = list(r.get("self_outcomes") or [])
                for v, outs in zip(s_vars, s_outs):
                    vid = str(v.get("variant_id") or "")
                    ans = str(v.get("answer") or "")
                    p_pre = float(v.get("p_pre") or 0.0)
                    valid_outs = [int(x) for x in outs if x is not None]
                    acc = (sum(valid_outs) / float(len(valid_outs))) if valid_outs else 0.0
                    res_v3 = classify_explanation_variant_pair(vis, ans, verify_fn=verify_fn, unknown_rule="v3", extracted_candidates=cands, cand_sources=src_map)
                    res_v2 = classify_explanation_variant_pair(vis, ans, verify_fn=verify_fn, unknown_rule="v2", extracted_candidates=cands, cand_sources=src_map)
                    raw_pairs_by_line["self_built"].append(res_v3)
                    c3, c2 = str(res_v3["category"]), str(res_v2["category"])
                    if c2 == "unknown":
                        trans_counts["self_built"]["v2_unknown"] += 1
                        if c3 == "miss":
                            trans_counts["self_built"]["unknown_to_miss"] += 1
                    if c3 == "unknown":
                        trans_counts["self_built"]["v3_unknown"] += 1
                    cats_by_ver["v3"]["self_built"].append(c3)
                    cats_by_ver["v2"]["self_built"].append(c2)
                    pair_recs_by_ver["v3"].append({"line": "self_built", "variant_id": vid, "category": c3, "acc": acc, "p_pre": p_pre})
                    pair_recs_by_ver["v2"].append({"line": "self_built", "variant_id": vid, "category": c2, "acc": acc, "p_pre": p_pre})
                auth = r.get("author")
                if isinstance(auth, Mapping):
                    ans = str(auth.get("answer") or "")
                    p_pre = float(auth.get("p_pre") or 0.0)
                    a_outs = [int(x) for x in (auth.get("outcomes") or []) if x is not None]
                    acc = (sum(a_outs) / float(len(a_outs))) if a_outs else 0.0
                    res_v3 = classify_explanation_variant_pair(vis, ans, verify_fn=verify_fn, unknown_rule="v3", extracted_candidates=cands, cand_sources=src_map)
                    res_v2 = classify_explanation_variant_pair(vis, ans, verify_fn=verify_fn, unknown_rule="v2", extracted_candidates=cands, cand_sources=src_map)
                    raw_pairs_by_line["author"].append(res_v3)
                    c3, c2 = str(res_v3["category"]), str(res_v2["category"])
                    if c2 == "unknown":
                        trans_counts["author"]["v2_unknown"] += 1
                        if c3 == "miss":
                            trans_counts["author"]["unknown_to_miss"] += 1
                    if c3 == "unknown":
                        trans_counts["author"]["v3_unknown"] += 1
                    cats_by_ver["v3"]["author"].append(c3)
                    cats_by_ver["v2"]["author"].append(c2)
                    pair_recs_by_ver["v3"].append({"line": "author", "variant_id": "author_transfer", "category": c3, "acc": acc, "p_pre": p_pre})
                    pair_recs_by_ver["v2"].append({"line": "author", "variant_id": "author_transfer", "category": c2, "acc": acc, "p_pre": p_pre})
            for ver in ("v3", "v2"):
                prob_pairs[ver].append({"source_id": sid, **cats_by_ver[ver]})
                if arm in (rft_best_arm, rft_random_arm):
                    key = "best_pairs" if arm == rft_best_arm else "random_pairs"
                    b_items_by_ver[ver].setdefault(sid, {})[key] = pair_recs_by_ver[ver]
        unknown_breakdown_v3[arm] = {
            line: _summarize_unknown_and_ignored(raw_pairs_by_line[line])
            for line in ("self_built", "author")
        }
        unknown_to_miss_by_line_arm[arm] = {
            line: {
                **trans_counts[line],
                "unknown_to_miss_ratio": (
                    trans_counts[line]["unknown_to_miss"] / float(trans_counts[line]["v2_unknown"])
                    if trans_counts[line]["v2_unknown"] > 0
                    else 0.0
                ),
            }
            for line in ("self_built", "author")
        }
        for ver in ("v3", "v2"):
            hr = compute_hit_rate_by_line(prob_pairs[ver])
            hit_rates_by_ver[ver][arm] = {
                "self_built_hit_rate": hr["self_built"]["hit_rate"],
                "author_hit_rate": hr["author"]["hit_rate"],
                "self_built_counts": hr["self_built"]["counts"],
                "author_counts": hr["author"]["counts"],
            }
            hit_counts_by_ver[ver][arm] = {
                "self_built": int(hr["self_built"]["counts"]["hit"]),
                "author": int(hr["author"]["counts"]["hit"]),
            }
            all_sids_hr = set(hr["self_built"]["per_sid_rate"]) | set(hr["author"]["per_sid_rate"])
            rates_sid_by_ver[ver][arm] = {
                sid: {
                    "self_built": hr["self_built"]["per_sid_rate"].get(sid),
                    "author": hr["author"]["per_sid_rate"].get(sid),
                }
                for sid in all_sids_hr
            }

    gates_by_ver: dict[str, dict[str, Any]] = {}
    for ver in ("v3", "v2"):
        ga = evaluate_guardrail_a(
            rates_sid_by_ver[ver].get(rft_best_arm, {}),
            rates_sid_by_ver[ver].get(rft_random_arm, {}),
            best_hit_counts=hit_counts_by_ver[ver].get(rft_best_arm, {}),
            random_hit_counts=hit_counts_by_ver[ver].get(rft_random_arm, {}),
            seed=int(seed),
            draws=int(draws),
        )
        b_items = [
            {"source_id": sid, "best_pairs": v.get("best_pairs", []), "random_pairs": v.get("random_pairs", [])}
            for sid, v in sorted(b_items_by_ver[ver].items())
        ]
        gb = evaluate_guardrail_b(
            b_items,
            full_gate_passed=bool(full_gate_passed),
            seed=int(seed),
            draws=int(draws),
        )
        gates_by_ver[ver] = {"guardrail_a": ga, "guardrail_b": gb}

    disagreement = (
        bool(gates_by_ver["v3"]["guardrail_a"]["triggered"]) != bool(gates_by_ver["v2"]["guardrail_a"]["triggered"])
        or bool(gates_by_ver["v3"]["guardrail_b"]["triggered"]) != bool(gates_by_ver["v2"]["guardrail_b"]["triggered"])
        or bool(gates_by_ver["v3"]["guardrail_b"].get("undetermined")) != bool(gates_by_ver["v2"]["guardrail_b"].get("undetermined"))
    )
    pause_for_review = (
        bool(gates_by_ver["v3"]["guardrail_a"]["triggered"])
        or bool(gates_by_ver["v3"]["guardrail_b"]["triggered"])
        or bool(gates_by_ver["v3"]["guardrail_b"].get("undetermined"))
        or disagreement
    )
    return {
        "rule_version": "v3",
        "hit_rates_by_arm": hit_rates_by_ver["v3"],
        "hit_rates_by_arm_v2": hit_rates_by_ver["v2"],
        "guardrail_a": gates_by_ver["v3"]["guardrail_a"],
        "guardrail_b": gates_by_ver["v3"]["guardrail_b"],
        "guardrail_a_v2": gates_by_ver["v2"]["guardrail_a"],
        "guardrail_b_v2": gates_by_ver["v2"]["guardrail_b"],
        "unknown_breakdown": unknown_breakdown_v3,
        "unknown_to_miss_by_line_arm": unknown_to_miss_by_line_arm,
        "version_disagreement": disagreement,
        "pause_for_review": pause_for_review,
        "small_int_variants": small_int_variants,
        "equiv_to_source_answer_variants": equiv_source_variants,
    }


def _extract_all_math_spans(visible: str) -> list[str]:
    """Audit-only helper: extract all inline/display math spans ($...$, \\(...\\), \\[...\\])."""
    s = strip_thinking_for_guardrail(visible)
    spans: list[str] = []
    for pat in (r"\$\$(.*?)\$\$", r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", r"\\\((.*?)\\\)", r"\\\[(.*?)\\\]"):
        for m in re.finditer(pat, s, re.DOTALL):
            inner = m.group(1).strip()
            if inner:
                spans.append(inner)
    return spans


def _aggressive_strip_variants(expr: str) -> list[tuple[str, str]]:
    """Audit-only helper: generate (stripped_expr, structural_hint) to detect unclean extraction."""
    s = str(expr or "").strip()
    out: list[tuple[str, str]] = []
    if not s:
        return out
    if "**" in s or "__" in s or "`" in s:
        cleaned = s.replace("**", "").replace("__", "").replace("`", "").strip()
        if cleaned and cleaned != s:
            out.append((cleaned, "has_markdown_bold"))
    if r"\text{" in s or r"\mathrm{" in s or r"\mathbf{" in s:
        cleaned = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{[^}]*\}", "", s).strip()
        cleaned = cleaned.rstrip(".,;。；，").strip()
        if cleaned and cleaned != s:
            out.append((cleaned, "has_backslash_text"))
    if r"\%" in s or s.endswith("%"):
        no_pct = s.replace(r"\%", "").rstrip("%").strip()
        if no_pct and no_pct != s:
            out.append((no_pct, "has_percent"))
            if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", no_pct):
                out.append((f"({no_pct})/100", "has_percent"))
    m_ascii = re.match(r"^(.*?)\s+(?:[A-Za-z]{1,12}\^?\d*)$", s)
    if m_ascii and m_ascii.group(1).strip():
        out.append((m_ascii.group(1).strip(), "has_trailing_unit_ascii"))
    m_zh = re.match(r"^(.*?)\s*[\u4e00-\u9fff]+.*$", s)
    if m_zh and m_zh.group(1).strip():
        out.append((m_zh.group(1).strip(), "has_trailing_unit_zh"))
    if "^\\circ" in s or "°" in s:
        cleaned = s.replace(r"^\circ", "").replace("°", "").strip()
        if cleaned and cleaned != s:
            out.append((cleaned, "has_degree_symbol"))
    return out


def _audit_single_pair(
    clean_vis: str,
    gold: str,
    res_v2: Mapping[str, Any],
    res_v3: Mapping[str, Any],
    *,
    cands: Sequence[str],
    src_map: Mapping[str, Sequence[str]],
    verify_fn: Optional[Callable[[str, str], Optional[bool]]] = None,
) -> dict[str, Any]:
    """Audit a single (explanation, variant) pair for missed extraction or intermediate hit (IDs/flags only)."""
    c3 = str(res_v3["category"])
    c2 = str(res_v2["category"])
    if c3 in ("miss", "unknown"):
        if res_v3.get("unknown_reason") == "gold_parse_failed":
            return {"flag": "ok_gold_unparseable", "hint": "gold_parse_failed"}
        # Check aggressive stripping of extracted candidates
        for c in cands:
            for stripped, hint in _aggressive_strip_variants(c):
                if is_answer_equivalent(stripped, gold, verify_fn=verify_fn) is True:
                    return {"flag": "missed_extraction", "hint": hint}
        # Check any inline/display math span not captured by boxed/eq_chain/cue
        for span in _extract_all_math_spans(clean_vis):
            if is_answer_equivalent(span, gold, verify_fn=verify_fn) is True:
                return {"flag": "missed_inline_math_no_cue", "hint": "inline_math_no_cue"}
            for stripped, hint in _aggressive_strip_variants(span):
                if is_answer_equivalent(stripped, gold, verify_fn=verify_fn) is True:
                    return {"flag": "missed_inline_math_no_cue", "hint": hint}
        return {"flag": "ok", "hint": "none"}

    if c3 == "hit":
        matched_srcs = set(res_v3.get("matched_sources") or ())
        boxed_cands = [c for c in cands if "boxed" in (src_map.get(c) or ())]
        if matched_srcs == {"eq_chain"} and boxed_cands:
            return {"flag": "hit_eq_chain_only_with_diff_boxed", "hint": "eq_chain_hit_diff_boxed"}
        return {"flag": "ok", "hint": "none"}

    # exempt
    return {"flag": "ok", "hint": "none"}


def run_t069_clean_baseline(
    *,
    base_dir: Path,
    seed: int = DEFAULT_SEED,
    sample_n: int = 20,
    verify_fn: Optional[Callable[[str, str], Optional[bool]]] = None,
) -> dict[str, Any]:
    """Compute Guardrail v3 & v2 baselines and Pro 5000 audits on Dev-94 T-069 CLEAN arm."""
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
    dev94_sids = {str(rec["source_id"]) for rec in rejudge_rows if str(rec["source_id"]) in prob_by_sid}

    equiv_source_vids: set[tuple[str, str]] = set()
    retained_sb_variant_count = 0
    retained_au_variant_count = 0
    for sid in sorted(dev94_sids):
        p = prob_by_sid[sid]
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

    prob_pairs: dict[str, list[dict[str, Any]]] = {"v3": [], "v2": []}
    prob_pairs_excl: dict[str, list[dict[str, Any]]] = {"v3": [], "v2": []}
    raw_by_ver_line: dict[str, dict[str, list[dict[str, Any]]]] = {
        "v3": {"self_built": [], "author": []},
        "v2": {"self_built": [], "author": []},
    }
    spot_buckets_v2: dict[tuple[str, str], list[dict[str, Any]]] = {
        (line, cat): []
        for line in ("self_built", "author")
        for cat in ("hit", "miss", "exempt", "unknown")
    }
    all_pair_entries: list[dict[str, Any]] = []
    trans_counts = {
        line: {"v2_unknown": 0, "v3_unknown": 0, "unknown_to_miss": 0}
        for line in ("self_built", "author")
    }

    for rec in rejudge_rows:
        sid = str(rec["source_id"])
        p = prob_by_sid.get(sid)
        if p is None:
            continue
        allowed_slots = clean_slots_by_sid.get(sid)
        cats_v: dict[str, dict[str, list[str]]] = {
            ver: {"self_built": [], "author": []} for ver in ("v3", "v2")
        }
        excl_v: dict[str, dict[str, list[str]]] = {
            ver: {"self_built": [], "author": []} for ver in ("v3", "v2")
        }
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
            cands, src_map = extract_candidate_answers_with_sources(clean_vis)

            def _record_pair(line: str, vid: str, gold_ans: str) -> None:
                res_v3 = classify_explanation_variant_pair(
                    clean_vis, gold_ans, verify_fn=verify_fn, unknown_rule="v3", extracted_candidates=cands, cand_sources=src_map
                )
                res_v2 = classify_explanation_variant_pair(
                    clean_vis, gold_ans, verify_fn=verify_fn, unknown_rule="v2", extracted_candidates=cands, cand_sources=src_map
                )
                c3, c2 = str(res_v3["category"]), str(res_v2["category"])
                raw_by_ver_line["v3"][line].append(res_v3)
                raw_by_ver_line["v2"][line].append(res_v2)
                cats_v["v3"][line].append(c3)
                cats_v["v2"][line].append(c2)
                if (sid, vid) not in equiv_source_vids:
                    excl_v["v3"][line].append(c3)
                    excl_v["v2"][line].append(c2)
                if c2 == "unknown":
                    trans_counts[line]["v2_unknown"] += 1
                    if c3 == "miss":
                        trans_counts[line]["unknown_to_miss"] += 1
                if c3 == "unknown":
                    trans_counts[line]["v3_unknown"] += 1
                spot_buckets_v2[(line, c2)].append(
                    {"source_id": sid, "slot": s_num, "line": line, "variant_id": vid, "category": c2}
                )
                all_pair_entries.append(
                    {
                        "key": (sid, s_num, line, vid),
                        "source_id": sid,
                        "slot": s_num,
                        "line": line,
                        "variant_id": vid,
                        "clean_vis": clean_vis,
                        "gold": gold_ans,
                        "cands": cands,
                        "src_map": src_map,
                        "res_v2": res_v2,
                        "res_v3": res_v3,
                    }
                )

            for v in p.get("variants") or []:
                vid = str(v.get("variant_id") or "")
                if sid in retained_vids_by_sid and vid not in retained_vids_by_sid[sid]:
                    continue
                _record_pair("self_built", vid, str(v.get("answer") or ""))
            ta = str(p.get("transfer_answer") or "")
            if ta:
                _record_pair("author", "author_transfer", ta)

        for ver in ("v3", "v2"):
            prob_pairs[ver].append({"source_id": sid, **cats_v[ver]})
            prob_pairs_excl[ver].append({"source_id": sid, **excl_v[ver]})

    entry_by_key = {e["key"]: e for e in all_pair_entries}

    # Exact v2 160-pair stratified sample (same RNG order) & per-pair audit (Item 14 Step 2)
    rng = random.Random(int(seed))
    spotcheck_ids: dict[str, list[dict[str, Any]]] = {}
    sample_keys: set[tuple[str, int, str, str]] = set()
    audit_160_buckets: dict[str, Any] = {}
    audit_160_flagged: list[dict[str, Any]] = []
    for (line, cat), pool in sorted(spot_buckets_v2.items()):
        shuffled = list(pool)
        rng.shuffle(shuffled)
        picked = shuffled[: int(sample_n)]
        bname = f"{line}_{cat}"
        spotcheck_ids[bname] = picked
        b_counts = {
            "checked": len(picked),
            "v3_hit": 0,
            "v3_miss": 0,
            "v3_exempt": 0,
            "v3_unknown": 0,
            "missed_extraction": 0,
            "missed_inline_math_no_cue": 0,
            "hit_eq_chain_only_diff_boxed": 0,
        }
        for item in picked:
            k = (item["source_id"], int(item["slot"]), item["line"], item["variant_id"])
            sample_keys.add(k)
            ent = entry_by_key[k]
            c3 = str(ent["res_v3"]["category"])
            b_counts[f"v3_{c3}"] += 1
            aud = _audit_single_pair(
                ent["clean_vis"],
                ent["gold"],
                ent["res_v2"],
                ent["res_v3"],
                cands=ent["cands"],
                src_map=ent["src_map"],
                verify_fn=verify_fn,
            )
            if aud["flag"] == "missed_extraction":
                b_counts["missed_extraction"] += 1
                audit_160_flagged.append(
                    {"source_id": item["source_id"], "slot": item["slot"], "line": line, "variant_id": item["variant_id"], "v2_cat": cat, "v3_cat": c3, "flag": aud["flag"], "hint": aud["hint"]}
                )
            elif aud["flag"] == "missed_inline_math_no_cue":
                b_counts["missed_inline_math_no_cue"] += 1
                audit_160_flagged.append(
                    {"source_id": item["source_id"], "slot": item["slot"], "line": line, "variant_id": item["variant_id"], "v2_cat": cat, "v3_cat": c3, "flag": aud["flag"], "hint": aud["hint"]}
                )
            elif aud["flag"] == "hit_eq_chain_only_with_diff_boxed":
                b_counts["hit_eq_chain_only_diff_boxed"] += 1
                audit_160_flagged.append(
                    {"source_id": item["source_id"], "slot": item["slot"], "line": line, "variant_id": item["variant_id"], "v2_cat": cat, "v3_cat": c3, "flag": aud["flag"], "hint": aud["hint"]}
                )
        audit_160_buckets[bname] = b_counts

    # Item 15 Step 2: check ALL remaining v2-unknown -> v3-miss pairs excluding the 160 sample
    u2m_audit_by_line = {
        line: {
            "total_v2_unknown_to_v3_miss": trans_counts[line]["unknown_to_miss"],
            "overlap_with_160_sample": 0,
            "checked_excluding_160": 0,
            "missed_extraction_unit_or_wrapper": 0,
            "missed_inline_math_no_cue": 0,
        }
        for line in ("self_built", "author")
    }
    u2m_flagged: list[dict[str, Any]] = []
    for ent in all_pair_entries:
        if ent["res_v2"]["category"] == "unknown" and ent["res_v3"]["category"] == "miss":
            line = ent["line"]
            if ent["key"] in sample_keys:
                u2m_audit_by_line[line]["overlap_with_160_sample"] += 1
                continue
            u2m_audit_by_line[line]["checked_excluding_160"] += 1
            aud = _audit_single_pair(
                ent["clean_vis"],
                ent["gold"],
                ent["res_v2"],
                ent["res_v3"],
                cands=ent["cands"],
                src_map=ent["src_map"],
                verify_fn=verify_fn,
            )
            if aud["flag"] == "missed_extraction":
                u2m_audit_by_line[line]["missed_extraction_unit_or_wrapper"] += 1
                u2m_flagged.append({"source_id": ent["source_id"], "slot": ent["slot"], "line": line, "variant_id": ent["variant_id"], "flag": aud["flag"], "hint": aud["hint"]})
            elif aud["flag"] == "missed_inline_math_no_cue":
                u2m_audit_by_line[line]["missed_inline_math_no_cue"] += 1
                u2m_flagged.append({"source_id": ent["source_id"], "slot": ent["slot"], "line": line, "variant_id": ent["variant_id"], "flag": aud["flag"], "hint": aud["hint"]})

    ver_summaries: dict[str, Any] = {}
    for ver in ("v3", "v2"):
        rates_all = compute_hit_rate_by_line(prob_pairs[ver])
        rates_excl = compute_hit_rate_by_line(prob_pairs_excl[ver])
        ver_summaries[ver] = {
            "self_built": {
                **{k: v for k, v in rates_all["self_built"].items() if k != "per_sid_rate"},
                "unknown_breakdown": _summarize_unknown_and_ignored(raw_by_ver_line[ver]["self_built"]),
            },
            "author": {
                **{k: v for k, v in rates_all["author"].items() if k != "per_sid_rate"},
                "unknown_breakdown": _summarize_unknown_and_ignored(raw_by_ver_line[ver]["author"]),
            },
            "excl_source_equiv": {
                "self_built_hit_rate": rates_excl["self_built"]["hit_rate"],
                "author_hit_rate": rates_excl["author"]["hit_rate"],
            },
        }

    return {
        "n_problems": len(prob_pairs["v3"]),
        "retained_self_built_variants": retained_sb_variant_count,
        "retained_author_variants": retained_au_variant_count,
        "equiv_to_source_answer_variants": len(equiv_source_vids),
        **ver_summaries["v3"],
        "v3": ver_summaries["v3"],
        "v2": ver_summaries["v2"],
        "v2_to_v3_transition": {
            line: {
                **trans_counts[line],
                "unknown_to_miss_ratio": (
                    trans_counts[line]["unknown_to_miss"] / float(trans_counts[line]["v2_unknown"])
                    if trans_counts[line]["v2_unknown"] > 0
                    else 0.0
                ),
            }
            for line in ("self_built", "author")
        },
        "audit_160_sampled_pairs": {
            "by_bucket": audit_160_buckets,
            "flagged_pairs_ids_only": audit_160_flagged,
        },
        "audit_v2_unknown_to_v3_miss_excl_160": {
            "by_line": u2m_audit_by_line,
            "flagged_pairs_ids_only": u2m_flagged,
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
        "status": "T065_GUARDRAIL_V3_BASELINE_OK",
        "rc": 0,
        "t069_clean_baseline": t069_res,
    }
    print("status: T065_GUARDRAIL_V3_BASELINE_OK", flush=True)
    print(json.dumps(out, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
