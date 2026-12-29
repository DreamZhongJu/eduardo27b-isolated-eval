"""T-090 data preparation, mandatory Inbox #4 own-orig drop, and student-perspective SFT builder.

CRITICAL ROLE DIRECTION (do NOT invert!):
  In raw T-053 / T-052 ``train_synth_b1.jsonl``:
    - ``role == 'assistant'`` is the TEACHER  -> becomes ``role == 'user'`` (masked, labels=-100)
    - ``role == 'user'``      is the STUDENT  -> becomes ``role == 'assistant'`` (supervised ONLY for real replies, turn_idx >= 1)

Mandatory filtering (Card v1 + Inbox #3/#4):
  1. T-053 segment-level filter (+ optional turn-level empty-visible / >3800 token report explaining 505 vs 504).
  2. T-069 3-rule dedup (exact, NFKC+strip-LaTeX-space, char 5-gram Jaccard >= 4/5):
     - internal dedup inside paper_transfer and self_generated
     - cross-origin dedup dropping self_generated overlapping paper_transfer
     - MANDATORY Inbox #4: drop ALL homework (both author & self_generated) matching its OWN original problem!
  3. Deterministic seed=42 selection of 200 problems with backfill if own-orig drop empties a problem.
  4. Sort by mean pretest homework accuracy, pair adjacent, seed=42 split into Half A (100) and Half B (100).
  5. Cross-half collision check: drop any homework colliding with the OTHER half's original problems.
  6. Original 200 examples kept separately for the original-example closed-book exam.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from .config import (
    DEFAULT_DIALOGUES_PER_PROBLEM,
    DEFAULT_HIGH_PRETEST_THRESHOLD,
    DEFAULT_SAMPLE_PROBLEMS,
    DEFAULT_SEED,
    FORBIDDEN_SUPERVISED_LOSS_TOKENS,
    FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
    STUDENT_OPENING_PREFIX,
    assert_no_private_tags,
    assert_not_forbidden_path,
)

# Exact T-069 dedup regexes and constants
_LATEX_SPACE_RE = re.compile(
    r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"
    r"|\\hspace\*?\{[^}]*\}"
    r"|~"
)
_WS_RE = re.compile(r"\s+")
NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5

# Exact T-085 cleaning regexes
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PAIRED_PROTOCOL_BLOCK_RE = re.compile(
    r"<cs_bsp_protocol>.*?</cs_bsp_protocol>|<cs_bsp_memory>.*?</cs_bsp_memory>",
    re.DOTALL | re.IGNORECASE,
)
_CTRL_TAG_RE = re.compile(
    r"</?(?:think|cs_bsp_memory|cs_bsp_protocol)>|<end_of_conversation>",
    re.IGNORECASE,
)

# Defensive trailing homework/final-attempt request detector
_TRAILING_HW_REQ_RE = re.compile(
    r"(?:the\s+conversation\s+with\s+the\s+teacher\s+has\s+ended|"
    r"you\s+are\s+now\s+tested\s+on\s+a\s+new\s+problem|"
    r"create\s+a\s+step\s+by\s+step\s+complete\s+solution\s+such\s+that\s+it\s+can\s+be\s+graded\s+without|"
    r"here\s+is\s+a\s+(?:new|similar|follow[- ]?up|transfer|homework|practice)\s+problem)",
    re.IGNORECASE,
)

FALLBACK_STUDENT_SYSTEM_PROMPT = (
    "You are a student in a conversation with a teacher in training. "
    "If possible do not respond with overly long messages.\n"
    "The conversation with the teacher will be about this math problem:\n"
    "{problem}\n\n"
    "Start the conversation by presenting your initial thoughts or questions about the problem to the teacher.\n"
    "You may or may not know how to solve it already, let the teacher guide you to the correct understanding "
    "so you can solve a similar problem on your own afterwards.\n"
    "You will be tested at the end and scored thus it is best if you collaborate with the teacher "
    "as it has more experience in math than you."
)


# ── T-069 3-rule normalization & overlap ─────────────────────────────────────

def norm_exact(text: Any) -> str:
    return " ".join(str(text or "").split()).strip()


def norm_nfkc(text: Any) -> str:
    s = str(text or "")
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = _LATEX_SPACE_RE.sub("", s)
    return _WS_RE.sub("", s)


def char_ngrams(norm_text: str, n: int = NGRAM_N) -> FrozenSet[str]:
    s = str(norm_text or "")
    if not s:
        return frozenset()
    if len(s) < n:
        return frozenset((s,))
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def jaccard_5gram_ge(
    a_grams: FrozenSet[str],
    b_grams: FrozenSet[str],
    num: int = JACCARD_NUM,
    den: int = JACCARD_DEN,
) -> bool:
    if not a_grams or not b_grams:
        return False
    la, lb = len(a_grams), len(b_grams)
    if la * den < lb * num or lb * den < la * num:
        return False
    inter = len(a_grams & b_grams)
    union = la + lb - inter
    return inter * den >= union * num


def prep_overlap_key(text: Any) -> Tuple[str, str, FrozenSet[str]]:
    ex = norm_exact(text)
    nf = norm_nfkc(text)
    gr = char_ngrams(nf)
    return ex, nf, gr


def overlap_reason(
    a: Tuple[str, str, FrozenSet[str]],
    b: Tuple[str, str, FrozenSet[str]],
) -> Optional[str]:
    """Return 'exact', 'nfkc', 'jaccard5', or None under T-069 3 rules."""
    if a[0] and b[0] and a[0] == b[0]:
        return "exact"
    if a[1] and b[1] and a[1] == b[1]:
        return "nfkc"
    if a[2] and b[2] and jaccard_5gram_ge(a[2], b[2]):
        return "jaccard5"
    return None


# ── T-085 cleaning (teacher & student turns) ─────────────────────────────────

def _strip_controls_local(text: str, *, assume_thinking: bool) -> str:
    s = str(text or "")
    s = _THINK_BLOCK_RE.sub("", s)
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    elif assume_thinking:
        # Match T-085/T-053: tag-free text with assume_thinking=True is pure thinking -> empty
        return ""
    s = _PAIRED_PROTOCOL_BLOCK_RE.sub("", s)
    s = _CTRL_TAG_RE.sub("", s)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in s:
            s = s.replace(tok, "")
    return s.strip()


def clean_teacher_turn(raw: str, *, is_final_unseen: bool = False) -> str:
    """Clean a raw assistant (teacher) turn following T-085 rules."""
    source = str(raw or "")
    # Remove closed <think>...</think> blocks first
    rest = _THINK_BLOCK_RE.sub("", source)
    n_close = rest.count("</think>")
    if n_close >= 1:
        source = "</think>" + rest.rsplit("</think>", 1)[1]
    # Note: if raw had zero </think> and no <think>, assume_thinking=False preserves visible text;
    # if raw had an orphan <think> without </think>, treat as pure thinking -> empty (matches T-085).
    has_think_tag = ("</think>" in str(raw or "")) or ("<think>" in str(raw or ""))
    vis = _strip_controls_local(source, assume_thinking=has_think_tag)
    vis = _PAIRED_PROTOCOL_BLOCK_RE.sub("", vis)
    vis = _CTRL_TAG_RE.sub("", vis)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in vis:
            vis = vis.replace(tok, "")
    vis = vis.strip()
    assert_no_private_tags(vis, context="t090_cleaned_teacher_turn")
    return vis


def clean_student_turn(raw: str) -> str:
    """Clean a raw user (student) turn (never drop non-thinking student content)."""
    s = str(raw or "")
    s = _THINK_BLOCK_RE.sub("", s)
    s = _PAIRED_PROTOCOL_BLOCK_RE.sub("", s)
    s = _CTRL_TAG_RE.sub("", s)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in s:
            s = s.replace(tok, "")
    s = s.strip()
    assert_no_private_tags(s, context="t090_cleaned_student_turn")
    return s


def is_trailing_homework_request(text: str) -> bool:
    return bool(_TRAILING_HW_REQ_RE.search(str(text or "")))


def is_opening_student_turn(text: str, turn_idx: int) -> bool:
    if turn_idx != 0:
        return False
    return str(text or "").lstrip().startswith(STUDENT_OPENING_PREFIX)


# ── T-053 eligibility & 505 vs 504 turn-level check ──────────────────────────

def eligible_t053_segment(rec: Mapping[str, Any]) -> bool:
    return (
        str(rec.get("no_leak")) == "OK"
        and str(rec.get("teaching")) == "OK"
        and int(rec.get("blanked_turns", 1)) == 0
        and int(rec.get("tutor_turns", 0)) >= 3
        and bool(rec.get("ever_solved"))
        and bool(rec.get("worked_boxed_correct"))
    )


def _turn_level_check(
    rec: Mapping[str, Any],
    *,
    max_turn_tokens: int = 3800,
    token_count_fn: Optional[Callable[[str], int]] = None,
) -> Tuple[bool, str]:
    """Replicate T-053 turn-level check purely for 505 vs 504 reconciliation reporting."""
    msgs = [m for m in (rec.get("messages") or []) if str(m.get("role", "")) != "system"]
    for idx, m in enumerate(msgs):
        if str(m.get("role", "")) not in ("assistant", "teacher"):
            continue
        raw = str(m.get("content", ""))
        vis = clean_teacher_turn(raw, is_final_unseen=(idx == len(msgs) - 1))
        if not vis.strip():
            return False, "empty_visible"
        if token_count_fn is not None:
            if token_count_fn(raw) > max_turn_tokens:
                return False, "turn_too_long"
    return True, "ok"


# ── Dedup + mandatory Inbox #4 own-orig drop + backfill + split half ─────────

def dedup_and_drop_own_orig(
    variants: Sequence[Mapping[str, Any]],
    orig_problem: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    """Apply T-069 3-rule dedup AND mandatory Inbox #4 own-orig exclusion.

    Returns ``(kept_self_generated, kept_paper_transfer, stats)``.
    """
    orig_key = prep_overlap_key(orig_problem)
    st: Counter = Counter()
    author_raw: List[Dict[str, Any]] = []
    self_raw: List[Dict[str, Any]] = []

    for v in variants:
        origin = str(v.get("origin", "")).strip()
        prob_text = str(v.get("problem", "") or "")
        ans_text = str(v.get("answer", "") or "")
        n_scored = int(v.get("n_scored", 16) or 0)
        n_hyb = v.get("n_correct_hybrid")
        p_pre: Optional[float] = None
        if n_hyb is not None and n_scored > 0:
            p_pre = float(n_hyb) / float(n_scored)
        item = {
            "variant_id": str(v.get("variant_id", "")),
            "origin": origin,
            "generation_tier": str(v.get("generation_tier", "")),
            "problem": prob_text,
            "answer": ans_text,
            "key": prep_overlap_key(prob_text),
            "p_pre": p_pre,
            "n_scored": n_scored,
            "n_correct_hybrid": int(n_hyb) if n_hyb is not None else None,
        }
        st[f"before_origin_{origin or 'empty'}"] += 1
        if origin == "paper_transfer":
            author_raw.append(item)
        elif origin == "self_generated":
            self_raw.append(item)
        else:
            st["before_other_origin"] += 1

    # 1. Internal dedup for paper_transfer
    author_deduped: List[Dict[str, Any]] = []
    for item in author_raw:
        dup = next((overlap_reason(item["key"], p["key"]) for p in author_deduped if overlap_reason(item["key"], p["key"]) is not None), None)
        if dup is not None:
            st[f"author_internal_dup_{dup}"] += 1
            continue
        author_deduped.append(item)

    # 2. Cross-origin & internal dedup for self_generated
    self_deduped: List[Dict[str, Any]] = []
    for item in self_raw:
        cross = next((overlap_reason(item["key"], a["key"]) for a in author_deduped if overlap_reason(item["key"], a["key"]) is not None), None)
        if cross is not None:
            st[f"dropped_cross_origin_{cross}"] += 1
            continue
        dup = next((overlap_reason(item["key"], p["key"]) for p in self_deduped if overlap_reason(item["key"], p["key"]) is not None), None)
        if dup is not None:
            st[f"self_internal_dup_{dup}"] += 1
            continue
        self_deduped.append(item)

    # 3. MANDATORY Inbox #4: drop ALL homework matching its OWN original problem (not optional!)
    author_kept: List[Dict[str, Any]] = []
    for item in author_deduped:
        hit = overlap_reason(item["key"], orig_key)
        if hit is not None:
            st[f"dropped_own_orig_author_{hit}"] += 1
            st["dropped_own_orig_author_total"] += 1
            st["dropped_own_orig_total"] += 1
            continue
        author_kept.append(item)

    self_kept: List[Dict[str, Any]] = []
    for item in self_deduped:
        hit = overlap_reason(item["key"], orig_key)
        if hit is not None:
            st[f"dropped_own_orig_self_{hit}"] += 1
            st["dropped_own_orig_self_total"] += 1
            st["dropped_own_orig_total"] += 1
            continue
        self_kept.append(item)

    return self_kept, author_kept, st


def select_and_split_dataset(
    *,
    synth_jsonl: Path,
    t023_jsonl: Path,
    source_pretest_jsonl: Optional[Path] = None,
    seed: int = DEFAULT_SEED,
    sample_n: int = DEFAULT_SAMPLE_PROBLEMS,
    dialogues_per_problem: int = DEFAULT_DIALOGUES_PER_PROBLEM,
    high_pretest_threshold: float = DEFAULT_HIGH_PRETEST_THRESHOLD,
    token_count_fn: Optional[Callable[[str], int]] = None,
) -> Dict[str, Any]:
    """Build the complete T-090 selected problem set, Half A / Half B split, and audit metadata."""
    assert_not_forbidden_path(synth_jsonl)
    assert_not_forbidden_path(t023_jsonl)
    if source_pretest_jsonl is not None:
        assert_not_forbidden_path(source_pretest_jsonl)

    # 1. Load T-053 eligible segments
    by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with synth_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            if eligible_t053_segment(rec):
                by_sid[str(rec["source_id"])].append(rec)

    seg_ge2_sids = sorted(s for s, segs in by_sid.items() if len(segs) >= dialogues_per_problem)

    # Reconcile 505 vs 504 (turn-level check telemetry only)
    turn_reject_in_ge2: Counter = Counter()
    turn_clean_ge2_sids: List[str] = []
    for sid in seg_ge2_sids:
        segs = sorted(by_sid[sid], key=lambda r: int(r.get("dialogue_idx", 0)))
        ok_segs = []
        for r in segs:
            ok, reason = _turn_level_check(r, token_count_fn=token_count_fn)
            if ok:
                ok_segs.append(r)
            else:
                turn_reject_in_ge2[reason] += 1
        if len(ok_segs) >= dialogues_per_problem:
            turn_clean_ge2_sids.append(sid)

    # 2. Load T-023 train split ONLY
    ge2_set = set(seg_ge2_sids)
    t023_by_sid: Dict[str, Dict[str, Any]] = {}
    with t023_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if str(row.get("split", "")) != "train":
                continue
            sid = str(row.get("source_id", ""))
            if sid in ge2_set:
                t023_by_sid[sid] = {
                    "source_id": sid,
                    "problem": str(row.get("source_problem") or row.get("problem") or ""),
                    "answer": str(row.get("source_answer") or row.get("answer") or ""),
                    "variants": row.get("variants") or [],
                }

    # 3. Optional source pretest map
    src_pre_map: Dict[str, float] = {}
    if source_pretest_jsonl is not None and source_pretest_jsonl.is_file():
        with source_pretest_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                sid = str(row.get("source_id", ""))
                if sid not in ge2_set:
                    continue
                ns = int(row.get("n_scored", 0) or 0)
                nc = row.get("n_correct")
                if nc is None:
                    nc = row.get("n_correct_hybrid")
                if nc is not None and ns > 0:
                    src_pre_map[sid] = float(nc) / float(ns)

    # 4. Apply T-069 dedup + MANDATORY Inbox #4 own-orig drop to every problem in the pool
    dedup_stats: Counter = Counter()
    pre_own_orig_has_hw: List[str] = []
    pool_after_own_orig: Dict[str, Dict[str, Any]] = {}
    emptied_by_own_orig_sids: List[str] = []

    for sid in seg_ge2_sids:
        rec = t023_by_sid.get(sid)
        if rec is None or not rec["problem"].strip() or not rec["answer"].strip():
            dedup_stats["missing_or_incomplete_in_t023"] += 1
            continue
        self_kept, author_kept, st = dedup_and_drop_own_orig(rec["variants"], rec["problem"])
        dedup_stats.update(st)
        had_any_before_own_orig = (
            st.get("before_origin_self_generated", 0) + st.get("before_origin_paper_transfer", 0)
        ) > 0
        if had_any_before_own_orig:
            pre_own_orig_has_hw.append(sid)
        if not self_kept and not author_kept:
            if had_any_before_own_orig:
                emptied_by_own_orig_sids.append(sid)
                dedup_stats["problems_emptied_by_own_orig_drop"] += 1
            else:
                dedup_stats["problems_zero_hw_before_own_orig_drop"] += 1
            continue
        all_hw = self_kept + author_kept
        p_vals = [v["p_pre"] for v in all_hw if v["p_pre"] is not None]
        mean_hw_pre = sum(p_vals) / len(p_vals) if p_vals else -1.0
        segs_sorted = sorted(by_sid[sid], key=lambda r: int(r.get("dialogue_idx", 0)))[:dialogues_per_problem]
        pool_after_own_orig[sid] = {
            "source_id": sid,
            "orig_problem": rec["problem"],
            "orig_answer": rec["answer"],
            "orig_key": prep_overlap_key(rec["problem"]),
            "orig_pre": src_pre_map.get(sid),
            "orig_pre_ge90": (src_pre_map.get(sid) is not None and src_pre_map[sid] >= high_pretest_threshold),
            "self_hw": self_kept,
            "author_hw": author_kept,
            "mean_hw_pre": mean_hw_pre,
            "dialogues": segs_sorted,
        }

    # 5. Same seed=42 order walk with explicit backfill count (Inbox #4 item 2)
    rng = random.Random(seed)
    order_candidates = list(pre_own_orig_has_hw)
    rng.shuffle(order_candidates)
    initial_window = order_candidates[:sample_n]
    initial_emptied_and_skipped = sum(1 for sid in initial_window if sid not in pool_after_own_orig)
    chosen_sids = [sid for sid in order_candidates if sid in pool_after_own_orig][:sample_n]
    if len(chosen_sids) < sample_n:
        raise ValueError(
            f"Insufficient problems after T-069 dedup + mandatory own-orig drop: "
            f"{len(chosen_sids)} < {sample_n}"
        )

    # Sort chosen by (mean_hw_pre, source_id), pair adjacent, seed=42 decide Half A vs Half B
    chosen = [pool_after_own_orig[sid] for sid in chosen_sids]
    chosen.sort(key=lambda x: (x["mean_hw_pre"], x["source_id"]))

    split_rng = rng  # Keep single deterministic RNG stream (seed=42)
    half_a: List[Dict[str, Any]] = []
    half_b: List[Dict[str, Any]] = []
    for i in range(0, sample_n, 2):
        p0, p1 = chosen[i], chosen[i + 1]
        if split_rng.random() < 0.5:
            half_a.append(p0)
            half_b.append(p1)
        else:
            half_a.append(p1)
            half_b.append(p0)

    # 6. Cross-half collision drop (homework in half X vs original problem in half Y)
    a_orig_keys = [p["orig_key"] for p in half_a]
    b_orig_keys = [p["orig_key"] for p in half_b]
    cross_stats: Counter = Counter()

    def _filter_cross(mine: List[Dict[str, Any]], other_orig_keys: List[Tuple[str, str, FrozenSet[str]]], half_label: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for p in mine:
            new_self = []
            new_author = []
            for v in p["self_hw"]:
                hit = next((overlap_reason(v["key"], ok) for ok in other_orig_keys if overlap_reason(v["key"], ok) is not None), None)
                if hit is not None:
                    cross_stats[f"cross_half_dropped_self_{hit}"] += 1
                    cross_stats["cross_half_dropped_total"] += 1
                else:
                    new_self.append(v)
            for v in p["author_hw"]:
                hit = next((overlap_reason(v["key"], ok) for ok in other_orig_keys if overlap_reason(v["key"], ok) is not None), None)
                if hit is not None:
                    cross_stats[f"cross_half_dropped_author_{hit}"] += 1
                    cross_stats["cross_half_dropped_total"] += 1
                else:
                    new_author.append(v)
            if not new_self and not new_author:
                cross_stats["problems_losing_all_hw_after_cross_drop"] += 1
            out.append(
                {
                    "source_id": p["source_id"],
                    "half": half_label,
                    "orig_problem": p["orig_problem"],
                    "orig_answer": p["orig_answer"],
                    "orig_pre": p["orig_pre"],
                    "orig_pre_ge90": bool(p["orig_pre_ge90"]),
                    "mean_hw_pre": p["mean_hw_pre"],
                    "self_hw": [
                        {k: v[k] for k in ("variant_id", "origin", "generation_tier", "problem", "answer", "p_pre", "n_scored", "n_correct_hybrid")}
                        for v in new_self
                    ],
                    "author_hw": [
                        {k: v[k] for k in ("variant_id", "origin", "generation_tier", "problem", "answer", "p_pre", "n_scored", "n_correct_hybrid")}
                        for v in new_author
                    ],
                    "dialogues": p["dialogues"],
                }
            )
        return out

    half_a_final = _filter_cross(half_a, b_orig_keys, "A")
    half_b_final = _filter_cross(half_b, a_orig_keys, "B")
    all_final = half_a_final + half_b_final

    # Assert zero remaining own-orig or cross-half overlap (hard invariant!)
    all_orig_by_half = {
        "A": [prep_overlap_key(p["orig_problem"]) for p in half_a_final],
        "B": [prep_overlap_key(p["orig_problem"]) for p in half_b_final],
    }
    for p in all_final:
        own_k = prep_overlap_key(p["orig_problem"])
        other_half = "B" if p["half"] == "A" else "A"
        for v in p["self_hw"] + p["author_hw"]:
            vk = prep_overlap_key(v["problem"])
            if overlap_reason(vk, own_k) is not None:
                raise AssertionError(f"Own-orig homework leaked past Inbox #4 drop: {p['source_id']} {v['variant_id']}")
            for ok in all_orig_by_half[other_half]:
                if overlap_reason(vk, ok) is not None:
                    raise AssertionError(f"Cross-half homework leaked past filter: {p['source_id']} {v['variant_id']}")

    # Aggregate counts (zero plaintext!)
    hw_self_total = sum(len(p["self_hw"]) for p in all_final)
    hw_author_total = sum(len(p["author_hw"]) for p in all_final)
    hw_ge90_self = sum(1 for p in all_final for v in p["self_hw"] if v["p_pre"] is not None and v["p_pre"] >= high_pretest_threshold)
    hw_ge90_author = sum(1 for p in all_final for v in p["author_hw"] if v["p_pre"] is not None and v["p_pre"] >= high_pretest_threshold)
    orig_ge90_total = sum(1 for p in all_final if p["orig_pre_ge90"])

    # Flat exam item list (homework + original, each tagged cleanly)
    exam_items: List[Dict[str, Any]] = []
    for p in sorted(all_final, key=lambda x: x["source_id"]):
        exam_items.append(
            {
                "item_type": "original",
                "line": "original",
                "source_id": p["source_id"],
                "variant_id": "__orig__",
                "half": p["half"],
                "problem": p["orig_problem"],
                "answer": p["orig_answer"],
                "p_pre": p["orig_pre"],
                "pre_ge90": bool(p["orig_pre_ge90"]),
            }
        )
        for v in p["self_hw"]:
            exam_items.append(
                {
                    "item_type": "homework",
                    "line": "self_built",
                    "source_id": p["source_id"],
                    "variant_id": v["variant_id"],
                    "half": p["half"],
                    "problem": v["problem"],
                    "answer": v["answer"],
                    "p_pre": v["p_pre"],
                    "pre_ge90": (v["p_pre"] is not None and v["p_pre"] >= high_pretest_threshold),
                }
            )
        for v in p["author_hw"]:
            exam_items.append(
                {
                    "item_type": "homework",
                    "line": "author",
                    "source_id": p["source_id"],
                    "variant_id": v["variant_id"],
                    "half": p["half"],
                    "problem": v["problem"],
                    "answer": v["answer"],
                    "p_pre": v["p_pre"],
                    "pre_ge90": (v["p_pre"] is not None and v["p_pre"] >= high_pretest_threshold),
                }
            )

    summary = {
        "seed": seed,
        "sample_n": sample_n,
        "t053_seg_ge2_problems": len(seg_ge2_sids),
        "t053_turn_clean_ge2_problems": len(turn_clean_ge2_sids),
        "t053_turn_reject_in_ge2": dict(sorted(turn_reject_in_ge2.items())),
        "pool_after_own_orig_drop": len(pool_after_own_orig),
        "problems_emptied_by_own_orig_drop": len(emptied_by_own_orig_sids),
        "initial_200_backfilled_count": initial_emptied_and_skipped,
        "dedup_stats": dict(sorted(dedup_stats.items())),
        "cross_half_stats": dict(sorted(cross_stats.items())),
        "half_a_problems": len(half_a_final),
        "half_b_problems": len(half_b_final),
        "half_a_mean_hw_pre": round(sum(p["mean_hw_pre"] for p in half_a_final if p["mean_hw_pre"] >= 0) / max(1, sum(1 for p in half_a_final if p["mean_hw_pre"] >= 0)), 6),
        "half_b_mean_hw_pre": round(sum(p["mean_hw_pre"] for p in half_b_final if p["mean_hw_pre"] >= 0) / max(1, sum(1 for p in half_b_final if p["mean_hw_pre"] >= 0)), 6),
        "hw_self_total": hw_self_total,
        "hw_author_total": hw_author_total,
        "hw_total": hw_self_total + hw_author_total,
        "orig_total": len(all_final),
        "orig_pre_ge90": orig_ge90_total,
        "hw_pre_ge90_self": hw_ge90_self,
        "hw_pre_ge90_author": hw_ge90_author,
        "hw_pre_ge90_total": hw_ge90_self + hw_ge90_author,
        "exam_items_total": len(exam_items),
        "mandatory_own_orig_drop": True,
    }
    return {
        "half_A": half_a_final,
        "half_B": half_b_final,
        "exam_items": exam_items,
        "summary": summary,
    }


# ── Student-perspective SFT dialogue & loss mask builder ─────────────────────

def convert_dialogue_to_student_view(
    raw_messages: Sequence[Mapping[str, Any]],
    *,
    original_problem: str,
    student_system_prompt_tmpl: str = FALLBACK_STUDENT_SYSTEM_PROMPT,
    include_opening_loss: bool = False,
) -> Dict[str, Any]:
    """Convert raw T-053 dialogue (assistant=teacher, user=student) to STUDENT perspective.

    Output ``turns`` list elements:
      ``{"role": "system"|"user"|"assistant", "content": str, "compute_loss": bool, "source_role": str}``
    Guarantees:
      - ALL raw ``assistant`` (teacher) turns become ``role='user'`` with ``compute_loss=False``.
      - Raw ``user`` (student) turns become ``role='assistant'``; opening boilerplate turn (idx 0)
        has ``compute_loss=include_opening_loss`` (default False); real replies have ``compute_loss=True``.
      - Trailing homework requests and trailing teacher turns with no student reply are stripped.
      - Private tags (<think>, </think>, <cs_bsp_memory>, <cs_bsp_protocol>, <end_of_conversation>)
        are completely stripped and asserted absent.
    """
    non_sys = [m for m in raw_messages if str(m.get("role", "")) != "system"]
    # Strip trailing homework requests
    stripped_hw = 0
    while non_sys and is_trailing_homework_request(str(non_sys[-1].get("content", ""))):
        non_sys.pop()
        stripped_hw += 1

    # Determine final unseen teacher flags
    later_student = False
    final_unseen = [False] * len(non_sys)
    for i in range(len(non_sys) - 1, -1, -1):
        role = str(non_sys[i].get("role", ""))
        if role in ("assistant", "teacher") and not later_student:
            final_unseen[i] = True
        if role in ("user", "student"):
            later_student = True

    sys_text = student_system_prompt_tmpl.format(problem=str(original_problem))
    turns: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_text, "compute_loss": False, "source_role": "system"}
    ]
    raw_student_idx = 0
    teacher_turns_kept = 0
    student_turns_kept = 0
    student_loss_turns = 0
    dropped_empty_student = 0
    dropped_hw_mid = 0

    for idx, msg in enumerate(non_sys):
        raw_role = str(msg.get("role", ""))
        raw_content = str(msg.get("content", ""))
        if is_trailing_homework_request(raw_content) and idx >= len(non_sys) - 2:
            dropped_hw_mid += 1
            continue
        if raw_role in ("assistant", "teacher"):
            cleaned = clean_teacher_turn(raw_content, is_final_unseen=final_unseen[idx])
            turns.append(
                {
                    "role": "user",
                    "content": cleaned,
                    "compute_loss": False,  # NEVER compute loss on teacher turns!
                    "source_role": "teacher",
                }
            )
            teacher_turns_kept += 1
        elif raw_role in ("user", "student"):
            cleaned = clean_student_turn(raw_content)
            if not cleaned:
                dropped_empty_student += 1
                raw_student_idx += 1
                continue
            is_opening = is_opening_student_turn(cleaned, raw_student_idx)
            compute_loss = bool(include_opening_loss) if is_opening else True
            turns.append(
                {
                    "role": "assistant",
                    "content": cleaned,
                    "compute_loss": compute_loss,
                    "source_role": "student_opening" if is_opening else "student_reply",
                }
            )
            student_turns_kept += 1
            if compute_loss:
                student_loss_turns += 1
            raw_student_idx += 1
        else:
            raise ValueError(f"Unsupported role in raw dialogue: {raw_role!r}")

    # Drop any trailing teacher ('user') turns that carry no following student reply
    dropped_trailing_teacher = 0
    while len(turns) > 1 and turns[-1]["role"] == "user":
        turns.pop()
        dropped_trailing_teacher += 1
        teacher_turns_kept -= 1

    # Hard invariants
    for t in turns:
        if t["role"] in ("system", "user") and t["compute_loss"]:
            raise AssertionError("CRITICAL: Non-student turn marked compute_loss=True!")
        if t["source_role"] == "teacher" and t["role"] != "user":
            raise AssertionError("CRITICAL: Teacher turn not mapped to user role!")
        assert_no_private_tags(t["content"], context=f"student_view_{t['source_role']}")

    return {
        "turns": turns,
        "stats": {
            "teacher_turns_kept": teacher_turns_kept,
            "student_turns_kept": student_turns_kept,
            "student_loss_turns": student_loss_turns,
            "dropped_trailing_teacher": dropped_trailing_teacher,
            "dropped_trailing_hw_req": stripped_hw + dropped_hw_mid,
            "dropped_empty_student": dropped_empty_student,
        },
    }


def tokenize_student_example(
    student_view: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 4096,
) -> Dict[str, Any]:
    """Tokenize student-perspective turns with exact turn-level loss masking.

    Builds exact prefix-difference spans via ``tokenizer.apply_chat_template`` when available,
    so labels match the exact assistant token positions emitted by Llama-3.1-8B-Instruct's
    chat template. System, teacher ('user'), opening boilerplate, and chat headers are ALL -100.
    """
    turns = list(student_view["turns"])
    messages = [{"role": t["role"], "content": t["content"]} for t in turns]
    if hasattr(tokenizer, "apply_chat_template"):
        def _extract_ids(obj: Any) -> List[int]:
            if isinstance(obj, Mapping) or hasattr(obj, "get"):
                return list(obj["input_ids"])
            return list(obj)

        full_ids = _extract_ids(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        labels = [-100] * len(full_ids)
        # Walk each turn; for compute_loss=True assistant turns, compute exact prefix length
        for i, t in enumerate(turns):
            if not t.get("compute_loss"):
                continue
            if t["role"] != "assistant":
                raise AssertionError("Loss requested on non-assistant turn!")
            prompt_ids = _extract_ids(
                tokenizer.apply_chat_template(
                    messages[:i],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            through_ids = _extract_ids(
                tokenizer.apply_chat_template(
                    messages[: i + 1],
                    tokenize=True,
                    add_generation_prompt=False,
                )
            )
            start = len(prompt_ids)
            end = min(len(through_ids), len(full_ids))
            if end <= start:
                continue
            for pos in range(start, end):
                labels[pos] = full_ids[pos]
    else:
        # Fallback for simple fake tokenizers in unit tests: encode(text) -> list[int]
        full_ids = []
        labels = []
        for t in turns:
            seg_ids = list(tokenizer.encode(t["content"], add_special_tokens=False))
            sep_ids = list(tokenizer.encode("\n", add_special_tokens=False))
            if t.get("compute_loss"):
                if t["role"] != "assistant":
                    raise AssertionError("Loss requested on non-assistant turn!")
                full_ids.extend(seg_ids + sep_ids)
                labels.extend(seg_ids + [-100] * len(sep_ids))
            else:
                full_ids.extend(seg_ids + sep_ids)
                labels.extend([-100] * (len(seg_ids) + len(sep_ids)))

    truncated = False
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        labels = labels[:max_seq_len]
        truncated = True

    n_supervised = sum(1 for x in labels if x != -100)
    n_masked = len(labels) - n_supervised
    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": [1] * len(full_ids),
        "n_tokens": len(full_ids),
        "n_supervised": n_supervised,
        "n_masked": n_masked,
        "truncated": truncated,
    }


def verify_loss_mask_purity(
    student_view: Mapping[str, Any],
    tokenized: Mapping[str, Any],
    tokenizer: Any,
) -> Dict[str, Any]:
    """Assert ZERO teacher content is supervised and student reply tokens ARE supervised."""
    input_ids = tokenized["input_ids"]
    labels = tokenized["labels"]
    if len(input_ids) != len(labels):
        raise AssertionError("input_ids and labels length mismatch")
    sup_ids = [tid for tid, lab in zip(input_ids, labels) if lab != -100]
    if not sup_ids:
        raise AssertionError("Zero supervised tokens in student training example!")
    decoded_sup = tokenizer.decode(sup_ids, skip_special_tokens=False)
    for t in student_view["turns"]:
        if t["source_role"] == "teacher" and len(t["content"]) >= 16:
            # Check distinctive slice of teacher text does not appear in supervised tokens
            if t["content"] in decoded_sup:
                raise AssertionError("CRITICAL: Teacher turn text leaked into supervised loss tokens!")
    # Allow legitimate Llama-3.1 turn-end EOS (<|eot_id|>) in supervised assistant spans,
    # while still forbidding all private thinking/protocol tags and chat role headers.
    assert_no_private_tags(
        decoded_sup,
        context="supervised_loss_tokens",
        forbidden_tokens=FORBIDDEN_SUPERVISED_LOSS_TOKENS,
    )
    return {
        "ok": True,
        "n_tokens": len(input_ids),
        "n_supervised": len(sup_ids),
        "n_masked": len(input_ids) - len(sup_ids),
    }


def build_training_examples_for_half(
    half_problems: Sequence[Mapping[str, Any]],
    *,
    student_system_prompt_tmpl: str = FALLBACK_STUDENT_SYSTEM_PROMPT,
    include_opening_loss: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    examples: List[Dict[str, Any]] = []
    agg: Counter = Counter()
    for p in half_problems:
        sid = str(p["source_id"])
        orig_prob = str(p["orig_problem"])
        for d in p["dialogues"]:
            sv = convert_dialogue_to_student_view(
                d.get("messages") or [],
                original_problem=orig_prob,
                student_system_prompt_tmpl=student_system_prompt_tmpl,
                include_opening_loss=include_opening_loss,
            )
            if sv["stats"]["student_loss_turns"] <= 0:
                agg["skipped_zero_student_loss_turns"] += 1
                continue
            agg.update(sv["stats"])
            examples.append(
                {
                    "source_id": sid,
                    "dialogue_idx": int(d.get("dialogue_idx", -1)),
                    "half": str(p["half"]),
                    "turns": sv["turns"],
                    "stats": sv["stats"],
                }
            )
    return examples, {
        "n_examples": len(examples),
        "n_unique_problems": len({e["source_id"] for e in examples}),
        "stats": dict(sorted(agg.items())),
    }
