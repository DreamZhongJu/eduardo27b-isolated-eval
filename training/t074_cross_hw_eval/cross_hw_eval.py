"""T-074 Inbox #9 & #11: Cross-homework lesson selection validation (read-only CPU).

Reads ONLY the persistent T-081 Stage 1 backup directory (686 problems, 2,744 lessons):
  - ``stage1_train_problems.jsonl``
  - ``transcripts/a7_r2_rollouts.jsonl``

Hard requirements (frozen in T-074 Inbox #9 & #11):
  1. Recompute T-081 9-item hard qualification via T-081's original
     ``training.t081_rft_r2.filter_and_select.select_r2_datasets`` passing the
     original Qwen3.6-27B tokenizer. Abort immediately if tokenizer fails to load
     (NEVER fall back to character estimation).
  2. Verify exact counts BEFORE any analysis: 2,420 hard-qualified lessons and
     668 problems with >= 2 hard-qualified lessons (pre-dedup). Abort immediately
     without outputting any advantage/drop numbers if either mismatches.
  3. Deduplicate variants per T-069's 3 rules (whitespace-stripped exact, NFKC +
     LaTeX-space + whitespace-stripped, character 5-gram Jaccard >= 0.8):
     first drop variants overlapping the original problem, then deduplicate among
     variants keeping author (paper_transfer) first, else smallest variant ID,
     never looking at scores. Exclude problems with < 2 kept variants.
  4. For every ordered pair (A, B), select highest-scoring lesson(s) using A's
     chunk_a and evaluate on B's chunk_b (cross-variant), and compare against
     selecting on B's chunk_a and evaluating on B's chunk_b (same-variant); then
     swap chunks (select on chunk_b, evaluate on chunk_a) and average.
     Tie-first averages; all-equal scores 0 and stays in denominator.
     drop = same_variant_adv - cross_variant_adv (percentage points).
  5. Primary scope: hard-qualified lessons (>= 2 qualified lessons/problem).
     Secondary scope: all lessons (>= 2 lessons/problem).
  6. Aggregate within problem over ordered pairs, then problem-level cluster
     bootstrap (10,000 resamples, seed=42) for 95% CI. Report overall + 3
     subgroups: self->author, author->self, self->self.
  7. Never read t081_work, Dev-500, or test sets. Never print problem text,
     answers, or dialogue prose (including in error messages).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Mapping, Optional, Sequence
import unicodedata

DEFAULT_BACKUP_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t081_stage1_full_backup_20261227"
)
DEFAULT_TOKENIZER_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/weights/Qwen3.6-27B"
)

EXPECTED_TOTAL_PROBLEMS = 686
EXPECTED_TOTAL_LESSONS = 2744
EXPECTED_QUALIFIED_LESSONS = 2420
EXPECTED_GE2_QUALIFIED_PROBLEMS = 668
MIN_PROBLEMS_FOR_CONCLUSION = 300

NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5

_LATEX_SPACE_RE = re.compile(
    r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"
    r"|\\hspace\*?\{[^}]*\}"
    r"|~"
)
_WS_RE = re.compile(r"\s+")
_NAT_SPLIT_RE = re.compile(r"(\d+)")

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "t081_work",
    "dev500",
    "dev_500",
    "test500",
    "test_500",
    "author494",
    "author_494",
)


def assert_safe_input_path(path: Path) -> None:
    """Forbid reading t081_work, Dev-500, or test sets."""
    low = str(path).lower().replace("\\", "/")
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise ValueError(f"FORBIDDEN_INPUT_PATH: path contains disallowed segment {tok!r}")


# ------------------------------------------------------------------ T-069 3-rule dedup
def norm_no_ws(text: Any) -> str:
    """Whitespace-stripped exact string (rule 1)."""
    return _WS_RE.sub("", str(text or ""))


def norm_nfkc_t069(text: Any) -> str:
    """T-069 / T-023 NFKC + LaTeX-space + whitespace-stripped string (rule 2 & 3)."""
    s = str(text or "")
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = _LATEX_SPACE_RE.sub("", s)
    return _WS_RE.sub("", s)


def char_ngrams(norm_text: str, n: int = NGRAM_N) -> frozenset[str]:
    s = str(norm_text or "")
    if not s:
        return frozenset()
    if len(s) < int(n):
        return frozenset((s,))
    return frozenset(s[i : i + int(n)] for i in range(len(s) - int(n) + 1))


def jaccard_5gram_ge(
    norm_a: str,
    norm_b: str,
    *,
    num: int = JACCARD_NUM,
    den: int = JACCARD_DEN,
    n: int = NGRAM_N,
) -> bool:
    """Exact integer check |A & B| / |A | B| >= num / den (default 4/5 = 0.8)."""
    a = char_ngrams(norm_a, n=n)
    b = char_ngrams(norm_b, n=n)
    if not a or not b:
        return False
    la, lb = len(a), len(b)
    if la * int(den) < lb * int(num) or lb * int(den) < la * int(num):
        return False
    inter = len(a & b)
    union = la + lb - inter
    return inter * int(den) >= union * int(num)


def text_overlap_flags(text_a: Any, text_b: Any) -> tuple[bool, bool, bool]:
    """Return ``(exact_no_ws, nfkc_equal, jaccard5_ge_08)`` per T-069 rules."""
    a_ex = norm_no_ws(text_a)
    b_ex = norm_no_ws(text_b)
    a_nf = norm_nfkc_t069(text_a)
    b_nf = norm_nfkc_t069(text_b)
    is_ex = bool(a_ex and b_ex and a_ex == b_ex)
    is_nf = bool(a_nf and b_nf and a_nf == b_nf)
    is_j5 = bool(a_nf and b_nf and jaccard_5gram_ge(a_nf, b_nf))
    return is_ex, is_nf, is_j5


def is_author_variant(v: Mapping[str, Any]) -> bool:
    """True iff variant is an author transfer problem (``paper_transfer``)."""
    for key in ("origin", "source", "generation_tier", "tier"):
        val = str(v.get(key) or "").strip().lower().replace(" ", "_")
        if val and ("paper_transfer" in val or ("paper" in val and "transfer" in val)):
            return True
    vid = str(v.get("variant_id") or "").strip().lower()
    if "paper_transfer" in vid or "author_transfer" in vid:
        return True
    return False


def variant_origin_label(v: Mapping[str, Any]) -> str:
    return "author" if is_author_variant(v) else "self"


def _natural_id_key(vid: str) -> tuple[tuple[int, Any], ...]:
    parts = _NAT_SPLIT_RE.split(str(vid))
    out: list[tuple[int, Any]] = []
    for p in parts:
        if not p:
            continue
        if p.isdigit():
            out.append((0, int(p)))
        else:
            out.append((1, p))
    return tuple(out)


def deduplicate_problem_variants(
    orig_problem: str,
    variants: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply Inbox #9.2 deduplication (never looks at scores).

    1. Drop any variant overlapping ``orig_problem`` (exact_no_ws / NFKC / 5-gram Jaccard >= 0.8).
    2. Among remaining variants, sort by priority: author (paper_transfer) first,
       then smallest variant_id; greedily keep non-overlapping variants.
    """
    stats = {
        "variants_before": len(variants),
        "dropped_orig_total": 0,
        "dropped_orig_exact": 0,
        "dropped_orig_nfkc_only": 0,
        "dropped_orig_jaccard5_only": 0,
        "dropped_between_total": 0,
        "dropped_between_exact": 0,
        "dropped_between_nfkc_only": 0,
        "dropped_between_jaccard5_only": 0,
        "variants_after": 0,
    }

    after_orig: list[dict[str, Any]] = []
    seen_vids: set[str] = set()
    for v in variants:
        vid = str(v.get("variant_id") or "").strip()
        if not vid:
            raise ValueError("VARIANT_MISSING_ID: variant has empty variant_id")
        if vid in seen_vids:
            raise ValueError("DUPLICATE_VARIANT_ID: duplicate variant_id within problem")
        seen_vids.add(vid)
        v_prob = str(v.get("problem") or "")
        if not v_prob.strip():
            raise ValueError("VARIANT_MISSING_TEXT: variant has empty problem text")

        ex, nf, j5 = text_overlap_flags(v_prob, orig_problem)
        if ex or nf or j5:
            stats["dropped_orig_total"] += 1
            if ex:
                stats["dropped_orig_exact"] += 1
            elif nf:
                stats["dropped_orig_nfkc_only"] += 1
            else:
                stats["dropped_orig_jaccard5_only"] += 1
            continue
        after_orig.append(dict(v))

    ordered = sorted(
        after_orig,
        key=lambda x: (0 if is_author_variant(x) else 1, _natural_id_key(str(x["variant_id"])), str(x["variant_id"])),
    )

    kept: list[dict[str, Any]] = []
    for cand in ordered:
        hit_flags: Optional[tuple[bool, bool, bool]] = None
        for prev in kept:
            ex, nf, j5 = text_overlap_flags(cand["problem"], prev["problem"])
            if ex or nf or j5:
                hit_flags = (ex, nf, j5)
                break
        if hit_flags is not None:
            ex, nf, _ = hit_flags
            stats["dropped_between_total"] += 1
            if ex:
                stats["dropped_between_exact"] += 1
            elif nf:
                stats["dropped_between_nfkc_only"] += 1
            else:
                stats["dropped_between_jaccard5_only"] += 1
        else:
            kept.append(cand)

    stats["variants_after"] = len(kept)
    return kept, stats


# ------------------------------------------------------------------ Tokenizer & T-081 hard filter
def load_original_tokenizer(tokenizer_dir: Optional[Path]) -> Any:
    """Strictly load the original tokenizer; NEVER fall back to character estimation."""
    if tokenizer_dir is None or not str(tokenizer_dir).strip():
        raise RuntimeError("TOKENIZER_LOAD_FAILED: tokenizer_dir is empty (fallback forbidden)")
    tok_path = Path(tokenizer_dir)
    if not tok_path.is_dir():
        raise RuntimeError(f"TOKENIZER_LOAD_FAILED: directory not found ({tok_path.name})")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            str(tok_path), local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:
        raise RuntimeError(f"TOKENIZER_LOAD_FAILED: {type(exc).__name__}") from exc
    if tok is None or not hasattr(tok, "encode"):
        raise RuntimeError("TOKENIZER_LOAD_FAILED: loaded object lacks .encode()")
    return tok


def recompute_t081_hard_qualification(
    lesson_rows: Sequence[Mapping[str, Any]],
    *,
    gold_answers_by_source: Mapping[str, str],
    tokenizer: Any,
    expected_qualified_lessons: Optional[int] = EXPECTED_QUALIFIED_LESSONS,
    expected_ge2_qualified_problems: Optional[int] = EXPECTED_GE2_QUALIFIED_PROBLEMS,
    select_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> tuple[set[tuple[str, int]], dict[str, Any]]:
    """Recompute T-081 9-item hard qualification via T-081's original ``select_r2_datasets``.

    Aborts immediately if ``tokenizer is None`` or if recomputed counts do not match
    expected (2,420 qualified lessons and 668 problems with >= 2 qualified lessons).
    """
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        raise RuntimeError("TOKENIZER_MISSING: valid original tokenizer is mandatory (char fallback forbidden)")

    if select_fn is None:
        from training.t081_rft_r2.filter_and_select import select_r2_datasets
        select_fn = select_r2_datasets

    sel = select_fn(
        lesson_rows,
        seed=42,
        gold_answers_by_source=gold_answers_by_source,
        tokenizer=tokenizer,
    )
    qual_rows = sel["hard_qualified_rows"]
    qual_keys: set[tuple[str, int]] = set()
    qual_counts_by_sid: Counter[str] = Counter()
    for r in qual_rows:
        sid = str(r["source_id"])
        didx = int(r["dialogue_idx"])
        key = (sid, didx)
        if key in qual_keys:
            raise ValueError("DUPLICATE_QUALIFIED_KEY: duplicate (source_id, dialogue_idx)")
        qual_keys.add(key)
        qual_counts_by_sid[sid] += 1

    n_qual_lessons = len(qual_keys)
    n_qual_problems = len(qual_counts_by_sid)
    n_ge2_qual_problems = sum(1 for c in qual_counts_by_sid.values() if c >= 2)

    recheck = {
        "n_total_lessons": len(lesson_rows),
        "n_hard_qualified_lessons": n_qual_lessons,
        "n_hard_qualified_problems": n_qual_problems,
        "n_ge2_qualified_problems_pre_dedup": n_ge2_qual_problems,
        "expected_qualified_lessons": expected_qualified_lessons,
        "expected_ge2_qualified_problems": expected_ge2_qualified_problems,
        "counts_matched": True,
        "check_pass_counts": dict(sel.get("summary", {}).get("check_pass_counts", {})),
    }

    mismatches: list[str] = []
    if expected_qualified_lessons is not None and n_qual_lessons != int(expected_qualified_lessons):
        mismatches.append(
            f"qualified_lessons={n_qual_lessons} != expected {int(expected_qualified_lessons)}"
        )
    if expected_ge2_qualified_problems is not None and n_ge2_qual_problems != int(expected_ge2_qualified_problems):
        mismatches.append(
            f"ge2_qualified_problems={n_ge2_qual_problems} != expected {int(expected_ge2_qualified_problems)}"
        )
    if mismatches:
        recheck["counts_matched"] = False
        raise RuntimeError("COUNT_MISMATCH_ABORT: " + "; ".join(mismatches))

    return qual_keys, recheck


# ------------------------------------------------------------------ Chunk extraction & integrity
def _parse_binary_chunk(raw: Any, *, expected_len: int = 8) -> list[int]:
    if not isinstance(raw, list) or len(raw) != int(expected_len):
        raise ValueError(
            f"INVALID_CHUNK_LEN: expected list of length {expected_len}, got {type(raw).__name__} len={len(raw) if isinstance(raw, list) else -1}"
        )
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            out.append(1 if item else 0)
        elif isinstance(item, int) and item in (0, 1):
            out.append(item)
        else:
            raise ValueError(f"INVALID_CHUNK_VALUE: non-binary attempt value type={type(item).__name__}")
    return out


def extract_lesson_chunk_rates(
    rec: Mapping[str, Any],
    *,
    expected_source_id: str,
    required_vids: Sequence[str],
    expected_chunk_len: int = 8,
) -> dict[str, tuple[float, float]]:
    """Extract ``{vid: (rate_a, rate_b)}`` with strict integrity checks (no cross-problem or chunk mix)."""
    rec_sid = str(rec.get("source_id") or "")
    if rec_sid != str(expected_source_id):
        raise ValueError("CROSS_PROBLEM_MISMATCH: lesson source_id does not match problem source_id")

    chunks = rec.get("posttest_chunks")
    if not isinstance(chunks, Mapping) or not chunks:
        raise ValueError("MISSING_POSTTEST_CHUNKS: lesson lacks posttest_chunks mapping")

    rates: dict[str, tuple[float, float]] = {}
    for vid in required_vids:
        obj = chunks.get(vid)
        if not isinstance(obj, Mapping):
            raise ValueError("MISSING_VARIANT_CHUNKS: kept variant absent from lesson posttest_chunks")
        if "chunk_a" not in obj or "chunk_b" not in obj:
            raise ValueError("MISSING_CHUNK_A_OR_B: variant lacks explicit chunk_a or chunk_b")
        if obj["chunk_a"] is obj["chunk_b"]:
            raise ValueError("CHUNK_ALIAS_ERROR: chunk_a and chunk_b reference identical list object")
        ca = _parse_binary_chunk(obj["chunk_a"], expected_len=expected_chunk_len)
        cb = _parse_binary_chunk(obj["chunk_b"], expected_len=expected_chunk_len)
        rates[vid] = (sum(ca) / len(ca), sum(cb) / len(cb))
    return rates


# ------------------------------------------------------------------ Selection & bootstrap math
def _select_and_eval_one_dir(
    sel_scores: Sequence[float],
    eval_scores: Sequence[float],
    *,
    sel_chunk_tag: str,
    eval_chunk_tag: str,
) -> tuple[float, bool, bool]:
    """Compute advantage = mean(eval[argmax(sel)]) - mean(eval).

    Enforces ``sel_chunk_tag != eval_chunk_tag`` so the same chunk can never be used
    for both selection and evaluation.
    Returns ``(adv, is_tie, is_all_equal)``.
    """
    if sel_chunk_tag == eval_chunk_tag:
        raise ValueError("CHUNK_BLEED_ERROR: selection and evaluation must use opposite chunks")
    n = len(sel_scores)
    if n < 2 or len(eval_scores) != n:
        raise ValueError("INVALID_GROUP_SIZE: need >= 2 lessons with matching score lengths")

    max_s = max(sel_scores)
    min_s = min(sel_scores)
    if max_s == min_s:
        return 0.0, True, True

    top_idx = [i for i, v in enumerate(sel_scores) if v == max_s]
    is_tie = len(top_idx) > 1
    eval_mean = sum(eval_scores) / n
    top_eval_mean = sum(eval_scores[i] for i in top_idx) / len(top_idx)
    return top_eval_mean - eval_mean, is_tie, False


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Problem-level cluster bootstrap (10,000 resamples, seed=42) for mean & 95% percentile CI."""
    n = len(values)
    if n == 0:
        return {"n_problems": 0, "mean": None, "ci95": None}
    mean_v = sum(values) / n
    if n < 2 or n_boot <= 0:
        return {"n_problems": n, "mean": round(mean_v, 4), "ci95": None}
    rng = random.Random(int(seed))
    boot_means: list[float] = []
    for _ in range(int(n_boot)):
        s = 0.0
        for _j in range(n):
            s += values[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    lo = _percentile(boot_means, 2.5)
    hi = _percentile(boot_means, 97.5)
    return {
        "n_problems": n,
        "mean": round(mean_v, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def _read_cross_verdict(ci95: Optional[Sequence[float]], *, sample_gate_ok: bool) -> str:
    if not sample_gate_ok or ci95 is None:
        return "只作描述，不下结论"
    lo, hi = float(ci95[0]), float(ci95[1])
    if lo > 0.0:
        return "挑课信号能换到同题的另一道作业"
    if hi < 0.0:
        return "换作业后反而更差"
    return "未定"


def _read_drop_verdict(ci95: Optional[Sequence[float]], *, sample_gate_ok: bool) -> str:
    if not sample_gate_ok or ci95 is None:
        return "只作描述，不下结论"
    lo = float(ci95[0])
    if lo > 0.0:
        return "换作业后会缩水"
    return "未定"


def evaluate_scope(
    problems_by_sid: Mapping[str, Mapping[str, Any]],
    kept_variants_by_sid: Mapping[str, Sequence[Mapping[str, Any]]],
    lessons_by_sid: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    scope_name: str,
    n_boot: int = 10000,
    seed: int = 42,
    expected_chunk_len: int = 8,
) -> dict[str, Any]:
    """Compute cross-variant adv, same-variant adv, and drop for one scope (qualified or all)."""
    categories = ("all_pairs", "self_to_author", "author_to_self", "self_to_self", "author_to_author")
    prob_cross: dict[str, list[float]] = {c: [] for c in categories}
    prob_same: dict[str, list[float]] = {c: [] for c in categories}
    prob_drop: dict[str, list[float]] = {c: [] for c in categories}
    pair_counts: Counter[str] = Counter()

    excluded_lt2_variants = 0
    excluded_lt2_lessons = 0
    n_valid_problems = 0
    n_valid_lessons_used = 0

    sel_eval_total = 0
    sel_cross_ties = 0
    sel_cross_all_eq = 0
    sel_same_ties = 0
    sel_same_all_eq = 0

    block_total = 0
    block_full = 0
    block_zero = 0

    for sid in sorted(problems_by_sid.keys()):
        kept_vars = list(kept_variants_by_sid.get(sid) or ())
        if len(kept_vars) < 2:
            excluded_lt2_variants += 1
            continue
        lessons = list(lessons_by_sid.get(sid) or ())
        if len(lessons) < 2:
            excluded_lt2_lessons += 1
            continue

        lessons.sort(key=lambda r: int(r.get("dialogue_idx", -1)))
        didxs = [int(r.get("dialogue_idx", -1)) for r in lessons]
        if len(set(didxs)) != len(didxs):
            raise ValueError("DUPLICATE_DIALOGUE_IDX: duplicate dialogue_idx within problem")

        vids = [str(v["variant_id"]) for v in kept_vars]
        origins = {str(v["variant_id"]): variant_origin_label(v) for v in kept_vars}

        lesson_rates = [
            extract_lesson_chunk_rates(
                r,
                expected_source_id=sid,
                required_vids=vids,
                expected_chunk_len=expected_chunk_len,
            )
            for r in lessons
        ]

        n_valid_problems += 1
        n_valid_lessons_used += len(lessons)

        for lr in lesson_rates:
            for vid in vids:
                ra, rb = lr[vid]
                for rate in (ra, rb):
                    block_total += 1
                    if rate == 1.0:
                        block_full += 1
                    elif rate == 0.0:
                        block_zero += 1

        vec_a = {vid: [lr[vid][0] for lr in lesson_rates] for vid in vids}
        vec_b = {vid: [lr[vid][1] for lr in lesson_rates] for vid in vids}

        by_cat_cross: dict[str, list[float]] = defaultdict(list)
        by_cat_same: dict[str, list[float]] = defaultdict(list)
        by_cat_drop: dict[str, list[float]] = defaultdict(list)

        for va in vids:
            for vb in vids:
                if va == vb:
                    continue
                c1, c1_tie, c1_eq = _select_and_eval_one_dir(
                    vec_a[va], vec_b[vb], sel_chunk_tag="a", eval_chunk_tag="b"
                )
                s1, s1_tie, s1_eq = _select_and_eval_one_dir(
                    vec_a[vb], vec_b[vb], sel_chunk_tag="a", eval_chunk_tag="b"
                )
                c2, c2_tie, c2_eq = _select_and_eval_one_dir(
                    vec_b[va], vec_a[vb], sel_chunk_tag="b", eval_chunk_tag="a"
                )
                s2, s2_tie, s2_eq = _select_and_eval_one_dir(
                    vec_b[vb], vec_a[vb], sel_chunk_tag="b", eval_chunk_tag="a"
                )

                sel_eval_total += 2
                sel_cross_ties += int(c1_tie) + int(c2_tie)
                sel_cross_all_eq += int(c1_eq) + int(c2_eq)
                sel_same_ties += int(s1_tie) + int(s2_tie)
                sel_same_all_eq += int(s1_eq) + int(s2_eq)

                cross_pp = 0.5 * (c1 + c2) * 100.0
                same_pp = 0.5 * (s1 + s2) * 100.0
                drop_pp = same_pp - cross_pp

                cat = f"{origins[va]}_to_{origins[vb]}"
                for target_cat in ("all_pairs", cat):
                    by_cat_cross[target_cat].append(cross_pp)
                    by_cat_same[target_cat].append(same_pp)
                    by_cat_drop[target_cat].append(drop_pp)
                    pair_counts[target_cat] += 1

        for cat in categories:
            if by_cat_cross[cat]:
                prob_cross[cat].append(sum(by_cat_cross[cat]) / len(by_cat_cross[cat]))
                prob_same[cat].append(sum(by_cat_same[cat]) / len(by_cat_same[cat]))
                prob_drop[cat].append(sum(by_cat_drop[cat]) / len(by_cat_drop[cat]))

    sample_gate_ok = bool(n_valid_problems >= MIN_PROBLEMS_FOR_CONCLUSION)
    metrics_by_cat: dict[str, Any] = {}
    for cat in categories:
        n_p = len(prob_cross[cat])
        c_res = bootstrap_mean_ci(prob_cross[cat], n_boot=n_boot, seed=seed)
        s_res = bootstrap_mean_ci(prob_same[cat], n_boot=n_boot, seed=seed)
        d_res = bootstrap_mean_ci(prob_drop[cat], n_boot=n_boot, seed=seed)
        retention_desc = None
        if c_res["mean"] is not None and s_res["mean"] is not None and s_res["mean"] > 0.0:
            retention_desc = round(c_res["mean"] / s_res["mean"], 4)
        metrics_by_cat[cat] = {
            "n_problems": n_p,
            "n_ordered_pairs": int(pair_counts[cat]),
            "cross_adv_pp": c_res["mean"],
            "cross_adv_ci95_pp": c_res["ci95"],
            "same_adv_pp": s_res["mean"],
            "same_adv_ci95_pp": s_res["ci95"],
            "drop_pp": d_res["mean"],
            "drop_ci95_pp": d_res["ci95"],
            "retention_ratio_descriptive": retention_desc,
            "cross_verdict": _read_cross_verdict(c_res["ci95"], sample_gate_ok=sample_gate_ok)
            if cat == "all_pairs"
            else None,
            "drop_verdict": _read_drop_verdict(d_res["ci95"], sample_gate_ok=sample_gate_ok)
            if cat == "all_pairs"
            else None,
        }

    return {
        "scope": scope_name,
        "n_valid_problems": n_valid_problems,
        "n_valid_lessons": n_valid_lessons_used,
        "excluded_lt2_variants": excluded_lt2_variants,
        "excluded_lt2_lessons": excluded_lt2_lessons,
        "sample_size_gate_ge_300": sample_gate_ok,
        "diagnostics": {
            "selection_evals": sel_eval_total,
            "cross_tie_rate": round(sel_cross_ties / sel_eval_total, 4) if sel_eval_total else 0.0,
            "cross_all_equal_rate": round(sel_cross_all_eq / sel_eval_total, 4) if sel_eval_total else 0.0,
            "same_tie_rate": round(sel_same_ties / sel_eval_total, 4) if sel_eval_total else 0.0,
            "same_all_equal_rate": round(sel_same_all_eq / sel_eval_total, 4) if sel_eval_total else 0.0,
            "variant_chunk_blocks_total": block_total,
            "full_score_block_rate": round(block_full / block_total, 4) if block_total else 0.0,
            "zero_score_block_rate": round(block_zero / block_total, 4) if block_total else 0.0,
        },
        "categories": metrics_by_cat,
    }


def run_cross_homework_evaluation(
    *,
    problem_rows: Sequence[Mapping[str, Any]],
    lesson_rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    expected_total_problems: Optional[int] = EXPECTED_TOTAL_PROBLEMS,
    expected_total_lessons: Optional[int] = EXPECTED_TOTAL_LESSONS,
    expected_qualified_lessons: Optional[int] = EXPECTED_QUALIFIED_LESSONS,
    expected_ge2_qualified_problems: Optional[int] = EXPECTED_GE2_QUALIFIED_PROBLEMS,
    n_boot: int = 10000,
    seed: int = 42,
    expected_chunk_len: int = 8,
    select_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """End-to-end read-only cross-homework validation pipeline."""
    problems_by_sid: dict[str, Mapping[str, Any]] = {}
    gold_answers: dict[str, str] = {}
    for p in problem_rows:
        sid = str(p.get("source_id") or "").strip()
        if not sid:
            raise ValueError("PROBLEM_MISSING_SOURCE_ID")
        if sid in problems_by_sid:
            raise ValueError("DUPLICATE_PROBLEM_SOURCE_ID")
        problems_by_sid[sid] = p
        gold_answers[sid] = str(p.get("answer") or p.get("gold_answer") or "")

    if expected_total_problems is not None and len(problems_by_sid) != int(expected_total_problems):
        raise RuntimeError(
            f"PROBLEM_COUNT_MISMATCH: got {len(problems_by_sid)}, expected {int(expected_total_problems)}"
        )
    if expected_total_lessons is not None and len(lesson_rows) != int(expected_total_lessons):
        raise RuntimeError(
            f"LESSON_COUNT_MISMATCH: got {len(lesson_rows)}, expected {int(expected_total_lessons)}"
        )

    lessons_all_by_sid: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in lesson_rows:
        sid = str(rec.get("source_id") or "").strip()
        if sid not in problems_by_sid:
            raise ValueError("CROSS_PROBLEM_MISMATCH: lesson references unknown source_id")
        lessons_all_by_sid[sid].append(rec)

    # Step 1: Recompute T-081 9-item hard qualification with original function + real tokenizer
    qual_keys, qual_recheck = recompute_t081_hard_qualification(
        lesson_rows,
        gold_answers_by_source=gold_answers,
        tokenizer=tokenizer,
        expected_qualified_lessons=expected_qualified_lessons,
        expected_ge2_qualified_problems=expected_ge2_qualified_problems,
        select_fn=select_fn,
    )

    lessons_qual_by_sid: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sid, rows in lessons_all_by_sid.items():
        for rec in rows:
            if (sid, int(rec["dialogue_idx"])) in qual_keys:
                lessons_qual_by_sid[sid].append(rec)

    # Step 2: Deduplicate variants per problem (T-069 3 rules; never looks at scores)
    kept_variants_by_sid: dict[str, list[dict[str, Any]]] = {}
    dedup_totals: Counter[str] = Counter()
    origin_before: Counter[str] = Counter()
    origin_after: Counter[str] = Counter()
    probs_lt2_variants = 0

    for sid in sorted(problems_by_sid.keys()):
        prob = problems_by_sid[sid]
        raw_vars = list(prob.get("variants") or ())
        for v in raw_vars:
            origin_before[variant_origin_label(v)] += 1
        kept, st = deduplicate_problem_variants(str(prob.get("problem") or ""), raw_vars)
        kept_variants_by_sid[sid] = kept
        for k, v in st.items():
            dedup_totals[k] += int(v)
        for v in kept:
            origin_after[variant_origin_label(v)] += 1
        if len(kept) < 2:
            probs_lt2_variants += 1

    dedup_summary = {
        **dict(sorted(dedup_totals.items())),
        "problems_lt2_variants_after_dedup": probs_lt2_variants,
        "problems_ge2_variants_after_dedup": len(problems_by_sid) - probs_lt2_variants,
        "origin_before": dict(sorted(origin_before.items())),
        "origin_after": dict(sorted(origin_after.items())),
    }

    # Step 3: Evaluate both scopes (qualified primary, all secondary)
    qual_scope = evaluate_scope(
        problems_by_sid,
        kept_variants_by_sid,
        lessons_qual_by_sid,
        scope_name="qualified",
        n_boot=n_boot,
        seed=seed,
        expected_chunk_len=expected_chunk_len,
    )
    all_scope = evaluate_scope(
        problems_by_sid,
        kept_variants_by_sid,
        lessons_all_by_sid,
        scope_name="all",
        n_boot=n_boot,
        seed=seed,
        expected_chunk_len=expected_chunk_len,
    )

    return {
        "status": "CROSS_HW_EVAL_OK",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "chunk_independence_note": "chunk_a and chunk_b had no explicit seeds in T-081 Stage 1; independence unverified",
        "bootstrap": {"n_boot": int(n_boot), "seed": int(seed)},
        "qualification_recheck": qual_recheck,
        "dedup": dedup_summary,
        "qualified": qual_scope,
        "all": all_scope,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="T-074 Inbox #9 & #11 cross-homework validation (read-only CPU, zero prose output)"
    )
    ap.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    assert_safe_input_path(args.backup_dir)
    assert_safe_input_path(args.tokenizer_dir)

    prob_path = args.backup_dir / "stage1_train_problems.jsonl"
    lesson_path = args.backup_dir / "transcripts" / "a7_r2_rollouts.jsonl"
    if not prob_path.is_file() or not lesson_path.is_file():
        print("status: CROSS_HW_MISSING_INPUT")
        print("rc: 2")
        print("calls: 0")
        print("failures: 1")
        return 2

    try:
        tokenizer = load_original_tokenizer(args.tokenizer_dir)
        problem_rows = _read_jsonl(prob_path)
        lesson_rows = _read_jsonl(lesson_path)
        res = run_cross_homework_evaluation(
            problem_rows=problem_rows,
            lesson_rows=lesson_rows,
            tokenizer=tokenizer,
            n_boot=int(args.n_boot),
            seed=int(args.seed),
        )
    except Exception as exc:
        safe_msg = str(exc).replace("\n", " ")[:220]
        print("status: CROSS_HW_EVAL_ABORT")
        print("rc: 2")
        print("calls: 0")
        print("failures: 1")
        print(f"error: {type(exc).__name__}: {safe_msg}")
        return 2

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))
    q_all = res["qualified"]["categories"]["all_pairs"]
    a_all = res["all"]["categories"]["all_pairs"]
    print("status: CROSS_HW_EVAL_OK")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"recheck_qualified_lessons: {res['qualification_recheck']['n_hard_qualified_lessons']}")
    print(f"recheck_ge2_qualified_problems: {res['qualification_recheck']['n_ge2_qualified_problems_pre_dedup']}")
    print(f"qualified_valid_problems: {res['qualified']['n_valid_problems']}")
    print(f"qualified_cross_adv_pp: {q_all['cross_adv_pp']} {q_all['cross_adv_ci95_pp']}")
    print(f"qualified_same_adv_pp: {q_all['same_adv_pp']} {q_all['same_adv_ci95_pp']}")
    print(f"qualified_drop_pp: {q_all['drop_pp']} {q_all['drop_ci95_pp']}")
    print(f"all_valid_problems: {res['all']['n_valid_problems']}")
    print(f"all_cross_adv_pp: {a_all['cross_adv_pp']} {a_all['cross_adv_ci95_pp']}")
    print(f"all_drop_pp: {a_all['drop_pp']} {a_all['drop_ci95_pp']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
