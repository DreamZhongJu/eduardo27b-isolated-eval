"""Data loading, T-023 verification, and anti-leakage deduplication for T-044.

Privacy guarantee: NEVER prints or writes problem text, answers, or transcripts.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.headroom_test.author_overlap import normalize_problem_text
from training.routeA2_train.prepare_parquet import (
    DEFAULT_T026_TRAIN_PARQUET,
    DEFAULT_T026_VAL_PARQUET,
    EXPECTED_T026_TRAIN_PARQUET_SHA256,
    EXPECTED_T026_VAL_PARQUET_SHA256,
    B_TOLERANCE,
    expected_b_from_n_correct,
    load_t023_n_correct_map,
)
from training.routeA_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    EXPECTED_T023_JSONL_SHA256,
    sha256_file,
)


def char_5grams(text: str) -> set[str]:
    """Return set of character 5-grams over T-023-normalized problem text."""
    norm = normalize_problem_text(text)
    if len(norm) < 5:
        return {norm} if norm else set()
    return {norm[i : i + 5] for i in range(len(norm) - 4)}


def char_5gram_jaccard(text_a: str, text_b: str) -> float:
    """Compute character 5-gram Jaccard similarity on normalized problem texts."""
    norm_a = normalize_problem_text(text_a)
    norm_b = normalize_problem_text(text_b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    ga = char_5grams(norm_a)
    gb = char_5grams(norm_b)
    if not ga or not gb:
        return 0.0
    inter = len(ga & gb)
    if inter == 0:
        return 0.0
    union = len(ga) + len(gb) - inter
    return inter / float(union)


def load_train_pool_with_t023(
    train_parquet: Path = DEFAULT_T026_TRAIN_PARQUET,
    t023_jsonl: Path = DEFAULT_T023_JSONL,
    *,
    verify_sha256: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the 1,895 training problems and attach verified T-023 pre-test counts."""
    import pandas as pd

    if verify_sha256:
        tr_sha = sha256_file(train_parquet)
        if tr_sha != EXPECTED_T026_TRAIN_PARQUET_SHA256:
            raise ValueError(
                f"train.parquet SHA-256 mismatch: got {tr_sha}, expected {EXPECTED_T026_TRAIN_PARQUET_SHA256}"
            )
        t23_sha = sha256_file(t023_jsonl)
        if t23_sha != EXPECTED_T023_JSONL_SHA256:
            raise ValueError(
                f"T-023 JSONL SHA-256 mismatch: got {t23_sha}, expected {EXPECTED_T023_JSONL_SHA256}"
            )

    n_correct_map = load_t023_n_correct_map(t023_jsonl)
    df = pd.read_parquet(train_parquet)
    rows: list[dict[str, Any]] = []
    seen_sids: set[str] = set()

    for idx in range(len(df)):
        ei_raw = df.iloc[idx]["extra_info"]
        ei = dict(ei_raw) if isinstance(ei_raw, dict) else json.loads(str(ei_raw))
        sid = str(ei.get("source_id") or "")
        if not sid:
            raise ValueError(f"train.parquet row {idx} missing source_id")
        if sid in seen_sids:
            raise ValueError(f"Duplicate train source_id: {sid}")
        seen_sids.add(sid)

        raw_vars = ei.get("variants")
        variants = json.loads(raw_vars) if isinstance(raw_vars, str) else list(raw_vars or [])
        if not variants:
            raise ValueError(f"train.parquet row {idx} ({sid}) has empty variants")

        norm_vars: list[dict[str, Any]] = []
        for v in variants:
            vc = dict(v)
            vid = str(vc.get("variant_id") or "")
            key = (sid, vid)
            if key not in n_correct_map:
                raise ValueError(f"Missing T-023 pre-test entry for {key}")
            n_t023 = int(n_correct_map[key])
            if vc.get("n_correct_hybrid") is not None and int(vc["n_correct_hybrid"]) != n_t023:
                raise ValueError(f"n_correct_hybrid mismatch for {key}")
            b_existing = float(vc["b"])
            b_expected = expected_b_from_n_correct(n_t023)
            if abs(b_existing - b_expected) > B_TOLERANCE:
                raise ValueError(f"b mismatch for {key}: {b_existing} vs {b_expected}")
            vc["n_correct_hybrid"] = n_t023
            vc["p_pre"] = n_t023 / 16.0
            norm_vars.append(vc)

        rows.append(
            {
                "row_idx": idx,
                "source_id": sid,
                "problem": str(ei["problem"]),
                "answer": str(ei["answer"]),
                "variants": norm_vars,
            }
        )

    meta = {
        "train_parquet": str(train_parquet),
        "t023_jsonl": str(t023_jsonl),
        "total_train_rows": len(rows),
    }
    return rows, meta


def sample_clean_train_problems(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    *,
    n_samples: int = 800,
    seed: int = 42,
    jaccard_threshold: float = 0.8,
    excluded_source_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample ``n_samples`` train problems without replacement while filtering dev & excluded overlap.

    Anti-leakage check 1:
      - Pre-excludes any train problem whose ``source_id`` is in ``excluded_source_ids`` (e.g. T-041).
      - Rejects any train problem whose ``source_id`` appears in ``dev_rows``.
      - Rejects any train problem with normalized exact match or character 5-gram
        Jaccard >= ``jaccard_threshold`` against any problem in ``dev_rows``.
      - Replaces rejected items sequentially from the same seeded permutation.
      - Asserts zero ID overlap and max Jaccard < ``jaccard_threshold`` in final set.
    """
    excl_ids = {str(x) for x in (excluded_source_ids or set())}
    filtered_pool = [dict(r) for r in train_rows if str(r["source_id"]) not in excl_ids]
    excluded_pre_count = len(train_rows) - len(filtered_pool)

    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if len(filtered_pool) < n_samples:
        raise ValueError(f"Insufficient train rows ({len(filtered_pool)}) for n_samples={n_samples}")

    dev_ids = {str(r["source_id"]) for r in dev_rows}
    dev_norms: list[str] = []
    dev_grams: list[set[str]] = []
    for dr in dev_rows:
        norm = normalize_problem_text(str(dr["problem"]))
        dev_norms.append(norm)
        dev_grams.append(char_5grams(norm))

    def _check_candidate(tr: Mapping[str, Any]) -> tuple[bool, str, float]:
        sid = str(tr["source_id"])
        if sid in dev_ids:
            return True, "id_overlap", 1.0
        t_norm = normalize_problem_text(str(tr["problem"]))
        t_grams = char_5grams(t_norm)
        max_jacc = 0.0
        for d_norm, d_grams in zip(dev_norms, dev_grams):
            if t_norm and t_norm == d_norm:
                return True, "exact_norm", 1.0
            if t_grams and d_grams:
                inter = len(t_grams & d_grams)
                if inter > 0:
                    j = inter / float(len(t_grams) + len(d_grams) - inter)
                    if j > max_jacc:
                        max_jacc = j
                    if j >= jaccard_threshold:
                        return True, "near_dup_jaccard", j
        return False, "clean", max_jacc

    rng = random.Random(seed)
    perm = [dict(r) for r in rng.sample(filtered_pool, len(filtered_pool))]

    selected: list[dict[str, Any]] = []
    removed_initial_id = 0
    removed_initial_neardup = 0
    removed_refill_id = 0
    removed_refill_neardup = 0
    max_kept_jaccard = 0.0

    for idx, cand in enumerate(perm):
        is_init = idx < n_samples
        flagged, reason, jacc = _check_candidate(cand)
        if flagged:
            if is_init:
                if reason == "id_overlap":
                    removed_initial_id += 1
                else:
                    removed_initial_neardup += 1
            else:
                if reason == "id_overlap":
                    removed_refill_id += 1
                else:
                    removed_refill_neardup += 1
            continue
        if len(selected) < n_samples:
            selected.append(cand)
            if jacc > max_kept_jaccard:
                max_kept_jaccard = jacc
        if idx >= n_samples - 1 and len(selected) >= n_samples:
            break

    if len(selected) < n_samples:
        raise RuntimeError(
            f"Only {len(selected)} clean train problems remained after filtering dev overlap (needed {n_samples})"
        )

    assert_clean_train_dev_split(selected, dev_rows, jaccard_threshold=jaccard_threshold)

    stats = {
        "seed": int(seed),
        "requested_samples": int(n_samples),
        "train_pool_size": len(train_rows),
        "excluded_pre_count": excluded_pre_count,
        "dev_pool_size": len(dev_rows),
        "jaccard_threshold": float(jaccard_threshold),
        "initial_removed_id_overlap": removed_initial_id,
        "initial_removed_near_dup": removed_initial_neardup,
        "initial_removed_total": removed_initial_id + removed_initial_neardup,
        "refill_removed_id_overlap": removed_refill_id,
        "refill_removed_near_dup": removed_refill_neardup,
        "replacements_drawn": removed_initial_id + removed_initial_neardup,
        "total_removed_scanned": (
            removed_initial_id + removed_initial_neardup + removed_refill_id + removed_refill_neardup
        ),
        "final_selected_count": len(selected),
        "final_id_overlap_count": 0,
        "final_near_dup_count": 0,
        "max_kept_jaccard": float(max_kept_jaccard),
    }
    return selected, stats


def assert_clean_train_dev_split(
    selected_train: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    *,
    jaccard_threshold: float = 0.8,
) -> None:
    """Hard anti-leakage assertion between selected training rows and dev rows."""
    train_ids = [str(r["source_id"]) for r in selected_train]
    if len(set(train_ids)) != len(train_ids):
        raise AssertionError("Duplicate source_id in selected_train")
    dev_ids = {str(r["source_id"]) for r in dev_rows}
    id_overlap = set(train_ids) & dev_ids
    if id_overlap:
        raise AssertionError(
            f"Anti-leakage violation: {len(id_overlap)} source_id(s) overlap with dev"
        )

    dev_norms = [normalize_problem_text(str(r["problem"])) for r in dev_rows]
    dev_grams = [char_5grams(dn) for dn in dev_norms]
    for tr in selected_train:
        t_norm = normalize_problem_text(str(tr["problem"]))
        t_grams = char_5grams(t_norm)
        for dn, dg in zip(dev_norms, dev_grams):
            if t_norm and t_norm == dn:
                raise AssertionError(
                    f"Anti-leakage violation: exact normalized match for source_id={tr['source_id']}"
                )
            if t_grams and dg:
                inter = len(t_grams & dg)
                if inter > 0:
                    j = inter / float(len(t_grams) + len(dg) - inter)
                    if j >= jaccard_threshold:
                        raise AssertionError(
                            f"Anti-leakage violation: 5-gram Jaccard {j:.4f} >= {jaccard_threshold} "
                            f"for source_id={tr['source_id']}"
                        )
