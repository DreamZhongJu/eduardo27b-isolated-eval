"""Clean training pool loading, T-041 exclusion, Dev-100 zero-overlap guard, and stratified sampling.

Strict anti-leakage (T-052 Redline #1):
  1. Hard path guard rejects any test-set path (t021_bundle, author494_eval,
     t049_test_sw_v1, self_built_499, test.parquet).
  2. Automatically reads T-041 ``matched_ids_private.json`` and removes all
     ``D_our_train`` overlap IDs (6 problems -> 1,889 clean problems).
  3. Hard-asserts ZERO overlap between selected training problems and Dev-100
     ``val.parquet`` by ``source_id`` AND by 5-gram Jaccard >= 0.8.
  4. Never prints problem statements or answers; all private files written mode 0600.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.dataset_and_pretest import (
    DEFAULT_SOURCE_PRETEST_JSONL,
    EXPECTED_SOURCE_PRETEST_SHA256,
    load_source_pretest_map,
    load_t023_variant_meta_map,
)
from training.cs_bsp_t051.prompts_and_protocol import assert_no_forbidden_test_paths
from training.routeA_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    EXPECTED_T023_JSONL_SHA256,
)
from training.routeA2_train.prepare_parquet import (
    DEFAULT_T026_TRAIN_PARQUET,
    DEFAULT_T026_VAL_PARQUET,
    EXPECTED_T026_TRAIN_PARQUET_SHA256,
    EXPECTED_T026_VAL_PARQUET_SHA256,
)

DEFAULT_T041_MATCHED_IDS_JSON = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/"
    "t041_overlap_20261205_v1/matched_ids_private.json"
)
EXPECTED_T041_TRAIN_EXCLUDE_COUNT = 6


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_for_5gram(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    return s


def extract_5grams(text: str) -> set[str]:
    """Extract word 5-grams (falling back to char 5-grams for short strings)."""
    norm = _normalize_for_5gram(text)
    if not norm:
        return set()
    words = norm.split(" ")
    if len(words) >= 5:
        return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}
    if len(norm) >= 5:
        return {norm[i : i + 5] for i in range(len(norm) - 4)}
    return {norm}


def jaccard_5gram(text_a: str, text_b: str) -> float:
    sa = extract_5grams(text_a)
    sb = extract_5grams(text_b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return (inter / union) if union > 0 else 0.0


def load_t041_excluded_train_ids(
    matched_ids_path: Path = DEFAULT_T041_MATCHED_IDS_JSON,
    *,
    expected_count: Optional[int] = None,
    min_count: int = 1,
) -> set[str]:
    """Extract all ``D_our_train`` source_ids that matched any test set in T-041.

    Supports T-041 ``matched_ids_private.json`` schema:
      ``data[left_name]["D_our_train"][bucket] -> [{"matched_refs": [{"row_refs": [[rid, role], ...]}]}]``
    Also defensively handles flat ``D_our_all`` entries prefixed with ``"Dtr:"``.
    """
    assert_no_forbidden_test_paths([matched_ids_path])
    data = json.loads(matched_ids_path.read_text(encoding="utf-8"))
    excluded: set[str] = set()

    def _collect_from_hits(hits: Any, *, require_dtr_prefix: bool = False) -> None:
        if not isinstance(hits, list):
            return
        for h in hits:
            if not isinstance(h, Mapping):
                continue
            for ref in h.get("matched_refs") or []:
                if not isinstance(ref, Mapping):
                    continue
                for rr in ref.get("row_refs") or []:
                    if isinstance(rr, (list, tuple)) and rr:
                        rid = str(rr[0])
                    elif isinstance(rr, str):
                        rid = rr
                    else:
                        continue
                    if require_dtr_prefix:
                        if rid.startswith("Dtr:"):
                            excluded.add(rid[4:])
                    else:
                        if rid.startswith("Dtr:"):
                            excluded.add(rid[4:])
                        else:
                            excluded.add(rid)

    if isinstance(data, Mapping):
        for left_name in ("selfbuilt", "author494"):
            left_block = data.get(left_name)
            if not isinstance(left_block, Mapping):
                continue
            d_train = left_block.get("D_our_train")
            if isinstance(d_train, Mapping):
                for bucket in ("orig", "variant_all"):
                    _collect_from_hits(d_train.get(bucket), require_dtr_prefix=False)
            d_all = left_block.get("D_our_all")
            if isinstance(d_all, Mapping):
                for bucket in ("orig", "variant_all"):
                    _collect_from_hits(d_all.get(bucket), require_dtr_prefix=True)

    if len(excluded) < int(min_count):
        raise ValueError(
            f"Expected at least {min_count} excluded train IDs from T-041 matched_ids_private.json, "
            f"got {len(excluded)}"
        )
    if expected_count is not None and len(excluded) != int(expected_count):
        raise ValueError(
            f"Expected {expected_count} excluded train IDs from T-041 matched_ids_private.json, "
            f"got {len(excluded)}"
        )
    return excluded


def filter_val_overlaps(
    train_problems: Sequence[Mapping[str, Any]],
    val_problems: Sequence[Mapping[str, Any]],
    *,
    jaccard_threshold: float = 0.8,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove any training problems colliding with val by source_id or 5-gram Jaccard >= threshold."""
    val_ids = {str(v["source_id"]) for v in val_problems}
    val_grams = [(str(v["source_id"]), extract_5grams(str(v["problem"]))) for v in val_problems]

    kept: list[dict[str, Any]] = []
    dropped_id = 0
    dropped_ngram = 0
    for tp in train_problems:
        tsid = str(tp["source_id"])
        if tsid in val_ids:
            dropped_id += 1
            continue
        tg = extract_5grams(str(tp["problem"]))
        hit_ngram = False
        if tg:
            for _vsid, vg in val_grams:
                if not vg:
                    continue
                inter = len(tg & vg)
                if inter > 0 and (inter / len(tg | vg)) >= jaccard_threshold:
                    hit_ngram = True
                    break
        if hit_ngram:
            dropped_ngram += 1
            continue
        kept.append(dict(tp))
    return kept, {"dropped_val_id": dropped_id, "dropped_val_ngram": dropped_ngram}


def assert_zero_overlap_with_val(
    train_problems: Sequence[Mapping[str, Any]],
    val_problems: Sequence[Mapping[str, Any]],
    *,
    jaccard_threshold: float = 0.8,
) -> dict[str, Any]:
    """Hard-assert zero source_id overlap and zero 5-gram Jaccard >= threshold overlap."""
    val_ids = {str(v["source_id"]) for v in val_problems}
    val_grams = [(str(v["source_id"]), extract_5grams(str(v["problem"]))) for v in val_problems]

    id_collisions: list[str] = []
    ngram_collisions: list[tuple[str, str, float]] = []

    for tp in train_problems:
        tsid = str(tp["source_id"])
        if tsid in val_ids:
            id_collisions.append(tsid)
            continue
        tg = extract_5grams(str(tp["problem"]))
        if not tg:
            continue
        for vsid, vg in val_grams:
            if not vg:
                continue
            inter = len(tg & vg)
            if inter == 0:
                continue
            j = inter / len(tg | vg)
            if j >= jaccard_threshold:
                ngram_collisions.append((tsid, vsid, round(j, 6)))
                break

    if id_collisions or ngram_collisions:
        raise AssertionError(
            f"Train/Val overlap detected! id_collisions={len(id_collisions)} "
            f"ngram_collisions={len(ngram_collisions)} (threshold={jaccard_threshold})"
        )
    return {
        "train_count": len(train_problems),
        "val_count": len(val_problems),
        "id_collisions": 0,
        "ngram_collisions": 0,
        "jaccard_threshold": jaccard_threshold,
    }


def _parse_extra_info(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def load_parquet_problems(
    parquet_path: Path,
    *,
    expected_sha256: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Load problems from a T-026 train/val parquet with SHA-256 and path-guard checks."""
    assert_no_forbidden_test_paths([parquet_path])
    if expected_sha256:
        actual = _sha256_file(parquet_path)
        if actual != expected_sha256.strip().lower():
            raise ValueError(
                f"Parquet SHA-256 mismatch for {parquet_path.name}: {actual} != {expected_sha256}"
            )
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    out: list[dict[str, Any]] = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        ei = _parse_extra_info(row["extra_info"]) if "extra_info" in df.columns else {}
        sid = str(ei.get("source_id") if ei.get("source_id") is not None else idx)
        prob = str(ei.get("problem") if ei.get("problem") is not None else row.get("problem", ""))
        ans = str(ei.get("answer") if ei.get("answer") is not None else row.get("answer", ""))
        variants_raw = ei.get("variants") or []
        if isinstance(variants_raw, str):
            try:
                variants_raw = json.loads(variants_raw)
            except Exception:
                variants_raw = []
        variants: list[dict[str, Any]] = []
        for vi, v in enumerate(variants_raw):
            if not isinstance(v, Mapping):
                continue
            variants.append(
                {
                    "variant_id": str(v.get("variant_id", f"v{vi}")),
                    "problem": str(v.get("problem", "")),
                    "answer": str(v.get("answer", "")),
                    "n_correct_hybrid": v.get("n_correct_hybrid"),
                    "n_scored": int(v.get("n_scored", 16)),
                    "p_pre": v.get("p_pre"),
                }
            )
        out.append(
            {
                "source_id": sid,
                "problem": prob,
                "answer": ans,
                "variants": variants,
            }
        )
    return out


def load_clean_train_pool(
    *,
    train_parquet: Path = DEFAULT_T026_TRAIN_PARQUET,
    val_parquet: Path = DEFAULT_T026_VAL_PARQUET,
    t041_matched_json: Path = DEFAULT_T041_MATCHED_IDS_JSON,
    t023_jsonl: Path = DEFAULT_T023_JSONL,
    source_pretest_jsonl: Path = DEFAULT_SOURCE_PRETEST_JSONL,
    verify_sha256: bool = True,
    expected_t041_count: Optional[int] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load T-026 train pool, drop T-041 overlap IDs, attach pre_same & variants, verify zero val overlap."""
    assert_no_forbidden_test_paths(
        [train_parquet, val_parquet, t041_matched_json, t023_jsonl, source_pretest_jsonl]
    )
    train_raw = load_parquet_problems(
        train_parquet,
        expected_sha256=EXPECTED_T026_TRAIN_PARQUET_SHA256 if verify_sha256 else None,
    )
    val_probs = load_parquet_problems(
        val_parquet,
        expected_sha256=EXPECTED_T026_VAL_PARQUET_SHA256 if verify_sha256 else None,
    )
    excluded_ids = load_t041_excluded_train_ids(
        t041_matched_json, expected_count=expected_t041_count
    )
    source_pretest = load_source_pretest_map(
        source_pretest_jsonl,
        expected_sha256=EXPECTED_SOURCE_PRETEST_SHA256 if verify_sha256 else None,
    )
    t023_meta = load_t023_variant_meta_map(
        t023_jsonl,
        expected_sha256=EXPECTED_T023_JSONL_SHA256 if verify_sha256 else None,
    )

    clean: list[dict[str, Any]] = []
    dropped = 0
    for p in train_raw:
        sid = str(p["source_id"])
        if sid in excluded_ids:
            dropped += 1
            continue
        sp = source_pretest.get(sid)
        if sp is not None:
            pre_same = float(sp["n_correct"]) / float(sp["n_scored"])
        else:
            # Fallback to mean variant pretest if source pretest entry absent
            pre_same = 0.5
        enriched_variants: list[dict[str, Any]] = []
        for v in p["variants"]:
            vid = str(v["variant_id"])
            meta = t023_meta.get((sid, vid))
            v_copy = dict(v)
            if meta is not None:
                v_copy["n_correct_hybrid"] = int(meta["n_correct_hybrid"])
                v_copy["n_scored"] = int(meta["n_scored"])
                v_copy["p_pre"] = float(meta["n_correct_hybrid"]) / float(meta["n_scored"])
                v_copy["generation_tier"] = str(meta.get("generation_tier", ""))
            elif v_copy.get("p_pre") is None and v_copy.get("n_correct_hybrid") is not None:
                v_copy["p_pre"] = float(v_copy["n_correct_hybrid"]) / float(
                    v_copy.get("n_scored", 16)
                )
            enriched_variants.append(v_copy)

        clean.append(
            {
                "source_id": sid,
                "problem": p["problem"],
                "answer": p["answer"],
                "pre_same": pre_same,
                "difficulty_bucket": "hard_mid" if pre_same < 0.5 else "easy",
                "variants": enriched_variants,
            }
        )

    clean, val_drop_stats = filter_val_overlaps(clean, val_probs, jaccard_threshold=0.8)
    overlap_report = assert_zero_overlap_with_val(clean, val_probs, jaccard_threshold=0.8)
    meta_summary = {
        "raw_train_count": len(train_raw),
        "t041_excluded_count": dropped,
        "val_id_excluded_count": val_drop_stats["dropped_val_id"],
        "val_ngram_excluded_count": val_drop_stats["dropped_val_ngram"],
        "clean_train_count": len(clean),
        "hard_mid_count": sum(1 for x in clean if x["difficulty_bucket"] == "hard_mid"),
        "easy_count": sum(1 for x in clean if x["difficulty_bucket"] == "easy"),
        "val_overlap_check": overlap_report,
    }
    return clean, meta_summary


def stratified_sample_train_problems(
    clean_pool: Sequence[Mapping[str, Any]],
    *,
    n_total: int,
    n_easy: Optional[int] = None,
    n_hard_mid: Optional[int] = None,
    hard_ratio: float = 0.65,
    seed: int = 42,
    priority_source_ids: Optional[Sequence[str]] = None,
) -> list[dict[str, Any]]:
    """Deterministically sample stratified training problems (pre_same < 0.5 vs >= 0.5).

    Supports ``priority_source_ids`` so Stage 2 (900 problems) reuses Stage 1's 50 problems
    exactly without recomputing them.
    """
    if n_easy is None or n_hard_mid is None:
        n_hard_mid = int(round(n_total * hard_ratio))
        n_easy = int(n_total) - n_hard_mid
    if n_easy + n_hard_mid != n_total:
        raise ValueError(f"n_easy({n_easy}) + n_hard_mid({n_hard_mid}) != n_total({n_total})")

    easy_pool = [dict(p) for p in clean_pool if float(p.get("pre_same", 0.5)) >= 0.5]
    hard_pool = [dict(p) for p in clean_pool if float(p.get("pre_same", 0.5)) < 0.5]
    easy_pool.sort(key=lambda x: str(x["source_id"]))
    hard_pool.sort(key=lambda x: str(x["source_id"]))

    if len(easy_pool) < n_easy or len(hard_pool) < n_hard_mid:
        raise ValueError(
            f"Insufficient pool for stratified sample: need easy={n_easy} (have {len(easy_pool)}), "
            f"hard_mid={n_hard_mid} (have {len(hard_pool)})"
        )

    prio_set = set(str(x) for x in (priority_source_ids or []))
    rng = random.Random(int(seed))

    def _pick(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        prio = [p for p in pool if str(p["source_id"]) in prio_set]
        rest = [p for p in pool if str(p["source_id"]) not in prio_set]
        rng.shuffle(rest)
        selected = prio[:k]
        if len(selected) < k:
            selected.extend(rest[: k - len(selected)])
        return selected

    chosen_hard = _pick(hard_pool, n_hard_mid)
    chosen_easy = _pick(easy_pool, n_easy)
    combined = chosen_hard + chosen_easy
    rng.shuffle(combined)
    return combined
