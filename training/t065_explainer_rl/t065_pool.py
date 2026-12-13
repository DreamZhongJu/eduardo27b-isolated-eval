"""T-065 Stage 0 item 3 (CPU-only): 1,389 training pool check and 300/1,089 split.

Reconstructs the T-054 W2 clean training pool (1,889) minus Dev-500 (= 1,389),
checks zero overlap with Dev-500, Dev-100 (and Dev-94), and T-041 test-overlap
IDs, counts two-line homework variants per problem, and pins the deterministic
seed=42 split into 300 RFT + 1,089 GRPO (held out, untouched in T-065).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from training.t064_same_batch_sft.t064_core import (
    DEFAULT_SEED,
    assert_no_text_leak,
    assert_paths_safe,
    file_sha256,
    read_jsonl,
)

RAW_EXPECTED = 1895
T041_EXPECTED = 5
VAL_ID_EXPECTED = 0
NGRAM_EXPECTED = 1
CLEAN_EXPECTED = 1889
DEV500_EXPECTED = 500
POOL_EXPECTED = 1389
RFT_COUNT = 300
GRPO_COUNT = 1089
JACCARD_THRESHOLD = 0.8


def _normalize_for_5gram(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def extract_5grams(text: str) -> set[str]:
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
    sa, sb = extract_5grams(text_a), extract_5grams(text_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def find_val_ngram_overlaps(
    train_problems: Sequence[tuple[str, str]],
    val_problems: Sequence[tuple[str, str]],
    *,
    threshold: float = JACCARD_THRESHOLD,
) -> set[str]:
    val_grams = [extract_5grams(p) for _, p in val_problems]
    dropped: set[str] = set()
    for sid, prob in train_problems:
        sg = extract_5grams(prob)
        if not sg:
            continue
        for vg in val_grams:
            if vg and (len(sg & vg) / len(sg | vg)) >= threshold:
                dropped.add(sid)
                break
    return dropped


def load_t041_excluded(path: Path) -> set[str]:
    assert_paths_safe([path])
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    excluded: set[str] = set()

    def collect(hits: Any, require_dtr: bool) -> None:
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
                    if require_dtr:
                        if rid.startswith("Dtr:"):
                            excluded.add(rid[4:])
                    else:
                        excluded.add(rid[4:] if rid.startswith("Dtr:") else rid)

    if isinstance(data, Mapping):
        for left in ("selfbuilt", "author494"):
            block = data.get(left)
            if not isinstance(block, Mapping):
                continue
            for name, require_dtr in (("D_our_train", False), ("D_our_all", True)):
                sub = block.get(name)
                if isinstance(sub, Mapping):
                    for bucket in ("orig", "variant_all"):
                        collect(sub.get(bucket), require_dtr)
    return excluded


def load_dev500_ids(path: Path) -> set[str]:
    assert_paths_safe([path])
    return {str(r["source_id"]) for r in read_jsonl(path) if r.get("source_id") is not None}


def build_clean_pool_and_split(
    *,
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    t041_ids: set[str],
    dev500_ids: set[str],
    dev94_ids: Optional[set[str]] = None,
    seed: int = DEFAULT_SEED,
    rft_count: int = RFT_COUNT,
) -> dict[str, Any]:
    """Build 1,389 pool, assert zero overlap, count variants, and split 300/1,089."""
    train_by_sid: dict[str, Mapping[str, Any]] = {}
    for row in train_rows:
        sid = str(row.get("source_id") or "")
        if sid:
            train_by_sid[sid] = row
    val_by_sid: dict[str, Mapping[str, Any]] = {}
    for row in val_rows:
        sid = str(row.get("source_id") or "")
        if sid:
            val_by_sid[sid] = row

    train_ids = set(train_by_sid)
    val_ids = set(val_by_sid)
    val_id_overlap = train_ids & val_ids

    after_t041 = [
        (sid, str(train_by_sid[sid].get("problem") or ""))
        for sid in sorted(train_ids - t041_ids)
    ]
    val_probs = [
        (sid, str(val_by_sid[sid].get("problem") or ""))
        for sid in sorted(val_ids)
    ]
    ngram_ids = find_val_ngram_overlaps(after_t041, val_probs)

    clean_ids = train_ids - t041_ids - ngram_ids - val_id_overlap
    pool_ids = sorted(clean_ids - dev500_ids)

    if len(train_ids) != RAW_EXPECTED:
        raise RuntimeError(f"raw train count {len(train_ids)} != {RAW_EXPECTED}")
    if len(t041_ids) != T041_EXPECTED or not t041_ids.issubset(train_ids):
        raise RuntimeError(f"t041 count {len(t041_ids)} != {T041_EXPECTED}")
    if len(val_id_overlap) != VAL_ID_EXPECTED:
        raise RuntimeError(f"val_id overlap {len(val_id_overlap)} != {VAL_ID_EXPECTED}")
    if len(ngram_ids) != NGRAM_EXPECTED:
        raise RuntimeError(f"val_ngram count {len(ngram_ids)} != {NGRAM_EXPECTED}")
    if len(clean_ids) != CLEAN_EXPECTED:
        raise RuntimeError(f"clean pool {len(clean_ids)} != {CLEAN_EXPECTED}")
    if len(dev500_ids) != DEV500_EXPECTED or not dev500_ids.issubset(clean_ids):
        raise RuntimeError(f"dev500 count {len(dev500_ids)} != {DEV500_EXPECTED}")
    if len(pool_ids) != POOL_EXPECTED:
        raise RuntimeError(f"pool count {len(pool_ids)} != {POOL_EXPECTED}")

    pool_set = set(pool_ids)
    assert not (pool_set & dev500_ids)
    assert not (pool_set & val_ids)
    assert not (pool_set & t041_ids)
    if dev94_ids is not None:
        assert not (pool_set & dev94_ids)

    rng = random.Random(int(seed))
    shuffled = list(pool_ids)
    rng.shuffle(shuffled)
    rft_ids = sorted(shuffled[: int(rft_count)])
    grpo_ids = sorted(shuffled[int(rft_count) :])

    if len(rft_ids) != rft_count or len(grpo_ids) != (POOL_EXPECTED - rft_count):
        raise RuntimeError("split size mismatch")
    if set(rft_ids) & set(grpo_ids):
        raise RuntimeError("rft and grpo overlap")

    self_counts: Counter[int] = Counter()
    auth_counts: Counter[int] = Counter()
    both_lines = 0
    for sid in pool_ids:
        ei = train_by_sid[sid]
        raw_vars = ei.get("variants")
        if isinstance(raw_vars, str):
            raw_vars = json.loads(raw_vars) if raw_vars.strip() else []
        n_self = len(raw_vars or [])
        has_auth = 1 if (
            str(ei.get("transfer_problem") or "").strip()
            and str(ei.get("transfer_answer") or "").strip()
        ) else 0
        self_counts[n_self] += 1
        auth_counts[has_auth] += 1
        if n_self > 0 and has_auth > 0:
            both_lines += 1

    def ids_sha256(ids: Iterable[str]) -> str:
        payload = ("\n".join(ids) + "\n").encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    self_vals = sorted(
        k for k, v in self_counts.items() for _ in range(v)
    )
    n_sv = len(self_vals)
    self_median = (
        float(self_vals[n_sv // 2])
        if n_sv % 2 == 1
        else 0.5 * (self_vals[n_sv // 2 - 1] + self_vals[n_sv // 2])
    ) if n_sv else None

    return {
        "counts": {
            "raw_train": len(train_ids),
            "t041_excluded": len(t041_ids),
            "val_id_overlap": len(val_id_overlap),
            "val_ngram_excluded": len(ngram_ids),
            "clean_pool": len(clean_ids),
            "dev500": len(dev500_ids),
            "pool_1389": len(pool_ids),
            "rft_300": len(rft_ids),
            "grpo_1089": len(grpo_ids),
        },
        "overlaps": {
            "pool_and_dev500": len(pool_set & dev500_ids),
            "pool_and_val100": len(pool_set & val_ids),
            "pool_and_dev94": len(pool_set & dev94_ids) if dev94_ids is not None else 0,
            "pool_and_t041": len(pool_set & t041_ids),
            "rft_and_grpo": len(set(rft_ids) & set(grpo_ids)),
        },
        "variant_counts_1389": {
            "self_built_hist": {str(k): int(v) for k, v in sorted(self_counts.items())},
            "self_built_min": self_vals[0] if self_vals else None,
            "self_built_max": self_vals[-1] if self_vals else None,
            "self_built_mean": (sum(self_vals) / n_sv) if n_sv else None,
            "self_built_median": self_median,
            "author_hist": {str(k): int(v) for k, v in sorted(auth_counts.items())},
            "both_lines_present": both_lines,
        },
        "hashes": {
            "pool_1389_ids_sha256": ids_sha256(pool_ids),
            "rft_300_ids_sha256": ids_sha256(rft_ids),
            "grpo_1089_ids_sha256": ids_sha256(grpo_ids),
        },
    }


def _load_parquet_extra_info(path: Path) -> list[Mapping[str, Any]]:
    import pyarrow.parquet as pq

    assert_paths_safe([path])
    col = pq.ParquetFile(str(path)).read(columns=["extra_info"]).column("extra_info").to_pylist()
    return [dict(e or {}) for e in col]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-065 Stage 0 item 3: training pool check")
    ap.add_argument("--train-parquet", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--t041-matched-json", type=Path, required=True)
    ap.add_argument("--dev500-ids", type=Path, required=True)
    ap.add_argument("--t063-posttest", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    paths = [
        args.train_parquet,
        args.val_parquet,
        args.t041_matched_json,
        args.dev500_ids,
        args.t063_posttest,
    ]
    assert_paths_safe(paths)

    train_rows = _load_parquet_extra_info(args.train_parquet)
    val_rows = _load_parquet_extra_info(args.val_parquet)
    t041_ids = load_t041_excluded(args.t041_matched_json)
    dev500_ids = load_dev500_ids(args.dev500_ids)
    dev94_ids = {str(r["sid"]) for r in read_jsonl(args.t063_posttest) if r.get("sid") is not None}

    res = build_clean_pool_and_split(
        train_rows=train_rows,
        val_rows=val_rows,
        t041_ids=t041_ids,
        dev500_ids=dev500_ids,
        dev94_ids=dev94_ids,
        seed=int(args.seed),
    )

    input_hashes = {
        "train_parquet_sha256": file_sha256(args.train_parquet),
        "val_parquet_sha256": file_sha256(args.val_parquet),
        "t041_matched_sha256": file_sha256(args.t041_matched_json),
        "dev500_ids_sha256": file_sha256(args.dev500_ids),
    }

    out = {
        "status": "T065_STAGE0_POOL_DONE",
        "rc": 0,
        "calls": 0,
        "failures": 0,
        "input_hashes": input_hashes,
        **res,
    }
    assert_no_text_leak(out)

    print(f"status: {out['status']}")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"pool_1389_ids_sha256: {out['hashes']['pool_1389_ids_sha256']}")
    print(f"rft_300_ids_sha256: {out['hashes']['rft_300_ids_sha256']}")
    print(f"grpo_1089_ids_sha256: {out['hashes']['grpo_1089_ids_sha256']}")
    print(json.dumps(out, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
