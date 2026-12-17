"""Deterministic training & smoke pool sampler from T-061's 1,389-problem pool.

Reads ``pool_ids.jsonl`` (before spine filtering), sorts by stable ``source_id``,
and samples without replacement using ``seed=42``:
- ``train_128``: 128 problems for Stage 2 (16 steps x 8 problems/step)
- ``smoke_24``: 24 disjoint problems for Stage 1 (2-3 steps x 8 problems/step)

Never prints problem text or answers; writes only IDs and summary hashes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Optional, Sequence

EXPECTED_POOL_SIZE = 1389
DEFAULT_TRAIN_SIZE = 128
DEFAULT_SMOKE_SIZE = 24
DEFAULT_SEED = 42


def load_jsonl_ids(path: Path) -> list[str]:
    """Load stable problem IDs from a JSONL file (supports ``source_id`` or ``id``)."""
    ids: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, str):
                ids.append(obj)
            elif isinstance(obj, Mapping):
                val = obj.get("source_id") or obj.get("id") or obj.get("problem_id")
                if not val:
                    raise ValueError(f"Missing source_id/id at {path}:{line_no}")
                ids.append(str(val))
            else:
                raise ValueError(f"Unsupported JSONL entry at {path}:{line_no}")
    return ids


def sha256_id_list(ids: Sequence[str]) -> str:
    payload = "\n".join(ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sample_train_and_smoke(
    pool_ids: Sequence[str],
    *,
    train_size: int = DEFAULT_TRAIN_SIZE,
    smoke_size: int = DEFAULT_SMOKE_SIZE,
    seed: int = DEFAULT_SEED,
    expected_pool_size: Optional[int] = EXPECTED_POOL_SIZE,
    forbidden_ids: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Deterministically sample disjoint ``train_128`` and ``smoke_24`` lists."""
    unique_sorted = sorted(set(str(x) for x in pool_ids))
    if len(unique_sorted) != len(pool_ids):
        raise ValueError(f"Duplicate IDs in pool: {len(pool_ids)} rows vs {len(unique_sorted)} unique")
    if expected_pool_size is not None and len(unique_sorted) != expected_pool_size:
        raise ValueError(f"Expected pool size {expected_pool_size}, got {len(unique_sorted)}")

    forbidden = set(str(x) for x in (forbidden_ids or ()))
    overlap_forbidden = sorted(set(unique_sorted) & forbidden)
    if overlap_forbidden:
        raise ValueError(
            f"Pool overlaps forbidden split (Dev-100/Dev-500/test): {len(overlap_forbidden)} IDs"
        )

    need = int(train_size) + int(smoke_size)
    if len(unique_sorted) < need:
        raise ValueError(f"Pool too small ({len(unique_sorted)}) for train={train_size} + smoke={smoke_size}")

    rng = random.Random(int(seed))
    picked = rng.sample(unique_sorted, need)
    train_ids = picked[:train_size]
    smoke_ids = picked[train_size:need]

    if set(train_ids) & set(smoke_ids):
        raise AssertionError("train_ids and smoke_ids must be disjoint")

    return {
        "seed": int(seed),
        "pool_size": len(unique_sorted),
        "pool_sorted_sha256": sha256_id_list(unique_sorted),
        "train_size": len(train_ids),
        "train_ids": train_ids,
        "train_order_sha256": sha256_id_list(train_ids),
        "train_sorted_sha256": sha256_id_list(sorted(train_ids)),
        "smoke_size": len(smoke_ids),
        "smoke_ids": smoke_ids,
        "smoke_order_sha256": sha256_id_list(smoke_ids),
        "smoke_sorted_sha256": sha256_id_list(sorted(smoke_ids)),
        "train_smoke_overlap": 0,
        "forbidden_overlap": 0,
    }


def write_manifest_summary_0600(out_dir: Path, split: Mapping[str, Any]) -> dict[str, Path]:
    """Write ``train_128_ids.jsonl``, ``smoke_24_ids.jsonl``, and ``manifest_summary.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_128_ids.jsonl"
    smoke_path = out_dir / "smoke_24_ids.jsonl"
    summary_path = out_dir / "manifest_summary.json"

    for p, ids in ((train_path, split["train_ids"]), (smoke_path, split["smoke_ids"])):
        payload = "".join(json.dumps({"source_id": sid}) + "\n" for sid in ids)
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)

    summary = {k: v for k, v in split.items() if k not in ("train_ids", "smoke_ids")}
    summary_payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    fd = os.open(str(summary_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, summary_payload.encode("utf-8"))
    finally:
        os.close(fd)

    return {"train_ids": train_path, "smoke_ids": smoke_path, "summary": summary_path}


def filter_parquet_by_ordered_ids(
    src_parquet: Path,
    ordered_ids: Sequence[str],
    dst_parquet: Path,
) -> int:
    """Create a deterministic parquet subset in the exact order of ``ordered_ids``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(src_parquet)
    rows = table.to_pylist()
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        ei = row.get("extra_info") or {}
        sid = str(ei.get("source_id") or row.get("source_id") or row.get("id") or "")
        if not sid:
            raise ValueError(f"Row missing source_id in {src_parquet}")
        by_id[sid] = row

    missing = [sid for sid in ordered_ids if sid not in by_id]
    if missing:
        raise ValueError(f"Missing {len(missing)} sampled IDs in {src_parquet}")

    selected = [by_id[sid] for sid in ordered_ids]
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_table = pa.Table.from_pylist(selected, schema=table.schema)
    pq.write_table(out_table, dst_parquet)
    os.chmod(dst_parquet, 0o600)
    return len(selected)
