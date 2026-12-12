"""Stage 1 item 0: the 1,389-problem pool, built from records only (0 card).

Provenance (no near-duplicate re-judging here):
  * T-026 / A-2 ``train.parquet`` 1,895 problems (ids checked identical in Stage 0).
  * ``T-041 matched_ids_private.json`` -> the 6 ``D_our_train`` ids (T-041's own record; the
    documented W2 arithmetic is 1,895 - 6 = 1,889, i.e. the Dev-100 5-gram drop was 0).
  * ``dev500_ids.jsonl`` 500 problems, drawn from that same clean pool by T-054 W2.
  * pool = train - T-041 - Dev-500 = 1,389, asserted disjoint from Dev-500 and Dev-100 by id.
If the records do not add up, this stops (`PoolProvenanceError`) and prints what the files
contain instead of guessing.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl import pool_guard as pg

RAW_EXPECTED = 1895
T041_EXPECTED = 6
DEV500_EXPECTED = 500
CLEAN_EXPECTED = 1889
POOL_EXPECTED = 1389

T041_JSON = Path("/data/users/zhujie/bzhang/a_group_pro5000/runs/"
                 "t041_overlap_20261205_v1/matched_ids_private.json")
W2_SUMMARY = Path("/data/users/zhujie/bzhang/a_group_pro5000/runs/"
                  "t054_w2_inventory_v1/w2_summary.json")
W2_KEYS = ("raw_train_count", "t041_excluded_count", "val_id_excluded_count",
           "val_ngram_excluded_count", "clean_train_count")


class PoolProvenanceError(RuntimeError):
    pass


def load_t041_excluded(path: Path, *, expected_count: int = T041_EXPECTED) -> set[str]:
    """Mirror of ``cs_bsp_t052.dataset_train_pool.load_t041_excluded_train_ids``."""
    pg.guard_paths([path])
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
            d_train = block.get("D_our_train")
            if isinstance(d_train, Mapping):
                for bucket in ("orig", "variant_all"):
                    collect(d_train.get(bucket), False)
            d_all = block.get("D_our_all")
            if isinstance(d_all, Mapping):
                for bucket in ("orig", "variant_all"):
                    collect(d_all.get(bucket), True)
    if len(excluded) != int(expected_count):
        raise PoolProvenanceError(
            f"T-041 record yields {len(excluded)} train ids, expected {expected_count}"
            f" (top-level keys: {sorted(data) if isinstance(data, Mapping) else type(data).__name__})"
        )
    return excluded


def w2_recorded_counts(path: Path) -> dict[str, int]:
    """Numbers W2 itself wrote, if present (used to pin the split, never recomputed)."""
    if not Path(path).is_file():
        return {}
    found: dict[str, int] = {}

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                if k in W2_KEYS and isinstance(v, int) and not isinstance(v, bool):
                    found.setdefault(k, v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node[:64]:
                walk(v)

    walk(json.loads(Path(path).read_text(encoding="utf-8")))
    return found


def build_pool(train_ids: set[str], t041_ids: set[str], dev500_ids: set[str],
               dev100_ids: set[str]) -> tuple[list[str], dict[str, Any]]:
    rep = {
        "raw_train": len(train_ids),
        "t041_excluded": len(t041_ids),
        "dev500": len(dev500_ids),
        "dev100": len(dev100_ids),
        "t041_not_in_train": len(t041_ids - train_ids),
        "dev500_not_in_train": len(dev500_ids - train_ids),
    }
    pool = train_ids - t041_ids - dev500_ids
    rep["pool"] = len(pool)
    rep["pool_and_dev500"] = len(pool & dev500_ids)
    rep["pool_and_dev100"] = len(pool & dev100_ids)
    if rep["raw_train"] != RAW_EXPECTED:
        raise PoolProvenanceError(f"train ids {rep['raw_train']} != {RAW_EXPECTED}")
    if rep["t041_excluded"] != T041_EXPECTED:
        raise PoolProvenanceError(f"T-041 ids {rep['t041_excluded']} != {T041_EXPECTED}")
    if rep["dev500"] != DEV500_EXPECTED:
        raise PoolProvenanceError(f"dev500 ids {rep['dev500']} != {DEV500_EXPECTED}")
    if rep["t041_not_in_train"] or rep["dev500_not_in_train"]:
        raise PoolProvenanceError(f"ids outside train: {rep}")
    if rep["pool_and_dev500"] or rep["pool_and_dev100"]:
        raise PoolProvenanceError(f"pool not disjoint: {rep}")
    if rep["pool"] != POOL_EXPECTED:
        raise PoolProvenanceError(
            f"pool {rep['pool']} != {POOL_EXPECTED} (clean pool should be"
            f" {rep['raw_train'] - rep['t041_excluded']} = {CLEAN_EXPECTED})"
        )
    return sorted(pool), rep


def filter_parquet_rows(src: Path, pool_ids: Iterable[str], dst: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pg.guard_paths([src, dst])
    keep = set(str(x) for x in pool_ids)
    table = pq.read_table(str(src))
    flags = [str((e or {}).get("source_id") or "") in keep
             for e in table.column("extra_info").to_pylist()]
    out = table.filter(pa.array(flags, type=pa.bool_()))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, str(dst))
    os.chmod(dst, 0o600)
    return int(out.num_rows)


def write_ids_0600(path: Path, ids: Sequence[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(Path(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        for sid in ids:
            fh.write(json.dumps({"source_id": sid}) + "\n")
    os.chmod(path, 0o600)


def _free_gib(path: str) -> float:
    import shutil

    return shutil.disk_usage(path).free / (1 << 30)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 1 item 0 pool build (0 card)")
    ap.add_argument("--base", type=Path, default=hp.BASE)
    ap.add_argument("--train-parquet", type=Path,
                    default=hp.BASE / "data" / "routeA2_t035" / "train.parquet")
    ap.add_argument("--val-parquet", type=Path,
                    default=hp.BASE / "data" / "routeA2_t035" / "val.parquet")
    ap.add_argument("--t041-matched-json", type=Path, default=T041_JSON)
    ap.add_argument("--dev500-ids", type=Path, default=hp.DEV500_IDS)
    ap.add_argument("--w2-summary", type=Path, default=W2_SUMMARY)
    ap.add_argument("--run-dir", type=Path, default=hp.RUN_DIR)
    a = ap.parse_args(argv)

    print(f"w2_recorded_counts: {json.dumps(w2_recorded_counts(a.w2_summary), sort_keys=True)}",
          flush=True)
    try:
        train_ids = pg.load_parquet_source_ids(a.train_parquet)
        dev100_ids = pg.load_parquet_source_ids(a.val_parquet)
        dev500_ids = pg.load_jsonl_ids(a.dev500_ids)
        t041_ids = load_t041_excluded(a.t041_matched_json)
        pool, rep = build_pool(train_ids, t041_ids, dev500_ids, dev100_ids)
    except (PoolProvenanceError, OSError, ValueError, KeyError) as exc:
        print("status: FAIL", flush=True)
        print("rc: 4", flush=True)
        print("failures: 1", flush=True)
        print(f"stop: {type(exc).__name__}: {exc}", flush=True)
        return 4
    print(f"pool_arithmetic: {json.dumps(rep, sort_keys=True)}", flush=True)

    out_ids = Path(a.run_dir) / "pool" / "pool_ids.jsonl"
    out_parquet = Path(a.run_dir) / "data" / "train.parquet"
    write_ids_0600(out_ids, pool)
    rows = filter_parquet_rows(a.train_parquet, pool, out_parquet)
    print(f"pool_ids: {out_ids}", flush=True)
    print(f"train_parquet_rows: {rows}", flush=True)
    print(f"data_free_gib: {_free_gib('/data'):.2f}", flush=True)
    print(f"shm_free_gib: {_free_gib('/dev/shm'):.2f}", flush=True)
    print("status: OK", flush=True)
    print("rc: 0", flush=True)
    print(f"calls: {len(pool)}", flush=True)
    print("failures: 0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
