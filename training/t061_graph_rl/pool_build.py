"""Stage 1 item 0: the 1,389-problem pool, built from records only (0 card).

Provenance, with T-054 W2's own recorded split ``raw 1895 / t041 5 / val_id 0 / val_ngram 1 /
clean 1889``:
  * A-2 ``train.parquet`` 1,895 problems (ids identical to T-026, checked in Stage 0).
  * ``matched_ids_private.json`` -> the 5 ``D_our_train`` ids T-041 recorded for the train pool.
  * ``val.parquet`` (Dev-100) + W2's 5-gram rule (word 5-grams, Jaccard >= 0.8) -> exactly 1
    problem. W2 recorded only the count, not the id, so the id is either supplied
    (``--ngram-ids``) or recomputed with W2's verbatim rule (``--allow-ngram-recompute``) and
    asserted to be exactly 1; only ids and counts are printed, never problem text.
  * ``dev500_ids.jsonl`` 500 problems.
  * pool = train - t041 - ngram - dev500 = 1,389, disjoint from Dev-500 and Dev-100 by id.
Any mismatch stops with ``PoolProvenanceError`` and prints what the records contain.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl import pool_guard as pg

RAW_EXPECTED = 1895
T041_EXPECTED = 5
NGRAM_EXPECTED = 1
VAL_ID_EXPECTED = 0
DEV500_EXPECTED = 500
CLEAN_EXPECTED = 1889
POOL_EXPECTED = 1389
JACCARD_THRESHOLD = 0.8
T053_EXPECTED = 900
PROBLEM_FIELD = "extra_info.problem"   # W2 load_clean_train_pool uses ei["problem"]

T041_JSON = Path("/data/users/zhujie/bzhang/a_group_pro5000/runs/"
                 "t041_overlap_20261205_v1/matched_ids_private.json")
T053_JSONL = Path("/data/users/zhujie/bzhang/a_group_pro5000/runs/"
                  "t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl")
W2_SUMMARY = Path("/data/users/zhujie/bzhang/a_group_pro5000/runs/"
                  "t054_w2_inventory_v1/w2_summary.json")
W2_KEYS = ("raw_train_count", "t041_excluded_count", "val_id_excluded_count",
           "val_ngram_excluded_count", "clean_train_count")
W2_EXPECTED = {
    "raw_train_count": RAW_EXPECTED,
    "t041_excluded_count": T041_EXPECTED,
    "val_id_excluded_count": VAL_ID_EXPECTED,
    "val_ngram_excluded_count": NGRAM_EXPECTED,
    "clean_train_count": CLEAN_EXPECTED,
}


class PoolProvenanceError(RuntimeError):
    pass


# ---------------------------------------------------------------- 5-gram rule, verbatim from
# cs_bsp_t052/dataset_train_pool.py (the code T-054 W2 ran)

def _normalize_for_5gram(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def extract_5grams(text: str) -> set[str]:
    norm = _normalize_for_5gram(text)
    if not norm:
        return set()
    words = norm.split(" ")
    if len(words) >= 5:
        return {" ".join(words[i: i + 5]) for i in range(len(words) - 4)}
    if len(norm) >= 5:
        return {norm[i: i + 5] for i in range(len(norm) - 4)}
    return {norm}


def jaccard_5gram(text_a: str, text_b: str) -> float:
    sa, sb = extract_5grams(text_a), extract_5grams(text_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def scan_ngram(problems: Sequence[tuple[str, str]],
               val_problems: Sequence[tuple[str, str]],
               *, threshold: float = JACCARD_THRESHOLD) -> tuple[list[str], dict[str, float]]:
    """Ids W2's ``filter_val_overlaps`` would drop, plus the two max Jaccard numbers."""
    val_grams = [(sid, extract_5grams(txt)) for sid, txt in val_problems]
    dropped: list[str] = []
    max_dropped = 0.0
    max_kept = 0.0
    for sid, text in problems:
        grams = extract_5grams(text)
        best = 0.0
        if grams:
            for _vsid, vg in val_grams:
                if not vg:
                    continue
                inter = len(grams & vg)
                if inter and (inter / len(grams | vg)) > best:
                    best = inter / len(grams | vg)
        if grams and best >= threshold:
            dropped.append(sid)
            max_dropped = max(max_dropped, best)
        else:
            max_kept = max(max_kept, best)
    return dropped, {"max_dropped": max_dropped, "max_kept": max_kept}


def find_ngram_drop(problems: Sequence[tuple[str, str]],
                    val_problems: Sequence[tuple[str, str]],
                    *, threshold: float = JACCARD_THRESHOLD) -> list[str]:
    return scan_ngram(problems, val_problems, threshold=threshold)[0]


# ---------------------------------------------------------------- records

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
            for name, require_dtr in (("D_our_train", False), ("D_our_all", True)):
                sub = block.get(name)
                if isinstance(sub, Mapping):
                    for bucket in ("orig", "variant_all"):
                        collect(sub.get(bucket), require_dtr)
    if len(excluded) != int(expected_count):
        raise PoolProvenanceError(
            f"T-041 record yields {len(excluded)} train ids, expected {expected_count}"
        )
    return excluded


def w2_recorded_counts(path: Path) -> dict[str, int]:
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


def assert_w2_counts(recorded: Mapping[str, int]) -> dict[str, int]:
    if not recorded:
        return {}
    bad = {k: (recorded.get(k), v) for k, v in W2_EXPECTED.items() if recorded.get(k) != v}
    if bad:
        raise PoolProvenanceError(f"W2 recorded counts differ from the card: {bad}")
    return dict(recorded)


def load_problems(path: Path) -> list[tuple[str, str]]:
    import pyarrow.parquet as pq

    pg.guard_paths([path])
    col = pq.ParquetFile(str(path)).read(columns=["extra_info"]).column("extra_info").to_pylist()
    return [(str((e or {}).get("source_id") or ""), str((e or {}).get("problem") or ""))
            for e in col]


# ---------------------------------------------------------------- pool

def build_pool(train_ids: set[str], t041_ids: set[str], ngram_ids: set[str],
               dev500_ids: set[str], dev100_ids: set[str]) -> tuple[list[str], dict[str, Any]]:
    rep = {
        "raw_train": len(train_ids),
        "t041_excluded": len(t041_ids),
        "val_ngram_excluded": len(ngram_ids),
        "dev500": len(dev500_ids),
        "dev100": len(dev100_ids),
        "t041_not_in_train": len(t041_ids - train_ids),
        "ngram_not_in_train": len(ngram_ids - train_ids),
        "dev500_not_in_train": len(dev500_ids - train_ids),
        "ngram_in_dev500": len(ngram_ids & dev500_ids),
    }
    pool = train_ids - t041_ids - ngram_ids - dev500_ids
    rep["clean"] = len(train_ids - t041_ids - ngram_ids)
    rep["pool"] = len(pool)
    rep["pool_and_dev500"] = len(pool & dev500_ids)
    rep["pool_and_dev100"] = len(pool & dev100_ids)
    for got, want, name in (
        (rep["raw_train"], RAW_EXPECTED, "train ids"),
        (rep["t041_excluded"], T041_EXPECTED, "T-041 ids"),
        (rep["val_ngram_excluded"], NGRAM_EXPECTED, "ngram ids"),
        (rep["dev500"], DEV500_EXPECTED, "dev500 ids"),
        (rep["clean"], CLEAN_EXPECTED, "clean pool"),
        (rep["pool"], POOL_EXPECTED, "pool"),
    ):
        if got != want:
            raise PoolProvenanceError(f"{name} {got} != {want} ({json.dumps(rep, sort_keys=True)})")
    if any(rep[k] for k in ("t041_not_in_train", "ngram_not_in_train", "dev500_not_in_train",
                            "ngram_in_dev500", "pool_and_dev500", "pool_and_dev100")):
        raise PoolProvenanceError(f"pool membership violated: {json.dumps(rep, sort_keys=True)}")
    return sorted(pool), rep


def filter_parquet_rows(src: Path, pool_ids: Iterable[str], dst: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pg.guard_paths([src, dst])
    keep = {str(x) for x in pool_ids}
    table = pq.read_table(str(src))
    flags = [str((e or {}).get("source_id") or "") in keep
             for e in table.column("extra_info").to_pylist()]
    out = table.filter(pa.array(flags, type=pa.bool_()))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, str(dst))
    os.chmod(dst, 0o600)
    return int(out.num_rows)


def _write_json_0600(path: Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(Path(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
    os.chmod(path, 0o600)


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


def _load_ngram_ids(path: Path) -> set[str]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = obj.get("ngram_excluded_ids") if isinstance(obj, Mapping) else obj
    return pg.normalize_ids(ids or [])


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
    ap.add_argument("--ngram-ids", type=Path, default=None,
                    help="json with the single ngram-dropped id, if a record is supplied")
    ap.add_argument("--allow-ngram-recompute", action="store_true",
                    help="recompute the single ngram drop with W2's verbatim rule")
    ap.add_argument("--t053-jsonl", type=Path, default=T053_JSONL)
    ap.add_argument("--run-dir", type=Path, default=hp.RUN_DIR)
    a = ap.parse_args(argv)

    recorded = w2_recorded_counts(a.w2_summary)
    print(f"w2_recorded_counts: {json.dumps(recorded, sort_keys=True)}", flush=True)
    try:
        assert_w2_counts(recorded)
        train_ids = pg.load_parquet_source_ids(a.train_parquet)
        dev100_ids = pg.load_parquet_source_ids(a.val_parquet)
        dev500_ids = pg.load_jsonl_ids(a.dev500_ids)
        t041_ids = load_t041_excluded(a.t041_matched_json)
        if a.ngram_ids is not None:
            ngram_ids = _load_ngram_ids(a.ngram_ids)
        elif a.allow_ngram_recompute:
            train_problems = [p for p in load_problems(a.train_parquet) if p[0] not in t041_ids]
            ngram, jac = scan_ngram(train_problems, load_problems(a.val_parquet))
            if len(ngram) != NGRAM_EXPECTED:
                raise PoolProvenanceError(f"ngram recompute dropped {len(ngram)}, expected 1")
            ngram_ids = set(ngram)
            print(f"ngram_drop_ids: {sorted(ngram_ids)}", flush=True)
            print(f"problem_field: {PROBLEM_FIELD}", flush=True)
            print(f"jaccard_dropped_max: {jac['max_dropped']:.6f}", flush=True)
            print(f"jaccard_others_max: {jac['max_kept']:.6f}", flush=True)
            print(f"t053_in_pool: {len(t053_ids & (train_ids - t041_ids - ngram_ids - dev500_ids))}",
                  flush=True)
        else:
            raise PoolProvenanceError(
                "the single ngram-dropped id is not in W2's records (counts only);"
                " supply --ngram-ids or approve --allow-ngram-recompute"
            )
        pool, rep = build_pool(train_ids, t041_ids, ngram_ids, dev500_ids, dev100_ids)
        t053_ids = pg.load_jsonl_ids(a.t053_jsonl)
        if len(t053_ids) != T053_EXPECTED:
            raise PoolProvenanceError(f"T-053 ids {len(t053_ids)} != {T053_EXPECTED}")
        if ngram_ids & t053_ids:
            raise PoolProvenanceError("the ngram-dropped id is inside T-053's 900 problems")
        if len(t053_ids & set(pool)) != T053_EXPECTED:
            raise PoolProvenanceError(
                f"T-053 problems inside pool {len(t053_ids & set(pool))} != {T053_EXPECTED}")
        if t053_ids & dev500_ids:
            raise PoolProvenanceError("T-053 and Dev-500 overlap")
    except (PoolProvenanceError, OSError, ValueError, KeyError) as exc:
        print("status: FAIL", flush=True)
        print("rc: 4", flush=True)
        print("failures: 1", flush=True)
        print(f"stop: {type(exc).__name__}: {exc}", flush=True)
        return 4

    print(f"pool_arithmetic: {json.dumps(rep, sort_keys=True)}", flush=True)
    print(f"t053_in_pool: {len(t053_ids & set(pool))} t053_and_dev500: 0", flush=True)
    out_ids = Path(a.run_dir) / "pool" / "pool_ids.jsonl"
    out_parquet = Path(a.run_dir) / "data" / "train.parquet"
    write_ids_0600(out_ids, pool)
    _write_json_0600(Path(a.run_dir) / "pool" / "ngram_drop.json",
                     {"ngram_excluded_ids": sorted(ngram_ids)})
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
