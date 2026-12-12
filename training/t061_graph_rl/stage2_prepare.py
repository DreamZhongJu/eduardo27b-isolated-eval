"""Stage 2 pre-step (0 card): the spine-backed training parquet for both arms.

Keeps only the problems Stage 1 actually produced a spine for ("没生成出主干的题两臂都不用"),
and re-asserts the Dev-500 / Dev-100 disjointness and the pinned ``w_bar`` context.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from training.t060_student_graph import student_graph as sg
from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl import pool_build as pb
from training.t061_graph_rl import pool_guard as pg

EXPECTED_POOL = 1389
EXPECTED_WITH_SPINE = 1298


def spine_ids(path: Path) -> set[str]:
    pg.guard_paths([path])
    out: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("spine_prompt_sha256") != sg.PROMPT_SHA256["spine_prompt.txt"]:
                raise pb.PoolProvenanceError("spine file written with a different spine prompt")
            if rec.get("spine"):
                out.add(str(rec["source_id"]))
    return out


def prepare(*, spines: Path, pool_parquet: Path, val_parquet: Path, dev500_ids: Path,
            out_parquet: Path, expected_with_spine: int = EXPECTED_WITH_SPINE) -> dict[str, Any]:
    have = spine_ids(spines)
    pool_ids = pg.load_parquet_source_ids(pool_parquet)
    dev100 = pg.load_parquet_source_ids(val_parquet)
    dev500 = pg.load_jsonl_ids(dev500_ids)
    keep = sorted(pool_ids & have)
    rep = {
        "pool": len(pool_ids),
        "with_spine": len(have),
        "keep": len(keep),
        "without_spine": len(pool_ids - have),
        "spine_outside_pool": len(have - pool_ids),
        "keep_and_dev500": len(set(keep) & dev500),
        "keep_and_dev100": len(set(keep) & dev100),
    }
    if rep["pool"] != EXPECTED_POOL:
        raise pb.PoolProvenanceError(f"pool {rep['pool']} != {EXPECTED_POOL}")
    if rep["keep"] != expected_with_spine:
        raise pb.PoolProvenanceError(f"problems with spine {rep['keep']} != {expected_with_spine}")
    if rep["spine_outside_pool"] or rep["keep_and_dev500"] or rep["keep_and_dev100"]:
        raise pb.PoolProvenanceError(f"membership violated: {json.dumps(rep, sort_keys=True)}")
    rows = pb.filter_parquet_rows(pool_parquet, keep, out_parquet)
    rep["rows"] = rows
    rep["p_pre_mean"] = _p_pre_mean(out_parquet)
    return rep


def _p_pre_mean(parquet: Path) -> float:
    import pyarrow.parquet as pq

    col = pq.ParquetFile(str(parquet)).read(columns=["extra_info"]).column(0).to_pylist()
    vals = [float((e or {}).get("p_pre_mean")) for e in col if (e or {}).get("p_pre_mean") is not None]
    return (sum(vals) / len(vals)) if vals else float("nan")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 2 pre-step (0 card)")
    ap.add_argument("--run-dir", type=Path, default=hp.RUN_DIR)
    ap.add_argument("--spines", type=Path, default=None)
    ap.add_argument("--pool-parquet", type=Path, default=None)
    ap.add_argument("--val-parquet", type=Path,
                    default=hp.BASE / "data" / "routeA2_t035" / "val.parquet")
    ap.add_argument("--dev500-ids", type=Path, default=hp.DEV500_IDS)
    ap.add_argument("--expect-with-spine", type=int, default=EXPECTED_WITH_SPINE)
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    spines = Path(a.spines) if a.spines else run_dir / "spines" / "spines.jsonl"
    pool = Path(a.pool_parquet) if a.pool_parquet else run_dir / "data" / "train.parquet"
    out = run_dir / "arm_data" / "train.parquet"
    try:
        rep = prepare(spines=spines, pool_parquet=pool, val_parquet=a.val_parquet,
                      dev500_ids=a.dev500_ids, out_parquet=out,
                      expected_with_spine=a.expect_with_spine)
    except (pb.PoolProvenanceError, OSError, ValueError, KeyError) as exc:
        print("status: FAIL", flush=True)
        print("rc: 4", flush=True)
        print("failures: 1", flush=True)
        print(f"stop: {type(exc).__name__}: {exc}", flush=True)
        return 4
    import shutil as _sh
    val_dst = run_dir / "arm_data" / "val.parquet"
    _sh.copyfile(a.val_parquet, val_dst)
    import os as _os
    _os.chmod(val_dst, 0o600)
    rep["val_copy"] = str(val_dst)
    print(f"prepare: {json.dumps(rep, sort_keys=True)}", flush=True)
    print(f"train_parquet: {out}", flush=True)
    print("status: OK", flush=True)
    print("rc: 0", flush=True)
    print(f"calls: {rep['keep']}", flush=True)
    print("failures: 0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
