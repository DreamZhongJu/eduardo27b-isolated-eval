"""Training pool vs Dev-500 / Dev-100 disjointness, and the test-set path guard.

The unit tests drive this on synthetic id sets; the real parquet and id files live on Pro 5000
only, so the real assertion runs there as a 0-card preflight (``preflight_server_facts.py``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from training.t059_graph_probe import graph_probe as gp

ID_ALIASES = ("source_id", "problem_id", "id", "orig_problem_id", "prob_id")


class PoolOverlapError(RuntimeError):
    pass


def guard_paths(paths: Iterable[Any]) -> None:
    gp.guard_paths(list(paths))


def normalize_ids(values: Iterable[Any]) -> set[str]:
    return {str(v).strip() for v in values if str(v or "").strip()}


def source_ids_from_extra_infos(extra_infos: Sequence[Mapping[str, Any]]) -> set[str]:
    return normalize_ids((e or {}).get("source_id") for e in extra_infos)


def load_parquet_source_ids(path: Path) -> set[str]:
    import pyarrow.parquet as pq

    guard_paths([path])
    col = pq.ParquetFile(str(path)).read(columns=["extra_info"]).column("extra_info").to_pylist()
    return source_ids_from_extra_infos(col)


def load_jsonl_ids(path: Path, aliases: Sequence[str] = ID_ALIASES) -> set[str]:
    guard_paths([path])
    out: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if isinstance(rec, dict):
                for a in aliases:
                    if a in rec:
                        out.add(str(rec[a]).strip())
                        break
                else:
                    raise PoolOverlapError(f"{path.name}: no id field among {aliases}")
            else:
                out.add(str(rec).strip())
    return {v for v in out if v}


def overlap_counts(a: set[str], b: set[str]) -> dict[str, Any]:
    common = sorted(a & b)
    return {"n_a": len(a), "n_b": len(b), "n_common": len(common), "examples": common[:5]}


def check_disjoint(a: set[str], b: set[str], *, label_a: str, label_b: str) -> dict[str, Any]:
    out = overlap_counts(a, b)
    out.update({"label_a": label_a, "label_b": label_b})
    if out["n_common"]:
        raise PoolOverlapError(
            f"{label_a} ∩ {label_b} = {out['n_common']} ids, e.g. {out['examples']}"
        )
    return out


def guard_all(
    *,
    train_ids: set[str],
    dev500_ids: set[str],
    dev100_ids: set[str],
    train_path: Optional[Path] = None,
    dev500_path: Optional[Path] = None,
    dev100_path: Optional[Path] = None,
) -> dict[str, Any]:
    for p in (train_path, dev500_path, dev100_path):
        if p is not None:
            guard_paths([p])
    rep: dict[str, Any] = {
        "n_train": len(train_ids),
        "n_dev500": len(dev500_ids),
        "n_dev100": len(dev100_ids),
        "train_dev500": overlap_counts(train_ids, dev500_ids),
        "train_dev100": overlap_counts(train_ids, dev100_ids),
        "dev500_dev100": overlap_counts(dev500_ids, dev100_ids),
        "pool_minus_dev500": len(train_ids - dev500_ids),
        "pool_minus_dev500_dev100": len(train_ids - dev500_ids - dev100_ids),
    }
    bad = [k for k in ("train_dev500", "train_dev100", "dev500_dev100") if rep[k]["n_common"]]
    if bad:
        raise PoolOverlapError("; ".join(f"{k}={rep[k]['n_common']}" for k in bad))
    return rep
