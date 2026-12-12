"""Stage 3 Dev-500 comparison: per-problem paired delta with ``k`` segments per problem.

Input is one JSONL of evaluation segments (numeric fields only), one row per generated dialogue::

    {"arm": "S0" | "B40" | "G40", "source_id": "...", "dialogue_idx": 0,
     "wnorm_g_over_w": 0.0123, "author_transfer_g": 0.0101}

Non-finite / missing metric values are dropped per field. Statistics are T-062's
``dev_power.paired_problem_diffs`` + ``bootstrap_paired_delta`` (by-problem resample only,
10,000 draws, seed 42, 2.5/97.5 percentiles) so the pairing formula is shared, not reimplemented.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from training.t062_dev_power import dev_power as dp

FIELDS = ("self", "author")
FIELD_NAME = dp.METRIC_FIELDS            # self -> wnorm_g_over_w, author -> author_transfer_g
POINT_HINT = 0.02


class Stage3InputError(RuntimeError):
    pass


def _num(v: Any) -> float:
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_records(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for key in ("arm", "source_id"):
                if key not in rec:
                    raise Stage3InputError(f"record missing {key!r}")
            rows.append(rec)
    if not rows:
        raise Stage3InputError(f"no records in {path}")
    return rows


def select_segments(rows: Sequence[Mapping[str, Any]], k: int) -> list[dict[str, Any]]:
    """Keep the first ``k`` segments of every (arm, problem), ordered by dialogue_idx."""
    if int(k) < 1:
        raise Stage3InputError(f"segments per problem must be >= 1, got {k}")
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((str(r["arm"]), str(r["source_id"])), []).append(r)
    out: list[dict[str, Any]] = []
    for key in sorted(grouped):
        segs = sorted(grouped[key], key=lambda r: int(r.get("dialogue_idx", 0)))
        out.extend(dict(r) for r in segs[: int(k)])
    return out


def _arrays(rows: Sequence[Mapping[str, Any]], arm: str, field: str) -> tuple[np.ndarray, np.ndarray]:
    sel = [r for r in rows if str(r["arm"]) == arm]
    codes = np.array([str(r["source_id"]) for r in sel], dtype=object)
    vals = np.array([_num(r.get(FIELD_NAME[field])) for r in sel], dtype=np.float64)
    return vals, codes


def paired_delta(
    rows: Sequence[Mapping[str, Any]], arm_a: str, arm_b: str, field: str, k: int
) -> dict[str, Any]:
    segs = select_segments(rows, k)
    vals_a, codes_a = _arrays(segs, arm_a, field)
    vals_b, codes_b = _arrays(segs, arm_b, field)
    common, diffs = dp.paired_problem_diffs(vals_a, codes_a, vals_b, codes_b)
    if common.size == 0:
        return {"field": FIELD_NAME[field], "a": arm_a, "b": arm_b, "k": int(k), "n": 0}
    _, mean_a, mean_b = dp.paired_problem_means(vals_a, codes_a, vals_b, codes_b)
    boot = dp.bootstrap_paired_delta(mean_a, mean_b, int(common.size))
    point = float(np.mean(diffs))
    return {
        "field": FIELD_NAME[field],
        "a": arm_a,
        "b": arm_b,
        "k": int(k),
        "n": int(common.size),
        "delta": point,
        "lo": boot["lo"],
        "hi": boot["hi"],
        "halfwidth": boot["halfwidth"],
        "significant": bool(boot["lo"] > 0.0),
    }


def verdict(delta: Mapping[str, Any]) -> str:
    if not delta.get("n"):
        return "no_data"
    lo, hi, point = delta["lo"], delta["hi"], delta["delta"]
    if lo > 0.0:
        return "useful"
    if point >= POINT_HINT:
        return "direction_not_significant"
    if hi < 0.0:
        return "dead_negative"
    return "dead"


def report(rows: Sequence[Mapping[str, Any]], *, k: int, arm_b: str = "B40", arm_g: str = "G40",
           s0: str = "S0") -> dict[str, Any]:
    pairs = [(arm_g, arm_b), (arm_g, s0), (arm_b, s0)]
    table = []
    for field in FIELDS:
        for a, b in pairs:
            d = paired_delta(rows, a, b, field, k)
            d["verdict"] = verdict(d)
            table.append(d)
    main = next(d for d in table if d["a"] == arm_g and d["b"] == arm_b and d["field"] == FIELD_NAME["self"])
    base_gain = next(d for d in table if d["a"] == arm_b and d["b"] == s0 and d["field"] == FIELD_NAME["self"])
    out = {
        "k": int(k),
        "table": table,
        "main": main,
        "base_arm_gain": base_gain,
        "base_limited": bool(base_gain.get("n") and base_gain["lo"] <= 0.0),
    }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 3 paired delta on Dev-500")
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--segments-per-problem", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows = load_records(a.records)
    res = report(rows, k=a.segments_per_problem)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    m = res["main"]
    print(f"status: {'OK' if math.isfinite(m.get('delta', float('nan'))) else 'NO_DATA'}")
    print("rc: 0")
    print(f"calls: {len(rows)}")
    print("failures: 0")
    print(f"k: {res['k']}")
    print(f"n_problems: {int(m.get('n', 0))}")
    print(f"delta: {m.get('delta')}")
    print(f"ci: [{m.get('lo')}, {m.get('hi')}]")
    print(f"verdict: {m.get('verdict')}")
    print(f"base_limited: {int(res['base_limited'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
