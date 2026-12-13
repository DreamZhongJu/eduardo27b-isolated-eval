"""Stage 1 item 3: empirical-graph A^G vs the pre-defined ladder A^G on the smoke rollouts.

Reads the hook's per-step dump (node names, tutor turns, A^G; no text), rebuilds the same
segments, recomputes A^G with ``graph_probe.empirical_distances`` (a real state-transition graph
and shortest paths to CONSOLIDATED), and reports the agreement. Descriptive only.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from training.t059_graph_probe import graph_probe as gp
from training.t060_student_graph import student_graph as sg
from training.t061_graph_rl import graph_advantage as ga
from training.t061_graph_rl import pool_guard as pg

GOAL_MISSING = "CONSOLIDATED"


def load_dump(path: Path) -> list[dict[str, Any]]:
    pg.guard_paths([path])
    out = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    if not out:
        raise RuntimeError(f"empty segment dump: {path}")
    return out


def to_segments(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    segs = []
    for r in rows:
        steps = [(int(t), str(a), str(b))
                 for t, a, b in zip(r["tutor"], r["anchor"], r["next"])]
        segs.append({"source_id": str(r["uid"]), "dialogue_idx": int(r["didx"]),
                     "steps": steps, "teach_rej": bool(int(r.get("teach_rej", 0))),
                     "excluded": False})
    return segs


def compare(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    segs = to_segments(rows)
    base = ga.step_advantages_with_veto(segs, veto_mode="exclude")
    dist_emp = gp.empirical_distances(segs)
    emp = gp.step_advantages([dict(s, steps=s["steps"]) for s in segs], dist_emp)
    flat_b, flat_e = [], []
    for b, e in zip(base, emp):
        for x, y in zip(b, e):
            flat_b.append(float(x))
            flat_e.append(float(y))
    a = np.asarray(flat_b, dtype=np.float64)
    c = np.asarray(flat_e, dtype=np.float64)
    n = int(a.size)
    corr = float(np.corrcoef(a, c)[0, 1]) if n > 2 and a.std() > 0 and c.std() > 0 else float("nan")
    agree_exact = float(np.mean(np.abs(a - c) <= 1e-6)) if n else float("nan")
    agree_sign = float(np.mean(np.sign(a) == np.sign(c))) if n else float("nan")
    edges_seen = Counter((x, y) for s in segs for _, x, y in s["steps"])
    ladder_nodes = set(ga.ladder_distances())
    seen_nodes = {x for e in edges_seen for x in e}
    missing_nodes = sorted(ladder_nodes - set(dist_emp))
    unreached = [n_ for n_ in missing_nodes if n_ != GOAL_MISSING]
    return {
        "segments": len(segs),
        "steps": n,
        "corr": corr,
        "agree_exact": agree_exact,
        "agree_sign": agree_sign,
        "edges_observed": len(edges_seen),
        "nodes_seen": len(seen_nodes),
        "nodes_missing_in_empirical_graph": len(missing_nodes),
        "nodes_missing_examples": missing_nodes[:5],
        "dist_empirical": {k: float(v) for k, v in sorted(dist_emp.items())},
        "dist_ladder": {k: float(v) for k, v in sorted(ga.ladder_distances().items())},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 1 item 3 empirical-graph comparison")
    ap.add_argument("--segments", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=0, help="0 = all dumped steps pooled")
    a = ap.parse_args(argv)
    rows = load_dump(a.segments)
    if a.step:
        rows = [r for r in rows if int(r["step"]) == a.step]
    by_step: dict[int, int] = Counter(int(r["step"]) for r in rows)
    res = {"pooled": compare(rows), "steps_included": sorted(by_step)}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    p = res["pooled"]
    print(f"segments: {p['segments']}")
    print(f"steps: {p['steps']}")
    print(f"corr: {p['corr']}")
    print(f"agree_exact: {p['agree_exact']}")
    print(f"agree_sign: {p['agree_sign']}")
    print(f"edges_observed: {p['edges_observed']}")
    print(f"nodes_missing_in_empirical_graph: {p['nodes_missing_in_empirical_graph']}")
    print(f"dist_empirical: {json.dumps(p['dist_empirical'], sort_keys=True)}")
    print("status: OK")
    print("rc: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
