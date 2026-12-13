"""Stage 1/2 empirical-graph A^G vs pre-defined ladder A^G comparison (0 GPU, CPU).

Reads the hook's per-step dump (node names, tutor turns, A^G; no text), rebuilds the same
segments, recomputes A^G with empirical shortest-path distances to each requested goal
(CONSOLIDATED and SOLVED by default), and reports correlation and agreement.
Wraps T-059's vendored ComplexGraph locally without modifying T-059 source files.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from training.t059_graph_probe import graph_probe as gp
from training.t061_graph_rl import graph_advantage as ga
from training.t061_graph_rl import pool_guard as pg

DEFAULT_GOALS = ("CONSOLIDATED", "SOLVED")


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


def empirical_distances_for_goal(
    segs: Sequence[Mapping[str, Any]],
    goal: str = "CONSOLIDATED",
) -> Optional[dict[str, float]]:
    """Compute all-to-goal shortest paths on the empirical transition graph.

    Returns None if ``goal`` was never observed in ``segs``.
    """
    core_graph, _, _ = gp.load_vendor()
    g = core_graph.ComplexGraph()
    for s in segs:
        for _, a, b in s["steps"]:
            g.add_edge(a, b)
    if goal not in g.nodes:
        return None
    dist, _ = g.all_to_target_shortest_paths(goal)
    return {k: float(v) for k, v in dist.items()}


def compare(rows: Sequence[Mapping[str, Any]], *, goal: str = "CONSOLIDATED") -> dict[str, Any]:
    segs = to_segments(rows)
    base = ga.step_advantages_with_veto(segs, veto_mode="exclude")
    edges_seen = Counter((x, y) for s in segs for _, x, y in s["steps"])
    seen_nodes = {x for e in edges_seen for x in e}
    ladder_nodes = set(ga.ladder_distances())
    dist_emp = empirical_distances_for_goal(segs, goal=goal)
    if dist_emp is None:
        return {
            "goal": goal,
            "status": "undefined",
            "reason": f"{goal} never observed in segments",
            "segments": len(segs),
            "steps": sum(len(s["steps"]) for s in segs),
            "corr": None,
            "agree_exact": None,
            "agree_sign": None,
            "edges_observed": len(edges_seen),
            "nodes_seen": len(seen_nodes),
            "nodes_missing_in_empirical_graph": len(ladder_nodes),
            "nodes_missing_examples": sorted(ladder_nodes)[:5],
            "dist_empirical": {},
            "dist_ladder": {k: float(v) for k, v in sorted(ga.ladder_distances().items())},
        }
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
    missing_nodes = sorted(ladder_nodes - set(dist_emp))
    return {
        "goal": goal,
        "status": "ok",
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


def compare_multi(
    rows: Sequence[Mapping[str, Any]],
    goals: Sequence[str] = DEFAULT_GOALS,
) -> dict[str, dict[str, Any]]:
    return {g: compare(rows, goal=g) for g in goals}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 empirical-graph comparison (dual endpoint)")
    ap.add_argument("--segments", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=0, help="0 = all dumped steps pooled")
    ap.add_argument("--goals", default=",".join(DEFAULT_GOALS), help="comma-separated goal nodes")
    a = ap.parse_args(argv)
    rows = load_dump(a.segments)
    if a.step:
        rows = [r for r in rows if int(r["step"]) == a.step]
    by_step: dict[int, int] = Counter(int(r["step"]) for r in rows)
    goals = [g.strip() for g in str(a.goals).split(",") if g.strip()]
    by_goal = compare_multi(rows, goals=goals)
    res = {
        "by_goal": by_goal,
        "pooled": by_goal.get("CONSOLIDATED", next(iter(by_goal.values()))),
        "steps_included": sorted(by_step),
    }
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    for g, p in by_goal.items():
        print(f"goal[{g}].status: {p['status']}")
        print(f"goal[{g}].segments: {p['segments']} / steps: {p['steps']}")
        print(f"goal[{g}].corr: {p['corr']} / agree_exact: {p['agree_exact']} / agree_sign: {p['agree_sign']}")
        print(f"goal[{g}].edges_observed: {p['edges_observed']} / nodes_missing: {p['nodes_missing_in_empirical_graph']}")
    print("status: OK")
    print("rc: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
