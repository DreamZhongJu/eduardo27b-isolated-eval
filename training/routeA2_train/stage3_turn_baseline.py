"""T-035 inbox #6 baseline from an existing Stage 3 pilot run (read-only, numbers only).

Per training step: visible tokens per teacher turn (turn-weighted) and teacher turns per dialogue,
computed from the numeric rollout rows in ``routeA-metrics/*.jsonl``. Rows (split=train) are
ordered by ``ts_ns`` and assigned to steps by each step's ``routeA_metrics.n_rollouts``; the step's
``u`` mean is recomputed from the same rows and compared with ``step-statistics`` as a check.

usage: python stage3_turn_baseline.py RUN_DIR
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List


def load_rows(metrics_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(metrics_dir.glob("routeA-metrics-*.jsonl")):
        if p.is_symlink():
            continue
        with p.open("r", encoding="ascii") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("split") == "train" and isinstance(r.get("ts_ns"), int):
                    rows.append(r)
    rows.sort(key=lambda r: r["ts_ns"])
    return rows


def step_baselines(run_dir: Path) -> List[Dict[str, Any]]:
    steps = {}
    for p in (run_dir / "step-statistics").glob("*.json"):
        if p.stem.isdigit():
            steps[int(p.stem)] = json.loads(p.read_text(encoding="utf-8"))
    rows = load_rows(run_dir / "routeA-metrics")
    out: List[Dict[str, Any]] = []
    pos = 0
    for st in sorted(steps):
        ra = steps[st].get("routeA_metrics", {})
        n = int(ra.get("n_rollouts", 0))
        seg = rows[pos: pos + n]
        pos += n
        turns = sum(int(r.get("num_turns", 0)) for r in seg)
        vis = sum(float(r.get("visible_tokens_mean", 0.0)) * int(r.get("num_turns", 0)) for r in seg)
        u_rows = sum(float(r.get("simple_u", 0.0)) for r in seg) / len(seg) if seg else 0.0
        u_step = float(ra.get("metrics", {}).get("eduardo/routeA2_u_mean", 0.0))
        out.append(
            {
                "step": st,
                "n_rollouts": n,
                "rows_assigned": len(seg),
                "visible_tokens_per_turn": vis / turns if turns else 0.0,
                "turns_per_dialogue": turns / len(seg) if seg else 0.0,
                "u_mean_rows": u_rows,
                "u_mean_step_stats": u_step,
                "u_check_ok": abs(u_rows - u_step) < 1e-6 and len(seg) == n,
            }
        )
    return out


def main() -> int:
    run_dir = Path(sys.argv[1])
    res = step_baselines(run_dir)
    for r in res:
        print(
            f"step{r['step']}_baseline: vis_tok_turn={r['visible_tokens_per_turn']:.1f} "
            f"turns_dlg={r['turns_per_dialogue']:.3f} n={r['rows_assigned']}/{r['n_rollouts']} "
            f"u_rows={r['u_mean_rows']:.4f} u_step={r['u_mean_step_stats']:.4f} check_ok={r['u_check_ok']}"
        )
    ok = bool(res) and all(r["u_check_ok"] for r in res)
    print(f"status: {'T035_TURN_BASELINE_DONE' if ok else 'T035_TURN_BASELINE_CHECK_FAILED'}")
    print(f"rc: {0 if ok else 1}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
