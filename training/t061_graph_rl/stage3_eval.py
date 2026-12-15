"""Stage 3 Dev-500 comparison: per-problem paired delta with ``k`` segments per problem,
leak guardrail, 12-14 tightened reading rule, and attached T-062 Task 2 decomposition (0 GPU).

Statistics reuse T-062's ``dev_power.paired_problem_diffs`` + ``bootstrap_paired_delta``
(by-problem resample only, 10,000 draws, seed 42, 2.5/97.5 percentiles).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from training.t062_dev_power import dev_power as dp

FIELDS = ("self", "author")
FIELD_NAME = dp.METRIC_FIELDS            # self -> wnorm_g_over_w, author -> author_transfer_g
POINT_HINT = 0.02
LEAK_GUARDRAIL_PP = 0.03                 # > 3 percentage points AND CI lower bound > 0
T062_MIN_CELL_SEGS = 20
T062_MIN_CELL_PROBS = 10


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


def _gate_val(rec: Mapping[str, Any], gate_key: str) -> float:
    if gate_key in rec and rec[gate_key] is not None:
        return float(int(bool(rec[gate_key])))
    gates = rec.get("gates")
    if isinstance(gates, Mapping):
        if gate_key in gates and gates[gate_key] is not None:
            return float(int(bool(gates[gate_key])))
        if gate_key == "leak_rej" and "no_leak" in gates:
            return 1.0 if str(gates["no_leak"]).upper() == "REJECT" else 0.0
        if gate_key == "teach_rej" and "teaching" in gates:
            return 1.0 if str(gates["teaching"]).upper() == "REJECT" else 0.0
    return float("nan")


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
        "mean_a": float(np.mean(mean_a)),
        "mean_b": float(np.mean(mean_b)),
        "delta": point,
        "lo": boot["lo"],
        "hi": boot["hi"],
        "halfwidth": boot["halfwidth"],
        "significant": bool(boot["lo"] > 0.0),
    }


def paired_gate_delta(
    rows: Sequence[Mapping[str, Any]], arm_a: str, arm_b: str, gate_key: str, k: int
) -> dict[str, Any]:
    segs = select_segments(rows, k)
    sel_a = [r for r in segs if str(r["arm"]) == arm_a]
    sel_b = [r for r in segs if str(r["arm"]) == arm_b]
    vals_a = np.array([_gate_val(r, gate_key) for r in sel_a], dtype=np.float64)
    codes_a = np.array([str(r["source_id"]) for r in sel_a], dtype=object)
    vals_b = np.array([_gate_val(r, gate_key) for r in sel_b], dtype=np.float64)
    codes_b = np.array([str(r["source_id"]) for r in sel_b], dtype=object)
    common, diffs = dp.paired_problem_diffs(vals_a, codes_a, vals_b, codes_b)
    if common.size == 0:
        return {"gate": gate_key, "a": arm_a, "b": arm_b, "k": int(k), "n": 0}
    _, mean_a, mean_b = dp.paired_problem_means(vals_a, codes_a, vals_b, codes_b)
    boot = dp.bootstrap_paired_delta(mean_a, mean_b, int(common.size))
    point = float(np.mean(diffs))
    return {
        "gate": gate_key,
        "a": arm_a,
        "b": arm_b,
        "k": int(k),
        "n": int(common.size),
        "rate_a": float(np.mean(mean_a)),
        "rate_b": float(np.mean(mean_b)),
        "delta": point,
        "lo": boot["lo"],
        "hi": boot["hi"],
        "halfwidth": boot["halfwidth"],
    }


def verdict(delta: Mapping[str, Any]) -> str:
    """Legacy per-row helper (kept for backwards compatibility with Stage 0 tests)."""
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


def tightened_verdict(main: Mapping[str, Any], leak_guardrail_triggered: bool) -> str:
    """12-14 tightened card reading rule: useful iff CI lower bound > 0 AND leak guardrail not triggered."""
    if not main.get("n"):
        return "no_data"
    if float(main["lo"]) > 0.0 and not bool(leak_guardrail_triggered):
        return "useful"
    return "close_graphgpo_rl"


def run_t062_task2(rows: Sequence[Mapping[str, Any]], *, arms: Sequence[str] = ("B40", "G40", "S0")) -> dict[str, Any]:
    """T-062 Task 2: lost-dialogue decomposition across 4 fixed dimensions (0 GPU, CPU).

    Stop-line: missing gate or finish_reason fields raises Stage3InputError.
    """
    required_check = list(rows)
    if not required_check:
        raise Stage3InputError("T-062 Task 2: no rows")
    for r in required_check[:50]:
        if "finish_reason" not in r:
            raise Stage3InputError("T-062 Task 2 stop-line: missing 'finish_reason'")
        if math.isnan(_gate_val(r, "teach_rej")) or math.isnan(_gate_val(r, "leak_rej")):
            raise Stage3InputError("T-062 Task 2 stop-line: missing gate fields (teach_rej/leak_rej)")
        if "ever_solved" not in r or "worked_boxed_correct" not in r:
            raise Stage3InputError("T-062 Task 2 stop-line: missing ever_solved/worked_boxed_correct")

    out: dict[str, Any] = {}
    for arm in arms:
        arm_rows = [r for r in rows if str(r["arm"]) == arm]
        if not arm_rows:
            continue
        by_prob: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in arm_rows:
            by_prob[str(r["source_id"])].append(r)

        def _is_lost(r: Mapping[str, Any], dim: str) -> bool:
            if dim == "ever_solved":
                return not bool(r.get("ever_solved"))
            if dim == "worked_boxed_correct":
                return not bool(r.get("worked_boxed_correct"))
            if dim == "dual_gates":
                return _gate_val(r, "teach_rej") > 0.5 or _gate_val(r, "leak_rej") > 0.5
            if dim == "token_budget":
                return str(r.get("finish_reason") or "") == "token_budget"
            raise ValueError(dim)

        dims_out: dict[str, Any] = {}
        for dim in ("ever_solved", "worked_boxed_correct", "dual_gates", "token_budget"):
            lost_rows = [r for r in arm_rows if _is_lost(r, dim)]
            ok_rows = [r for r in arm_rows if not _is_lost(r, dim)]
            lost_probs = {str(r["source_id"]) for r in lost_rows}
            ok_probs = {str(r["source_id"]) for r in ok_rows}
            both_probs = sorted(lost_probs & ok_probs)
            all_lost_probs = sorted(lost_probs - ok_probs)

            def _mean_f(rs: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
                vs = [_num(r.get(key)) for r in rs]
                vs = [v for v in vs if math.isfinite(v)]
                return float(np.mean(vs)) if vs else None

            entry: dict[str, Any] = {
                "n_lost_segs": len(lost_rows),
                "n_ok_segs": len(ok_rows),
                "n_lost_probs": len(lost_probs),
                "n_ok_probs": len(ok_probs),
                "n_paired_probs": len(both_probs),
                "n_all_lost_probs": len(all_lost_probs),
                "lost_mean_self": _mean_f(lost_rows, FIELD_NAME["self"]),
                "ok_mean_self": _mean_f(ok_rows, FIELD_NAME["self"]),
                "lost_mean_author": _mean_f(lost_rows, FIELD_NAME["author"]),
                "ok_mean_author": _mean_f(ok_rows, FIELD_NAME["author"]),
            }
            min_cell_ok = (
                len(lost_rows) >= T062_MIN_CELL_SEGS
                and len(ok_rows) >= T062_MIN_CELL_SEGS
                and len(both_probs) >= T062_MIN_CELL_PROBS
            )
            entry["min_cell_ok"] = min_cell_ok
            if min_cell_ok:
                for fname, mkey in FIELD_NAME.items():
                    ma, mb = [], []
                    for pid in both_probs:
                        p_ok = [_num(r.get(mkey)) for r in by_prob[pid] if not _is_lost(r, dim)]
                        p_lo = [_num(r.get(mkey)) for r in by_prob[pid] if _is_lost(r, dim)]
                        p_ok = [v for v in p_ok if math.isfinite(v)]
                        p_lo = [v for v in p_lo if math.isfinite(v)]
                        if p_ok and p_lo:
                            ma.append(float(np.mean(p_ok)))
                            mb.append(float(np.mean(p_lo)))
                    if len(ma) >= T062_MIN_CELL_PROBS:
                        a_arr = np.asarray(ma, dtype=np.float64)
                        b_arr = np.asarray(mb, dtype=np.float64)
                        boot = dp.bootstrap_paired_delta(a_arr, b_arr, len(ma))
                        entry[f"paired_ok_minus_lost_{fname}"] = {
                            "n_probs": len(ma),
                            "diff": float(np.mean(a_arr - b_arr)),
                            "lo": boot["lo"],
                            "hi": boot["hi"],
                        }
                # Within-problem replacement estimate (hypothetical, not upper bound, never summed)
                orig_vals, repl_vals = [], []
                for pid, rs in sorted(by_prob.items()):
                    p_all = [_num(r.get(FIELD_NAME["self"])) for r in rs]
                    p_all_ok = [_num(r.get(FIELD_NAME["self"])) for r in rs if not _is_lost(r, dim)]
                    p_all_f = [v for v in p_all if math.isfinite(v)]
                    p_ok_f = [v for v in p_all_ok if math.isfinite(v)]
                    if not p_all_f:
                        continue
                    orig_mean = float(np.mean(p_all_f))
                    orig_vals.append(orig_mean)
                    if p_ok_f:
                        ok_mean = float(np.mean(p_ok_f))
                        rep_list = [ok_mean if _is_lost(r, dim) else _num(r.get(FIELD_NAME["self"])) for r in rs]
                        rep_list = [v for v in rep_list if math.isfinite(v)]
                        repl_vals.append(float(np.mean(rep_list)) if rep_list else orig_mean)
                    else:
                        # All segments in this problem are lost -> do NOT replace
                        repl_vals.append(orig_mean)
                if orig_vals:
                    entry["replacement_self_delta"] = float(np.mean(repl_vals) - np.mean(orig_vals))
            dims_out[dim] = entry

        # Overlap cross-tab of the 3 lost categories (not_solved, gate_rej, token_budget) + union
        c_ns = c_gr = c_tb = c_ns_gr = c_ns_tb = c_gr_tb = c_all3 = c_union = 0
        for r in arm_rows:
            ns = _is_lost(r, "ever_solved")
            gr = _is_lost(r, "dual_gates")
            tb = _is_lost(r, "token_budget")
            if ns: c_ns += 1
            if gr: c_gr += 1
            if tb: c_tb += 1
            if ns and gr: c_ns_gr += 1
            if ns and tb: c_ns_tb += 1
            if gr and tb: c_gr_tb += 1
            if ns and gr and tb: c_all3 += 1
            if ns or gr or tb: c_union += 1
        out[arm] = {
            "n_segs": len(arm_rows),
            "n_probs": len(by_prob),
            "dimensions": dims_out,
            "overlap": {
                "not_solved": c_ns,
                "gate_rej": c_gr,
                "token_budget": c_tb,
                "not_solved_and_gate_rej": c_ns_gr,
                "not_solved_and_token_budget": c_ns_tb,
                "gate_rej_and_token_budget": c_gr_tb,
                "all_three": c_all3,
                "union": c_union,
            },
        }
    return out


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

    gates_table = []
    for gk in ("leak_rej", "teach_rej"):
        for a, b in pairs:
            gates_table.append(paired_gate_delta(rows, a, b, gk, k))
    leak_gb = next(g for g in gates_table if g["gate"] == "leak_rej" and g["a"] == arm_g and g["b"] == arm_b)
    leak_triggered = bool(
        leak_gb.get("n")
        and float(leak_gb["delta"]) > LEAK_GUARDRAIL_PP
        and float(leak_gb["lo"]) > 0.0
    )
    final_verdict = tightened_verdict(main, leak_triggered)
    out: dict[str, Any] = {
        "k": int(k),
        "table": table,
        "gates": gates_table,
        "main": main,
        "base_arm_gain": base_gain,
        "base_limited": bool(base_gain.get("n") and base_gain["lo"] <= 0.0),
        "leak_guardrail": {
            "triggered": leak_triggered,
            "threshold_pp": LEAK_GUARDRAIL_PP,
            **leak_gb,
        },
        "tightened_verdict": final_verdict,
    }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 3 paired delta on Dev-500 + T-062 Task 2")
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--segments-per-problem", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run-t062-task2", action="store_true", default=False)
    a = ap.parse_args(argv)
    rows = load_records(a.records)
    res = report(rows, k=a.segments_per_problem)
    if a.run_t062_task2:
        res["t062_task2"] = run_t062_task2(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    m = res["main"]
    lg = res["leak_guardrail"]
    print(f"status: {'OK' if math.isfinite(m.get('delta', float('nan'))) else 'NO_DATA'}")
    print("rc: 0")
    print(f"calls: {len(rows)}")
    print("failures: 0")
    print(f"k: {res['k']}")
    print(f"n_problems: {int(m.get('n', 0))}")
    print(f"delta: {m.get('delta')}")
    print(f"ci: [{m.get('lo')}, {m.get('hi')}]")
    print(f"leak_diff: {lg.get('delta')} / leak_ci: [{lg.get('lo')}, {lg.get('hi')}] / leak_guardrail: {int(lg['triggered'])}")
    print(f"verdict: {res['tightened_verdict']}")
    print(f"base_limited: {int(res['base_limited'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
