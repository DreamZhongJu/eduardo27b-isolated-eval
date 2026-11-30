#!/usr/bin/env python3
"""T-033 inbox #6 / #7: Route A vs A-group paired gains on Author 494, plus splits.

CPU only. Reads existing result JSONs / the T-018 per-problem table and writes
aggregate numbers only: no problem text, answers, dialogue, judge reasoning or
row ids are printed or written.

- #6: Route A - A-group (T-020) paired Delta_transfer / Delta_same, bootstrap
  10,000 draws, seed 42, via the frozen ``paired_gain.py`` exactly as T-020
  verdict B. Not-worse rule: CI low of Delta_transfer diff >= -0.04.
  Self-check: A-group - base must reproduce T-020's published numbers.
- #7: the same paired diff inside groups of Route A's dialogue end reason
  (token_budget / end_of_conversation / max_teacher_turns) and of Route A's
  blanked teacher turns (0 / 1 / >=2), with each group's contribution
  n_g / N * diff_g to the overall diff.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PAIRED_DIR = HERE.parent / "paired_gain"
if str(PAIRED_DIR) not in sys.path:
    sys.path.insert(0, str(PAIRED_DIR))

import paired_gain as pg  # noqa: E402

DEFAULT_BASE = Path(os.environ.get("PRO5000_BASE", str(Path.home() / "bzhang" / "a_group_pro5000")))
DEFAULT_AGROUP_JSON = (
    "runs/eval_author494_agroup_full_20261123_134421/a_group_step100/"
    "transfer_eval_a_group_step100_author494_pro5000_20261123_134533.json"
)
GROUPS = (("author494_transfer", "pre_t", "c_t"), ("author494_same", "pre_s", "c_s"))
END_REASONS = ("token_budget", "end_of_conversation", "max_teacher_turns")
BLANK_BUCKETS = ("0", "1", "ge2")
NOT_WORSE_FLOOR = -0.04
DRAWS = 10000
SEED = 42
TOL = 1e-9
# T-020 verdict B, A-group - base (T-018), as published in 结果/T-020.md.
T020_PUBLISHED = {
    "author494_transfer": (0.1864, 0.1459, 0.2280),
    "author494_same": (0.2767, 0.2318, 0.3213),
}
T020_AGROUP_DELTAS = {"delta_transfer": 0.3111, "delta_same": 0.4536}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _counts_from_rate(rate: float, total: int, field: str) -> int:
    raw = float(rate) * total
    rounded = int(round(raw))
    if not (0.0 <= float(rate) <= 1.0) or not math.isclose(raw, rounded, abs_tol=TOL):
        raise ValueError(f"{field} is not a multiple of 1/{total}")
    return rounded


def blank_bucket(n_blank: int) -> str:
    return "0" if n_blank <= 0 else ("1" if n_blank == 1 else "ge2")


def load_result_doc(path: Path, label: str) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Return (metrics, per-row info) from an author-style transfer_eval JSON."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    metrics = doc.get("metrics")
    convs = doc.get("conversations")
    if not isinstance(metrics, dict) or not isinstance(convs, list) or not convs:
        raise ValueError(f"{label}: result JSON missing metrics / conversations")
    k = int((doc.get("args") or {}).get("num_student_attempts", 16))
    infos: dict[int, dict[str, Any]] = {}
    for rec in convs:
        ridx = int(rec["row_index"])
        if ridx in infos:
            raise ValueError(f"{label}: more than one conversation for a row_index")
        n_turns = int(rec["num_teacher_turns"])
        n_blank = rec.get("num_blanked_teacher_turns")
        if n_blank is None:
            n_blank = round(float(rec["blanked_teacher_turn_rate"]) * n_turns)
        info = {
            "pre_t": float(rec["pre_solve_rate_transfer"]),
            "pre_s": float(rec["pre_solve_rate"]),
            "c_t": _counts_from_rate(rec["post_solve_transfer"], k, "post_solve_transfer"),
            "c_s": _counts_from_rate(rec["post_solve_same"], k, "post_solve_same"),
            "k": k,
            "delta_t": float(rec["delta_transfer"]),
            "delta_s": float(rec["delta_same"]),
            "end_reason": str(rec.get("end_reason") or "unknown"),
            "n_turns": n_turns,
            "n_blank": int(n_blank),
            "think": [float(x) for x in (rec.get("thinking_tokens") or [])],
        }
        # The author's per-problem delta must equal formula (4) on (pre, post).
        for pre_key, c_key, d_key in (("pre_t", "c_t", "delta_t"), ("pre_s", "c_s", "delta_s")):
            g = pg.normalized_gain(info[pre_key], info[c_key] / k)
            if abs(g - info[d_key]) > TOL:
                raise ValueError(f"{label}: per-problem delta != formula (4)")
        infos[ridx] = info
    for key, d_key in (("delta_transfer", "delta_t"), ("delta_same", "delta_s")):
        mean = sum(i[d_key] for i in infos.values()) / len(infos)
        if abs(mean - float(metrics[key])) > TOL:
            raise ValueError(f"{label}: recomputed {key} does not match metrics")
    return metrics, infos


def load_t018_table(path: Path) -> dict[int, dict[str, Any]]:
    infos: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            ridx = int(raw["row_index"])
            infos[ridx] = {
                "pre_t": float(raw["pre_solve_rate_transfer"]),
                "pre_s": float(raw["pre_solve_rate"]),
                "c_t": int(raw["post_transfer_correct"]),
                "c_s": int(raw["post_same_correct"]),
                "k_t": int(raw["post_transfer_total"]),
                "k_s": int(raw["post_same_total"]),
                "is_truncated": int(raw["is_truncated"]),
                "has_blanked_turn": int(raw["has_blanked_turn"]),
            }
    if not infos:
        raise ValueError("T-018 table is empty")
    return infos


def build_rows(cond_infos: dict[str, dict[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    """paired_gain rows, built like make_paired_csv.py (unit_id = str(row_index))."""
    rows: list[dict[str, Any]] = []
    line_no = 2
    for cond, infos in cond_infos.items():
        for ridx in sorted(infos):
            info = infos[ridx]
            for group, pre_key, c_key in GROUPS:
                total = info.get("k", info.get("k_t" if c_key == "c_t" else "k_s"))
                rows.append(
                    {
                        "unit_id": str(ridx),
                        "condition": cond,
                        "group": group,
                        "pre": float(f"{info[pre_key]:.17g}"),
                        "post_correct": int(info[c_key]),
                        "post_total": int(total),
                        "post_unknown": 0,
                        "line_no": line_no,
                    }
                )
                line_no += 1
    pg.validate_pre_consistency(rows)
    return rows


def paired(rows: list[dict[str, Any]], base: str, target: str, units: set[str] | None = None) -> dict[str, Any]:
    sub = rows if units is None else [r for r in rows if r["unit_id"] in units]
    out: dict[str, Any] = {}
    for group, _, _ in GROUPS:
        res = pg.evaluate_group(
            rows=sub,
            group=group,
            base_condition=base,
            target_condition=target,
            unknown_as_wrong=True,
            filter_high_pre=False,
            draws=DRAWS,
            seed=SEED,
        )
        out[group] = {"n_paired": res["n_paired"], "n_unpaired": res["n_unpaired_total"], "stats": res["stats"]}
    return out


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def split_table(
    rows: list[dict[str, Any]],
    route_a: dict[int, dict[str, Any]],
    a_group: dict[int, dict[str, Any]],
    key_fn: Any,
    labels: tuple[str, ...],
    overall: dict[str, Any],
) -> list[dict[str, Any]]:
    n_all = len(route_a)
    buckets: dict[str, set[int]] = {}
    for ridx, info in route_a.items():
        buckets.setdefault(key_fn(info), set()).add(ridx)
    ordered = list(labels) + sorted(set(buckets) - set(labels))
    table: list[dict[str, Any]] = []
    for label in ordered:
        ids = buckets.get(label, set())
        cell: dict[str, Any] = {"label": label, "n": len(ids), "share": len(ids) / n_all}
        if ids:
            res = paired(rows, "a_group", "route_a", {str(i) for i in ids})
            for group, _, _ in GROUPS:
                st = res[group]["stats"]
                tag = "dt" if group.endswith("transfer") else "ds"
                cell[f"route_a_{tag}"] = st["target_mean"]
                cell[f"a_group_{tag}"] = st["base_mean"]
                cell[f"diff_{tag}"] = st["diff_mean"]
                cell[f"diff_{tag}_ci"] = [st["diff_ci_low"], st["diff_ci_high"]]
                cell[f"contrib_{tag}"] = len(ids) / n_all * st["diff_mean"]
            cell["pre_t_mean"] = _mean([route_a[i]["pre_t"] for i in ids])
            cell["a_group_token_budget_rate"] = _mean([float(a_group[i]["end_reason"] == "token_budget") for i in ids])
            cell["a_group_blank_rate_turns"] = (
                sum(a_group[i]["n_blank"] for i in ids) / max(1, sum(a_group[i]["n_turns"] for i in ids))
            )
            turns = [t for i in ids for t in route_a[i]["think"]]
            cell["route_a_think_per_turn"] = _mean(turns)
        table.append(cell)
    for tag, group in (("dt", "author494_transfer"), ("ds", "author494_same")):
        total = sum(c.get(f"contrib_{tag}", 0.0) for c in table)
        if abs(total - overall[group]["stats"]["diff_mean"]) > 1e-9:
            raise ValueError("split contributions do not add up to the overall diff")
    return table


def model_diag(infos: dict[int, dict[str, Any]], metrics: dict[str, Any]) -> dict[str, Any]:
    ends: dict[str, int] = {}
    for info in infos.values():
        ends[info["end_reason"]] = ends.get(info["end_reason"], 0) + 1
    n_turns = sum(i["n_turns"] for i in infos.values())
    return {
        "n": len(infos),
        "end_reasons": dict(sorted(ends.items())),
        "token_budget_rate": ends.get("token_budget", 0) / len(infos),
        "token_budget_rate_metrics": metrics.get("token_budget_truncated_rate"),
        "blank_rate_turns": sum(i["n_blank"] for i in infos.values()) / max(1, n_turns),
        "dialogues_with_blank": sum(1 for i in infos.values() if i["n_blank"] > 0),
        "think_per_turn_metrics": metrics.get("thinking_tokens_avg_per_turn"),
    }


def _fmt_ci(mean: float, ci: list[float]) -> str:
    return f"{mean:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _stat_line(st: dict[str, Any]) -> str:
    return _fmt_ci(st["diff_mean"], [st["diff_ci_low"], st["diff_ci_high"]])


def _cell_line(c: dict[str, Any]) -> str:
    if not c["n"]:
        return "n=0"
    return (
        f"n={c['n']} share={c['share']:.4f} "
        f"dt_routeA={c['route_a_dt']:+.4f} dt_agroup={c['a_group_dt']:+.4f} "
        f"dt_diff={_fmt_ci(c['diff_dt'], c['diff_dt_ci'])} dt_contrib={c['contrib_dt']:+.4f} "
        f"ds_routeA={c['route_a_ds']:+.4f} ds_agroup={c['a_group_ds']:+.4f} "
        f"ds_diff={_fmt_ci(c['diff_ds'], c['diff_ds_ci'])} ds_contrib={c['contrib_ds']:+.4f} "
        f"pre_t={c['pre_t_mean']:.4f} agroup_trunc={c['a_group_token_budget_rate']:.4f} "
        f"agroup_blank_turns={c['a_group_blank_rate_turns']:.4f} "
        f"routeA_think={c['route_a_think_per_turn'] if c['route_a_think_per_turn'] is not None else float('nan'):.1f}"
    )


def find_routea_dir(base: Path) -> Path:
    cands = sorted(
        (p for p in (base / "runs").glob("t033_stage2_author494_*") if (p / "author494_summary.json").is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    if not cands:
        raise SystemExit("ERROR: no runs/t033_stage2_author494_* with author494_summary.json")
    return cands[-1]


def find_t018_csv(base: Path) -> Path:
    cands = sorted((base / "t018_bundle").rglob("t018_per_problem.csv"))
    if len(cands) != 1:
        raise SystemExit(f"ERROR: expected 1 t018_per_problem.csv under t018_bundle, found {len(cands)}")
    return cands[0]


def run(args: argparse.Namespace) -> dict[str, Any]:
    base = Path(args.base)
    ra_dir = Path(args.routea_dir) if args.routea_dir else find_routea_dir(base)
    ra_summary = json.loads((ra_dir / "author494_summary.json").read_text(encoding="utf-8"))
    ra_json = ra_dir / ra_summary["result_json"]
    ag_json = Path(args.agroup_json) if args.agroup_json else base / DEFAULT_AGROUP_JSON
    t018_csv = Path(args.t018_csv) if args.t018_csv else find_t018_csv(base)

    ra_metrics, route_a = load_result_doc(ra_json, "route_a")
    ag_metrics, a_group = load_result_doc(ag_json, "a_group")
    base_infos = load_t018_table(t018_csv)
    for key in ("delta_transfer", "delta_same"):
        if abs(float(ra_metrics[key]) - float(ra_summary["metrics"][key])) > TOL:
            raise ValueError(f"route_a {key} differs from author494_summary.json")
        if abs(float(ag_metrics[key]) - T020_AGROUP_DELTAS[key]) > 5e-5:
            raise ValueError(f"a_group {key} differs from T-020 published value")
    if not (set(route_a) == set(a_group) == set(base_infos)):
        raise ValueError("row_index sets differ between route_a, a_group and T-018 table")

    t018_manifest = t018_csv.parent / "t018_manifest.json"
    t018_sha = sha256_file(t018_csv)
    manifest_has = None
    if t018_manifest.is_file():
        manifest_has = t018_sha in t018_manifest.read_text(encoding="utf-8")

    rows = build_rows({"route_a": route_a, "a_group": a_group, "base": base_infos})
    ra_vs_ag = paired(rows, "a_group", "route_a")
    ra_vs_base = paired(rows, "base", "route_a")
    ag_vs_base = paired(rows, "base", "a_group")

    t020_ok = True
    for group, (m, lo, hi) in T020_PUBLISHED.items():
        st = ag_vs_base[group]["stats"]
        for got, want in ((st["diff_mean"], m), (st["diff_ci_low"], lo), (st["diff_ci_high"], hi)):
            t020_ok = t020_ok and abs(got - want) <= 5e-5

    dt_low = ra_vs_ag["author494_transfer"]["stats"]["diff_ci_low"]
    not_worse = dt_low >= NOT_WORSE_FLOOR - 1e-12

    by_end = split_table(rows, route_a, a_group, lambda i: i["end_reason"], END_REASONS, ra_vs_ag)
    by_blank = split_table(rows, route_a, a_group, lambda i: blank_bucket(i["n_blank"]), BLANK_BUCKETS, ra_vs_ag)

    n = len(base_infos)
    diag = {
        "route_a": model_diag(route_a, ra_metrics),
        "a_group": model_diag(a_group, ag_metrics),
        "base_t018": {
            "n": n,
            "token_budget_rate": sum(i["is_truncated"] for i in base_infos.values()) / n,
            "dialogues_with_blank": sum(i["has_blanked_turn"] for i in base_infos.values()),
            "end_reasons": None,
        },
    }
    return {
        "inputs": {
            "route_a_json_sha256": sha256_file(ra_json),
            "a_group_json_sha256": sha256_file(ag_json),
            "t018_csv_sha256": t018_sha,
            "t018_csv_sha_in_manifest": manifest_has,
            "paired_gain_py_sha256": sha256_file(PAIRED_DIR / "paired_gain.py"),
            "draws": DRAWS,
            "seed": SEED,
        },
        "n_problems": n,
        "route_a_minus_a_group": ra_vs_ag,
        "route_a_minus_base": ra_vs_base,
        "a_group_minus_base": ag_vs_base,
        "t020_reproduced": t020_ok,
        "not_worse_floor": NOT_WORSE_FLOOR,
        "not_worse": not_worse,
        "split_by_end_reason": by_end,
        "split_by_blank_turns": by_blank,
        "diagnostics": diag,
    }


def machine_lines(rep: dict[str, Any]) -> list[str]:
    ok = rep["t020_reproduced"]
    ra_ag = rep["route_a_minus_a_group"]
    lines = [
        f"status: {'T033_SPLIT_DONE' if ok else 'T033_SPLIT_T020_MISMATCH'}",
        f"rc: {0 if ok else 2}",
        "calls: 0",
        "failures: 0",
        f"n_problems: {rep['n_problems']}",
        f"routeA_minus_agroup_dt: {_stat_line(ra_ag['author494_transfer']['stats'])}",
        f"routeA_minus_agroup_ds: {_stat_line(ra_ag['author494_same']['stats'])}",
        f"routeA_minus_agroup_dt_p_gt0: {ra_ag['author494_transfer']['stats']['prop_diff_gt_zero']:.4f}",
        f"not_worse_rule: dt_ci_low>={rep['not_worse_floor']} -> {'PASS' if rep['not_worse'] else 'FAIL'}",
        f"routeA_minus_base_dt: {_stat_line(rep['route_a_minus_base']['author494_transfer']['stats'])}",
        f"routeA_minus_base_ds: {_stat_line(rep['route_a_minus_base']['author494_same']['stats'])}",
        f"agroup_minus_base_dt: {_stat_line(rep['a_group_minus_base']['author494_transfer']['stats'])}",
        f"agroup_minus_base_ds: {_stat_line(rep['a_group_minus_base']['author494_same']['stats'])}",
        f"t020_reproduced: {ok}",
    ]
    d = rep["diagnostics"]
    lines += [
        f"trunc_rate_routeA: {d['route_a']['token_budget_rate']:.4f}",
        f"trunc_rate_agroup: {d['a_group']['token_budget_rate']:.4f}",
        f"trunc_rate_base: {d['base_t018']['token_budget_rate']:.4f}",
        f"end_reasons_routeA: {json.dumps(d['route_a']['end_reasons'], sort_keys=True)}",
        f"end_reasons_agroup: {json.dumps(d['a_group']['end_reasons'], sort_keys=True)}",
        f"blank_rate_turns_routeA: {d['route_a']['blank_rate_turns']:.4f}",
        f"blank_rate_turns_agroup: {d['a_group']['blank_rate_turns']:.4f}",
        f"dialogues_with_blank_routeA_agroup_base: {d['route_a']['dialogues_with_blank']}/"
        f"{d['a_group']['dialogues_with_blank']}/{d['base_t018']['dialogues_with_blank']}",
    ]
    for c in rep["split_by_end_reason"]:
        lines.append(f"split_end_{c['label']}: {_cell_line(c)}")
    for c in rep["split_by_blank_turns"]:
        lines.append(f"split_blank_{c['label']}: {_cell_line(c)}")
    for k, v in rep["inputs"].items():
        lines.append(f"{k}: {v}")
    return lines



def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--base", default=str(DEFAULT_BASE))
    ap.add_argument("--routea-dir", default=None, help="Default: newest runs/t033_stage2_author494_*")
    ap.add_argument("--agroup-json", default=None, help="Default: T-020 A-group result JSON")
    ap.add_argument("--t018-csv", default=None, help="Default: t018_bundle/**/t018_per_problem.csv")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    rep = run(args)
    (out_dir / "split_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = machine_lines(rep)
    (out_dir / "split_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if rep["t020_reproduced"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
