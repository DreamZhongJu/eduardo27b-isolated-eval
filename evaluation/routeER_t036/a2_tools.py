#!/usr/bin/env python3
"""T-036 A-2 line CLI (card v2, A2-2 .. A2-5), CPU only.  Prints numbers, paths and sha256 only.

  scale-adapter   B *= alpha copy of an A2-1 adapter (the alpha = 0.5 version for D4 / vLLM check).
  merge           host (base or repro-A) + alpha * LoRA and/or + alpha * full-rank dW_A2, fp32 add,
                  host dtype out; /dev/shm only (D3-D6 tutor models, the vLLM reference merges).
  manifest        lines / sha256 per transcript JSONL (card "对话存档" item 2).
  decide          A2-3 rules: D3 retention, D4/D5 rules 1-3, which combination goes to A2-4.
  blind-sample    A2-4 item 1: the 50 dev problems from a fixed seed (written into the command
                  before A2-3 starts).
  blind-export    A2-4 item 3: 150 items, shuffled, neutral ids, visible text only; sealed key.
  blind-stats     A2-4 item 6, after both label passes are back: rates, McNemar, author judge
                  vs blind labels, kappa.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import a2_common as A  # noqa: E402
from common_t036 import retention_bootstrap, write_json_atomic  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def read_theta(csv_path: Path, metric: str) -> Dict[str, float]:
    with Path(csv_path).open(encoding="utf-8") as f:
        return {r["source_id"]: float(r[metric]) for r in csv.DictReader(f) if r.get(metric) not in (None, "")}


def load_conditions(spec_path: Path, metric: str) -> Dict[str, Dict[str, Any]]:
    """spec: {"D0": {"theta_csv": ..., "gate_fail": r, "empty": r, "unfinished": r}, ...}; relative paths from the spec."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    out = {}
    for c, d in spec.items():
        p = Path(d["theta_csv"])
        p = p if p.is_absolute() else Path(spec_path).parent / p
        out[c] = {"theta": read_theta(p, metric), **{k: float(d[k]) for k in ("gate_fail", "empty", "unfinished")},
                  **{k: float(d[k]) for k in ("leak_fail", "token_cap") if d.get(k) is not None}}
    return out


def cmd_decide(args) -> int:
    cs = load_conditions(args.spec, args.metric)
    d0, d1, d2 = cs["D0"], cs["D1"], cs["D2"]
    out: Dict[str, Any] = {"status": "T036_A2_DECIDED", "rc": 0, "metric": args.metric}
    if "D3" in cs:
        ret = retention_bootstrap(cs["D3"]["theta"], d2["theta"], d0["theta"])
        r = ret.get("retention")
        out["D3"] = {"retention": ret, "empty_minus_d2": cs["D3"]["empty"] - d2["empty"],
                     "pass": (r is not None and r >= 0.8 and cs["D3"]["empty"] - d2["empty"] <= 0.05),
                     "vs_D0": A.paired_mean_diff(cs["D3"]["theta"], d0["theta"])}
    rules = {c: A.combo_rules(cs[c], d0, d1, d2) for c in ("D4", "D5", "D6") if c in cs}
    out["rules"] = rules
    if "D4" in rules and "D5" in rules:
        out["blind_combo"] = A.choose_blind_combo(rules["D4"], rules["D5"])
    for c in sorted(cs):
        out.setdefault("vs", {})[c] = {ref: A.paired_mean_diff(cs[c]["theta"], cs[ref]["theta"]) for ref in ("D0", "D1", "D2") if ref != c}
        out.setdefault("rates", {})[c] = {k: cs[c].get(k) for k in ("gate_fail", "leak_fail", "empty", "unfinished", "token_cap")}
        out.setdefault("theta_mean", {})[c] = A.mean(list(cs[c]["theta"].values()))
    write_json_atomic(args.out, out)
    for k in ("status", "rc", "metric", "blind_combo"):
        if k in out:
            log(f"{k}: {out[k]}")
    for c in sorted(cs):
        log(f"cond_{c}: theta_mean={out['theta_mean'][c]} rates={json.dumps(out['rates'][c])} vs={json.dumps(out['vs'][c])}")
    if "D3" in out:
        log(f"D3: {json.dumps(out['D3'])}")
    for c, r in rules.items():
        log(f"rules_{c}: {json.dumps(r)}")
    return 0


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_problem_table(path: Path, id_col: str, problem_col: str, answer_col: str) -> Dict[str, Dict[str, str]]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd  # type: ignore

        rows = pd.read_parquet(path).to_dict("records")
    else:
        rows = read_jsonl(path)
    return {str(r[id_col]): {"problem": str(r[problem_col]), "answer": str(r[answer_col])} for r in rows}


def cmd_blind_sample(args) -> int:
    table = load_problem_table(args.problems, args.id_col, args.problem_col, args.answer_col)
    ids = A.sample_problems(list(table), args.n, args.seed)
    Path(args.out).write_text("\n".join(ids) + "\n", encoding="utf-8")
    log(f"status: T036_A2_BLIND_SAMPLED\nrc: 0\nn: {len(ids)}\nseed: {args.seed}\nids_sha256: {A.sha256_file(Path(args.out))}")
    return 0


def cmd_blind_export(args) -> int:
    table = load_problem_table(args.problems, args.id_col, args.problem_col, args.answer_col)
    ids = [x.strip() for x in Path(args.sample).read_text(encoding="utf-8").splitlines() if x.strip()]
    items = []
    for spec in args.transcripts:
        cond, path = spec.split("=", 1)
        by_pid: Dict[str, Dict[str, Any]] = {}
        for rec in read_jsonl(Path(path)):
            pid = str(rec["source_id"])
            if pid in ids and (pid not in by_pid or int(rec.get("episode", 0)) < int(by_pid[pid].get("episode", 0))):
                by_pid[pid] = rec  # one dialogue per problem and condition: the lowest episode number
        missing = sorted(set(ids) - set(by_pid))
        if missing:
            raise RuntimeError(f"{cond}: {len(missing)} sampled problems have no dialogue")
        for pid in ids:
            rec = by_pid[pid]
            items.append({"condition": cond, "source_id": pid, "episode": int(rec.get("episode", 0)),
                          "problem": table[pid]["problem"], "reference_answer": table[pid]["answer"], "messages": rec["messages"]})
    info = A.blind_export(items, args.seed, args.out_dir, args.key_dir)
    # second-pass items in their own dir: downloaded only after pass-1 files are deleted locally (A2-4 item 5)
    rows = read_jsonl(Path(args.out_dir) / "blind_items.jsonl")
    sub = set(A.kappa_subset([r["blind_id"] for r in rows], args.kappa_n, args.seed + 1))
    kdir = Path(str(args.out_dir) + "_kappa")
    kdir.mkdir(parents=True, exist_ok=False)
    with (kdir / "blind_items.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            if r["blind_id"] in sub:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (kdir / "label_sheet.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(A.LABEL_COLUMNS)
        for bid in sorted(sub):
            w.writerow([bid] + [""] * (len(A.LABEL_COLUMNS) - 1))
    log("status: T036_A2_BLIND_EXPORTED\nrc: 0")
    for k, v in info.items():
        log(f"{k}: {v}")
    log(f"kappa_n: {len(sub)}\nkappa_items_sha256: {A.sha256_file(kdir / 'blind_items.jsonl')}")
    return 0


def cmd_blind_stats(args) -> int:
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))["key"]
    labels = A.read_labels(args.labels)
    relabels = A.read_labels(args.relabels) if args.relabels else None
    judge = None
    if args.author_judge:
        judge = {}
        for spec in args.author_judge:
            cond, path = spec.split("=", 1)
            for rec in read_jsonl(Path(path)):
                judge[(cond, str(rec["source_id"]), int(rec.get("episode", 0)))] = bool(rec["gates"][args.teach_gate_field])
    out = {"status": "T036_A2_BLIND_STATS", "rc": 0, **A.blind_stats(labels, key, args.combo, judge, relabels)}
    write_json_atomic(args.out, out)
    for k, v in out.items():
        log(f"{k}: {json.dumps(v) if isinstance(v, dict) else v}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scale-adapter")
    s.add_argument("--src", type=Path, required=True)
    s.add_argument("--dst", type=Path, required=True)
    s.add_argument("--alpha", type=float, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--host", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--adapter", type=Path, default=None)
    m.add_argument("--adapter-alpha", type=float, default=1.0)
    m.add_argument("--full-delta", type=Path, default=None)
    m.add_argument("--delta-alpha", type=float, default=1.0)
    mf = sub.add_parser("manifest")
    mf.add_argument("--dir", type=Path, required=True)
    d = sub.add_parser("decide")
    d.add_argument("--spec", type=Path, required=True)
    d.add_argument("--metric", default="theta_hat_k16")
    d.add_argument("--out", type=Path, required=True)
    for name in ("blind-sample", "blind-export"):
        b = sub.add_parser(name)
        b.add_argument("--problems", type=Path, required=True)
        b.add_argument("--id-col", default="source_id")
        b.add_argument("--problem-col", default="problem")
        b.add_argument("--answer-col", default="answer")
        b.add_argument("--seed", type=int, required=True)
        if name == "blind-sample":
            b.add_argument("--n", type=int, default=50)
            b.add_argument("--out", type=Path, required=True)
        else:
            b.add_argument("--sample", type=Path, required=True)
            b.add_argument("--transcripts", action="append", required=True, help="COND=path.jsonl, once per condition")
            b.add_argument("--out-dir", type=Path, required=True)
            b.add_argument("--key-dir", type=Path, required=True)
            b.add_argument("--kappa-n", type=int, default=30)
    st = sub.add_parser("blind-stats")
    st.add_argument("--key", type=Path, required=True)
    st.add_argument("--labels", type=Path, required=True)
    st.add_argument("--relabels", type=Path, default=None)
    st.add_argument("--combo", required=True, choices=("D4", "D5"))
    st.add_argument("--author-judge", action="append", default=None, help="COND=transcripts.jsonl (uses gates[<field>])")
    st.add_argument("--teach-gate-field", default="teaching_failed")
    st.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.cmd == "scale-adapter":
        info = A.scale_adapter(args.src, args.dst, args.alpha)
        log(f"status: T036_A2_ADAPTER_SCALED\nrc: 0\nalpha: {info['alpha']}\nadapter_sha256: {info['adapter_sha256']}")
        return 0
    if args.cmd == "merge":
        info = A.merge_into(args.host, args.out, adapter_dir=args.adapter, adapter_alpha=args.adapter_alpha,
                            full_delta_dir=args.full_delta, delta_alpha=args.delta_alpha)
        sums = A.write_sha256_manifest(args.out, args.out.parent / f"{args.out.name}_sha256.txt")
        log(f"status: T036_A2_MERGED\nrc: 0\nfiles: {len(sums)}")
        for k, v in info.items():
            log(f"{k}: {v}")
        return 0
    if args.cmd == "manifest":
        man = A.write_transcript_manifest(args.dir)
        log(f"status: T036_A2_TRANSCRIPT_MANIFEST\nrc: 0\nfiles: {len(man['files'])}\ntotal_lines: {man['total_lines']}\ntotal_bytes: {man['total_bytes']}")
        return 0
    if args.cmd == "decide":
        return cmd_decide(args)
    if args.cmd == "blind-sample":
        return cmd_blind_sample(args)
    if args.cmd == "blind-export":
        return cmd_blind_export(args)
    return cmd_blind_stats(args)


if __name__ == "__main__":
    sys.exit(main())
