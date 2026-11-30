#!/usr/bin/env python3
"""T-036 stage 3: dev-set (author val 100) evaluation of the chosen LoRA ranks.

Subcommands:
  materialize  base + adapter -> full merged model dir and a sha256 manifest (one at a time).
  devsim       run the unchanged T-033 pipeline ③ (run_t033_dev_sim.py: bf16, hybrid grader,
               16 ladder post-tests, 27B gate) on that merged model.  The only change is the
               hard-coded Tutor lock, swapped for the merged model's own manifest.
  compare      paired per-source diffs (LoRA - base, LoRA - A), retention =
               (LoRA - base) / (A - base), empty-turn and unfinished-thinking rates, 27B leak
               rate, and the card's fixed decision rule.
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

from common_t036 import (  # noqa: E402
    BASE_MODEL_DIR,
    load_peft_adapter,
    materialize_merged_model,
    paired_bootstrap,
    parse_sha256_manifest,
    peft_scaling,
    retention_bootstrap,
    stage3_decision,
    write_json_atomic,
    write_sha256_manifest,
)


def log(msg: str) -> None:
    print(msg, flush=True)


def cmd_materialize(args) -> int:
    config, factors = load_peft_adapter(args.adapter_dir)
    stats = materialize_merged_model(args.base_dir, factors, args.out_dir, scaling=peft_scaling(config))
    sums = write_sha256_manifest(args.out_dir, args.out_dir.parent / f"{args.out_dir.name}_sha256.txt")
    log(f"status: T036_MATERIALIZED\nrc: 0\nmerged_tensors: {stats['merged_tensors']}\nfiles: {len(sums)}\nrank: {config['r']}")
    return 0


def cmd_devsim(args, rest: List[str]) -> int:
    kit = args.t033_kit.resolve()
    for p in (kit, kit / "evaluation" / "routeA_t033"):
        sys.path.insert(0, str(p))
    import run_t033_dev_sim as devsim  # type: ignore

    lock = parse_sha256_manifest(args.manifest)
    devsim.ROUTEA_STEP100_LOCK = lock
    argv = ["--tutor-model", str(args.tutor_model), "--step100-sha-file", str(args.manifest)] + rest
    log(f"[t036] devsim tutor={args.tutor_model} lock_files={len(lock)}")
    sys.argv = [str(Path(devsim.__file__))] + argv  # run_t033_dev_sim.main() reads sys.argv
    return int(devsim.main() or 0)


def read_metric(csv_path: Path, metric: str) -> Dict[str, float]:
    with Path(csv_path).open(encoding="utf-8") as f:
        return {r["source_id"]: float(r[metric]) for r in csv.DictReader(f) if r.get(metric) not in (None, "")}


def find_key(obj: Any, key: str) -> Optional[float]:
    if isinstance(obj, dict):
        if key in obj and isinstance(obj[key], (int, float)):
            return float(obj[key])
        for v in obj.values():
            hit = find_key(v, key)
            if hit is not None:
                return hit
    return None


def cmd_compare(args) -> int:
    base = read_metric(args.base_csv, args.metric)
    agrp = read_metric(args.agroup_csv, args.metric)
    lora = read_metric(args.lora_csv, args.metric)
    ids = sorted(set(base) & set(agrp) & set(lora))
    a_vs_b = paired_bootstrap([agrp[i] - base[i] for i in ids])
    l_vs_b = paired_bootstrap([lora[i] - base[i] for i in ids])
    l_vs_a = paired_bootstrap([lora[i] - agrp[i] for i in ids])
    ret = retention_bootstrap(lora, agrp, base)
    leak = {n: read_metric(p, "leak_rate") for n, p in (("base", args.base_csv), ("agroup", args.agroup_csv), ("lora", args.lora_csv))}
    rates: Dict[str, Dict[str, Optional[float]]] = {}
    for n, p in (("base", args.base_summary), ("agroup", args.agroup_summary), ("lora", args.lora_summary)):
        doc = json.loads(Path(p).read_text(encoding="utf-8")) if p else {}
        rates[n] = {k: find_key(doc, k) for k in ("empty_rate", "unterminated_think_rate")}
    e_l, e_a = rates["lora"]["empty_rate"], rates["agroup"]["empty_rate"]
    decision = stage3_decision(ret["retention"], (a_vs_b["lo"], a_vs_b["hi"]),
                               e_l if e_l is not None else 1.0, e_a if e_a is not None else 0.0)
    out = {"status": "T036_STAGE3_COMPARED", "rc": 0, "calls": len(ids), "failures": 0, "metric": args.metric,
           "agroup_minus_base": a_vs_b, "lora_minus_base": l_vs_b, "lora_minus_agroup": l_vs_a, "retention": ret,
           "leak_rate_mean": {n: (sum(v.values()) / len(v) if v else None) for n, v in leak.items()},
           "rates": rates, "decision": decision, "tag": args.tag}
    write_json_atomic(args.out, out)
    for k in ("status", "rc", "calls", "failures", "metric", "tag"):
        log(f"{k}: {out[k]}")
    for k in ("agroup_minus_base", "lora_minus_base", "lora_minus_agroup", "retention", "leak_rate_mean", "rates"):
        log(f"{k}: {json.dumps(out[k])}")
    log(f"decision: {decision}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("materialize")
    m.add_argument("--adapter-dir", type=Path, required=True)
    m.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    m.add_argument("--out-dir", type=Path, required=True)
    d = sub.add_parser("devsim")
    d.add_argument("--t033-kit", type=Path, required=True)
    d.add_argument("--tutor-model", type=Path, required=True)
    d.add_argument("--manifest", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--metric", default="theta_hat_k16")
    c.add_argument("--base-csv", type=Path, required=True)
    c.add_argument("--agroup-csv", type=Path, required=True)
    c.add_argument("--lora-csv", type=Path, required=True)
    c.add_argument("--base-summary", type=Path, default=None)
    c.add_argument("--agroup-summary", type=Path, default=None)
    c.add_argument("--lora-summary", type=Path, default=None)
    c.add_argument("--tag", default="")
    c.add_argument("--out", type=Path, required=True)
    args, rest = ap.parse_known_args(argv)
    if rest and args.cmd != "devsim":
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.cmd == "materialize":
        return cmd_materialize(args)
    if args.cmd == "devsim":
        return cmd_devsim(args, rest)
    return cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
