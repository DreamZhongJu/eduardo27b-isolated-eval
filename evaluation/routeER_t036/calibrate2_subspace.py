#!/usr/bin/env python3
"""T-036 calibration 2 (inbox #2): how much of the true (fp32) update a LoRA built from the bf16
delta captures.  Route A (T-026) again, the only run with an fp32 checkpoint left.

For every LoRA-target matrix and r in --ranks, with U_r, S_r, V_r the top-r SVD of dW_bf16:
  (1) subspace capture  ||U_r U_r^T dW_fp32 V_r V_r^T||^2 / ||dW_fp32||^2
  (2) direct error      ||dW_fp32 - [dW_bf16]_r||^2      / ||dW_fp32||^2
each next to the fp32 optimum: energy_r(dW_fp32) for (1), 1 - energy_r(dW_fp32) for (2).
SVD via the fp64 Gram matrix of the short side; U_r = dW V_r / S_r.  CPU only, read-only.
Yields to T-035: stops at once if the checkpoint files disappear or a new runs/t035_* dir
appears, so it never holds the checkpoint's disk space against T-035 stage 4.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from common_t036 import (  # noqa: E402
    BASE_MODEL_DIR,
    BASE_SHARD_SHA256,
    PRO5000_BASE,
    RANKS,
    FSDPShardReader,
    T035Guard,
    TensorReader,
    canonical_name,
    is_lora_target,
    median,
    module_type,
    parse_sha256_manifest,
    safetensors_key_map,
    sha256_file,
    write_json_atomic,
)
from calibrate_fp32 import ROUTEA_CKPT_BYTES, ROUTEA_RUN_REL  # noqa: E402
from stage1_spectrum import TYPE_ORDER, fmt  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def gram_top(d: torch.Tensor, rmax: int, chunk_rows: int = 16384) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Top-rmax (U, S, V) of d (float64) via the Gram matrix of the short side, plus all sigma^2.

    Returns (U [m x k], S [k], V [n x k], transposed) for the matrix as given."""
    t = d.shape[0] < d.shape[1]
    x = d.t() if t else d  # tall: rows >= cols
    n = x.shape[1]
    g = torch.zeros((n, n), dtype=torch.float64)
    for s in range(0, x.shape[0], chunk_rows):
        c = x[s : s + chunk_rows].to(torch.float64)
        g.addmm_(c.t(), c)
    ev, vec = torch.linalg.eigh(g)
    ev, vec = ev.flip(0).clamp_min(0.0), vec.flip(1)
    k = min(rmax, int((ev > ev[0] * 1e-24).sum()) if float(ev[0]) > 0 else 0)
    sig = ev[:k].sqrt()
    v = vec[:, :k]
    u = torch.empty((x.shape[0], k), dtype=torch.float64)
    for s in range(0, x.shape[0], chunk_rows):
        u[s : s + chunk_rows] = (x[s : s + chunk_rows].to(torch.float64) @ v) / sig
    if t:
        u, v = v, u
    return u, sig, v, ev


def capture_metrics(d32: torch.Tensor, d16: torch.Tensor, ranks) -> Dict[str, Any]:
    """(1) and (2) for every r, next to their fp32 optimum."""
    rmax = max(ranks)
    fro32 = float((d32.double() ** 2).sum())
    out: Dict[str, Any] = {"fro2_fp32": fro32}
    if fro32 == 0.0:
        return out
    _, _, _, ev32 = gram_top(d32, 1)
    cs32 = torch.cumsum(ev32, 0) / float(ev32.sum())
    u, sig, v, _ = gram_top(d16, rmax)
    k = sig.numel()
    if k == 0:
        return out
    # C = U^T dW_fp32 V  (k x k); computed as U^T (dW V) in chunks of rows
    dv = torch.zeros((d32.shape[0], k), dtype=torch.float64)
    for s in range(0, d32.shape[0], 16384):
        dv[s : s + 16384] = d32[s : s + 16384].to(torch.float64) @ v
    c = u.t() @ dv
    c2 = c * c
    cap_cum = torch.cumsum(torch.cumsum(c2, 0), 1)  # cap_cum[r-1, r-1] = ||C[:r,:r]||^2
    diag_cum = torch.cumsum(sig * torch.diagonal(c), 0)
    s2_cum = torch.cumsum(sig * sig, 0)
    kmin = min(d32.shape)
    for r in ranks:
        re = min(r, k)
        cap = float(cap_cum[re - 1, re - 1]) / fro32
        err = 1.0 - (2.0 * float(diag_cum[re - 1]) - float(s2_cum[re - 1])) / fro32
        opt = 1.0 if r >= kmin else float(cs32[r - 1])
        out[f"capture_r{r}"] = cap
        out[f"opt_r{r}"] = opt
        out[f"capture_ratio_r{r}"] = cap / opt if opt > 0 else None
        out[f"err_bf16lora_r{r}"] = err
        out[f"err_opt_r{r}"] = 1.0 - opt
    return out


def summarize(rows: List[Dict[str, Any]], ranks) -> Dict[str, Any]:
    keys = [f"{p}_r{r}" for r in ranks for p in ("capture", "opt", "capture_ratio", "err_bf16lora", "err_opt")]
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["type"], []).append(r)
    types = {}
    for t in [t for t in TYPE_ORDER if t in by] + sorted(set(by) - set(TYPE_ORDER)):
        types[t] = {"n": len(by[t]), **{f"{k}_median": median([x.get(k) for x in by[t]]) for k in keys}}
    tgt = [r for r in rows if is_lora_target(r["type"]) and r.get("fro2_fp32")]
    tot = sum(r["fro2_fp32"] for r in tgt)
    agg: Dict[str, Any] = {"n_matrix_target": len(tgt)}
    for r in ranks:
        for p in ("capture", "opt", "capture_ratio", "err_bf16lora", "err_opt"):
            vals = [x.get(f"{p}_r{r}") for x in tgt if x.get(f"{p}_r{r}") is not None]
            agg[f"{p}_r{r}_median_target"] = median(vals)
            if p in ("capture", "capture_ratio"):
                agg[f"{p}_r{r}_min_target"] = min(vals) if vals else None
        for p in ("capture", "opt", "err_bf16lora", "err_opt"):
            agg[f"{p}_r{r}_weighted_target"] = sum(x["fro2_fp32"] * x[f"{p}_r{r}"] for x in tgt) / tot if tot else None
    return {"types": types, "aggregate": agg}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--routea-run", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ranks", default=",".join(map(str, RANKS)))
    ap.add_argument("--include-embed", action="store_true", help="also do embed_tokens (slow; not a LoRA target)")
    ap.add_argument("--t035-threshold", type=float, default=1.10)
    ap.add_argument("--skip-sha", action="store_true", help="tests only")
    ap.add_argument("--no-t035-guard", action="store_true", help="tests only")
    ap.add_argument("--expect-ckpt-bytes", type=int, default=ROUTEA_CKPT_BYTES)
    args = ap.parse_args(argv)

    t0 = time.time()
    ranks = tuple(sorted(int(x) for x in args.ranks.split(",")))
    torch.set_num_threads(args.threads)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    ra = (args.routea_run or args.pro5000_base / ROUTEA_RUN_REL).resolve()
    ckpt_step = ra / "checkpoints" / "global_step_100"
    export_dir = ra / "exports" / "step_100"
    runs_dir = args.pro5000_base / "runs"
    t035_dirs0 = {p.name for p in runs_dir.glob("t035_*")} if runs_dir.is_dir() else set()
    log(f"[preflight] torch={torch.__version__} threads={torch.get_num_threads()} nice={os.nice(0)} ranks={list(ranks)}")
    log(f"[preflight] routea_run={ra} t035_run_dirs_at_start={len(t035_dirs0)}")

    status, rc, failures, calls = "T036_CALIB2_DONE", 0, 0, 0
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}
    try:
        if not ckpt_step.is_dir():
            raise RuntimeError(f"fp32 checkpoint missing (already deleted?): {ckpt_step}")
        ck_bytes = sum(p.stat().st_size for p in ckpt_step.rglob("*") if p.is_file())
        extra["ckpt_bytes_match_T026"] = ck_bytes == args.expect_ckpt_bytes
        log(f"[preflight] ckpt_bytes={ck_bytes} match_T026_record={extra['ckpt_bytes_match_T026']}")
        if not args.skip_sha:
            for name, exp in BASE_SHARD_SHA256.items():
                ok = sha256_file(args.base_dir / name) == exp
                log(f"[preflight] base {name} sha256_ok={ok}")
                if not ok:
                    raise RuntimeError(f"base shard sha256 mismatch: {name}")
            man = parse_sha256_manifest(ra / "export_step100_sha256.txt")
            for p in sorted(export_dir.glob("*.safetensors")):
                ok = sha256_file(p) == man.get(p.name)
                log(f"[preflight] routea export {p.name} sha256_ok={ok}")
                if not ok:
                    raise RuntimeError(f"route A export sha256 mismatch: {p.name}")
        guard = None if args.no_t035_guard else T035Guard(args.pro5000_base, args.t035_threshold, 60.0)
        if guard is not None:
            log(f"[preflight] {guard.describe()}")
        bmap, emap = safetensors_key_map(args.base_dir), safetensors_key_map(export_dir)
        br, er = TensorReader(bmap), TensorReader(emap)
        cr = FSDPShardReader(ckpt_step / "actor")
        bc = {canonical_name(k): k for k in bmap}
        ec = {canonical_name(k): k for k in emap}
        cc = {canonical_name(k): k for k in cr.keys()}
        todo = []
        for c in sorted(set(bc) & set(ec) & set(cc)):
            mt = module_type(c, len(br.shape_of(bc[c])))
            if is_lora_target(mt) or (args.include_embed and mt == "embed_tokens"):
                todo.append((c, mt))
        log(f"[preflight] matrices={len(todo)} include_embed={args.include_embed}")
        jl = (run_dir / "calib2_layers.jsonl").open("w", encoding="utf-8")
        for i, (c, mt) in enumerate(todo, 1):
            if not all(p.exists() for p in cr.files):
                status, rc = "T036_CALIB2_ABORTED_CKPT_DELETED", 4
                log("[yield] checkpoint files are gone (T-035 stage 4); stopping")
                break
            new_t035 = ({p.name for p in runs_dir.glob("t035_*")} - t035_dirs0) if runs_dir.is_dir() else set()
            if new_t035:
                status, rc = "T036_CALIB2_YIELDED_T035_NEW_RUN", 4
                log(f"[yield] new T-035 run dir {sorted(new_t035)}; stopping so the checkpoint can be deleted")
                break
            if guard is not None and guard.check():
                status, rc = "T036_CALIB2_STOPPED_T035_SLOWDOWN", 3
                log(f"[guard] {guard.reason}")
                break
            try:
                wb, we, wc = br.get(bc[c]), er.get(ec[c]), cr.get(cc[c])
                if not (list(wb.shape) == list(we.shape) == list(wc.shape)) or wc.dtype != torch.float32:
                    raise RuntimeError(f"shape/dtype mismatch {list(wb.shape)} {list(we.shape)} {list(wc.shape)} {wc.dtype}")
                row = {"name": c, "type": mt, "shape": list(wb.shape),
                       **capture_metrics(wc.float() - wb.float(), we.float() - wb.float(), ranks)}
            except Exception as exc:  # noqa: BLE001
                failures += 1
                row = {"name": c, "type": "error", "error": str(exc)[:200]}
                log(f"[error] {c}: {str(exc)[:200]}")
            calls += 1
            rows.append(row)
            jl.write(json.dumps(row, allow_nan=False) + "\n")
            jl.flush()
            if i % 25 == 0 or i == len(todo):
                log(f"[progress] {i}/{len(todo)} elapsed_s={time.time() - t0:.0f}")
        jl.close()
        del cr
    except Exception as exc:  # noqa: BLE001
        status, rc = "T036_CALIB2_FAILED", 1
        log(f"[fatal] {type(exc).__name__}: {str(exc)[:300]}")

    good = [r for r in rows if r.get("type") != "error"]
    summ = summarize(good, ranks) if good else {"types": {}, "aggregate": {}}
    summary = {"status": status, "rc": rc, "calls": calls, "failures": failures, "elapsed_s": round(time.time() - t0, 1),
               "threads": args.threads, "ranks": list(ranks), **extra, **summ}
    write_json_atomic(run_dir / "calib2_summary.json", summary)
    log("")
    log("[type] name n | " + " ".join(f"r{r}:cap/opt/err_bf16/err_opt" for r in ranks))
    for t, d in summ["types"].items():
        log(f"[type] {t} n={d['n']} | " + " ".join(
            f"{fmt(d[f'capture_r{r}_median'])}/{fmt(d[f'opt_r{r}_median'])}/{fmt(d[f'err_bf16lora_r{r}_median'])}/{fmt(d[f'err_opt_r{r}_median'])}"
            for r in ranks))
    log("")
    for k in ("status", "rc", "calls", "failures"):
        log(f"{k}: {summary[k]}")
    for k, v in summ["aggregate"].items():
        log(f"{k}: {fmt(v)}")
    log(f"elapsed_s: {summary['elapsed_s']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
