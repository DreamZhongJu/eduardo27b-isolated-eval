#!/usr/bin/env python3
"""T-036 fp32 calibration (inbox #1): how much bf16 export rounding lowers the low-rank energy.

Uses route A (T-026), the only run whose fp32 FSDP checkpoint is still on disk, with the same
base, learning rate and step count as the A group.  For every tensor:
  dW_fp32 = W_ckpt(fp32, reassembled from the 4 FSDP shards) - W_base
  dW_bf16 = W_export(bf16, T-026's own export)               - W_base
Matrices get the stage 1 spectrum for both, the per-rank difference (fp32 - bf16), the share of
fp32 entries below half / one bf16 step of the base weight, ||dW_bf16 - dW_fp32|| / ||dW_fp32||,
their cosine, and whether the export equals the checkpoint rounded to bf16.
Read-only; CPU only; writes only small CSV/JSON into the run dir.  This calibrates how to read
the A-group numbers; it is not the A group's own spectrum.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    bf16_ulp,
    canonical_name,
    energy_profile,
    is_lora_target,
    median,
    module_type,
    parse_sha256_manifest,
    safetensors_key_map,
    sha256_file,
    squared_singular_values,
    write_json_atomic,
)
from stage1_spectrum import TYPE_ORDER, fmt  # noqa: E402

ROUTEA_RUN_REL = Path("runs/t026_stage3_formal_20261126_140508")
ROUTEA_CKPT_BYTES = 20721593091  # T-026 阶段 3 汇报 size_bytes of global_step_100
ROUTEA_MODEL_SHA256 = "9411088e35efc7106fa0f7ed2d9cc3990bfebb4180faa6f3bab2dce7501a96dd"


def log(msg: str) -> None:
    print(msg, flush=True)


def spectrum(delta: torch.Tensor, ranks) -> Dict[str, Any]:
    if float(delta.abs().max()) == 0.0:
        return {f"energy_r{r}": None for r in ranks} | {"fro2": 0.0, "rank90": None}
    ev, fro2 = squared_singular_values(delta)
    return {**energy_profile(ev, ranks), "fro2": fro2}


def calib_pair(canon: str, mtype: str, wb: torch.Tensor, wc: torch.Tensor, we: torch.Tensor, ranks) -> Dict[str, Any]:
    """wb base (bf16 or f32), wc fp32 checkpoint, we bf16 export."""
    d32 = wc.float() - wb.float()
    d16 = we.float() - wb.float()
    row: Dict[str, Any] = {"name": canon, "type": mtype, "shape": list(wb.shape), "numel": int(wb.numel())}
    n = float(wb.numel())
    base_norm = float(wb.float().double().norm())
    n32, n16 = float(d32.double().norm()), float(d16.double().norm())
    row["rel_fro_fp32"] = n32 / base_norm if base_norm else None
    row["rel_fro_bf16"] = n16 / base_norm if base_norm else None
    row["frac_changed_fp32"] = float((d32 != 0).sum()) / n
    row["frac_changed_bf16"] = float((d16 != 0).sum()) / n
    row["export_eq_rounded_ckpt"] = float((wc.float().to(torch.bfloat16) == we.to(torch.bfloat16)).sum()) / n
    row["rounding_err_rel"] = float((d16 - d32).double().norm()) / n32 if n32 else None
    row["cos_bf16_fp32"] = float((d16.double() * d32.double()).sum()) / (n16 * n32) if n16 and n32 else None
    ulp = bf16_ulp(wb)
    ad = d32.abs()
    tot = float((d32.double() ** 2).sum())
    lt_half = ad < 0.5 * ulp
    row["fp32_frac_lt_half_ulp"] = float(lt_half.sum()) / n
    row["fp32_frac_lt_1ulp"] = float((ad < ulp).sum()) / n
    row["fp32_energy_share_lt_half_ulp"] = float((d32.double()[lt_half] ** 2).sum()) / tot if tot else None
    if wb.dim() != 2:
        return row
    s32, s16 = spectrum(d32, ranks), spectrum(d16, ranks)
    row["fro2_fp32"], row["fro2_bf16"] = s32["fro2"], s16["fro2"]
    row["rank90_fp32"], row["rank90_bf16"] = s32.get("rank90"), s16.get("rank90")
    for r in ranks:
        a, b = s32.get(f"energy_r{r}"), s16.get(f"energy_r{r}")
        row[f"fp32_energy_r{r}"], row[f"bf16_energy_r{r}"] = a, b
        row[f"diff_energy_r{r}"] = (a - b) if a is not None and b is not None else None
    return row


def summarize(rows: List[Dict[str, Any]], ranks) -> Dict[str, Any]:
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["type"], []).append(r)
    types: Dict[str, Any] = {}
    for t in [t for t in TYPE_ORDER if t in by] + sorted(set(by) - set(TYPE_ORDER)):
        rs = by[t]
        d: Dict[str, Any] = {"n": len(rs)}
        for k in ("rel_fro_fp32", "rel_fro_bf16", "fp32_frac_lt_half_ulp", "fp32_frac_lt_1ulp",
                  "fp32_energy_share_lt_half_ulp", "rounding_err_rel", "cos_bf16_fp32", "export_eq_rounded_ckpt"):
            d[f"{k}_median"] = median([r.get(k) for r in rs])
        d["export_eq_rounded_ckpt_min"] = min(r["export_eq_rounded_ckpt"] for r in rs)
        if not t.startswith("non_matrix"):
            for k in ranks:
                for pre in ("fp32", "bf16", "diff"):
                    d[f"{pre}_energy_r{k}_median"] = median([r.get(f"{pre}_energy_r{k}") for r in rs])
            d["rank90_fp32_median"] = median([r.get("rank90_fp32") for r in rs])
            d["rank90_bf16_median"] = median([r.get("rank90_bf16") for r in rs])
        types[t] = d
    tgt = [r for r in rows if is_lora_target(r["type"]) and r.get("fro2_fp32")]
    agg: Dict[str, Any] = {"n_matrix_target": len(tgt)}
    t32 = sum(r["fro2_fp32"] for r in tgt)
    t16 = sum(r["fro2_bf16"] for r in tgt)
    for k in ranks:
        f = [r[f"fp32_energy_r{k}"] for r in tgt if r.get(f"fp32_energy_r{k}") is not None]
        b = [r[f"bf16_energy_r{k}"] for r in tgt if r.get(f"bf16_energy_r{k}") is not None]
        dd = [r[f"diff_energy_r{k}"] for r in tgt if r.get(f"diff_energy_r{k}") is not None]
        agg[f"fp32_energy_r{k}_median_target"] = median(f)
        agg[f"bf16_energy_r{k}_median_target"] = median(b)
        agg[f"diff_energy_r{k}_median_target"] = median(dd)
        agg[f"diff_energy_r{k}_min_target"] = min(dd) if dd else None
        agg[f"diff_energy_r{k}_max_target"] = max(dd) if dd else None
        agg[f"fp32_energy_weighted_r{k}_target"] = sum(r["fro2_fp32"] * r[f"fp32_energy_r{k}"] for r in tgt) / t32 if t32 else None
        agg[f"bf16_energy_weighted_r{k}_target"] = sum(r["fro2_bf16"] * r[f"bf16_energy_r{k}"] for r in tgt if r.get(f"bf16_energy_r{k}") is not None) / t16 if t16 else None
    agg["rank90_fp32_median_target"] = median([r.get("rank90_fp32") for r in tgt])
    agg["rank90_bf16_median_target"] = median([r.get("rank90_bf16") for r in tgt])
    for k in ("fp32_frac_lt_half_ulp", "fp32_frac_lt_1ulp", "fp32_energy_share_lt_half_ulp", "rounding_err_rel",
              "cos_bf16_fp32", "frac_changed_bf16", "rel_fro_fp32", "rel_fro_bf16"):
        agg[f"{k}_median_target"] = median([r.get(k) for r in tgt])
    allr = [r for r in rows if "export_eq_rounded_ckpt" in r]
    agg["export_eq_rounded_ckpt_min_all"] = min(r["export_eq_rounded_ckpt"] for r in allr) if allr else None
    return {"types": types, "aggregate": agg}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--routea-run", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ranks", default=",".join(map(str, RANKS)))
    ap.add_argument("--t035-threshold", type=float, default=1.10)
    ap.add_argument("--t035-poll-seconds", type=float, default=60.0)
    ap.add_argument("--skip-sha", action="store_true", help="tests only")
    ap.add_argument("--no-t035-guard", action="store_true", help="tests only")
    ap.add_argument("--expect-ckpt-bytes", type=int, default=ROUTEA_CKPT_BYTES)
    args = ap.parse_args(argv)

    t0 = time.time()
    ranks = tuple(int(x) for x in args.ranks.split(","))
    torch.set_num_threads(args.threads)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    ra = (args.routea_run or args.pro5000_base / ROUTEA_RUN_REL).resolve()
    ckpt_step = ra / "checkpoints" / "global_step_100"
    export_dir = ra / "exports" / "step_100"
    log(f"[preflight] torch={torch.__version__} threads={torch.get_num_threads()} nice={os.nice(0)} ranks={list(ranks)}")
    log(f"[preflight] routea_run={ra}")

    status, rc, failures, calls = "T036_CALIB_DONE", 0, 0, 0
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}
    try:
        if not ckpt_step.is_dir():
            raise RuntimeError(f"fp32 checkpoint missing: {ckpt_step}")
        ck_bytes = sum(p.stat().st_size for p in ckpt_step.rglob("*") if p.is_file())
        extra["ckpt_bytes"] = ck_bytes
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
                act = sha256_file(p)
                log(f"[preflight] routea export {p.name} sha256_ok={act == man.get(p.name)} equals_T026_report={act == ROUTEA_MODEL_SHA256}")
                if act != man.get(p.name):
                    raise RuntimeError(f"route A export sha256 mismatch: {p.name}")
        guard = None if args.no_t035_guard else T035Guard(args.pro5000_base, args.t035_threshold, args.t035_poll_seconds)
        if guard is not None:
            log(f"[preflight] {guard.describe()}")

        bmap, emap = safetensors_key_map(args.base_dir), safetensors_key_map(export_dir)
        br, er = TensorReader(bmap), TensorReader(emap)
        cr = FSDPShardReader(ckpt_step / "actor")
        extra["ckpt_shards"] = len(cr.files)
        bc = {canonical_name(k): k for k in bmap}
        ec = {canonical_name(k): k for k in emap}
        cc = {canonical_name(k): k for k in cr.keys()}
        if len(cc) != len(cr.keys()):
            raise RuntimeError("canonical-name collision in checkpoint")
        common = sorted(set(bc) & set(ec) & set(cc))
        extra["missing"] = {"in_ckpt": len(set(bc) - set(cc)), "in_export": len(set(bc) - set(ec)),
                            "ckpt_not_in_base": len(set(cc) - set(bc))}
        log(f"[preflight] ckpt_shards={len(cr.files)} tensors base={len(bc)} ckpt={len(cc)} export={len(ec)} paired={len(common)} missing={json.dumps(extra['missing'])}")
        ck_dtypes = sorted({str(cr.get(cc[common[0]]).dtype)}) if common else []
        log(f"[preflight] ckpt_dtype_first_tensor={ck_dtypes}")
        jl = (run_dir / "calib_layers.jsonl").open("w", encoding="utf-8")
        for i, c in enumerate(common, 1):
            if guard is not None and guard.check():
                status, rc = "T036_CALIB_STOPPED_T035_SLOWDOWN", 3
                log(f"[guard] {guard.reason}")
                break
            try:
                wb, we, wc = br.get(bc[c]), er.get(ec[c]), cr.get(cc[c])
                if not (list(wb.shape) == list(we.shape) == list(wc.shape)):
                    raise RuntimeError(f"shape mismatch {list(wb.shape)} {list(we.shape)} {list(wc.shape)}")
                if wc.dtype != torch.float32:
                    raise RuntimeError(f"checkpoint tensor dtype {wc.dtype}, expected float32")
                row = calib_pair(c, module_type(c, wb.dim()), wb, wc, we, ranks)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                row = {"name": c, "type": "error", "error": str(exc)[:200]}
                log(f"[error] {c}: {str(exc)[:200]}")
            calls += 1
            rows.append(row)
            jl.write(json.dumps(row, allow_nan=False) + "\n")
            jl.flush()
            if i % 25 == 0 or i == len(common):
                log(f"[progress] {i}/{len(common)} elapsed_s={time.time() - t0:.0f}")
        jl.close()
    except Exception as exc:  # noqa: BLE001
        status, rc = "T036_CALIB_FAILED", 1
        log(f"[fatal] {type(exc).__name__}: {str(exc)[:300]}")

    good = [r for r in rows if r.get("type") != "error"]
    summ = summarize(good, ranks) if good else {"types": {}, "aggregate": {}}
    summary = {"status": status, "rc": rc, "calls": calls, "failures": failures, "elapsed_s": round(time.time() - t0, 1),
               "threads": args.threads, "ranks": list(ranks), **extra, **summ}
    write_json_atomic(run_dir / "calib_summary.json", summary)
    if good:
        keys = ["name", "type"] + [f"{p}_energy_r{k}" for k in ranks for p in ("fp32", "bf16")] + [
            "rank90_fp32", "rank90_bf16", "fp32_frac_lt_half_ulp", "rounding_err_rel", "cos_bf16_fp32", "export_eq_rounded_ckpt"]
        with (run_dir / "calib_layers.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for r in good:
                w.writerow([fmt(r.get(k)) for k in keys])

    log("")
    log("[type] name n | " + " ".join(f"r{k}:fp32/bf16/diff" for k in ranks) + " | rank90 fp32/bf16 | lt_half_ulp e_lt_half err_rel cos export_eq_min")
    for t, d in summ["types"].items():
        tail = (f"{fmt(d['fp32_frac_lt_half_ulp_median'])} {fmt(d['fp32_energy_share_lt_half_ulp_median'])} "
                f"{fmt(d['rounding_err_rel_median'])} {fmt(d['cos_bf16_fp32_median'])} {fmt(d['export_eq_rounded_ckpt_min'])}")
        if t.startswith("non_matrix"):
            log(f"[type] {t} n={d['n']} relF fp32/bf16={fmt(d['rel_fro_fp32_median'])}/{fmt(d['rel_fro_bf16_median'])} | {tail}")
        else:
            log(f"[type] {t} n={d['n']} | " + " ".join(
                f"{fmt(d[f'fp32_energy_r{k}_median'])}/{fmt(d[f'bf16_energy_r{k}_median'])}/{fmt(d[f'diff_energy_r{k}_median'])}" for k in ranks)
                + f" | {fmt(d['rank90_fp32_median'])}/{fmt(d['rank90_bf16_median'])} | {tail}")
    log("")
    for k in ("status", "rc", "calls", "failures"):
        log(f"{k}: {summary[k]}")
    for k in ("ckpt_bytes", "ckpt_bytes_match_T026", "ckpt_shards", "missing"):
        if k in summary:
            log(f"{k}: {json.dumps(summary[k]) if isinstance(summary[k], dict) else summary[k]}")
    for k, v in summ["aggregate"].items():
        log(f"{k}: {fmt(v)}")
    log(f"elapsed_s: {summary['elapsed_s']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
