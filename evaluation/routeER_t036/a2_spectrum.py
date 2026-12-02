#!/usr/bin/env python3
"""T-036 inbox #3: A-2 (T-035) step 100 as a second LoRA source.

1. Spectrum: dW_fp32 = W(T-035 FSDP fp32 checkpoint in /dev/shm) - W_base and dW_bf16 =
   W(T-035's own bf16 export) - W_base, side by side, per tensor and per type (same metrics as
   the route A calibration: energy at r = 8/32/128/512, rounding stats, export == rounded ckpt).
2. LoRA from the fp32 delta (ranks 32/128/512, PEFT layout, bf16 factors, alpha = r) for the
   248 target matrices: written to this task's own /dev/shm dir; r32 and r128 also copied to the
   run dir on /data (<= 1 GB together); r512 stays in shm only.  No merged models anywhere.
CPU only, read-only on the checkpoint.  Stops if T-034 slows down >10% step over step, or if the
checkpoint files disappear.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from calibrate2_subspace import gram_top  # noqa: E402
from calibrate_fp32 import calib_pair, summarize  # noqa: E402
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
    lora_factors_from_svd,
    module_path_of,
    module_type,
    parse_sha256_manifest,
    safetensors_key_map,
    save_peft_adapter,
    sha256_file,
    write_json_atomic,
    write_sha256_manifest,
)
from stage1_spectrum import TYPE_ORDER, fmt  # noqa: E402

T035_RUN = "t035_stage4_formal_20261130_164515"
SHM_GROUP = Path("/dev/shm/zhujie_a_group")
LORA_RANKS = (32, 128, 512)
DATA_COPY_RANKS = (32, 128)
DATA_COPY_MAX_BYTES = 1_000_000_000


def log(msg: str) -> None:
    print(msg, flush=True)


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--t035-work", type=Path, default=None, help="T-035 stage 4 run dir (export + manifest)")
    ap.add_argument("--ckpt-step", type=Path, default=None, help="global_step_100 dir of the fp32 checkpoint")
    ap.add_argument("--shm-out", type=Path, default=None, help="this task's own shm dir for adapters")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ranks", default=",".join(map(str, RANKS)))
    ap.add_argument("--lora-ranks", default=",".join(map(str, LORA_RANKS)))
    ap.add_argument("--data-copy-ranks", default=",".join(map(str, DATA_COPY_RANKS)))
    ap.add_argument("--guard-glob", default="t034_*")
    ap.add_argument("--guard-threshold", type=float, default=1.10)
    ap.add_argument("--skip-sha", action="store_true", help="tests only")
    ap.add_argument("--no-guard", action="store_true", help="tests only")
    args = ap.parse_args(argv)

    t0 = time.time()
    ranks = tuple(int(x) for x in args.ranks.split(","))
    lranks = tuple(sorted(int(x) for x in args.lora_ranks.split(",")))
    rmax = lranks[-1]
    copy_ranks = tuple(int(x) for x in args.data_copy_ranks.split(",") if x)
    torch.set_num_threads(args.threads)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    work = (args.t035_work or args.pro5000_base / "runs" / T035_RUN).resolve()
    ckpt_step = (args.ckpt_step or SHM_GROUP / "t035_ckpt" / T035_RUN / "global_step_100").resolve()
    export_dir = work / "exports" / "step_100"
    shm_out = (args.shm_out or SHM_GROUP / "t036_a2_lora" / run_dir.name).resolve()
    log(f"[preflight] torch={torch.__version__} threads={torch.get_num_threads()} nice={os.nice(0)} ranks={list(ranks)} lora_ranks={list(lranks)}")
    log(f"[preflight] t035_work={work}")
    log(f"[preflight] ckpt_step={ckpt_step}")
    log(f"[preflight] shm_out={shm_out}")

    status, rc, failures, calls = "T036_A2SPEC_DONE", 0, 0, 0
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}
    factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    try:
        if not ckpt_step.is_dir():
            raise RuntimeError(f"fp32 checkpoint missing: {ckpt_step}")
        if not (export_dir / "config.json").is_file() or not list(export_dir.glob("*.safetensors")):
            raise RuntimeError(f"T-035 export not written yet: {export_dir}")
        extra["ckpt_bytes"] = dir_bytes(ckpt_step)
        log(f"[preflight] ckpt_bytes={extra['ckpt_bytes']}")
        if not args.skip_sha:
            for name, exp in BASE_SHARD_SHA256.items():
                ok = sha256_file(args.base_dir / name) == exp
                log(f"[preflight] base {name} sha256_ok={ok}")
                if not ok:
                    raise RuntimeError(f"base shard sha256 mismatch: {name}")
            man = parse_sha256_manifest(work / "export_step100_sha256.txt")
            for p in sorted(export_dir.glob("*.safetensors")):
                act = sha256_file(p)
                extra[f"export_sha256_{p.name}"] = act
                ok = act == man.get(p.name)
                log(f"[preflight] a2 export {p.name} sha256_ok={ok} sha256={act}")
                if not ok:
                    raise RuntimeError(f"A-2 export sha256 mismatch: {p.name}")
        anc = next(p for p in [shm_out, *shm_out.parents] if p.exists())
        shm_free = shutil.disk_usage(anc).free / 1e9
        data_free = shutil.disk_usage(run_dir).free / 1e9
        log(f"[preflight] shm_free_gb={shm_free:.1f} run_dir_free_gb={data_free:.1f}")
        if shm_free < 10:
            raise RuntimeError(f"/dev/shm free {shm_free:.1f} GB < 10 GB")
        guard = None if args.no_guard else T035Guard(args.pro5000_base, args.guard_threshold, 60.0, run_glob=args.guard_glob)
        if guard is not None:
            log(f"[preflight] {guard.describe()}")

        bmap, emap = safetensors_key_map(args.base_dir), safetensors_key_map(export_dir)
        br, er = TensorReader(bmap), TensorReader(emap)
        cr = FSDPShardReader(ckpt_step / "actor")
        extra["ckpt_shards"] = len(cr.files)
        bc = {canonical_name(k): k for k in bmap}
        ec = {canonical_name(k): k for k in emap}
        cc = {canonical_name(k): k for k in cr.keys()}
        common = sorted(set(bc) & set(ec) & set(cc))
        extra["missing"] = {"in_ckpt": len(set(bc) - set(cc)), "in_export": len(set(bc) - set(ec)),
                            "ckpt_not_in_base": len(set(cc) - set(bc))}
        log(f"[preflight] ckpt_shards={len(cr.files)} tensors base={len(bc)} ckpt={len(cc)} export={len(ec)} paired={len(common)} missing={json.dumps(extra['missing'])}")
        jl = (run_dir / "a2_layers.jsonl").open("w", encoding="utf-8")
        for i, c in enumerate(common, 1):
            if not all(p.exists() for p in cr.files):
                status, rc = "T036_A2SPEC_ABORTED_CKPT_GONE", 4
                log("[yield] checkpoint files are gone; stopping")
                break
            if guard is not None and guard.check():
                status, rc = "T036_A2SPEC_STOPPED_SLOWDOWN", 3
                log(f"[guard] {guard.reason}")
                break
            try:
                wb, we, wc = br.get(bc[c]), er.get(ec[c]), cr.get(cc[c])
                if not (list(wb.shape) == list(we.shape) == list(wc.shape)) or wc.dtype != torch.float32:
                    raise RuntimeError(f"shape/dtype mismatch {list(wb.shape)} {list(we.shape)} {list(wc.shape)} {wc.dtype}")
                mt = module_type(c, wb.dim())
                row = calib_pair(c, mt, wb, wc, we, ranks)
                if is_lora_target(mt):
                    d32 = wc.float() - wb.float()
                    u, sig, v, _ = gram_top(d32, rmax)
                    b, a = lora_factors_from_svd(u.float(), sig.float(), v.t().float(), rmax)
                    factors[module_path_of(bc[c])] = (b.to(torch.bfloat16), a.to(torch.bfloat16))
                    row["lora_rank_available"] = int(sig.numel())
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
        del cr

        if status == "T036_A2SPEC_DONE" and failures == 0:
            n_target = sum(1 for r in rows if is_lora_target(r.get("type", "")))
            if len(factors) != n_target or n_target == 0:
                raise RuntimeError(f"factors {len(factors)} != target matrices {n_target}")
            shm_out.mkdir(parents=True, exist_ok=False)
            adapters: Dict[str, Any] = {}
            for r in lranks:
                sub = {p: (b[:, :r], a[:r]) for p, (b, a) in factors.items()}
                d = save_peft_adapter(shm_out / f"r{r}", sub, r, base_model_path=str(args.base_dir))
                sums = write_sha256_manifest(d, shm_out / f"r{r}_sha256.txt")
                adapters[f"r{r}"] = {"shm_dir": str(d), "bytes": dir_bytes(d), "adapter_sha256": sums["adapter_model.safetensors"]}
                log(f"[adapter] r{r} shm bytes={adapters[f'r{r}']['bytes']} sha256={sums['adapter_model.safetensors']}")
            copy_bytes = sum(adapters[f"r{r}"]["bytes"] for r in copy_ranks if f"r{r}" in adapters)
            if copy_bytes > DATA_COPY_MAX_BYTES:
                raise RuntimeError(f"/data copy would be {copy_bytes} bytes > {DATA_COPY_MAX_BYTES}")
            for r in copy_ranks:
                if f"r{r}" in adapters:
                    dst = run_dir / "adapters" / f"r{r}"
                    shutil.copytree(adapters[f"r{r}"]["shm_dir"], dst)
                    ok = sha256_file(dst / "adapter_model.safetensors") == adapters[f"r{r}"]["adapter_sha256"]
                    adapters[f"r{r}"]["data_dir"] = str(dst)
                    adapters[f"r{r}"]["data_copy_sha256_ok"] = ok
                    if not ok:
                        raise RuntimeError(f"/data copy of r{r} does not match shm sha256")
            extra["adapters"] = adapters
            extra["data_adapter_bytes"] = copy_bytes
    except Exception as exc:  # noqa: BLE001
        status, rc = "T036_A2SPEC_FAILED", 1
        log(f"[fatal] {type(exc).__name__}: {str(exc)[:300]}")

    good = [r for r in rows if r.get("type") != "error"]
    summ = summarize(good, ranks) if good else {"types": {}, "aggregate": {}}
    summary = {"status": status, "rc": rc, "calls": calls, "failures": failures, "elapsed_s": round(time.time() - t0, 1),
               "threads": args.threads, "ranks": list(ranks), "lora_ranks": list(lranks), **extra, **summ}
    write_json_atomic(run_dir / "a2_summary.json", summary)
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
    for k in ("ckpt_bytes", "ckpt_shards", "missing", "data_adapter_bytes"):
        if k in summary:
            log(f"{k}: {json.dumps(summary[k]) if isinstance(summary[k], dict) else summary[k]}")
    for r, info in summary.get("adapters", {}).items():
        log(f"adapter_{r}: {json.dumps(info)}")
    for k, v in summ["aggregate"].items():
        log(f"{k}: {fmt(v)}")
    log(f"elapsed_s: {summary['elapsed_s']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
