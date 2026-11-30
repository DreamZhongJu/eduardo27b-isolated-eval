#!/usr/bin/env python3
"""T-036 stage 1: spectrum of the A-group step-100 weight delta (CPU only).

For every tensor present in both base Qwen3.5-4B and the A-group export:
  delta = W_A - W_base in fp32;  matrices get fraction changed, ||delta||_F/||W_base||_F,
  energy kept by the top r = 8/32/128/512 singular values (Gram matrix in fp64), rank for
  90% / 99% energy; when the A side is bf16, also the bf16 rounding diagnostics and the
  spectrum with the <=1-ulp entries zeroed ("denoised").  Non-matrix tensors get only norms.
Writes numbers and tensor names only: no weights leave the run dir.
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
    AGROUP_EXPORT_REL,
    AGROUP_MODEL_SHA256_REPORTED,
    AGROUP_SHA_REL,
    BASE_MODEL_DIR,
    BASE_SHARD_SHA256,
    PRO5000_BASE,
    RANKS,
    T035Guard,
    TensorReader,
    canonical_name,
    energy_profile,
    is_lora_target,
    median,
    module_type,
    parse_sha256_manifest,
    rounding_diagnostics,
    safetensors_key_map,
    sha256_file,
    squared_singular_values,
    write_json_atomic,
)

TYPE_ORDER = [
    "attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    "embed_tokens", "lm_head", "visual.matrix", "mtp.matrix", "other_matrix",
    "non_matrix.norm", "non_matrix.bias", "non_matrix.other",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def verify_inputs(base_dir: Path, a_dir: Path, sha_file: Path, skip_sha: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, exp in BASE_SHARD_SHA256.items():
        p = base_dir / name
        if not p.is_file():
            raise RuntimeError(f"base shard missing: {p}")
        if skip_sha:
            continue
        act = sha256_file(p)
        log(f"[preflight] base {name} sha256_ok={act == exp}")
        if act != exp:
            raise RuntimeError(f"base shard sha256 mismatch: {name} actual={act}")
    out["base_sha256_ok"] = not skip_sha
    manifest = parse_sha256_manifest(sha_file)
    a_files = sorted(p.name for p in a_dir.glob("*.safetensors"))
    if not a_files:
        raise RuntimeError(f"no safetensors in {a_dir}")
    for name in a_files:
        if name not in manifest:
            raise RuntimeError(f"{name} not in machine manifest {sha_file}")
        if skip_sha:
            continue
        act = sha256_file(a_dir / name)
        log(f"[preflight] agroup {name} sha256_ok={act == manifest[name]} equals_T017_report={act == AGROUP_MODEL_SHA256_REPORTED}")
        if act != manifest[name]:
            raise RuntimeError(f"agroup sha256 mismatch: {name} actual={act}")
    out["agroup_sha256_ok"] = not skip_sha
    verified = sha_file.parent / "export_step100_verified.json"
    if verified.is_file():
        out["export_verified_passed"] = bool(json.loads(verified.read_text(encoding="utf-8")).get("passed"))
    return out


def find_fp32_actor_shards(a_dir: Path) -> List[str]:
    """Look for a surviving FSDP actor checkpoint next to the export (T-017 deleted it on 11-23)."""
    run_dir = a_dir.parent.parent
    hits = sorted(str(p) for p in run_dir.glob("checkpoints/global_step_100/actor/model_world_size_*_rank_*.pt"))
    return hits


def analyse_pair(canon: str, mtype: str, wb: torch.Tensor, wa: torch.Tensor, a_is_bf16: bool, ranks) -> Dict[str, Any]:
    delta = wa.float() - wb.float()
    row: Dict[str, Any] = {"name": canon, "type": mtype, "shape": list(wb.shape), "numel": int(wb.numel())}
    base_norm = float(wb.float().double().norm())
    dnorm = float(delta.double().norm())
    row["frac_changed"] = float((delta != 0).sum()) / max(1, delta.numel())
    row["delta_fro"] = dnorm
    row["rel_fro"] = dnorm / base_norm if base_norm > 0 else None
    if wb.dim() != 2:
        return row
    m, n = wb.shape
    row["random_floor"] = {f"r{r}": min(1.0, r / min(m, n)) for r in ranks}
    if dnorm == 0.0:
        row.update({f"energy_r{r}": None for r in ranks})
        row["fro2"] = 0.0
        return row
    ev, fro2 = squared_singular_values(delta)
    row["fro2"] = fro2
    row.update(energy_profile(ev, ranks))
    if a_is_bf16:
        diag, le = rounding_diagnostics(wb, delta)
        row.update(diag)
        d2 = delta.masked_fill(le, 0.0)
        if float(d2.abs().max()) > 0:
            ev2, fro2b = squared_singular_values(d2)
            prof2 = energy_profile(ev2, ranks)
            row.update({f"denoised_{k}": v for k, v in prof2.items()})
            row["denoised_fro2"] = fro2b
        else:
            row["denoised_fro2"] = 0.0
    return row


def summarize(rows: List[Dict[str, Any]], ranks) -> Dict[str, Any]:
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    types: Dict[str, Any] = {}
    for t in [t for t in TYPE_ORDER if t in by_type] + sorted(set(by_type) - set(TYPE_ORDER)):
        rs = by_type[t]
        d: Dict[str, Any] = {
            "n": len(rs),
            "rel_fro_median": median([r.get("rel_fro") for r in rs]),
            "rel_fro_max": max([r["rel_fro"] for r in rs if r.get("rel_fro") is not None] or [0.0]),
            "frac_changed_median": median([r["frac_changed"] for r in rs]),
        }
        if not t.startswith("non_matrix"):
            for k in ranks:
                vals = [r.get(f"energy_r{k}") for r in rs if r.get(f"energy_r{k}") is not None]
                d[f"energy_r{k}_median"] = median(vals)
                d[f"energy_r{k}_min"] = min(vals) if vals else None
                dv = [r.get(f"denoised_energy_r{k}") for r in rs if r.get(f"denoised_energy_r{k}") is not None]
                d[f"denoised_energy_r{k}_median"] = median(dv)
            d["rank90_median"] = median([r.get("rank90") for r in rs])
            d["frac_lt_1ulp_median"] = median([r.get("frac_lt_1ulp") for r in rs])
            d["energy_share_le_1ulp_median"] = median([r.get("energy_share_le_1ulp") for r in rs])
            d["min_dim"] = min(min(r["shape"]) for r in rs)
        types[t] = d

    tgt = [r for r in rows if is_lora_target(r["type"]) and r.get("fro2")]
    agg: Dict[str, Any] = {"n_matrix_target": len(tgt)}
    tot = sum(r["fro2"] for r in tgt)
    tot_dn = sum(r.get("denoised_fro2", 0.0) for r in tgt)
    for k in ranks:
        vals = [r[f"energy_r{k}"] for r in tgt if r.get(f"energy_r{k}") is not None]
        agg[f"energy_r{k}_median_target"] = median(vals)
        agg[f"energy_r{k}_min_target"] = min(vals) if vals else None
        agg[f"energy_weighted_r{k}_target"] = (sum(r["fro2"] * r[f"energy_r{k}"] for r in tgt) / tot) if tot else None
        dn = [r for r in tgt if r.get(f"denoised_energy_r{k}") is not None]
        agg[f"denoised_energy_weighted_r{k}_target"] = (
            sum(r["denoised_fro2"] * r[f"denoised_energy_r{k}"] for r in dn) / tot_dn if tot_dn else None
        )
    agg["rank90_median_target"] = median([r.get("rank90") for r in tgt])
    agg["rel_fro_median_target"] = median([r.get("rel_fro") for r in tgt])
    agg["frac_changed_median_target"] = median([r["frac_changed"] for r in tgt])
    agg["frac_lt_1ulp_median_target"] = median([r.get("frac_lt_1ulp") for r in tgt])
    agg["energy_share_le_1ulp_weighted_target"] = (
        sum(r["fro2"] * r["energy_share_le_1ulp"] for r in tgt if r.get("energy_share_le_1ulp") is not None) / tot
        if tot and any(r.get("energy_share_le_1ulp") is not None for r in tgt) else None
    )
    nm = [r for r in rows if r["type"].startswith("non_matrix") and r.get("rel_fro") is not None]
    agg["nonmatrix_rel_fro_max"] = max([r["rel_fro"] for r in nm] or [0.0])
    agg["nonmatrix_changed_tensors"] = sum(1 for r in nm if r["delta_fro"] > 0)
    return {"types": types, "aggregate": agg}


def fmt(v: Any) -> str:
    if v is None:
        return "NA"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--agroup-dir", type=Path, default=None)
    ap.add_argument("--agroup-sha-file", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ranks", default=",".join(map(str, RANKS)))
    ap.add_argument("--t035-threshold", type=float, default=1.10)
    ap.add_argument("--t035-poll-seconds", type=float, default=60.0)
    ap.add_argument("--skip-sha", action="store_true", help="tests only")
    ap.add_argument("--no-t035-guard", action="store_true", help="tests only")
    args = ap.parse_args(argv)

    t0 = time.time()
    ranks = tuple(int(x) for x in args.ranks.split(","))
    torch.set_num_threads(args.threads)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    a_dir = (args.agroup_dir or args.pro5000_base / AGROUP_EXPORT_REL).resolve()
    sha_file = (args.agroup_sha_file or args.pro5000_base / AGROUP_SHA_REL).resolve()
    log(f"[preflight] torch={torch.__version__} threads={torch.get_num_threads()} nice={os.nice(0)} ranks={list(ranks)}")
    log(f"[preflight] base_dir={args.base_dir} agroup_dir={a_dir}")

    status, rc, failures, calls = "T036_STAGE1_DONE", 0, 0, 0
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}
    try:
        extra.update(verify_inputs(args.base_dir, a_dir, sha_file, args.skip_sha))
        fp32 = find_fp32_actor_shards(a_dir)
        extra["fp32_actor_shards"] = len(fp32)
        log(f"[preflight] fp32_actor_shards={len(fp32)}")

        guard = None if args.no_t035_guard else T035Guard(args.pro5000_base, args.t035_threshold, args.t035_poll_seconds)
        if guard is not None:
            log(f"[preflight] {guard.describe()}")

        bmap, amap = safetensors_key_map(args.base_dir), safetensors_key_map(a_dir)
        bc = {canonical_name(k): k for k in bmap}
        ac = {canonical_name(k): k for k in amap}
        if len(bc) != len(bmap) or len(ac) != len(amap):
            raise RuntimeError("canonical-name collision")
        br, ar = TensorReader(bmap), TensorReader(amap)
        a_dtypes = sorted({ar.dtype_of(k) for k in amap})
        extra["agroup_dtypes"] = a_dtypes
        extra["base_dtypes"] = sorted({br.dtype_of(k) for k in bmap})
        a_is_bf16 = a_dtypes == ["BF16"] or a_dtypes == ["bfloat16"]
        log(f"[preflight] agroup_dtypes={a_dtypes} base_dtypes={extra['base_dtypes']} rounding_diag={a_is_bf16}")

        common = sorted(set(bc) & set(ac))
        miss_a = sorted(set(bc) - set(ac))
        miss_b = sorted(set(ac) - set(bc))
        pairs = [(c, bc[c], ac[c]) for c in common]
        if "lm_head.weight" in miss_b and "lm.embed_tokens.weight" in bc:
            pairs.append(("lm_head.weight", bc["lm.embed_tokens.weight"], ac["lm_head.weight"]))
            miss_b.remove("lm_head.weight")
            extra["agroup_lm_head_equals_agroup_embed"] = bool(
                torch.equal(ar.get(ac["lm_head.weight"]), ar.get(ac["lm.embed_tokens.weight"]))
            ) if "lm.embed_tokens.weight" in ac else None
            log(f"[preflight] agroup has untied lm_head; compared against base embed; equals_own_embed={extra['agroup_lm_head_equals_agroup_embed']}")

        def group(names: List[str]) -> Dict[str, int]:
            g: Dict[str, int] = {}
            for nme in names:
                g[nme.split(".")[0]] = g.get(nme.split(".")[0], 0) + 1
            return g

        extra["missing_in_agroup"] = group(miss_a)
        extra["missing_in_base"] = group(miss_b)
        log(f"[preflight] tensors base={len(bmap)} agroup={len(amap)} paired={len(pairs)} missing_in_agroup={extra['missing_in_agroup']} missing_in_base={extra['missing_in_base']}")

        layers_jsonl = (run_dir / "stage1_layers.jsonl").open("w", encoding="utf-8")
        for i, (canon, kb, ka) in enumerate(pairs, 1):
            if guard is not None and guard.check():
                status, rc = "T036_STAGE1_STOPPED_T035_SLOWDOWN", 3
                log(f"[guard] {guard.reason}")
                break
            try:
                wb, wa = br.get(kb), ar.get(ka)
                if list(wb.shape) != list(wa.shape):
                    raise RuntimeError(f"shape mismatch {list(wb.shape)} vs {list(wa.shape)}")
                row = analyse_pair(canon, module_type(canon, wb.dim()), wb, wa, a_is_bf16, ranks)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                row = {"name": canon, "type": "error", "error": str(exc)[:200]}
                log(f"[error] {canon}: {str(exc)[:200]}")
            calls += 1
            rows.append(row)
            layers_jsonl.write(json.dumps(row, allow_nan=False) + "\n")
            layers_jsonl.flush()
            if i % 25 == 0 or i == len(pairs):
                log(f"[progress] {i}/{len(pairs)} elapsed_s={time.time() - t0:.0f}")
        layers_jsonl.close()
    except Exception as exc:  # noqa: BLE001
        status, rc = "T036_STAGE1_FAILED", 1
        log(f"[fatal] {type(exc).__name__}: {str(exc)[:300]}")

    good = [r for r in rows if r.get("type") != "error"]
    summ = summarize(good, ranks) if good else {"types": {}, "aggregate": {}}
    summary = {"status": status, "rc": rc, "calls": calls, "failures": failures, "elapsed_s": round(time.time() - t0, 1),
               "threads": args.threads, "ranks": list(ranks), **extra, **summ}
    write_json_atomic(run_dir / "stage1_summary.json", summary)
    if good:
        keys = ["name", "type", "shape", "frac_changed", "rel_fro"] + [f"energy_r{k}" for k in ranks] + [
            "rank90", "rank99", "frac_lt_1ulp", "energy_share_le_1ulp"] + [f"denoised_energy_r{k}" for k in ranks]
        with (run_dir / "stage1_layers.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for r in good:
                w.writerow([fmt(r.get(k)) if k != "shape" else "x".join(map(str, r["shape"])) for k in keys])

    log("")
    log("[type] name n min_dim relF_med frac_changed_med " + " ".join(f"r{k}_med/min" for k in ranks) + " rank90_med lt1ulp_med e_le1ulp_med " + " ".join(f"dn_r{k}_med" for k in ranks))
    for t, d in summ["types"].items():
        if t.startswith("non_matrix"):
            log(f"[type] {t} n={d['n']} relF_med={fmt(d['rel_fro_median'])} relF_max={fmt(d['rel_fro_max'])} changed_med={fmt(d['frac_changed_median'])}")
        else:
            log(f"[type] {t} n={d['n']} min_dim={d['min_dim']} relF_med={fmt(d['rel_fro_median'])} changed_med={fmt(d['frac_changed_median'])} "
                + " ".join(f"{fmt(d[f'energy_r{k}_median'])}/{fmt(d[f'energy_r{k}_min'])}" for k in ranks)
                + f" {fmt(d['rank90_median'])} {fmt(d['frac_lt_1ulp_median'])} {fmt(d['energy_share_le_1ulp_median'])} "
                + " ".join(fmt(d[f"denoised_energy_r{k}_median"]) for k in ranks))
    log("")
    for k in ("status", "rc", "calls", "failures"):
        log(f"{k}: {summary[k]}")
    for k in ("agroup_dtypes", "fp32_actor_shards", "base_sha256_ok", "agroup_sha256_ok", "export_verified_passed",
              "missing_in_agroup", "missing_in_base", "agroup_lm_head_equals_agroup_embed"):
        if k in summary:
            log(f"{k}: {json.dumps(summary[k]) if isinstance(summary[k], (dict, list)) else summary[k]}")
    for k, v in summ["aggregate"].items():
        log(f"{k}: {fmt(v)}")
    log(f"elapsed_s: {summary['elapsed_s']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
