#!/usr/bin/env python3
"""T-036 A-2 line, A2-0 + A2-1 (card v2; inbox #3 and #4): A-2 (T-035) step 100 as a second source.

A2-0 preconditions: base shards match the HF 851bf6e8 sha256 (the base T-035 trained from);
   every matrix of the fp32 checkpoint is within --base-max-relf of base (else the two deltas
   cannot be added, stop); the repro-A step-100 bf16 export matches its machine manifest and the
   T-017/T-020 value; /dev/shm and /data free space.
A2-1:
1. Spectrum: dW_fp32 = W(T-035 FSDP fp32 checkpoint in /dev/shm) - W_base and dW_bf16 =
   W(T-035's own bf16 export) - W_base, side by side, per tensor and per type (same metrics as
   the route A calibration: energy at r = 8/32/128/512, rounding stats, export == rounded ckpt).
2. LoRA from the fp32 delta (ranks 32/128/512, PEFT layout, bf16 factors, alpha = r) for the
   248 target matrices: written to this task's own /dev/shm dir; r32 and r128 also copied to the
   run dir on /data (<= 1 GB together); r512 stays in shm only.  No merged models anywhere.
3. Full-rank dW_A2 (fp32 delta stored as bf16 safetensors, base key names, every tensor with a
   nonzero delta) in <shm-out>/full_delta, plus its cosine to the fp32 delta.  Skipped (not
   failed) when /dev/shm would drop below --shm-reserve-gb, which is kept for T-034.
CPU only, read-only on the checkpoint.  Stops if T-034 slows down >10% step over step, or if the
checkpoint files disappear.

--source routea (card v3, RA-0 + RA-1, inbox #13): the same steps with route A (T-026) step 100 as the
source.  RA-0 first: the fp32 checkpoint must resolve into /dev/shm/zhujie_a_group/t026_archive/
(T-026's run dir keeps symlinks), hold a complete FSDP shard set and total exactly the bytes
recorded at the T-036 calibration; otherwise stop (rc 7) before anything is written, never falling
back to the bf16 export.  The route A export must match its manifest and the T-026 / T-033 sha256.
Adapters go to /dev/shm/zhujie_a_group/t036_ra_lora/<run name>/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from calibrate2_subspace import gram_top  # noqa: E402
from calibrate_fp32 import ROUTEA_CKPT_BYTES, ROUTEA_MODEL_SHA256, ROUTEA_RUN_REL, calib_pair, summarize  # noqa: E402
from common_t036 import (  # noqa: E402
    AGROUP_EXPORT_REL,
    AGROUP_MODEL_SHA256_REPORTED,
    AGROUP_SHA_REL,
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
T026_ARCHIVE = SHM_GROUP / "t026_archive"
LORA_RANKS = (32, 128, 512)
DATA_COPY_RANKS = (32, 128)
DATA_COPY_MAX_BYTES = 1_000_000_000
ADAPTER_SHM_EST_BYTES = 3_000_000_000
_MODEL_PATH_RE = re.compile(r"(/[\w.\-/]*/models/[\w.\-]+)")


def log(msg: str) -> None:
    print(msg, flush=True)


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


class BaseMismatch(RuntimeError):
    pass


class CkptProblem(RuntimeError):
    pass


def ckpt_inventory(ckpt_step: Path) -> Dict[str, Any]:
    """RA-0.1: every file under the checkpoint step dir (relative name, bytes) and the FSDP model shards."""
    files = sorted((str(f.relative_to(ckpt_step)), f.stat().st_size) for f in ckpt_step.rglob("*") if f.is_file())
    shards = [n for n, _ in files if re.search(r"(^|/)model_world_size_\d+_rank_\d+\.pt$", n)]
    return {"files": [list(x) for x in files], "bytes": sum(b for _, b in files), "model_shards": len(shards)}


def free_gb(p: Path) -> float:
    anc = next(q for q in [p, *p.parents] if q.exists())
    return shutil.disk_usage(anc).free / 1e9


def model_path_refs(work: Path, max_bytes: int = 2_000_000) -> List[str]:
    """Model paths named in T-035's small config/meta files (paths only, nothing else is printed)."""
    refs = set()
    for f in sorted(work.glob("**/*")):
        if (f.is_file() and f.suffix in (".json", ".yaml", ".yml", ".sh", ".txt", ".cfg")
                and len(f.relative_to(work).parts) <= 3 and f.stat().st_size <= max_bytes):
            refs.update(_MODEL_PATH_RE.findall(f.read_text(encoding="utf-8", errors="ignore")))
    return sorted(refs)


def verify_repro_a_export(pro5000_base: Path) -> Dict[str, Any]:
    """A2-0.2: repro-A step-100 bf16 export == its machine manifest (the files T-020 checked) and T-017's value."""
    exp_dir, man_file = pro5000_base / AGROUP_EXPORT_REL, pro5000_base / AGROUP_SHA_REL
    man = parse_sha256_manifest(man_file)
    if not man:
        raise RuntimeError(f"repro-A manifest empty or missing: {man_file}")
    ok = 0
    for name, exp in sorted(man.items()):
        act = sha256_file(exp_dir / name) if (exp_dir / name).is_file() else "missing"
        ok += act == exp
        if act != exp:
            log(f"[a2-0] repro-A {name} sha256 mismatch")
    model_ok = man.get("model.safetensors") == AGROUP_MODEL_SHA256_REPORTED
    log(f"[a2-0] repro-A export files_ok={ok}/{len(man)} model_equals_T017_T020={model_ok}")
    if ok != len(man) or not model_ok:
        raise RuntimeError("repro-A step-100 export does not match its manifest / T-017 value")
    return {"repro_a_files_ok": f"{ok}/{len(man)}", "repro_a_model_sha256": man["model.safetensors"]}


class FullDeltaWriter:
    """Streams bf16(dW_fp32) into sharded safetensors with an index, and accumulates the cosine to fp32."""

    def __init__(self, out_dir: Path, shard_bytes: int, content: str = "T-036 A2 dW=fp32(T-035 step100)-base, stored bf16"):
        self.out_dir, self.shard_bytes, self.content = out_dir, shard_bytes, content
        out_dir.mkdir(parents=True, exist_ok=False)
        self.buf: Dict[str, torch.Tensor] = {}
        self.buf_bytes, self.files, self.weight_map = 0, [], {}
        self.dot = self.n32 = self.n16 = self.err = 0.0
        self.cos_min, self.n_tensors, self.n_zero, self.n_elems = 1.0, 0, 0, 0

    def add(self, key: str, d32: torch.Tensor) -> None:
        if not bool((d32 != 0).any()):
            self.n_zero += 1
            return
        d16 = d32.to(torch.bfloat16)
        a, b = d32.double(), d16.double()
        dot, n32, n16 = float((a * b).sum()), float((a * a).sum()), float((b * b).sum())
        self.dot, self.n32, self.n16 = self.dot + dot, self.n32 + n32, self.n16 + n16
        self.err += float(((b - a) ** 2).sum())
        if n16 > 0:
            self.cos_min = min(self.cos_min, dot / (n32 * n16) ** 0.5)
        else:
            self.cos_min = 0.0
        self.buf[key] = d16.contiguous()
        self.buf_bytes += d16.numel() * 2
        self.n_tensors += 1
        self.n_elems += d16.numel()
        if self.buf_bytes >= self.shard_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        from safetensors.torch import save_file

        name = f"delta-{len(self.files) + 1:05d}.safetensors"
        save_file(self.buf, str(self.out_dir / name), metadata={"format": "pt", "content": self.content})
        self.files.append(name)
        self.weight_map.update({k: name for k in self.buf})
        self.buf, self.buf_bytes = {}, 0

    def finish(self) -> Dict[str, Any]:
        self.flush()
        write_json_atomic(self.out_dir / "delta.safetensors.index.json",
                          {"metadata": {"key_style": "base", "dtype": "bfloat16", "n_zero_delta_skipped": self.n_zero},
                           "weight_map": self.weight_map})
        sums = write_sha256_manifest(self.out_dir, self.out_dir.parent / "full_delta_sha256.txt")
        return {
            "dir": str(self.out_dir), "files": len(self.files), "tensors": self.n_tensors, "zero_delta_tensors": self.n_zero,
            "elements": self.n_elems, "bytes": dir_bytes(self.out_dir),
            "cos_global": self.dot / (self.n32 * self.n16) ** 0.5 if self.n32 and self.n16 else None,
            "cos_min_tensor": self.cos_min if self.n_tensors else None,
            "rel_err_global": (self.err / self.n32) ** 0.5 if self.n32 else None,
            "sha256_manifest": str(self.out_dir.parent / "full_delta_sha256.txt"), "n_files_hashed": len(sums),
        }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--pro5000-base", type=Path, default=PRO5000_BASE)
    ap.add_argument("--source", choices=("a2", "routea"), default="a2", help="a2 = T-035 step 100 (A2-0/A2-1); routea = T-026 step 100 (RA-0/RA-1)")
    ap.add_argument("--archive-root", type=Path, default=T026_ARCHIVE, help="routea: the fp32 checkpoint must resolve under this dir")
    ap.add_argument("--expect-ckpt-bytes", type=int, default=ROUTEA_CKPT_BYTES, help="routea: total bytes of global_step_100")
    ap.add_argument("--base-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--t035-work", type=Path, default=None, help="source run dir (export + manifest): T-035 stage 4, or T-026 stage 3 with --source routea")
    ap.add_argument("--ckpt-step", type=Path, default=None, help="global_step_100 dir of the fp32 checkpoint")
    ap.add_argument("--shm-out", type=Path, default=None, help="this task's own shm dir for adapters")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ranks", default=",".join(map(str, RANKS)))
    ap.add_argument("--lora-ranks", default=",".join(map(str, LORA_RANKS)))
    ap.add_argument("--data-copy-ranks", default=",".join(map(str, DATA_COPY_RANKS)))
    ap.add_argument("--guard-glob", default="t034_*")
    ap.add_argument("--guard-threshold", type=float, default=1.10)
    ap.add_argument("--base-max-relf", type=float, default=0.02, help="A2-0: any matrix with ||dW||/||W_base|| above this = not the same base")
    ap.add_argument("--shm-reserve-gb", type=float, default=100.0, help="free /dev/shm left for T-034 after our writes")
    ap.add_argument("--full-delta-shard-gb", type=float, default=2.0)
    ap.add_argument("--no-full-delta", action="store_true")
    ap.add_argument("--skip-repro-a-check", action="store_true", help="tests only")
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
    routea = args.source == "routea"
    P = "T036_RASPEC" if routea else "T036_A2SPEC"
    if routea:
        work = (args.t035_work or args.pro5000_base / ROUTEA_RUN_REL).resolve()
        ckpt_step = (args.ckpt_step or work / "checkpoints" / "global_step_100").resolve()
        shm_default = SHM_GROUP / "t036_ra_lora" / run_dir.name
    else:
        work = (args.t035_work or args.pro5000_base / "runs" / T035_RUN).resolve()
        ckpt_step = (args.ckpt_step or SHM_GROUP / "t035_ckpt" / T035_RUN / "global_step_100").resolve()
        shm_default = SHM_GROUP / "t036_a2_lora" / run_dir.name
    export_dir = (work / "exports" / "step_100").resolve()
    shm_out = (args.shm_out or shm_default).resolve()
    refs_key = "t026_model_path_refs" if routea else "t035_model_path_refs"
    log(f"[preflight] source={args.source}")
    log(f"[preflight] torch={torch.__version__} threads={torch.get_num_threads()} nice={os.nice(0)} ranks={list(ranks)} lora_ranks={list(lranks)}")
    log(f"[preflight] t035_work={work}")
    log(f"[preflight] ckpt_step={ckpt_step}")
    log(f"[preflight] export_dir={export_dir}")
    log(f"[preflight] shm_out={shm_out}")

    status, rc, failures, calls = f"{P}_DONE", 0, 0, 0
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {}
    factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    try:
        if routea:
            if not ckpt_step.is_dir():
                raise CkptProblem(f"fp32 checkpoint missing: {ckpt_step}")
            arch = args.archive_root.resolve()
            extra["ckpt_resolved"], extra["ckpt_in_archive"] = str(ckpt_step), ckpt_step.is_relative_to(arch)
            inv = ckpt_inventory(ckpt_step)
            extra["ckpt_files"], extra["ckpt_bytes"], extra["ckpt_model_shards"] = inv["files"], inv["bytes"], inv["model_shards"]
            extra["ckpt_bytes_expected"] = args.expect_ckpt_bytes
            for name, nb in inv["files"]:
                log(f"[a2-0] ckpt file {name} bytes={nb}")
            log(f"[a2-0] ckpt in_archive={extra['ckpt_in_archive']} files={len(inv['files'])} model_shards={inv['model_shards']} "
                f"bytes={inv['bytes']} expected={args.expect_ckpt_bytes} match={inv['bytes'] == args.expect_ckpt_bytes}")
            if not extra["ckpt_in_archive"]:
                raise CkptProblem(f"fp32 checkpoint is not under {arch}: {ckpt_step}")
            if inv["bytes"] != args.expect_ckpt_bytes:
                raise CkptProblem(f"fp32 checkpoint bytes {inv['bytes']} != recorded {args.expect_ckpt_bytes}")
            try:
                FSDPShardReader.check_shard_set(ckpt_step / "actor")
            except RuntimeError as exc:
                raise CkptProblem(str(exc)) from exc
        elif not ckpt_step.is_dir():
            raise RuntimeError(f"fp32 checkpoint missing: {ckpt_step}")
        if not (export_dir / "config.json").is_file() or not list(export_dir.glob("*.safetensors")):
            raise RuntimeError(f"source export not written yet: {export_dir}")
        if not routea:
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
                log(f"[preflight] {args.source} export {p.name} sha256_ok={ok} sha256={act}")
                if not ok:
                    raise RuntimeError(f"{args.source} export sha256 mismatch: {p.name}")
            if routea:
                eq = extra.get("export_sha256_model.safetensors") == ROUTEA_MODEL_SHA256
                extra["routea_export_equals_T026_T033"] = eq
                log(f"[a2-0] route A export model.safetensors equals T-026 report / T-033 = {eq}")
                if not eq:
                    raise RuntimeError("route A export model.safetensors != the sha256 T-033 used")
            extra["base_sha256_ok"] = True
        extra[refs_key] = model_path_refs(work)
        log(f"[a2-0] {args.source} model paths named in its run dir: {json.dumps(extra[refs_key])}")
        if not args.skip_repro_a_check:
            extra.update(verify_repro_a_export(args.pro5000_base))
        shm_free, data_free = free_gb(shm_out), free_gb(run_dir)
        extra["shm_free_gb_start"], extra["data_free_gb_start"] = round(shm_free, 1), round(data_free, 1)
        full_est = sum(p.stat().st_size for p in args.base_dir.glob("*.safetensors"))
        need_adapters = ADAPTER_SHM_EST_BYTES / 1e9 + args.shm_reserve_gb
        do_full = not args.no_full_delta and shm_free - full_est / 1e9 >= need_adapters
        extra["full_delta_planned"] = do_full
        log(f"[a2-0] shm_free_gb={shm_free:.1f} data_free_gb={data_free:.1f} full_delta_est_gb={full_est / 1e9:.1f} "
            f"shm_reserve_gb={args.shm_reserve_gb:.0f} full_delta_planned={do_full}")
        if shm_free < need_adapters:
            raise RuntimeError(f"/dev/shm free {shm_free:.1f} GB < adapters + reserve {need_adapters:.1f} GB")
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
        shm_out.mkdir(parents=True, exist_ok=False)
        content = "T-036 RA dW=fp32(T-026 step100)-base, stored bf16" if routea else "T-036 A2 dW=fp32(T-035 step100)-base, stored bf16"
        fdw = FullDeltaWriter(shm_out / "full_delta", int(args.full_delta_shard_gb * 1e9), content) if do_full else None
        relf_max, n_unchanged = 0.0, 0
        jl = (run_dir / "a2_layers.jsonl").open("w", encoding="utf-8")
        for i, c in enumerate(common, 1):
            if not all(p.exists() for p in cr.files):
                status, rc = f"{P}_ABORTED_CKPT_GONE", 4
                log("[yield] checkpoint files are gone; stopping")
                break
            if guard is not None and guard.check():
                status, rc = f"{P}_STOPPED_SLOWDOWN", 3
                log(f"[guard] {guard.reason}")
                break
            try:
                wb, we, wc = br.get(bc[c]), er.get(ec[c]), cr.get(cc[c])
                if not (list(wb.shape) == list(we.shape) == list(wc.shape)) or wc.dtype != torch.float32:
                    raise RuntimeError(f"shape/dtype mismatch {list(wb.shape)} {list(we.shape)} {list(wc.shape)} {wc.dtype}")
                mt = module_type(c, wb.dim())
                row = calib_pair(c, mt, wb, wc, we, ranks)
                n_unchanged += row["frac_changed_fp32"] == 0
                if wb.dim() == 2 and row["rel_fro_fp32"] is not None:
                    relf_max = max(relf_max, row["rel_fro_fp32"])
                    if row["rel_fro_fp32"] > args.base_max_relf:
                        raise BaseMismatch(f"{c}: ||dW||/||W_base|| = {row['rel_fro_fp32']:.4g} > {args.base_max_relf}")
                d32 = wc.float() - wb.float()
                if fdw is not None:
                    fdw.add(bc[c], d32)
                if is_lora_target(mt):
                    u, sig, v, _ = gram_top(d32, rmax)
                    b, a = lora_factors_from_svd(u.float(), sig.float(), v.t().float(), rmax)
                    factors[module_path_of(bc[c])] = (b.to(torch.bfloat16), a.to(torch.bfloat16))
                    row["lora_rank_available"] = int(sig.numel())
            except BaseMismatch:
                jl.close()
                raise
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
        extra["base_check"] = {"matrix_relf_max": relf_max, "threshold": args.base_max_relf, "unchanged_tensors": n_unchanged}
        log(f"[a2-0] same base: matrix_relf_max={relf_max:.4g} (<= {args.base_max_relf}) unchanged_tensors={n_unchanged}")

        if status == f"{P}_DONE" and failures:
            status, rc = f"{P}_PARTIAL", 1
        if status == f"{P}_DONE":
            n_target = sum(1 for r in rows if is_lora_target(r.get("type", "")))
            if len(factors) != n_target or n_target == 0:
                raise RuntimeError(f"factors {len(factors)} != target matrices {n_target}")
            if fdw is not None:
                extra["full_delta"] = fdw.finish()
                fd = extra["full_delta"]
                log(f"[full_delta] tensors={fd['tensors']} zero_skipped={fd['zero_delta_tensors']} bytes={fd['bytes']} "
                    f"cos_global={fd['cos_global']:.6f} cos_min={fd['cos_min_tensor']:.6f} rel_err={fd['rel_err_global']:.3g}")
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
            if fdw is None:
                status, rc = f"{P}_DONE_NO_FULL_DELTA", 5
    except CkptProblem as exc:
        status, rc = f"{P}_CKPT_MISSING_OR_INCOMPLETE", 7
        log(f"[fatal] RA-0 fp32 checkpoint check failed, stopping (no bf16 fallback): {str(exc)[:300]}")
    except BaseMismatch as exc:
        status, rc = f"{P}_BASE_MISMATCH", 6
        log(f"[fatal] A2-0 base mismatch, stopping: {str(exc)[:300]}")
    except Exception as exc:  # noqa: BLE001
        status, rc = f"{P}_FAILED", 1
        log(f"[fatal] {type(exc).__name__}: {str(exc)[:300]}")
    partial = shm_out / "full_delta"
    if not status.startswith(f"{P}_DONE") and "full_delta" not in extra and partial.is_dir():
        shutil.rmtree(partial, ignore_errors=True)  # our own unfinished output only; leave shm to T-034
        log(f"[cleanup] removed unfinished {partial}")
    extra["shm_free_gb_end"], extra["data_free_gb_end"] = round(free_gb(shm_out), 1), round(free_gb(run_dir), 1)

    good = [r for r in rows if r.get("type") != "error"]
    summ = summarize(good, ranks) if good else {"types": {}, "aggregate": {}}
    summary = {"status": status, "rc": rc, "calls": calls, "failures": failures, "elapsed_s": round(time.time() - t0, 1),
               "source": args.source, "threads": args.threads, "ranks": list(ranks), "lora_ranks": list(lranks), **extra, **summ}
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
    for k in ("base_sha256_ok", "repro_a_files_ok", refs_key, "routea_export_equals_T026_T033", "ckpt_resolved", "ckpt_in_archive",
              "ckpt_model_shards", "ckpt_bytes_expected", "base_check", "ckpt_bytes", "ckpt_shards", "missing",
              "shm_free_gb_start", "data_free_gb_start", "shm_free_gb_end", "data_free_gb_end", "full_delta_planned",
              "full_delta", "data_adapter_bytes"):
        if k in summary:
            log(f"{k}: {json.dumps(summary[k]) if isinstance(summary[k], (dict, list)) else summary[k]}")
    for r, info in summary.get("adapters", {}).items():
        log(f"adapter_{r}: {json.dumps(info)}")
    for k, v in summ["aggregate"].items():
        log(f"{k}: {fmt(v)}")
    log(f"elapsed_s: {summary['elapsed_s']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
