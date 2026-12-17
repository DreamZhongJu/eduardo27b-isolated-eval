#!/usr/bin/env python3
"""T-072 Stage 2 (Plan A): Safe offload of 2 hardcoded directories from /data to /dev/shm.

Hardcoded targets (approved by user, zero wildcards):
  1. /data/users/zhujie/bzhang/a_group_pro5000/weights/Qwen4-35B-A3B
       -> /dev/shm/zhujie_a_group/Qwen4-35B-A3B  (leave compat symlink at /data)
  2. /data/users/zhujie/bzhang/a_group_pro5000/shm_archive/t035_ckpt
       -> /dev/shm/zhujie_a_group/t035_ckpt      (leave compat symlink at /data)

Safety invariants:
- Copies BOTH items to /dev/shm staging dirs and verifies exact file list,
  byte sizes, and per-file SHA-256 BEFORE removing either /data directory.
- Replaces existing T-055 /dev/shm compat symlinks atomically (zero symlink loops).
- Removes BOTH /data source dirs BEFORE creating the two /data compat symlinks,
  because /data is over its 300G soft quota (grace=none) until BOTH (~175 GiB)
  are freed.
- Never touches any other path; verifies ownership (self uid) before any action.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class OffloadSpec:
    label: str
    data_src: str
    shm_dst: str
    shm_staging: str


DEFAULT_SPECS: Tuple[OffloadSpec, ...] = (
    OffloadSpec(
        label="Qwen4-35B-A3B",
        data_src="/data/users/zhujie/bzhang/a_group_pro5000/weights/Qwen4-35B-A3B",
        shm_dst="/dev/shm/zhujie_a_group/Qwen4-35B-A3B",
        shm_staging="/dev/shm/zhujie_a_group/.t072_staging_Qwen4-35B-A3B",
    ),
    OffloadSpec(
        label="t035_ckpt",
        data_src="/data/users/zhujie/bzhang/a_group_pro5000/shm_archive/t035_ckpt",
        shm_dst="/dev/shm/zhujie_a_group/t035_ckpt",
        shm_staging="/dev/shm/zhujie_a_group/.t072_staging_t035_ckpt",
    ),
)


def fmt_bytes(num: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    val = float(num)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{int(val)} B" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{num} B"


def sha256_file(path: str, bufsize: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(bufsize)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_manifest(root: str, self_uid: int) -> Tuple[List[str], Dict[str, int], Dict[str, str]]:
    """Return (rel_dirs, rel_files->size, rel_symlinks->target) without following symlinks."""
    rel_dirs: List[str] = []
    rel_files: Dict[str, int] = {}
    rel_links: Dict[str, str] = {}

    for cur, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        files.sort()
        rel_cur = os.path.relpath(cur, root)
        if rel_cur != ".":
            rel_dirs.append(rel_cur)
        for d in list(dirs):
            dp = os.path.join(cur, d)
            st = os.lstat(dp)
            if st.st_uid != self_uid:
                raise PermissionError(f"Directory not owned by self uid ({self_uid}): {dp}")
            if stat.S_ISLNK(st.st_mode):
                rel = os.path.relpath(dp, root)
                rel_links[rel] = os.readlink(dp)
                dirs.remove(d)
        for fn in files:
            fp = os.path.join(cur, fn)
            st = os.lstat(fp)
            if st.st_uid != self_uid:
                raise PermissionError(f"File not owned by self uid ({self_uid}): {fp}")
            rel = os.path.relpath(fp, root)
            if stat.S_ISLNK(st.st_mode):
                rel_links[rel] = os.readlink(fp)
            else:
                rel_files[rel] = int(st.st_size)

    return rel_dirs, rel_files, rel_links


def copy_and_hash_tree(
    src_root: str,
    dst_root: str,
    rel_dirs: List[str],
    rel_files: Dict[str, int],
    rel_links: Dict[str, str],
    workers: int = 4,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Copy src_root -> dst_root and compute SHA-256 on both sides for every file."""
    os.makedirs(dst_root, exist_ok=True)
    for d in rel_dirs:
        os.makedirs(os.path.join(dst_root, d), exist_ok=True)
    for rel, target in rel_links.items():
        os.symlink(target, os.path.join(dst_root, rel))

    total_files = len(rel_files)
    total_bytes = sum(rel_files.values())
    done_bytes = 0
    src_hashes: Dict[str, str] = {}
    dst_hashes: Dict[str, str] = {}

    def _copy_one(rel: str) -> Tuple[str, str, str, int]:
        sp = os.path.join(src_root, rel)
        dp = os.path.join(dst_root, rel)
        sh = hashlib.sha256()
        bufsize = 8 * 1024 * 1024
        with open(sp, "rb") as rfh, open(dp, "wb") as wfh:
            while True:
                chunk = rfh.read(bufsize)
                if not chunk:
                    break
                wfh.write(chunk)
                sh.update(chunk)
        shutil.copystat(sp, dp, follow_symlinks=False)
        dh = sha256_file(dp, bufsize=bufsize)
        return rel, sh.hexdigest(), dh, rel_files[rel]

    items = sorted(rel_files.keys())
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for idx, (rel, sh, dh, sz) in enumerate(pool.map(_copy_one, items), 1):
            src_hashes[rel] = sh
            dst_hashes[rel] = dh
            done_bytes += sz
            if sz >= 100 * 1024 * 1024 or idx == total_files or idx % 20 == 0:
                print(
                    f"  [copy+sha256] {idx}/{total_files} ({fmt_bytes(done_bytes)}/{fmt_bytes(total_bytes)}) {rel}",
                    flush=True,
                )

    return src_hashes, dst_hashes


def run_cmd_print(cmd: Sequence[str], title: str) -> str:
    print(f"--- {title} ---", flush=True)
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if out:
            print(out, flush=True)
        if err:
            print(f"[stderr] {err}", flush=True)
        if not out and not err:
            print(f"(empty, rc={proc.returncode})", flush=True)
        return out
    except Exception as exc:
        print(f"(failed: {exc})", flush=True)
        return ""


def execute_offload(
    specs: Sequence[OffloadSpec],
    run_dir: str,
    workers: int = 4,
    dry_run: bool = False,
    skip_system_cmds: bool = False,
) -> int:
    os.makedirs(run_dir, exist_ok=True)
    self_uid = os.getuid()
    t0 = time.monotonic()

    print("=== T-072 STAGE 2 (PLAN A) SAFE OFFLOAD /data -> /dev/shm ===", flush=True)
    print(f"dry_run={dry_run}, workers={workers}, uid={self_uid}", flush=True)

    # 1. Pre-flight checks on all specs BEFORE doing any copy or delete
    manifests: Dict[str, Tuple[List[str], Dict[str, int], Dict[str, str]]] = {}
    total_need_bytes = 0
    for spec in specs:
        if not os.path.exists(spec.data_src):
            raise FileNotFoundError(f"Source missing: {spec.data_src}")
        st = os.lstat(spec.data_src)
        if stat.S_ISLNK(st.st_mode):
            raise RuntimeError(f"Source is already a symlink (refusing to proceed): {spec.data_src} -> {os.readlink(spec.data_src)}")
        if not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"Source is not a directory: {spec.data_src}")
        if st.st_uid != self_uid:
            raise PermissionError(f"Source not owned by current user ({self_uid}): {spec.data_src}")

        if os.path.lexists(spec.shm_staging):
            raise RuntimeError(f"Staging path already exists (clean manually first): {spec.shm_staging}")
        if os.path.lexists(spec.shm_dst):
            dst_st = os.lstat(spec.shm_dst)
            if not stat.S_ISLNK(dst_st.st_mode):
                raise RuntimeError(f"Destination exists and is NOT a compat symlink (refusing to overwrite): {spec.shm_dst}")
            resolved = os.path.realpath(spec.shm_dst)
            if resolved != os.path.realpath(spec.data_src):
                raise RuntimeError(
                    f"Destination symlink points elsewhere: {spec.shm_dst} -> {resolved} (expected {spec.data_src})"
                )

        rel_dirs, rel_files, rel_links = collect_manifest(spec.data_src, self_uid)
        manifests[spec.label] = (rel_dirs, rel_files, rel_links)
        sz = sum(rel_files.values())
        total_need_bytes += sz
        print(
            f"[PREFLIGHT OK] {spec.label}: {len(rel_files)} files, {len(rel_links)} symlinks, {fmt_bytes(sz)}",
            flush=True,
        )

    # Check free space on /dev/shm parent
    shm_parent = os.path.dirname(specs[0].shm_dst)
    os.makedirs(shm_parent, exist_ok=True)
    shm_free = shutil.disk_usage(shm_parent).free
    min_free_required = int(total_need_bytes * 1.05) + 1024 * 1024 * 1024
    print(
        f"[SPACE CHECK] need={fmt_bytes(total_need_bytes)}, shm_free={fmt_bytes(shm_free)}",
        flush=True,
    )
    if not dry_run and shm_free < min_free_required:
        raise RuntimeError(
            f"Insufficient /dev/shm free space: need {fmt_bytes(min_free_required)}, have {fmt_bytes(shm_free)}"
        )

    if dry_run:
        print("DRY RUN PASSED — no files copied or removed.", flush=True)
        print("status: OFFLOAD_DRY_RUN_OK", flush=True)
        print("rc: 0", flush=True)
        return 0

    # 2. Copy BOTH items to staging & verify 100% SHA-256 match
    verified_reports: List[Dict[str, object]] = []
    for spec in specs:
        rel_dirs, rel_files, rel_links = manifests[spec.label]
        print(f"\n[STEP 1/4 COPY+VERIFY] {spec.label}: {spec.data_src} -> {spec.shm_staging}", flush=True)
        src_hashes, dst_hashes = copy_and_hash_tree(
            spec.data_src, spec.shm_staging, rel_dirs, rel_files, rel_links, workers=workers
        )
        mismatches = [k for k in rel_files if src_hashes.get(k) != dst_hashes.get(k)]
        if mismatches:
            raise RuntimeError(f"SHA-256 mismatch in {spec.label}: {mismatches[:5]}")
        # Double-check destination file count matches exactly
        d_dirs, d_files, d_links = collect_manifest(spec.shm_staging, self_uid)
        if d_files != rel_files or d_links != rel_links or sorted(d_dirs) != sorted(rel_dirs):
            raise RuntimeError(f"Manifest mismatch after copy for {spec.label}")
        print(
            f"[VERIFIED 100%] {spec.label}: {len(rel_files)}/{len(rel_files)} files SHA-256 matched.",
            flush=True,
        )
        verified_reports.append(
            {
                "label": spec.label,
                "data_src": spec.data_src,
                "shm_dst": spec.shm_dst,
                "files": len(rel_files),
                "bytes": sum(rel_files.values()),
                "sha256_all_matched": True,
            }
        )

    # 3. Switch /dev/shm targets atomically (unlink old compat symlink on /dev/shm, rename staging -> shm_dst)
    for spec in specs:
        print(f"[STEP 2/4 SWITCH SHM] {spec.shm_staging} -> {spec.shm_dst}", flush=True)
        if os.path.islink(spec.shm_dst):
            os.unlink(spec.shm_dst)
        os.rename(spec.shm_staging, spec.shm_dst)

    # 4. Remove BOTH /data originals BEFORE creating /data symlinks (frees ~175 GiB -> drops below 300G quota!)
    for spec in specs:
        print(f"[STEP 3/4 FREE /data] removing verified original {spec.data_src}", flush=True)
        shutil.rmtree(spec.data_src)

    # 5. Create compat symlinks on /data pointing to /dev/shm
    for spec in specs:
        print(f"[STEP 4/4 LINK /data] {spec.data_src} -> {spec.shm_dst}", flush=True)
        os.symlink(spec.shm_dst, spec.data_src)
        # Verify symlink resolves cleanly without loop
        if os.path.realpath(spec.data_src) != os.path.realpath(spec.shm_dst):
            raise RuntimeError(f"Post-link realpath check failed for {spec.data_src}")
        _, post_files, _ = collect_manifest(os.path.realpath(spec.data_src), self_uid)
        _, orig_files, _ = manifests[spec.label]
        if len(post_files) != len(orig_files) or sum(post_files.values()) != sum(orig_files.values()):
            raise RuntimeError(f"Post-link file/byte check failed for {spec.data_src}")

    elapsed = time.monotonic() - t0
    if not skip_system_cmds:
        run_cmd_print(["quota", "-s"], "quota -s")
        run_cmd_print(["df", "-h", "/data", "/dev/shm"], "df -h /data /dev/shm")
        run_cmd_print(["du", "-sh", "/data/users/zhujie"], "du -sh /data/users/zhujie")

    receipt = {
        "status": "OFFLOAD_DONE",
        "rc": 0,
        "elapsed_sec": round(elapsed, 2),
        "total_freed_bytes": total_need_bytes,
        "total_files_verified": sum(r["files"] for r in verified_reports),
        "items": verified_reports,
    }
    with open(os.path.join(run_dir, "offload_receipt.json"), "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, ensure_ascii=False, indent=2)

    print("\n--- MACHINE SUMMARY ---", flush=True)
    print("status: OFFLOAD_DONE", flush=True)
    print("rc: 0", flush=True)
    print("calls: 0", flush=True)
    print("failures: 0", flush=True)
    print(f"freed_bytes: {total_need_bytes}", flush=True)
    print(f"files_verified: {receipt['total_files_verified']}", flush=True)
    print(f"elapsed_sec: {receipt['elapsed_sec']}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-072 Plan A safe offload (/data -> /dev/shm).")
    parser.add_argument("--run-dir", required=True, help="Directory on /dev/shm for logs & receipt")
    parser.add_argument("--workers", type=int, default=4, help="Parallel copy+sha256 workers")
    parser.add_argument("--dry-run", action="store_true", help="Preflight checks only")
    parser.add_argument("--skip-system-cmds", action="store_true", help="Skip quota/df/du (tests)")
    args = parser.parse_args(argv)
    return execute_offload(
        specs=DEFAULT_SPECS,
        run_dir=args.run_dir,
        workers=args.workers,
        dry_run=args.dry_run,
        skip_system_cmds=args.skip_system_cmds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
