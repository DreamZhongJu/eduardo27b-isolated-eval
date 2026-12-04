#!/usr/bin/env python3
"""T-043 Stage 2: Safely offload 6 named cache directories from /data to /dev/shm with symlinks.

Implements Inbox #2:
- Pre-check 1: All 8 GPUs idle (< 500 MiB, 0 compute apps); no vLLM/Python/Ray processes owned by current user.
- Pre-check 2: All 6 hardcoded source paths exist as real directories (not symlinks) owned by current user;
  all 6 destination paths under /dev/shm/zhujie_a_group/data_offload/ do not exist yet.
- Pre-check 3: /dev/shm has >= total_size + 50 GiB free space.
- Pre-check 4: Read-only list level 1 of cache/vllm (names & sizes) and scan for weight files
  (*.safetensors, *.bin, *.pt, *.pth, *.gguf). Stop immediately without moving if any are found.
- Move one by one: cp -a -> verify file count, symlink count, and total bytes -> remove original -> symlink -> verify openable.
- Never opens or reads any file contents.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

OFFLOAD_PAIRS: Tuple[Tuple[str, str], ...] = (
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/cache/vllm",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/bzhang/a_group_pro5000/cache/vllm",
    ),
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/cache/triton",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/bzhang/a_group_pro5000/cache/triton",
    ),
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/cache/inductor",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/bzhang/a_group_pro5000/cache/inductor",
    ),
    (
        "/data/users/zhujie/.cache/vllm",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/.cache/vllm",
    ),
    (
        "/data/users/zhujie/.triton/cache",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/.triton/cache",
    ),
    (
        "/data/users/zhujie/bzhang/a_group_pro5000/cache/pip",
        "/dev/shm/zhujie_a_group/data_offload/data/users/zhujie/bzhang/a_group_pro5000/cache/pip",
    ),
)

WEIGHT_EXTENSIONS: Tuple[str, ...] = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
EXTRA_HEADROOM_BYTES: int = 50 * 1024 * 1024 * 1024  # 50 GiB
GPU_MEM_THRESHOLD_MIB: int = 500


@dataclass
class TreeStats:
    files: int
    symlinks: int
    dirs: int
    apparent_bytes: int
    alloc_bytes: int


def format_bytes(num_bytes: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    val = float(max(0, num_bytes))
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def count_tree(root_path: str) -> TreeStats:
    """Count files, symlinks, dirs, apparent bytes, and allocated bytes without following symlinks."""
    st_root = os.lstat(root_path)
    if not stat.S_ISDIR(st_root.st_mode):
        raise ValueError(f"Not a real directory: {root_path}")

    files = 0
    symlinks = 0
    dirs = 0
    apparent = 0
    alloc = 0
    stack: List[str] = [root_path]

    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for entry in it:
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    symlinks += 1
                elif stat.S_ISDIR(st.st_mode):
                    dirs += 1
                    stack.append(entry.path)
                else:
                    files += 1
                    apparent += st.st_size
                    blocks = getattr(st, "st_blocks", None)
                    alloc += blocks * 512 if blocks is not None else st.st_size

    return TreeStats(
        files=files,
        symlinks=symlinks,
        dirs=dirs,
        apparent_bytes=apparent,
        alloc_bytes=alloc,
    )


def list_first_level(root_path: str) -> List[Dict[str, object]]:
    """List first-level child names, types, and sizes without reading file contents."""
    rows: List[Dict[str, object]] = []
    with os.scandir(root_path) as it:
        entries = sorted(it, key=lambda e: e.name)
    for entry in entries:
        st = entry.stat(follow_symlinks=False)
        if stat.S_ISLNK(st.st_mode):
            kind = "symlink"
            size_b = 0
            target = os.readlink(entry.path)
        elif stat.S_ISDIR(st.st_mode):
            kind = "dir"
            stats = count_tree(entry.path)
            size_b = stats.alloc_bytes
            target = None
        else:
            kind = "file"
            blocks = getattr(st, "st_blocks", None)
            size_b = blocks * 512 if blocks is not None else st.st_size
            target = None
        rows.append(
            {
                "name": entry.name,
                "kind": kind,
                "size_bytes": size_b,
                "size_human": format_bytes(size_b),
                "symlink_target": target,
            }
        )
    return rows


def find_weight_files(root_path: str, extensions: Sequence[str] = WEIGHT_EXTENSIONS) -> List[Dict[str, object]]:
    """Walk root_path without following symlinks and return any files matching weight extensions."""
    exts = tuple(e.lower() for e in extensions)
    hits: List[Dict[str, object]] = []
    stack: List[str] = [root_path]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for entry in it:
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    continue
                if stat.S_ISDIR(st.st_mode):
                    stack.append(entry.path)
                elif entry.name.lower().endswith(exts):
                    hits.append(
                        {
                            "rel_path": os.path.relpath(entry.path, root_path),
                            "size_bytes": st.st_size,
                            "size_human": format_bytes(st.st_size),
                        }
                    )
    return sorted(hits, key=lambda x: str(x["rel_path"]))


def check_gpus_idle(expected_gpu_count: int = 8, max_mem_mib: int = GPU_MEM_THRESHOLD_MIB) -> Tuple[bool, str]:
    """Verify all GPUs have < max_mem_mib memory used and zero compute processes."""
    try:
        mem_proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        return False, f"nvidia-smi failed: {exc}"

    if mem_proc.returncode != 0:
        return False, f"nvidia-smi exited {mem_proc.returncode}: {mem_proc.stderr.strip()}"

    lines = [ln.strip() for ln in mem_proc.stdout.splitlines() if ln.strip()]
    if len(lines) < expected_gpu_count:
        return False, f"Expected {expected_gpu_count} GPUs, saw {len(lines)}: {lines}"

    for ln in lines:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 2:
            return False, f"Unexpected nvidia-smi output: {ln}"
        try:
            idx = int(parts[0])
            used_mib = float(parts[1])
        except ValueError:
            return False, f"Non-numeric GPU memory output: {ln}"
        if used_mib >= max_mem_mib:
            return False, f"GPU {idx} memory.used={used_mib} MiB >= {max_mem_mib} MiB"

    apps_proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if apps_proc.returncode != 0:
        return False, f"nvidia-smi compute-apps failed: {apps_proc.stderr.strip()}"
    app_lines = [ln.strip() for ln in apps_proc.stdout.splitlines() if ln.strip()]
    if app_lines:
        return False, f"Active GPU compute apps found: {app_lines}"

    return True, f"All {len(lines)} GPUs idle (<{max_mem_mib} MiB, 0 compute apps)"


def _get_ancestor_pids(pid: int, ppid_map: Dict[int, int]) -> Set[int]:
    ancestors: Set[int] = set()
    cur = pid
    while cur > 1 and cur not in ancestors:
        ancestors.add(cur)
        cur = ppid_map.get(cur, 0)
    return ancestors


def check_no_running_user_procs(current_uid: Optional[int] = None) -> Tuple[bool, str]:
    """Verify current user has no running vLLM, Python, or Ray processes outside our own ancestor chain."""
    uid = os.getuid() if current_uid is None else current_uid
    proc = subprocess.run(
        ["ps", "-u", str(uid), "-o", "pid=,ppid=,comm=,args="],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return False, f"ps failed: {proc.stderr.strip()}"

    rows: List[Tuple[int, int, str, str]] = []
    ppid_map: Dict[int, int] = {}
    for ln in proc.stdout.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 3)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        comm = parts[2]
        args = parts[3] if len(parts) > 3 else comm
        rows.append((pid, ppid, comm, args))
        ppid_map[pid] = ppid

    excluded = _get_ancestor_pids(os.getpid(), ppid_map)
    pattern = re.compile(r"(^|[^a-z0-9])(vllm|python[0-9.]*|ray)([^a-z0-9]|$)", re.IGNORECASE)
    matched: List[str] = []
    for pid, _, comm, args in rows:
        if pid in excluded:
            continue
        if pattern.search(comm) or pattern.search(args):
            matched.append(f"pid={pid} comm={comm}")

    if matched:
        return False, f"Active user vLLM/Python/Ray processes found: {', '.join(matched)}"
    return True, "No active vLLM/Python/Ray processes owned by current user"


def get_df_h(paths: Sequence[str]) -> str:
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        existing = ["/"]
    proc = subprocess.run(
        ["df", "-h", *existing],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return proc.stdout.strip()


def run_offload(
    pairs: Sequence[Tuple[str, str]] = OFFLOAD_PAIRS,
    shm_check_path: str = "/dev/shm",
    data_check_path: str = "/data",
    extra_headroom_bytes: int = EXTRA_HEADROOM_BYTES,
    current_uid: Optional[int] = None,
    skip_gpu_proc_check: bool = False,
    run_dir: Optional[str] = None,
) -> Tuple[int, Dict[str, object]]:
    """Run all pre-checks and, if all pass, copy-verify-symlink all 6 cache directories."""
    uid = os.getuid() if current_uid is None else current_uid
    report: Dict[str, object] = {
        "status": "OFFLOAD_FAILED",
        "pairs": [{"src": s, "dst": d} for s, d in pairs],
        "prechecks": {},
        "vllm_level1": [],
        "weight_hits": {},
        "moved": [],
    }

    # Pre-check 1: GPUs and user processes.
    if not skip_gpu_proc_check:
        gpu_ok, gpu_msg = check_gpus_idle()
        proc_ok, proc_msg = check_no_running_user_procs(uid)
        report["prechecks"] = {"gpu": gpu_msg, "proc": proc_msg}  # type: ignore[assignment]
        if not gpu_ok or not proc_ok:
            report["status"] = "OFFLOAD_BLOCKED_BUSY"
            return 2, report
    else:
        report["prechecks"] = {"gpu": "skipped (test)", "proc": "skipped (test)"}  # type: ignore[assignment]

    # Pre-check 2: Sources exist, real dirs, owned by uid; targets do not exist.
    src_stats: Dict[str, TreeStats] = {}
    for src, dst in pairs:
        try:
            st = os.lstat(src)
        except OSError as exc:
            report["status"] = "OFFLOAD_BLOCKED_PRECHECK"
            report["error"] = f"Source missing or unreadable: {src} ({exc})"
            return 2, report
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            report["status"] = "OFFLOAD_BLOCKED_PRECHECK"
            report["error"] = f"Source is not a real directory (symlink or file): {src}"
            return 2, report
        if st.st_uid != uid:
            report["status"] = "OFFLOAD_BLOCKED_PRECHECK"
            report["error"] = f"Source owner uid={st.st_uid} != current uid={uid}: {src}"
            return 2, report
        if os.path.lexists(dst):
            report["status"] = "OFFLOAD_BLOCKED_PRECHECK"
            report["error"] = f"Destination already exists: {dst}"
            return 2, report
        src_stats[src] = count_tree(src)

    # Pre-check 3: /dev/shm free space >= total + 50 GiB.
    total_apparent = sum(s.apparent_bytes for s in src_stats.values())
    total_alloc = sum(s.alloc_bytes for s in src_stats.values())
    need_bytes = max(total_apparent, total_alloc) + extra_headroom_bytes
    vfs = os.statvfs(shm_check_path)
    shm_avail = vfs.f_bavail * vfs.f_frsize
    report["shm_avail_before_bytes"] = shm_avail
    report["required_shm_bytes"] = need_bytes
    if shm_avail < need_bytes:
        report["status"] = "OFFLOAD_BLOCKED_NO_SPACE"
        report["error"] = f"/dev/shm avail {format_bytes(shm_avail)} < required {format_bytes(need_bytes)}"
        return 2, report

    # Pre-check 4: List first level of cache/vllm and scan for weight files in vllm caches.
    vllm_sources = [s for s, _ in pairs if os.path.basename(s).lower() == "vllm"]
    if vllm_sources:
        report["vllm_level1"] = list_first_level(vllm_sources[0])
    weight_hits: Dict[str, List[Dict[str, object]]] = {}
    for vs in vllm_sources:
        hits = find_weight_files(vs)
        if hits:
            weight_hits[vs] = hits
    report["weight_hits"] = weight_hits
    if weight_hits:
        report["status"] = "OFFLOAD_BLOCKED_WEIGHT_FOUND"
        report["error"] = "Weight-like files found inside vllm cache; aborting without moving anything."
        return 2, report

    # Record df before move.
    report["df_before"] = get_df_h([data_check_path, shm_check_path])
    report["data_avail_before_bytes"] = os.statvfs(data_check_path).f_bavail * os.statvfs(data_check_path).f_frsize

    # Move items one by one.
    moved_records: List[Dict[str, object]] = []
    for src, dst in pairs:
        expected = src_stats[src]
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cp_proc = subprocess.run(["cp", "-a", "--", src, dst], capture_output=True, text=True, check=False)
        if cp_proc.returncode != 0:
            report["status"] = "OFFLOAD_FAILED_COPY"
            report["error"] = f"cp -a failed for {src} -> {dst}: {cp_proc.stderr.strip()}"
            report["moved"] = moved_records
            return 2, report

        dst_stats = count_tree(dst)
        if (
            dst_stats.files != expected.files
            or dst_stats.symlinks != expected.symlinks
            or dst_stats.apparent_bytes != expected.apparent_bytes
        ):
            report["status"] = "OFFLOAD_FAILED_VERIFY"
            report["error"] = (
                f"Verify mismatch for {src} -> {dst}: "
                f"src={asdict(expected)} dst={asdict(dst_stats)} (original preserved)"
            )
            report["moved"] = moved_records
            return 2, report

        # Verified identical: delete original dir and place symlink.
        shutil.rmtree(src)
        os.symlink(dst, src)

        # Verify symlink points to dst and is openable.
        if not os.path.islink(src) or os.readlink(src) != dst:
            report["status"] = "OFFLOAD_FAILED_SYMLINK"
            report["error"] = f"Symlink check failed at {src}"
            report["moved"] = moved_records
            return 2, report
        with os.scandir(src) as it:
            _ = list(it)

        moved_records.append(
            {
                "src": src,
                "dst": dst,
                "symlink_target": os.readlink(src),
                "files": expected.files,
                "symlinks": expected.symlinks,
                "dirs": expected.dirs,
                "apparent_bytes": expected.apparent_bytes,
                "alloc_bytes": expected.alloc_bytes,
                "alloc_human": format_bytes(expected.alloc_bytes),
            }
        )

    report["moved"] = moved_records
    report["df_after"] = get_df_h([data_check_path, shm_check_path])
    report["data_avail_after_bytes"] = os.statvfs(data_check_path).f_bavail * os.statvfs(data_check_path).f_frsize
    report["shm_avail_after_bytes"] = os.statvfs(shm_check_path).f_bavail * os.statvfs(shm_check_path).f_frsize
    report["total_moved_apparent_bytes"] = total_apparent
    report["total_moved_alloc_bytes"] = total_alloc
    report["status"] = "OFFLOAD_DONE"

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "offload_receipt.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    return 0, report


def _apply_prefix(pairs: Sequence[Tuple[str, str]], prefix: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for s, d in pairs:
        out.append((os.path.join(prefix, s.lstrip("/")), os.path.join(prefix, d.lstrip("/"))))
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safely offload 6 Pro 5000 cache dirs to /dev/shm with symlinks.")
    parser.add_argument("--run-dir", required=True, help="Directory for offload_receipt.json.")
    parser.add_argument("--prefix-root", default="", help="Testing-only root prefix.")
    parser.add_argument("--skip-gpu-proc-check", action="store_true", help="Testing-only flag.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.prefix_root:
        pairs = _apply_prefix(OFFLOAD_PAIRS, args.prefix_root)
        shm_path = os.path.join(args.prefix_root, "dev/shm")
        data_path = os.path.join(args.prefix_root, "data")
        headroom = 0
    else:
        pairs = list(OFFLOAD_PAIRS)
        shm_path = "/dev/shm"
        data_path = "/data"
        headroom = EXTRA_HEADROOM_BYTES

    rc, report = run_offload(
        pairs=pairs,
        shm_check_path=shm_path,
        data_check_path=data_path,
        extra_headroom_bytes=headroom,
        skip_gpu_proc_check=args.skip_gpu_proc_check,
        run_dir=args.run_dir,
    )

    print("=== cache/vllm LEVEL 1 ===")
    for row in report.get("vllm_level1", []):  # type: ignore[union-attr]
        print(f"{row['kind']} | {row['name']} | {row['size_human']} ({row['size_bytes']})")

    if report.get("weight_hits"):
        print("=== WEIGHT FILE HITS (STOPPED) ===")
        for vs, hits in report["weight_hits"].items():  # type: ignore[union-attr]
            for h in hits[:30]:
                print(f"{vs}/{h['rel_path']} | {h['size_human']} ({h['size_bytes']})")

    if rc == 0:
        print("=== DF BEFORE ===")
        print(report.get("df_before", ""))
        print("=== DF AFTER ===")
        print(report.get("df_after", ""))
        print("=== SYMLINKS ===")
        for m in report.get("moved", []):  # type: ignore[union-attr]
            print(f"{m['src']} -> {m['symlink_target']} ({m['alloc_human']}, files={m['files']})")
    else:
        print(f"ERROR: {report.get('error', '')}", file=sys.stderr)
        print(f"PRECHECKS: {json.dumps(report.get('prechecks', {}), ensure_ascii=False)}", file=sys.stderr)

    print("---")
    print(f"status: {report['status']}")
    print(f"rc: {rc}")
    print("calls: 0")
    print(f"failures: {0 if rc == 0 else 1}")
    print(f"moved_items: {len(report.get('moved', []))}")
    print(f"moved_alloc_bytes: {report.get('total_moved_alloc_bytes', 0)}")
    print(f"moved_apparent_bytes: {report.get('total_moved_apparent_bytes', 0)}")
    print(f"data_avail_before_bytes: {report.get('data_avail_before_bytes', 0)}")
    print(f"data_avail_after_bytes: {report.get('data_avail_after_bytes', 0)}")
    print(f"shm_avail_after_bytes: {report.get('shm_avail_after_bytes', 0)}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
