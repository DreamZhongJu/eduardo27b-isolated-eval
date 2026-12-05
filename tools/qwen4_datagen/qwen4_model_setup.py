"""Pro 5000 Stage 1 preflight: GPU idle check, host RAM/shm check, and Qwen4 download+SHA256 verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence
import urllib.request

DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B"
DEFAULT_MODEL_DIR = Path("/dev/shm/zhujie_a_group/Qwen4-35B-A3B")


def check_gpus_idle(*, required_count: int = 8, max_used_mib: int = 500) -> Dict[str, Any]:
    """Verify all GPUs are idle by memory.used < 500 MiB and 0 compute apps (handles GPU 6 util bug)."""
    out_mem = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus: List[Dict[str, int]] = []
    busy_gpus: List[int] = []
    for line in out_mem.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        idx, mem_mib, util = int(parts[0]), int(parts[1]), int(parts[2])
        gpus.append({"index": idx, "memory_used_mib": mem_mib, "utilization_gpu": util})
        if mem_mib >= max_used_mib:
            busy_gpus.append(idx)

    out_apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    app_lines = [ln.strip() for ln in out_apps.strip().splitlines() if ln.strip()]

    ok = len(gpus) >= required_count and not busy_gpus and not app_lines
    return {
        "ok": ok,
        "gpu_count": len(gpus),
        "busy_gpus": busy_gpus,
        "compute_apps": len(app_lines),
        "gpus": gpus,
    }


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def check_host_resources(
    *,
    model_dir: Path = DEFAULT_MODEL_DIR,
    min_ram_avail_gib: float = 105.0,
    expected_model_gib: float = 118.0,
    min_shm_headroom_gib: float = 15.0,
) -> Dict[str, Any]:
    meminfo: Dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        toks = v.strip().split()
        if toks and toks[0].isdigit():
            meminfo[k] = int(toks[0]) * 1024  # kB -> bytes

    mem_total_gib = meminfo.get("MemTotal", 0) / (1024**3)
    mem_avail_gib = meminfo.get("MemAvailable", 0) / (1024**3)

    st = os.statvfs("/dev/shm")
    shm_avail_gib = (st.f_bavail * st.f_frsize) / (1024**3)
    existing_gib = dir_size_bytes(model_dir) / (1024**3)
    needed_shm_gib = max(min_shm_headroom_gib, expected_model_gib - existing_gib + min_shm_headroom_gib)

    ram_ok = mem_avail_gib >= min_ram_avail_gib
    shm_ok = shm_avail_gib >= needed_shm_gib
    return {
        "ok": ram_ok and shm_ok,
        "ram_ok": ram_ok,
        "shm_ok": shm_ok,
        "mem_total_gib": round(mem_total_gib, 2),
        "mem_avail_gib": round(mem_avail_gib, 2),
        "min_ram_avail_gib": min_ram_avail_gib,
        "shm_avail_gib": round(shm_avail_gib, 2),
        "existing_model_gib": round(existing_gib, 2),
        "needed_shm_gib": round(needed_shm_gib, 2),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_hf_tree(endpoint: str, model_id: str) -> List[Dict[str, Any]]:
    url = f"{endpoint.rstrip('/')}/api/models/{model_id}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "t046-qwen4-setup/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_and_verify_qwen4(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    target_dir: Path = DEFAULT_MODEL_DIR,
    endpoint: str = "https://hf-mirror.com",
) -> Dict[str, Any]:
    os.environ["HF_ENDPOINT"] = endpoint
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import snapshot_download  # type: ignore

    target_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(target_dir.parent, 0o700)

    tree = _fetch_hf_tree(endpoint, model_id)
    file_entries = [e for e in tree if e.get("type") == "file"]
    if not file_entries:
        raise RuntimeError(f"Empty file tree from {endpoint} for {model_id}")

    snapshot_download(
        repo_id=model_id,
        local_dir=str(target_dir),
        endpoint=endpoint,
        max_workers=8,
    )

    lfs_verified = 0
    non_lfs_verified = 0
    total_bytes = 0
    mismatches: List[str] = []
    for entry in file_entries:
        rel = entry["path"]
        local_path = target_dir / rel
        if not local_path.is_file():
            mismatches.append(f"missing:{rel}")
            continue
        sz = local_path.stat().st_size
        total_bytes += sz
        if "lfs" in entry and isinstance(entry["lfs"], dict) and entry["lfs"].get("sha256"):
            expected_sha = entry["lfs"]["sha256"].lower()
            expected_sz = int(entry["lfs"].get("size", entry.get("size", sz)))
            if sz != expected_sz:
                mismatches.append(f"size:{rel}:{sz}!={expected_sz}")
                continue
            actual_sha = _sha256_file(local_path)
            if actual_sha != expected_sha:
                mismatches.append(f"sha256:{rel}:{actual_sha[:12]}!={expected_sha[:12]}")
                continue
            lfs_verified += 1
        else:
            expected_sz = entry.get("size")
            if expected_sz is not None and sz != int(expected_sz):
                mismatches.append(f"size:{rel}:{sz}!={expected_sz}")
                continue
            non_lfs_verified += 1

    if mismatches:
        raise RuntimeError(f"Qwen4 verification failed ({len(mismatches)}): {mismatches[:5]}")

    return {
        "ok": True,
        "model_id": model_id,
        "target_dir": str(target_dir),
        "lfs_verified": lfs_verified,
        "non_lfs_verified": non_lfs_verified,
        "total_bytes": total_bytes,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Preflight & Qwen4 model setup on Pro 5000.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c_chk = sub.add_parser("check")
    c_chk.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    c_chk.add_argument("--min-ram-gib", type=float, default=105.0)

    c_dl = sub.add_parser("download")
    c_dl.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    c_dl.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    c_dl.add_argument("--endpoint", default="https://hf-mirror.com")

    args = ap.parse_args(argv)
    if args.cmd == "check":
        g = check_gpus_idle()
        r = check_host_resources(model_dir=args.model_dir, min_ram_avail_gib=args.min_ram_gib)
        print(json.dumps({"gpu_check": g, "host_check": r}, ensure_ascii=False))
        return 0 if (g["ok"] and r["ok"]) else 2
    res = download_and_verify_qwen4(
        model_id=args.model_id,
        target_dir=args.model_dir,
        endpoint=args.endpoint,
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
