"""Pro 5000 Stage 1 preflight: GPU idle check, host RAM/shm check, and Qwen4 download+SHA256 verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B"
DEFAULT_MODEL_DIR = Path("/dev/shm/zhujie_a_group/Qwen4-35B-A3B")


def check_gpus_idle(
    *,
    required_count: int = 8,
    max_used_mib: int = 500,
    target_gpus: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Verify target GPUs (or all GPUs) are idle by memory.used < 500 MiB and 0 compute apps."""
    out_mem = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,gpu_uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus: List[Dict[str, int]] = []
    uuid_to_idx: Dict[str, int] = {}
    mem_by_idx: Dict[int, int] = {}
    for line in out_mem.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        idx, uuid, mem_mib, util = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        uuid_to_idx[uuid] = idx
        mem_by_idx[idx] = mem_mib
        gpus.append({"index": idx, "memory_used_mib": mem_mib, "utilization_gpu": util})

    targets = sorted(set(target_gpus)) if target_gpus is not None else sorted(mem_by_idx.keys())
    missing_targets = [idx for idx in targets if idx not in mem_by_idx]
    busy_gpus = [idx for idx in targets if mem_by_idx.get(idx, 999999) >= max_used_mib]

    out_apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    app_lines = [ln.strip() for ln in out_apps.strip().splitlines() if ln.strip()]
    target_apps = 0
    for ln in app_lines:
        parts = [p.strip() for p in ln.split(",")]
        gidx = uuid_to_idx.get(parts[0])
        if target_gpus is None or (gidx is not None and gidx in targets):
            target_apps += 1

    ok = (
        len(gpus) >= (len(targets) if target_gpus is not None else required_count)
        and not missing_targets
        and not busy_gpus
        and target_apps == 0
    )
    return {
        "ok": ok,
        "gpu_count": len(gpus),
        "target_gpus": targets if target_gpus is not None else None,
        "busy_gpus": busy_gpus,
        "compute_apps": target_apps,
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


def _fetch_hf_tree_with_source(endpoint: str, model_id: str) -> Tuple[List[Dict[str, Any]], str]:
    url = f"{endpoint.rstrip('/')}/api/models/{model_id}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "t046-qwen4-setup/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8")), "hf_tree_live"
    except Exception:
        cache_path = Path(__file__).with_name("qwen4_tree_cache.json")
        if model_id == DEFAULT_MODEL_ID and cache_path.is_file():
            return json.loads(cache_path.read_text(encoding="utf-8")), "bundled_hf_tree_cache"
        raise


def _fetch_hf_tree(endpoint: str, model_id: str) -> List[Dict[str, Any]]:
    tree, _ = _fetch_hf_tree_with_source(endpoint, model_id)
    return tree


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

    all_sizes_present = True
    for entry in file_entries:
        rel = entry["path"]
        local_path = target_dir / rel
        if not local_path.is_file():
            all_sizes_present = False
            break
        lfs_meta = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else None
        exp_sz = (lfs_meta.get("size") if lfs_meta else None) or entry.get("size")
        if exp_sz is not None and local_path.stat().st_size != int(exp_sz):
            all_sizes_present = False
            break

    if not all_sizes_present:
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
        lfs_meta = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else None
        raw_sha = (lfs_meta.get("oid") or lfs_meta.get("sha256")) if lfs_meta else None
        if raw_sha:
            expected_sha = str(raw_sha).replace("sha256:", "").lower()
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


def _probe_remote_sha256(endpoint: str, model_id: str, rel: str) -> Optional[Tuple[str, str]]:
    """Best-effort lookup of official sha256 from raw LFS pointer (never ETag/xetHash)."""
    base = endpoint.rstrip("/")
    raw_url = f"{base}/{model_id}/raw/main/{rel}"
    try:
        req = urllib.request.Request(raw_url, headers={"User-Agent": "t046-qwen4-setup/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            chunk = resp.read(512).decode("utf-8", errors="ignore")
            if "oid sha256:" in chunk:
                for line in chunk.splitlines():
                    if line.startswith("oid sha256:"):
                        cand = line.split("oid sha256:", 1)[1].strip().lower()
                        if len(cand) == 64 and all(c in "0123456789abcdef" for c in cand):
                            return cand, "lfs_pointer"
    except Exception:
        pass
    return None


def compute_local_sha256_manifest(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    target_dir: Path = DEFAULT_MODEL_DIR,
    endpoint: str = "https://hf-mirror.com",
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute local SHA-256 of all weight files and compare against hf-mirror official SHA-256 if obtainable."""
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Missing model dir: {target_dir}")

    tree_by_path: Dict[str, Dict[str, Any]] = {}
    tree_source = "local_walk"
    try:
        tree, src_label = _fetch_hf_tree_with_source(endpoint, model_id)
        for e in tree:
            if e.get("type") == "file" and e.get("path"):
                tree_by_path[str(e["path"])] = e
        if tree_by_path:
            tree_source = src_label
    except Exception:
        tree_by_path = {}

    if tree_by_path:
        rel_paths = sorted(tree_by_path.keys())
    else:
        rel_paths = sorted(
            str(p.relative_to(target_dir)).replace("\\", "/")
            for p in target_dir.rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and not any(part.startswith(".") for part in p.relative_to(target_dir).parts)
        )

    files_out: List[Dict[str, Any]] = []
    mismatches: List[str] = []
    remote_sources: Dict[str, int] = {}
    total_bytes = 0
    remote_verified = 0

    for rel in rel_paths:
        local_path = target_dir / rel
        if not local_path.is_file():
            mismatches.append(f"missing:{rel}")
            continue
        sz = local_path.stat().st_size
        total_bytes += sz
        actual_sha = _sha256_file(local_path)

        entry = tree_by_path.get(rel) or {}
        remote_sha: Optional[str] = None
        remote_src: Optional[str] = None
        lfs_meta = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else None
        tree_sha = (lfs_meta.get("oid") or lfs_meta.get("sha256")) if lfs_meta else None
        if tree_sha:
            remote_sha = str(tree_sha).replace("sha256:", "").lower()
            remote_src = "lfs_tree"
        elif sz > 1024 * 1024:
            probed = _probe_remote_sha256(endpoint, model_id, rel)
            if probed is not None:
                remote_sha, remote_src = probed

        if remote_sha is not None:
            if actual_sha != remote_sha:
                mismatches.append(f"sha256:{rel}:{actual_sha[:12]}!={remote_sha[:12]}")
            else:
                remote_verified += 1
                remote_sources[remote_src or "remote"] = remote_sources.get(remote_src or "remote", 0) + 1

        files_out.append(
            {
                "path": rel,
                "size": sz,
                "sha256": actual_sha,
                "remote_sha256": remote_sha,
                "remote_source": remote_src,
            }
        )

    if mismatches:
        raise RuntimeError(f"Weight sha256 verification failed ({len(mismatches)}): {mismatches[:5]}")

    manifest = {
        "ok": True,
        "model_id": model_id,
        "target_dir": str(target_dir),
        "endpoint": endpoint,
        "tree_source": tree_source,
        "file_count": len(files_out),
        "total_bytes": total_bytes,
        "remote_verified_count": remote_verified,
        "remote_sources": remote_sources,
        "files": files_out,
    }
    if out_path is not None:
        os.umask(0o077)
        out_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.chmod(out_path, 0o600)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Preflight & Qwen4 model setup on Pro 5000.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c_chk = sub.add_parser("check")
    c_chk.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    c_chk.add_argument("--min-ram-gib", type=float, default=105.0)
    c_chk.add_argument("--gpus", default=None)

    c_dl = sub.add_parser("download")
    c_dl.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    c_dl.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    c_dl.add_argument("--endpoint", default="https://hf-mirror.com")

    c_sha = sub.add_parser("sha256-manifest")
    c_sha.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    c_sha.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    c_sha.add_argument("--endpoint", default="https://hf-mirror.com")
    c_sha.add_argument("--out", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "check":
        t_gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
        g = check_gpus_idle(target_gpus=t_gpus)
        r = check_host_resources(model_dir=args.model_dir, min_ram_avail_gib=args.min_ram_gib)
        print(json.dumps({"gpu_check": g, "host_check": r}, ensure_ascii=False))
        return 0 if (g["ok"] and r["ok"]) else 2
    if args.cmd == "sha256-manifest":
        man = compute_local_sha256_manifest(
            model_id=args.model_id,
            target_dir=args.model_dir,
            endpoint=args.endpoint,
            out_path=args.out,
        )
        summary = {k: v for k, v in man.items() if k != "files"}
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    res = download_and_verify_qwen4(
        model_id=args.model_id,
        target_dir=args.model_dir,
        endpoint=args.endpoint,
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
