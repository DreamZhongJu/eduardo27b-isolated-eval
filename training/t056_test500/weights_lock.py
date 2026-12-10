"""T-056 full weight, adapter, and pretest SHA-256 locking & pre-batch verification.

Locks all 5 models + SFT adapter + pretest_ckpt.jsonl in Stage 1, and asserts byte-exact
immutability before Stage 2 Batch A and Batch B (guarding against T-055 symlink migration
or /dev/shm volatility).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

# Locked T-053 wrapup hashes (T-056 card v2, verified in T-053 kit-v5 4a7fc06b)
LOCKED_ADAPTER_SHA256 = (
    "23b4df394d853ccc914288cf04f53c30c4de9c9ab9a1cf43b4bbbe292e850693"
)
LOCKED_MERGED_SHARDS: dict[str, str] = {
    "model-00001-of-00002.safetensors": (
        "4fc7b022fda9907e783284fa11ff452b46f78f36104fe4dd6f3b806e4f36e11f"
    ),
    "model-00002-of-00002.safetensors": (
        "61818ebfd69ab989b02d09d2cdd3056dca652738d1df703d77fc651627738cfe"
    ),
}

HASH_WORKERS = 8

TRACKED_META_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "adapter_config.json",
)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_model_dir(candidates: Sequence[Path], *, require_file: str = "config.json") -> Path:
    """Resolve the first valid directory (supports symlinks from /dev/shm to /data/weights)."""
    for cand in candidates:
        p = Path(cand)
        if p.is_dir() and (p / require_file).is_file():
            return p
    raise FileNotFoundError(
        f"None of candidate directories contain {require_file}: {[str(c) for c in candidates]}"
    )


def hash_model_dir(model_dir: Path, *, label: str = "") -> dict[str, Any]:
    """Compute full SHA-256 of every *.safetensors shard and tracked config/tokenizer file."""
    mdir = Path(model_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {mdir}")
    t0 = time.monotonic()
    real = str(Path(os.path.realpath(str(mdir))))

    files_to_hash: list[Path] = sorted(mdir.glob("*.safetensors"))
    for mf in TRACKED_META_FILES:
        fp = mdir / mf
        if fp.is_file():
            files_to_hash.append(fp)
    # Deduplicate while keeping sorted filename order
    by_name = {fp.name: fp for fp in files_to_hash}
    if not any(name.endswith(".safetensors") for name in by_name):
        raise FileNotFoundError(f"No .safetensors files found in {mdir}")

    entries: dict[str, dict[str, Any]] = {}
    manifest_lines: list[str] = []
    total_bytes = 0
    names = sorted(by_name.keys())
    with ThreadPoolExecutor(max_workers=HASH_WORKERS) as pool:
        digests = dict(zip(names, pool.map(lambda n: sha256_file(by_name[n]), names)))
    for fname in names:
        fp = by_name[fname]
        sz = int(fp.stat().st_size)
        dg = digests[fname]
        total_bytes += sz
        entries[fname] = {"bytes": sz, "sha256": dg}
        manifest_lines.append(f"{fname}  {sz}  {dg}\n")

    manifest_sha256 = hashlib.sha256("".join(manifest_lines).encode("utf-8")).hexdigest()
    elapsed = round(time.monotonic() - t0, 2)
    return {
        "label": label or mdir.name,
        "configured_path": str(mdir),
        "realpath": real,
        "n_files": len(entries),
        "n_safetensors": sum(1 for k in entries if k.endswith(".safetensors")),
        "total_bytes": total_bytes,
        "manifest_sha256": manifest_sha256,
        "elapsed_seconds": elapsed,
        "files": entries,
    }


def ensure_sft_merged_and_verify(
    *,
    adapter_backup_dir: Path,
    base_qwen_dir: Path,
    shm_merged_dir: Path,
    expected_adapter_sha256: str = LOCKED_ADAPTER_SHA256,
    expected_merged_shards: Mapping[str, str] = LOCKED_MERGED_SHARDS,
    allow_cpu_remerge: bool = True,
    require_shm_prefix: str = "/dev/shm/",
) -> dict[str, Any]:
    """Verify T-053 adapter backup & merged model; CPU re-merge into /dev/shm if merged absent."""
    ad_dir = Path(adapter_backup_dir)
    ad_file = ad_dir / "adapter_model.safetensors"
    if not ad_file.is_file():
        raise FileNotFoundError(f"Missing sft_best_adapter_backup weights: {ad_file}")
    ad_info = hash_model_dir(ad_dir, label="sft_best_adapter_backup")
    got_ad_sha = ad_info["files"]["adapter_model.safetensors"]["sha256"]
    if got_ad_sha != expected_adapter_sha256:
        raise ValueError(
            f"Adapter SHA-256 mismatch: got {got_ad_sha} expected {expected_adapter_sha256}"
        )

    m_dir = Path(shm_merged_dir)
    remerged = False
    remerge_seconds = 0.0
    if not (m_dir.is_dir() and all((m_dir / sh).is_file() for sh in expected_merged_shards)):
        if not allow_cpu_remerge:
            raise FileNotFoundError(f"Merged model missing at {m_dir} and allow_cpu_remerge=False")
        # Never write 51G merged weights to /data!
        if require_shm_prefix and not str(m_dir).startswith(require_shm_prefix):
            raise ValueError(
                f"Refusing to re-merge 51G weights outside {require_shm_prefix}: {m_dir}"
            )
        from training.cs_bsp_t053.sft_smoke_27b import _cmd_merge

        if m_dir.exists():
            shutil.rmtree(m_dir)
        m_dir.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        ns = argparse.Namespace(
            base_model=str(base_qwen_dir),
            adapter_dir=str(ad_dir),
            out_dir=str(m_dir),
        )
        rc = _cmd_merge(ns)
        remerge_seconds = round(time.monotonic() - t0, 2)
        if rc != 0:
            raise RuntimeError(f"CPU re-merge failed with rc={rc}")
        remerged = True

    merged_info = hash_model_dir(m_dir, label="cs_bsp_27b_sft_merged")
    for sh_name, exp_sha in expected_merged_shards.items():
        got = (merged_info["files"].get(sh_name) or {}).get("sha256")
        if got != exp_sha:
            raise ValueError(
                f"Merged shard {sh_name} SHA-256 mismatch: got {got} expected {exp_sha}"
            )

    return {
        "ok": True,
        "remerged": remerged,
        "remerge_seconds": remerge_seconds,
        "sft_best_adapter_backup": ad_info,
        "cs_bsp_27b_sft_merged": merged_info,
    }


def lock_all_weights(
    *,
    adapter_backup_dir: Path,
    shm_merged_dir: Path,
    qwen36_27b_dir: Path,
    eduardo_27b_dir: Path,
    qwen4_35b_dir: Path,
    student_8b_dir: Path,
    out_lock_json: Path,
    expected_adapter_sha256: str = LOCKED_ADAPTER_SHA256,
    expected_merged_shards: Mapping[str, str] = LOCKED_MERGED_SHARDS,
    allow_cpu_remerge: bool = True,
    require_shm_prefix: str = "/dev/shm/",
) -> dict[str, Any]:
    """Hash and lock all 5 model directories + SFT adapter to ``out_lock_json`` (0600)."""
    sft_check = ensure_sft_merged_and_verify(
        adapter_backup_dir=adapter_backup_dir,
        base_qwen_dir=qwen36_27b_dir,
        shm_merged_dir=shm_merged_dir,
        expected_adapter_sha256=expected_adapter_sha256,
        expected_merged_shards=expected_merged_shards,
        allow_cpu_remerge=allow_cpu_remerge,
        require_shm_prefix=require_shm_prefix,
    )
    models: dict[str, dict[str, Any]] = {
        "sft_best_adapter_backup": sft_check["sft_best_adapter_backup"],
        "cs_bsp_27b_sft_merged": sft_check["cs_bsp_27b_sft_merged"],
        "eduardo_27b": hash_model_dir(eduardo_27b_dir, label="eduardo_27b"),
        "qwen36_27b": hash_model_dir(qwen36_27b_dir, label="qwen36_27b"),
        "qwen4_35b": hash_model_dir(qwen4_35b_dir, label="qwen4_35b"),
        "student_8b": hash_model_dir(student_8b_dir, label="student_8b"),
    }

    lock_doc = {
        "schema": "t056_weights_lock_v1",
        "remerged": bool(sft_check["remerged"]),
        "remerge_seconds": float(sft_check["remerge_seconds"]),
        "models": models,
    }
    out_lock_json.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(out_lock_json, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(lock_doc, f, indent=2, sort_keys=True)
    return lock_doc


def verify_weights_lock(
    *,
    lock_json: Path,
    current_paths: Mapping[str, Path],
    required_keys: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Re-hash every required model directory and assert exact SHA-256 match vs Stage 1 lock."""
    if not lock_json.is_file():
        raise FileNotFoundError(f"Missing weights lock file: {lock_json}")
    locked = json.loads(lock_json.read_text(encoding="utf-8"))
    locked_models = locked.get("models") or {}
    keys = list(required_keys) if required_keys is not None else sorted(current_paths.keys())

    mismatches: list[str] = []
    verified: dict[str, str] = {}
    for k in keys:
        if k not in locked_models:
            mismatches.append(f"{k}:NOT_IN_LOCK")
            continue
        if k not in current_paths:
            mismatches.append(f"{k}:PATH_NOT_PROVIDED")
            continue
        cur = hash_model_dir(Path(current_paths[k]), label=k)
        exp_manifest = str(locked_models[k]["manifest_sha256"])
        if cur["manifest_sha256"] != exp_manifest:
            mismatches.append(
                f"{k}:MANIFEST_MISMATCH({cur['manifest_sha256'][:12]}!={exp_manifest[:12]})"
            )
            continue
        # Double-check every locked file explicitly
        exp_files = locked_models[k]["files"]
        for fname, fmeta in exp_files.items():
            got_f = (cur["files"].get(fname) or {}).get("sha256")
            if got_f != fmeta["sha256"]:
                mismatches.append(f"{k}/{fname}:SHA_MISMATCH")
        verified[k] = cur["manifest_sha256"]

    if mismatches:
        raise ValueError(f"Weights lock verification FAILED: {mismatches}")
    return {"ok": True, "verified_manifests": verified}


def lock_pretest_file(
    pretest_ckpt_path: Path,
    out_lock_json: Path,
    *,
    expected_lines: Optional[int] = None,
) -> dict[str, Any]:
    """Compute and lock SHA-256 and line count of pretest_ckpt.jsonl."""
    p = Path(pretest_ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing pretest checkpoint: {p}")
    n_lines = sum(1 for ln in p.open("r", encoding="utf-8") if ln.strip())
    if expected_lines is not None and n_lines != expected_lines:
        raise ValueError(f"Pretest ckpt has {n_lines} lines, expected {expected_lines}")
    doc = {
        "schema": "t056_pretest_lock_v1",
        "path": str(p),
        "bytes": int(p.stat().st_size),
        "n_lines": n_lines,
        "sha256": sha256_file(p),
    }
    out_lock_json.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(out_lock_json, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    return doc


def verify_pretest_lock(lock_json: Path, pretest_ckpt_path: Path) -> dict[str, Any]:
    """Assert pretest_ckpt.jsonl is byte-for-byte unchanged since Stage 1 lock."""
    if not lock_json.is_file():
        raise FileNotFoundError(f"Missing pretest lock file: {lock_json}")
    locked = json.loads(lock_json.read_text(encoding="utf-8"))
    p = Path(pretest_ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing pretest checkpoint: {p}")
    got_sha = sha256_file(p)
    if got_sha != str(locked["sha256"]):
        raise ValueError(
            f"Pretest SHA-256 mismatch: got {got_sha} expected {locked['sha256']}"
        )
    return {"ok": True, "sha256": got_sha, "n_lines": int(locked["n_lines"])}
