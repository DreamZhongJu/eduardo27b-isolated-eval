"""T-080 /dev/shm <-> /data archive sync and reboot-recovery restore with per-file SHA-256 verification (Inbox #8).

Rules:
  - Active runs write to /dev/shm/zhujie_a_group/t080_work/ (0700).
  - After each student batch, archive pretest, dialogues, summaries, manifests, and receipts to
    $BASE/runs/t080_student_family_test_v1/ with per-file SHA-256 verification.
  - Archive failure MUST exit non-zero and NEVER delete /dev/shm originals.
  - On resume: if /dev/shm files exist, keep them; if wiped by reboot, verify /data archive SHA-256
    manifest first, then restore to /dev/shm and re-verify SHA-256 before resuming.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Optional

MANIFEST_NAME = "archive_manifest.sha256.json"
ARCHIVE_SUFFIXES: tuple[str, ...] = (".jsonl", ".json", ".sha256")


class ArchiveSyncError(RuntimeError):
    """Raised when archive copy or restore fails SHA-256 verification."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_dir_with_sha256(
    src_dir: Path,
    dst_dir: Path,
    *,
    copy_fn: Callable[[Path, Path], Any] = shutil.copy2,
) -> dict[str, Any]:
    """Copy run artifacts from /dev/shm src_dir to /data dst_dir and verify every file's SHA-256.

    NEVER deletes src_dir. Raises ArchiveSyncError on any hash mismatch.
    """
    if not src_dir.is_dir():
        raise ArchiveSyncError(f"Source directory does not exist: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(dst_dir, 0o700)
    except OSError:
        pass

    manifest_files: dict[str, dict[str, Any]] = {}
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(src_dir)).replace("\\", "/")
        if rel == MANIFEST_NAME or rel.startswith("logs/"):
            continue
        if p.suffix not in ARCHIVE_SUFFIXES:
            continue
        src_sha = sha256_file(p)
        dst_p = dst_dir / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        copy_fn(p, dst_p)
        try:
            os.chmod(dst_p, 0o600)
        except OSError:
            pass
        dst_sha = sha256_file(dst_p)
        if dst_sha != src_sha:
            raise ArchiveSyncError(
                f"Archive SHA-256 mismatch on {rel}: src={src_sha} != dst={dst_sha} (src preserved)"
            )
        manifest_files[rel] = {"sha256": dst_sha, "bytes": int(dst_p.stat().st_size)}

    manifest = {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "file_count": len(manifest_files),
        "total_bytes": sum(v["bytes"] for v in manifest_files.values()),
        "files": manifest_files,
    }
    mf_path = dst_dir / MANIFEST_NAME
    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def restore_dir_from_archive_if_missing(
    shm_dir: Path,
    archive_dir: Path,
) -> dict[str, Any]:
    """If shm_dir already has persisted JSONL files, keep them; else verify archive hashes and restore."""
    shm_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(shm_dir, 0o700)
    except OSError:
        pass

    existing_jsonl = list(shm_dir.rglob("*.jsonl"))
    if existing_jsonl:
        return {"action": "kept_existing_shm", "files_restored": 0}

    mf_path = archive_dir / MANIFEST_NAME
    if not mf_path.is_file():
        return {"action": "no_archive_present", "files_restored": 0}

    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    files_spec = manifest.get("files") or {}
    restored = 0
    for rel, info in sorted(files_spec.items()):
        exp_sha = str(info["sha256"])
        arc_p = archive_dir / rel
        if not arc_p.is_file():
            raise ArchiveSyncError(f"Missing archived file during restore: {arc_p}")
        got_arc_sha = sha256_file(arc_p)
        if got_arc_sha != exp_sha:
            raise ArchiveSyncError(
                f"Archive file corrupted before restore ({rel}): got {got_arc_sha} != expected {exp_sha}"
            )
        dst_p = shm_dir / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(arc_p, dst_p)
        got_dst_sha = sha256_file(dst_p)
        if got_dst_sha != exp_sha:
            raise ArchiveSyncError(
                f"Restored shm file SHA-256 mismatch ({rel}): got {got_dst_sha} != expected {exp_sha}"
            )
        restored += 1
    return {"action": "restored_from_archive", "files_restored": restored}


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 /dev/shm <-> /data verified archive sync")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_a = sub.add_parser("archive", help="Copy /dev/shm run artifacts to /data and verify SHA-256")
    p_a.add_argument("--src", required=True)
    p_a.add_argument("--dst", required=True)
    p_r = sub.add_parser("restore", help="Restore /dev/shm from verified /data archive if shm is empty")
    p_r.add_argument("--shm", required=True)
    p_r.add_argument("--archive", required=True)
    args = parser.parse_args()

    try:
        if args.cmd == "archive":
            res = archive_dir_with_sha256(Path(args.src), Path(args.dst))
            print(f"archive_status: OK")
            print(f"archive_files: {res['file_count']}")
            print(f"archive_bytes: {res['total_bytes']}")
            return 0
        if args.cmd == "restore":
            res = restore_dir_from_archive_if_missing(Path(args.shm), Path(args.archive))
            print(f"restore_status: OK")
            print(f"restore_action: {res['action']}")
            print(f"restore_files: {res['files_restored']}")
            return 0
    except Exception as exc:
        print(f"archive_sync_error: {exc}")
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
