#!/usr/bin/env python3
"""Build whitelist-only release kit for T-055 Stage 3 (code & README only; zero data/logs/keys)."""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

KIT_NAME = sys.argv[1] if len(sys.argv) > 1 else "t055-shm-return-stage3-kit-v3.zip"

WHITELIST_REL = (
    "training/t055_shm_return/__init__.py",
    "training/t055_shm_return/shm_migrate.py",
    "training/t055_shm_return/run_stage1_copy.sh",
    "training/t055_shm_return/run_stage2_switch.sh",
    "training/t055_shm_return/run_stage3_cleanup.sh",
    "training/t055_shm_return/restore_shm_links.sh",
    "training/t055_shm_return/test_shm_migrate.py",
    "training/t055_shm_return/README.md",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    here = Path(__file__).resolve().parent
    root = here.parents[1]

    sums_lines: list[str] = []
    zip_path = here / KIT_NAME
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in WHITELIST_REL:
            src = root / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing whitelisted file: {src}")
            raw = src.read_bytes()
            sums_lines.append(f"{sha256_bytes(raw)}  {rel}")
            info = zipfile.ZipInfo(rel)
            info.compress_type = zipfile.ZIP_DEFLATED
            if rel.endswith(".sh"):
                info.external_attr = 0o100755 << 16
            else:
                info.external_attr = 0o100644 << 16
            zf.writestr(info, raw)

    sums_path = here / "SHA256SUMS"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    zip_digest = sha256_bytes(zip_path.read_bytes())
    (here / f"{KIT_NAME}.sha256").write_text(f"{zip_digest}  {KIT_NAME}\n", encoding="utf-8")

    print(f"kit={zip_path}")
    print(f"files={len(WHITELIST_REL)}")
    print(f"bytes={zip_path.stat().st_size}")
    print(f"sha256={zip_digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
