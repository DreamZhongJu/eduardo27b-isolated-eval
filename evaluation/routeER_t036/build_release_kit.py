#!/usr/bin/env python3
"""Build the allowlisted T-036 release kit (code only: .py/.sh/.md + SHA256SUMS)."""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
ZIP_NAME = f"routeER-t036-kit-{VERSION}.zip"
ALLOWED_SUFFIXES = {".py", ".sh", ".md"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    files = [p for p in sorted(HERE.iterdir())
             if p.is_file() and p.suffix in ALLOWED_SUFFIXES and not p.name.startswith(".")]
    sums = HERE / "SHA256SUMS"
    sums.write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in files), encoding="utf-8")
    zp = HERE / ZIP_NAME
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files + [sums]:
            info = zipfile.ZipInfo(f"routeER_t036/{p.name}", date_time=(2026, 11, 29, 0, 0, 0))
            info.external_attr = (0o755 if p.suffix == ".sh" else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, p.read_bytes())
    sha = sha256_file(zp)
    (HERE / f"{ZIP_NAME}.sha256").write_text(f"{sha}  {ZIP_NAME}\n", encoding="utf-8")
    print(f"BUILT {ZIP_NAME} bytes={zp.stat().st_size} sha256={sha} files={len(files)}")


if __name__ == "__main__":
    main()
