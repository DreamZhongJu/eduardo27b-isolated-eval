"""Build code-only T-073 Stage 0 release kit zip + .sha256 (strict whitelist)."""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_KIT = "t073-stage0-kit-v1.zip"

FILES = (
    "training/t073_source_audit/__init__.py",
    "training/t073_source_audit/constants.py",
    "training/t073_source_audit/visibility.py",
    "training/t073_source_audit/sampler.py",
    "training/t073_source_audit/rubric.py",
    "training/t073_source_audit/stats_eval.py",
    "training/t073_source_audit/stage0_prepare.py",
    "training/t073_source_audit/run_stage0.sh",
    "training/t073_source_audit/test_t073_stage0.py",
    "training/t073_source_audit/README.md",
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build code-only T-073 Stage 0 kit zip")
    ap.add_argument("--kit", default=DEFAULT_KIT)
    args = ap.parse_args(argv)

    here = Path(__file__).resolve().parent
    root = here.parents[1]
    for rel in FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing file: {root / rel}")

    zp = here / str(args.kit)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(FILES):
            zf.write(root / rel, rel)
    digest = hashlib.sha256(zp.read_bytes()).hexdigest()
    (here / f"{args.kit}.sha256").write_text(f"{digest}  {args.kit}\n", encoding="utf-8")
    print(f"kit={zp}")
    print(f"files={len(FILES)}")
    print(f"bytes={zp.stat().st_size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
