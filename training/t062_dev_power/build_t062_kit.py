"""Build the code-only T-062 release kit zip + .sha256."""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_KIT = "t062-dev-power-kit-v1.zip"

FILES = (
    "training/t062_dev_power/__init__.py",
    "training/t062_dev_power/dev_power.py",
    "training/t062_dev_power/stage1.py",
    "training/t062_dev_power/test_t062_dev_power.py",
    "training/t062_dev_power/run_stage1.sh",
    "training/t062_dev_power/build_t062_kit.py",
    "training/t062_dev_power/README.md",
)


def _collect(root: Path) -> list[str]:
    rels = []
    for rel in FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing file: {root / rel}")
        rels.append(rel)
    return sorted(set(rels))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build code-only T-062 kit zip")
    ap.add_argument("--kit", default=DEFAULT_KIT)
    args = ap.parse_args(argv)
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    rels = _collect(root)
    zp = here / str(args.kit)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(root / rel, rel)
    digest = hashlib.sha256(zp.read_bytes()).hexdigest()
    (here / f"{args.kit}.sha256").write_text(f"{digest}  {args.kit}\n", encoding="utf-8")
    print(f"kit={zp}")
    print(f"files={len(rels)}")
    print(f"bytes={zp.stat().st_size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
