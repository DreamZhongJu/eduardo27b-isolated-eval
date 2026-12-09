"""Build code-only whitelist kit for the T-053 CPU inventory."""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

DEFAULT_KIT = "cs-bsp-t053-inventory-kit-v1.zip"
WL = [
    "training/cs_bsp_t053/__init__.py",
    "training/cs_bsp_t053/lossless_state_tail.py",
    "training/cs_bsp_t053/pairs_inventory.py",
    "training/cs_bsp_t053/inventory_cli.py",
    "training/cs_bsp_t053/run_inventory.sh",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", default=DEFAULT_KIT, help="kit file name written next to this module")
    a = ap.parse_args(argv)
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    zp = here / a.kit
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in WL:
            zf.write(root / rel, rel)
    d = hashlib.sha256(zp.read_bytes()).hexdigest()
    (here / f"{a.kit}.sha256").write_text(f"{d}  {a.kit}\n", encoding="utf-8")
    print(f"kit={zp}\nfiles={len(WL)}\nbytes={zp.stat().st_size}\nsha256={d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
