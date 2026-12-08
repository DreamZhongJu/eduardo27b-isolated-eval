"""Build code-only whitelist kit for the T-053 CPU inventory."""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

KIT = sys.argv[1] if len(sys.argv) > 1 else "cs-bsp-t053-inventory-kit-v1.zip"
WL = [
    "training/cs_bsp_t053/__init__.py",
    "training/cs_bsp_t053/lossless_state_tail.py",
    "training/cs_bsp_t053/pairs_inventory.py",
    "training/cs_bsp_t053/inventory_cli.py",
    "training/cs_bsp_t053/run_inventory.sh",
]
here = Path(__file__).resolve().parent
root = here.parents[1]
zp = here / KIT
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
    for rel in WL:
        zf.write(root / rel, rel)
d = hashlib.sha256(zp.read_bytes()).hexdigest()
(here / f"{KIT}.sha256").write_text(f"{d}  {KIT}\n")
print(f"kit={zp}\nfiles={len(WL)}\nbytes={zp.stat().st_size}\nsha256={d}")
