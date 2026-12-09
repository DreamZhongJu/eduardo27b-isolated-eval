"""Build the T-054 W2 code-only release kit (whole ``training/`` tree, no data, no zips)."""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

KIT = sys.argv[1] if len(sys.argv) > 1 else "t054-w2-inventory-kit-v1.zip"
INCLUDE_SUFFIXES = {".py", ".sh", ".md", ".json", ".jinja"}
EXCLUDE_PARTS = {"__pycache__", ".git", ".ipynb_checkpoints"}

here = Path(__file__).resolve().parent
root = here.parents[1]
training = root / "training"

files: list[Path] = []
for p in sorted(training.rglob("*")):
    if not p.is_file():
        continue
    if any(part in EXCLUDE_PARTS for part in p.parts):
        continue
    if p.suffix.lower() not in INCLUDE_SUFFIXES:
        continue
    if p.name == KIT or p.name.endswith(".sha256"):
        continue
    files.append(p)

zp = here / KIT
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in files:
        zf.write(p, str(p.relative_to(root)))

digest = hashlib.sha256(zp.read_bytes()).hexdigest()
(here / f"{KIT}.sha256").write_text(f"{digest}  {KIT}\n", encoding="utf-8")
print(f"kit={zp}")
print(f"files={len(files)}")
print(f"bytes={zp.stat().st_size}")
print(f"sha256={digest}")
