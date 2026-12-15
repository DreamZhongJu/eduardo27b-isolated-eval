"""Build the code-only T-069 stage-1 kit zip (t069 module + read-only T-063 and
T-064 helper subsets).

T-053 code (kit v5) is NOT copied here: the run command downloads T-053 kit v5
separately and puts its root first on PYTHONPATH so the SFT dialogue arm imports
the sha256-locked T-053 builder in place.
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_KIT = "t069-clean-explain-stage1-kit-v1.zip"

MODULE_DIR = "training/t069_clean_explain"
CODE_SUFFIXES = (".py", ".sh")

T063_FILES = (
    "training/t063_example_homework/__init__.py",
    "training/t063_example_homework/t063_core.py",
    "training/t063_example_homework/t063_posttest.py",
    "training/t063_example_homework/t063_stats.py",
    "training/t063_example_homework/t063_sft_compare.py",
    "training/t063_example_homework/t063_explain.py",
    "training/t063_example_homework/t063_stage1.py",
)

T064_FILES = (
    "training/t064_same_batch_sft/__init__.py",
    "training/t064_same_batch_sft/t064_core.py",
    "training/t064_same_batch_sft/t064_dialogue.py",
    "training/t064_same_batch_sft/t064_posttest.py",
)


def _collect(root: Path) -> list:
    rels: list = []
    base = root / MODULE_DIR
    if not base.is_dir():
        raise FileNotFoundError(f"missing {base}")
    for p in sorted(base.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in CODE_SUFFIXES:
            if p.name.endswith(".zip") or p.name.endswith(".sha256"):
                continue
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    for rel in T063_FILES + T064_FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing {root / rel}")
        rels.append(rel)
    return rels


def build(root: Path, kit: Path) -> dict:
    rels = _collect(root)
    sums = []
    for rel in rels:
        sums.append(f"{hashlib.sha256((root / rel).read_bytes()).hexdigest()}  {rel}")
    with zipfile.ZipFile(kit, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(root / rel, rel)
        zf.writestr("SHA256SUMS", "\n".join(sums) + "\n")
    digest = hashlib.sha256(kit.read_bytes()).hexdigest()
    (kit.parent / f"{kit.name}.sha256").write_text(f"{digest}  {kit.name}\n", encoding="utf-8")
    return {"kit": str(kit), "files": len(rels) + 1, "bytes": kit.stat().st_size, "sha256": digest}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build the T-069 stage-1 kit zip")
    ap.add_argument("--kit", default=None)
    args = ap.parse_args(argv)
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    kit = Path(args.kit) if args.kit else (here / DEFAULT_KIT)
    info = build(root, kit)
    for key, value in info.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
