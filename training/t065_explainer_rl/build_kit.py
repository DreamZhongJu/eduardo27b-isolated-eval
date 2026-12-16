"""Build code-only T-065 release kit zip (t065 + T-063/T-064 subsets)."""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_KIT = "t065-explainer-rl-stage1-kit-v15.zip"
MODULE_DIR = "training/t065_explainer_rl"
CODE_SUFFIXES = (".py", ".sh")
EXTRA_FILES = (
    "training/t063_example_homework/__init__.py",
    "training/t063_example_homework/explain_prompt.txt",
    "training/t063_example_homework/t063_core.py",
    "training/t063_example_homework/t063_explain.py",
    "training/t063_example_homework/t063_posttest.py",
    "training/t063_example_homework/t063_sft_compare.py",
    "training/t063_example_homework/t063_stats.py",
    "training/t064_same_batch_sft/__init__.py",
    "training/t064_same_batch_sft/t064_core.py",
    "training/t064_same_batch_sft/t064_dialogue.py",
    "training/t064_same_batch_sft/t064_posttest.py",
    "training/t064_same_batch_sft/t064_stats.py",
    "training/t064_same_batch_sft/t064_wait.py",
)


def build(root: Path, kit: Path) -> dict:
    rels: list[str] = []
    for p in sorted((root / MODULE_DIR).rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in CODE_SUFFIXES:
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    for rel in EXTRA_FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing {root / rel}")
        rels.append(rel)
    sums = [f"{hashlib.sha256((root / rel).read_bytes()).hexdigest()}  {rel}" for rel in rels]
    with zipfile.ZipFile(kit, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(root / rel, rel)
        zf.writestr("SHA256SUMS", "\n".join(sums) + "\n")
    digest = hashlib.sha256(kit.read_bytes()).hexdigest()
    (kit.parent / f"{kit.name}.sha256").write_text(f"{digest}  {kit.name}\n", encoding="utf-8")
    return {"kit": str(kit), "files": len(rels) + 1, "bytes": kit.stat().st_size, "sha256": digest}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build the T-065 kit zip")
    ap.add_argument("--kit", default=None)
    args = ap.parse_args(argv)
    here = Path(__file__).resolve().parent
    info = build(here.parents[1], Path(args.kit) if args.kit else (here / DEFAULT_KIT))
    for k, v in info.items():
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
