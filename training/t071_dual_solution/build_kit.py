"""Build code-only T-071 kit zip (training/t071_dual_solution + T-064/T-063/routeA_reward deps)."""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_KIT = "t071-dual-solution-kit-v1.zip"

MODULE_DIR = "training/t071_dual_solution"
CODE_SUFFIXES = (".py", ".sh")
EXTRA_FILES = (
    "training/t064_same_batch_sft/__init__.py",
    "training/t064_same_batch_sft/t064_core.py",
    "training/t064_same_batch_sft/t064_posttest.py",
    "training/t064_same_batch_sft/t064_wait.py",
    "training/t063_example_homework/__init__.py",
    "training/t063_example_homework/t063_core.py",
    "training/t063_example_homework/t063_stats.py",
    "training/routeA_reward/__init__.py",
    "training/routeA_reward/hybrid_grader.py",
)


def _collect(root: Path) -> list[str]:
    rels: list[str] = []
    base = root / MODULE_DIR
    if not base.is_dir():
        raise FileNotFoundError(f"missing {base}")
    for p in sorted(base.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in CODE_SUFFIXES:
            if p.name.endswith(".zip") or p.name.endswith(".sha256"):
                continue
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    for rel in EXTRA_FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing {root / rel}")
        rels.append(rel)
    return rels


def build(root: Path, kit: Path) -> dict[str, object]:
    rels = _collect(root)
    sums = [f"{hashlib.sha256((root / rel).read_bytes()).hexdigest()}  {rel}" for rel in rels]
    with zipfile.ZipFile(kit, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(root / rel, rel)
        zf.writestr("SHA256SUMS", "\n".join(sums) + "\n")
    digest = hashlib.sha256(kit.read_bytes()).hexdigest()
    (kit.parent / f"{kit.name}.sha256").write_text(f"{digest}  {kit.name}\n", encoding="utf-8")
    return {"kit": str(kit), "files": len(rels) + 1, "bytes": kit.stat().st_size, "sha256": digest}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build T-071 code-only kit zip")
    ap.add_argument("--kit", default=None)
    args = ap.parse_args(argv)
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    kit = Path(args.kit) if args.kit else (here / DEFAULT_KIT)
    info = build(root, kit)
    for k, v in info.items():
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
