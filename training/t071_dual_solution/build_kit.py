"""Build T-071 kit zip (code + locked pilot_v1 data from 组织/参考/T-071/pilot_v1/).

Verifies every pilot_v1 SHA-256 against ``EXPECTED_PILOT_V1_SHA256`` before packing.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_KIT = "t071-dual-solution-kit-v4.zip"

MODULE_DIR = "training/t071_dual_solution"
CODE_SUFFIXES = (".py", ".sh")
EXTRA_FILES = (
    "training/t064_same_batch_sft/__init__.py",
    "training/t064_same_batch_sft/t064_core.py",
    "training/t064_same_batch_sft/t064_posttest.py",
    "training/t064_same_batch_sft/t064_wait.py",
    "training/t063_example_homework/__init__.py",
    "training/t063_example_homework/t063_core.py",
    "training/t063_example_homework/t063_posttest.py",
    "training/t063_example_homework/t063_stats.py",
    "training/routeA_reward/__init__.py",
    "training/routeA_reward/hybrid_grader.py",
    "training/routeA_reward/ladder.py",
    "training/routeA_reward/rasch.py",
    "training/routeA_reward/reward_function.py",
    "training/routeA_reward/simple_reward.py",
)
PILOT_FILES = (
    ("student_inputs", "student_inputs.jsonl"),
    ("private_key", "private_key.jsonl"),
    ("candidates", "candidates.jsonl"),
)


def _default_pilot_dir(root: Path) -> Path:
    # Worktree lives at <proj>/代码与工作树/<wt>/; org reference is <proj>/组织/参考/T-071/pilot_v1
    return root.parents[1] / "组织" / "参考" / "T-071" / "pilot_v1"


def _collect_code(root: Path) -> list[str]:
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


def build(root: Path, kit: Path, *, pilot_dir: Optional[Path] = None) -> dict[str, object]:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from training.t071_dual_solution import t071_core as core

    pdir = Path(pilot_dir) if pilot_dir is not None else _default_pilot_dir(root)
    if not pdir.is_dir():
        raise FileNotFoundError(f"missing pilot_v1 dir: {pdir}")

    pilot_paths = {key: pdir / fname for key, fname in PILOT_FILES}
    for path in pilot_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"missing pilot_v1 file: {path}")
    core.verify_input_hashes(pilot_paths, core.EXPECTED_PILOT_V1_SHA256)

    rels = _collect_code(root)
    sums = [f"{hashlib.sha256((root / rel).read_bytes()).hexdigest()}  {rel}" for rel in rels]
    for _, fname in PILOT_FILES:
        arc = f"data/t071_pilot_v1/{fname}"
        sums.append(f"{hashlib.sha256((pdir / fname).read_bytes()).hexdigest()}  {arc}")

    with zipfile.ZipFile(kit, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(root / rel, rel)
        for _, fname in PILOT_FILES:
            zf.write(pdir / fname, f"data/t071_pilot_v1/{fname}")
        zf.writestr("SHA256SUMS", "\n".join(sums) + "\n")

    digest = hashlib.sha256(kit.read_bytes()).hexdigest()
    (kit.parent / f"{kit.name}.sha256").write_text(f"{digest}  {kit.name}\n", encoding="utf-8")
    return {
        "kit": str(kit),
        "files": len(rels) + len(PILOT_FILES) + 1,
        "bytes": kit.stat().st_size,
        "sha256": digest,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build T-071 kit zip (code + locked pilot_v1)")
    ap.add_argument("--kit", default=None)
    ap.add_argument("--pilot-dir", default=None)
    args = ap.parse_args(argv)
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    kit = Path(args.kit) if args.kit else (here / DEFAULT_KIT)
    pdir = Path(args.pilot_dir) if args.pilot_dir else None
    info = build(root, kit, pilot_dir=pdir)
    for k, v in info.items():
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
