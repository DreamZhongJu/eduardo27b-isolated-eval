"""Build the code-only T-060 release kit zip + .sha256."""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_KIT = "t060-student-graph-kit-v3.zip"

FILES = (
    "training/t060_student_graph/__init__.py",
    "training/t060_student_graph/spine_prompt.txt",
    "training/t060_student_graph/label_prompt.txt",
    "training/t060_student_graph/student_graph.py",
    "training/t060_student_graph/qwen4_calls.py",
    "training/t060_student_graph/stage1.py",
    "training/t060_student_graph/test_t060_student_graph.py",
    "training/t060_student_graph/run_stage1.sh",
    "training/t060_student_graph/split_analysis.py",
    "training/t060_student_graph/run_split.sh",
    "training/t059_graph_probe/__init__.py",
    "training/t059_graph_probe/vendor_loader.py",
    "training/t059_graph_probe/graph_probe.py",
    "training/t059_graph_probe/vendor_graphgpo/core_graph.py",
    "training/t059_graph_probe/vendor_graphgpo/core_gigpo.py",
    "training/t059_graph_probe/vendor_graphgpo/graphgpo_trainer.yaml",
)
# assert_no_forbidden_test_paths lives in cs_bsp_t051 and imports these two packages
DIRS = ("training/cs_bsp_t051", "training/headroom_test", "training/schema_grounded")


def _collect(root: Path) -> list[str]:
    rels = []
    for rel in FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing file: {root / rel}")
        rels.append(rel)
    for d in DIRS:
        for p in sorted((root / d).glob("*.py")):
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    return sorted(set(rels))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build code-only T-060 kit zip")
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
