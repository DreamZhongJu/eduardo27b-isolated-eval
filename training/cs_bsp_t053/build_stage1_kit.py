"""Build the code-only T-053 stage-1 kit (step 0 + 8-GPU eval + SFT smoke)."""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

KIT = sys.argv[1] if len(sys.argv) > 1 else "cs-bsp-t053-kit-v1.zip"

CODE_DIRS = (
    "training/cs_bsp_t053",
    "training/cs_bsp_t051",
    "training/cs_bsp_t052",
    "training/headroom_test",
    "training/routeA_reward",
    "training/routeA2_train",
    "training/routeA_train",
    "training/t049_test_sw",
    "training/schema_grounded",
    "training/a_group_pro5000",
    "evaluation/agnes_eval_v3",
)
CODE_SUFFIXES = (".py", ".jinja")
PROMPT_DIR = "evaluation/official/eduardo/configs/prompts"
PROMPT_SUFFIXES = (".txt",)
EXTRA_FILES = ("training/cs_bsp_t053/run_precheck.sh", "training/cs_bsp_t053/run_stage1.sh")


def _collect(root: Path) -> list[str]:
    rels: list[str] = []
    for d in CODE_DIRS:
        base = root / d
        if not base.is_dir():
            raise FileNotFoundError(f"missing code dir: {base}")
        for p in sorted(base.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix not in CODE_SUFFIXES:
                continue
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    pdir = root / PROMPT_DIR
    if not pdir.is_dir():
        raise FileNotFoundError(f"missing author prompt dir: {pdir}")
    for p in sorted(pdir.rglob("*")):
        if p.is_file() and p.suffix in PROMPT_SUFFIXES:
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    for rel in EXTRA_FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing extra file: {root / rel}")
        rels.append(rel)
    return rels


def main() -> int:
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    rels = _collect(root)
    zp = here / KIT
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(root / rel, rel)
    digest = hashlib.sha256(zp.read_bytes()).hexdigest()
    (here / f"{KIT}.sha256").write_text(f"{digest}  {KIT}\n", encoding="utf-8")
    print(f"kit={zp}")
    print(f"files={len(rels)}")
    print(f"bytes={zp.stat().st_size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
