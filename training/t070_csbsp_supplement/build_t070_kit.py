"""Build code-only T-070 release ZIP kit + .sha256 (zero data/logs/secrets).

Follows T-056's standalone bundle layout so Pro 5000 has every runtime dependency.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

CODE_DIRS: tuple[str, ...] = (
    "training/t070_csbsp_supplement",
    "training/t056_test500",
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
CODE_SUFFIXES: tuple[str, ...] = (".py", ".jinja")
PROMPT_DIR = "evaluation/official/eduardo/configs/prompts"
PROMPT_SUFFIXES: tuple[str, ...] = (".txt",)
EXTRA_FILES: tuple[str, ...] = (
    "training/t070_csbsp_supplement/run_stage0_dev_provenance.sh",
    "training/t070_csbsp_supplement/run_rq3b_stage1_cpu.sh",
    "training/t070_csbsp_supplement/run_stage1.sh",
    "training/t070_csbsp_supplement/run_stage2.sh",
    "training/t070_csbsp_supplement/run_stage2_dev_smoke.sh",
    "training/t070_csbsp_supplement/run_dev100_a7_a4_randmask.sh",
)


def _collect(root: Path) -> list[str]:
    rels: list[str] = []
    for d in CODE_DIRS:
        base = root / d
        if not base.is_dir():
            raise FileNotFoundError(f"Missing code dir: {base}")
        for p in sorted(base.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix not in CODE_SUFFIXES:
                continue
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    pdir = root / PROMPT_DIR
    if not pdir.is_dir():
        raise FileNotFoundError(f"Missing author prompt dir: {pdir}")
    for p in sorted(pdir.rglob("*")):
        if p.is_file() and p.suffix in PROMPT_SUFFIXES:
            rels.append(str(p.relative_to(root)).replace("\\", "/"))
    for rel in EXTRA_FILES:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"Missing extra file: {root / rel}")
        rels.append(rel)
    return sorted(set(rels))


def main() -> int:
    parser = argparse.ArgumentParser(description="Build T-070 release kit zip")
    parser.add_argument("--version", default="v3", help="Kit version suffix (e.g. v3)")
    args = parser.parse_args()

    rels = _collect(REPO_ROOT)
    out_zip = HERE / f"t070-csbsp-supplement-kit-{args.version}.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(REPO_ROOT / rel, arcname=rel)

    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    sha_file = out_zip.with_suffix(".zip.sha256")
    sha_file.write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8")
    print(f"kit_zip: {out_zip.name}")
    print(f"kit_files: {len(rels)}")
    print(f"kit_bytes: {out_zip.stat().st_size}")
    print(f"kit_sha256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
