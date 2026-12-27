"""Build code-only T-085 release ZIP kit (zero data, zero logs, zero secrets).

Follows Worker Rule #8 & 12-26 No-Hash Rule:
  - Bundles only Python/Jinja/prompt/shell code needed to run T-085 Stage 0 audit & Stage 1
    on Pro 5000 (including reused T-070 / T-056 / T-053 / T-052 / T-051 modules).
  - Outputs exact file count and byte size for mirror download verification without
    requiring hash recomputation on Pro 5000.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

CODE_DIRS: tuple[str, ...] = (
    "training/t085_attribution",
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
    "training/t085_attribution/run_stage0_audit_cpu.sh",
    "training/t085_attribution/run_preflight_1200_cpu.sh",
    "training/t085_attribution/run_subclassify_1200_cpu.sh",
    "training/t085_attribution/run_stage1.sh",
    "training/t085_attribution/lib_release.sh",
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
            if "selfcheck" in p.parts:  # cu04-only synthetic end-to-end harness, never shipped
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
    parser = argparse.ArgumentParser(description="Build T-085 code-only release kit zip")
    parser.add_argument("--version", default="v1", help="Kit version suffix (e.g. v1)")
    args = parser.parse_args()

    rels = _collect(REPO_ROOT)
    out_zip = HERE / f"t085-attribution-kit-{args.version}.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(REPO_ROOT / rel, arcname=rel)

    print(f"kit_zip: {out_zip.name}")
    print(f"kit_files: {len(rels)}")
    print(f"kit_bytes: {out_zip.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
