"""Build code-only T-081 release ZIP kit + .sha256 (zero data/logs/secrets)."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

CODE_DIRS: tuple[str, ...] = (
    "training/t081_rft_r2",
    "training/t077_state_sft",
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
    "training/t081_rft_r2/run_stage0_cpu_audit.sh",
    "training/t081_rft_r2/run_stage0_rework1_cpu_est.sh",
    "training/t081_rft_r2/run_stage0_pro5000_cpu_preflight.sh",
    "training/t081_rft_r2/run_stage1_generate.sh",
    "training/t081_rft_r2/run_stage2_train.sh",
    "training/t081_rft_r2/run_stage3_eval.sh",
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
    parser = argparse.ArgumentParser(description="Build T-081 code-only release kit zip")
    parser.add_argument("--version", default="v1", help="Kit version suffix (e.g. v1)")
    args = parser.parse_args()

    rels = _collect(REPO_ROOT)
    out_zip = HERE / f"t081-rft-r2-kit-{args.version}.zip"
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
