"""Build T-070 release ZIP kit (code + scripts only, zero data/logs/secrets) and .sha256."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

INCLUDE_FILES: tuple[str, ...] = (
    "training/t070_csbsp_supplement/__init__.py",
    "training/t070_csbsp_supplement/arm_configs.py",
    "training/t070_csbsp_supplement/provenance.py",
    "training/t070_csbsp_supplement/stats.py",
    "training/t070_csbsp_supplement/dev100_provenance_audit.py",
    "training/t070_csbsp_supplement/gpu_budget.py",
    "training/t070_csbsp_supplement/stage1_runner.py",
    "training/t070_csbsp_supplement/stage2_runner.py",
    "training/t070_csbsp_supplement/test_t070_stage0.py",
    "training/t070_csbsp_supplement/run_stage0_dev_provenance.sh",
    "training/t070_csbsp_supplement/run_stage1.sh",
    "training/t070_csbsp_supplement/run_stage2.sh",
    # Required dependencies imported from existing tree (unchanged copies)
    "training/cs_bsp_t051/__init__.py",
    "training/cs_bsp_t051/prompts_and_protocol.py",
    "training/cs_bsp_t052/__init__.py",
    "training/cs_bsp_t052/batch_n_clients.py",
    "training/cs_bsp_t052/think_causal_normalizer.py",
    "training/cs_bsp_t053/__init__.py",
    "training/cs_bsp_t053/fair_specs.py",
    "training/cs_bsp_t053/eval_dev100_27b.py",
    "training/t056_test500/__init__.py",
    "training/t056_test500/fair_config.py",
    "training/t056_test500/weights_lock.py",
    "training/headroom_test/__init__.py",
    "training/headroom_test/prompts.py",
    "training/schema_grounded/__init__.py",
    "training/schema_grounded/schema_prompts.py",
    "evaluation/official/eduardo/configs/prompts/teacher_prompt.txt",
    "evaluation/official/eduardo/configs/prompts/student_prompt.txt",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build T-070 release kit zip")
    parser.add_argument("--version", default="v1", help="Kit version suffix (e.g. v1)")
    args = parser.parse_args()

    out_zip = HERE / f"t070-csbsp-supplement-kit-{args.version}.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            src = REPO_ROOT / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing required kit file: {src}")
            zf.write(src, arcname=rel)

    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    sha_file = out_zip.with_suffix(".zip.sha256")
    sha_file.write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8")
    print(f"kit_zip: {out_zip.name}")
    print(f"kit_bytes: {out_zip.stat().st_size}")
    print(f"kit_sha256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
