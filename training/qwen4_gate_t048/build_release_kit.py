"""Build strict whitelist release ZIP for T-048 Pro 5000 execution."""
from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile

KIT_NAME = "qwen4-gate-t048-kit-v1.zip"

WHITELIST_FILES = [
    "training/qwen4_gate_t048/__init__.py",
    "training/qwen4_gate_t048/gate_judge.py",
    "training/qwen4_gate_t048/metrics_and_io.py",
    "training/qwen4_gate_t048/calibration_runner.py",
    "training/qwen4_gate_t048/test_qwen4_gate_t048.py",
    "training/qwen4_gate_t048/run_stage1.sh",
    "training/qwen4_gate_t048/README.md",
    "evaluation/official/eduardo/configs/prompts/judge_leakage.txt",
    "evaluation/official/eduardo/configs/prompts/judge_quality.txt",
]


def main() -> None:
    here = Path(__file__).resolve().parent
    code_root = here.parents[1]
    zip_path = here / KIT_NAME
    sha_path = here / f"{KIT_NAME}.sha256"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in WHITELIST_FILES:
            fp = code_root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing whitelist file: {fp}")
            zf.write(fp, arcname=rel)

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{digest}  {KIT_NAME}\n", encoding="utf-8")
    print(f"kit={zip_path}")
    print(f"bytes={zip_path.stat().st_size}")
    print(f"sha256={digest}")


if __name__ == "__main__":
    main()
