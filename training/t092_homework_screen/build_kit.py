"""Build clean code-only zip kit for T-092 (zero data, logs, secrets, or file hashing)."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_ZIP = ROOT / "t092-homework-screen-kit-v11.zip"
ALLOW_FILES = (
    "README.md",
    "run_t092_stage1.sh",
    "run_t092_solve.sh",
    "test_t092_homework_screen.py",
    "t092_homework_screen/__init__.py",
    "t092_homework_screen/t092_core.py",
    "t092_homework_screen/t092_inventory.py",
    "t092_homework_screen/t092_client.py",
    "t092_homework_screen/t092_prepare.py",
    "t092_homework_screen/t092_supplement.py",
    "t092_homework_screen/t092_hw_gen.py",
    "t092_homework_screen/t092_pipeline.py",
    "t092_homework_screen/t092_cli.py",
)


def main() -> None:
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ALLOW_FILES:
            p = ROOT / rel
            if not p.exists():
                raise FileNotFoundError(f"missing_kit_file:{rel}")
            zf.write(p, arcname=rel)
    print(f"kit_path: {OUT_ZIP}")
    print(f"kit_files: {len(ALLOW_FILES)}")
    print(f"kit_bytes: {OUT_ZIP.stat().st_size}")


if __name__ == "__main__":
    main()
