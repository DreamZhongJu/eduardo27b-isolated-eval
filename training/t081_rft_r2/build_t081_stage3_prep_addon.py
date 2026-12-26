"""Build code-only T-081 Stage 3 Prep add-on ZIP + .sha256 (zero overlap with kit v10)."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

ADDON_FILES: tuple[str, ...] = (
    "training/t081_rft_r2/stage3_recompute_audit.py",
    "training/t081_rft_r2/stage3_launch_guard.py",
    "training/t081_rft_r2/run_stage3_guarded_full.sh",
    "training/t081_rft_r2/test_t081_stage3_prep.py",
    "training/t081_rft_r2/build_t081_stage3_prep_addon.py",
)


def build_addon_zip(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path = HERE,
    version: str = "v1",
    v10_zip_path: Path | None = None,
) -> dict[str, object]:
    """Package ONLY the new Stage 3 prep files and assert zero overlap with kit v10."""
    rels = sorted(ADDON_FILES)
    for rel in rels:
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing add-on file: {p}")

    v10_p = v10_zip_path if v10_zip_path is not None else (out_dir / "t081-rft-r2-kit-v10.zip")
    if v10_p.is_file():
        with zipfile.ZipFile(v10_p, "r") as z10:
            v10_names = set(z10.namelist())
        overlap = sorted(set(rels) & v10_names)
        if overlap:
            raise ValueError(f"Add-on overlaps with kit v10 files: {overlap}")

    out_zip = out_dir / f"t081-rft-r2-stage3-prep-addon-{version}.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rels:
            zf.write(repo_root / rel, arcname=rel)

    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    sha_file = out_zip.with_suffix(".zip.sha256")
    sha_file.write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8")
    return {
        "addon_zip": out_zip.name,
        "addon_files": len(rels),
        "addon_file_list": rels,
        "addon_bytes": out_zip.stat().st_size,
        "addon_sha256": digest,
        "sha_file": sha_file.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build T-081 Stage 3 prep add-on zip (zero kit v10 edits)")
    parser.add_argument("--version", default="v1", help="Add-on version suffix (e.g. v1)")
    args = parser.parse_args()
    info = build_addon_zip(version=str(args.version))
    print(f"addon_zip: {info['addon_zip']}")
    print(f"addon_files: {info['addon_files']}")
    print(f"addon_bytes: {info['addon_bytes']}")
    print(f"addon_sha256: {info['addon_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
