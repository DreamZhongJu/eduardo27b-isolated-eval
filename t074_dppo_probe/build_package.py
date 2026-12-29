"""Deterministic whitelist packager for t074_dppo_probe/dist/t074-dppo-probe-v3.zip.

Whitelist-only: packs source code, tests, and README inside ``t074_dppo_probe/``.
Strictly excludes caches, dist/, logs, datasets, raw transcripts, weights, and credentials.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

PACKAGE_NAME = "t074-dppo-probe-v3.zip"
FIXED_ZIP_DATE = (2026, 12, 29, 0, 0, 0)

WHITELIST_REL_PATHS = (
    "__init__.py",
    "README.md",
    "constants.py",
    "no_write_guard.py",
    "cpu_numa.py",
    "sanitize_guard.py",
    "dataset_pool.py",
    "config_builder.py",
    "verification_probes.py",
    "resource_watchdog.py",
    "probe_trainer_entry.py",
    "run_probe.py",
    "build_package.py",
    "tests/__init__.py",
    "tests/test_config_and_guards.py",
    "tests/test_probes_and_watchdog.py",
    "tests/test_e2e_synthetic.py",
    "tests/test_real_interface_contracts.py",
    "tests/test_v3_repairs.py",
)


def build_zip(pkg_root: Path | None = None) -> dict[str, object]:
    root = Path(pkg_root).resolve() if pkg_root is not None else Path(__file__).resolve().parent
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_zip = dist_dir / PACKAGE_NAME

    members: list[str] = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in WHITELIST_REL_PATHS:
            src = root / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing whitelisted package member: {src}")
            arcname = f"t074_dppo_probe/{rel}"
            zi = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, src.read_bytes())
            members.append(arcname)

    size_bytes = out_zip.stat().st_size
    return {
        "zip_path": str(out_zip),
        "size_bytes": size_bytes,
        "member_count": len(members),
        "members": members,
    }


if __name__ == "__main__":
    info = build_zip()
    print(json.dumps(info, ensure_ascii=False, indent=2))
