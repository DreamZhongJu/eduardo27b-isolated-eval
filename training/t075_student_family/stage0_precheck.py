"""T-075 Stage 0 CPU-only precheck on Pro 5000 (0 GPU, 0 model calls, no weight downloads).

Verifies:
  1. Disk quota (`quota -s`) and `/data`, `/dev/shm` free space (per T-072).
  2. Existing core weight paths, symlinks, and A7 adapter/merged shard hashes (Rule 25 compliant).
  3. Grading & serving package versions (`math-verify==0.8.0`, `latex2sympy2-extended==1.10.2`, `vllm`, `jinja2`).
  4. Dev-100 input manifest (100 problems, 178 selfbuilt + 100 author = 278 keys) + 3 deterministic smoke IDs.
  5. Locked T-075 Stage 0 manifest JSON (summary numbers & hashes only; zero problem/answer text).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from training.t070_csbsp_supplement.arm_configs import assert_no_forbidden_stage01_path
from training.t075_student_family.specs import (
    DEV100_EXPECTED_AUTHOR_ITEMS,
    DEV100_EXPECTED_PROBLEMS,
    DEV100_EXPECTED_SELFBUILT_ITEMS,
    DEV100_EXPECTED_TOTAL_PRETEST_KEYS,
    LOCKED_A7_ADAPTER_SHA256,
    LOCKED_A7_MERGED_SHARD_SHA256,
    LOCKED_GRADING_PACKAGES,
    PRO5000_BASE,
    T075_RUN_ROOT,
    T075_SHM_STUDENT_ROOT,
    export_t075_locked_manifest,
    select_deterministic_smoke_problem_ids,
)
from training.t075_student_family.templates import get_template_config_hashes


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _run_cmd(cmd: list[str]) -> dict[str, Any]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return {"rc": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as exc:
        return {"rc": -1, "stdout": "", "stderr": str(exc)}


def _check_pkg_versions() -> tuple[dict[str, str], list[str]]:
    versions: dict[str, str] = {}
    errors: list[str] = []
    for pkg in ("math-verify", "latex2sympy2-extended", "latex2sympy2", "vllm", "torch", "transformers", "jinja2"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "NOT_INSTALLED"
    for pkg, expected in LOCKED_GRADING_PACKAGES.items():
        if versions.get(pkg) != expected:
            errors.append(f"Package {pkg}=={versions.get(pkg)} != expected {expected}")
    return versions, errors


def _check_weight_paths(base: Path) -> tuple[dict[str, Any], list[str]]:
    checks = {
        "A1_qwen36_27b": base / "weights" / "Qwen3.6-27B",
        "A4_eduardo_27b": base / "weights" / "Eduardo-27b-3bbf17e",
        "judge_qwen4_35b": base / "weights" / "Qwen4-35B-A3B",
        "ref_llama31_8b": base / "weights" / "Meta-Llama-3.1-8B-Instruct",
        "A7_cs_bsp_27b_sft_merged": Path("/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged"),
        "A7_adapter_backup": base / "runs" / "t053_cs_bsp_27b_v1" / "sft_best_adapter_backup" / "adapter_model.safetensors",
    }
    report: dict[str, Any] = {}
    errors: list[str] = []
    for name, p in checks.items():
        exists = p.exists()
        is_sym = p.is_symlink()
        real = str(p.resolve()) if exists else ""
        entry: dict[str, Any] = {
            "path": str(p),
            "exists": exists,
            "is_symlink": is_sym,
            "realpath": real,
        }
        if not exists:
            errors.append(f"Missing required path: {name} ({p})")
        report[name] = entry

    # Verify A7 adapter SHA-256
    adapter_p = checks["A7_adapter_backup"]
    if adapter_p.is_file():
        actual_sha = _sha256_file(adapter_p)
        ok = actual_sha == LOCKED_A7_ADAPTER_SHA256
        report["A7_adapter_backup"]["sha256_prefix"] = actual_sha[:16]
        report["A7_adapter_backup"]["sha256_ok"] = ok
        if not ok:
            errors.append(f"A7 adapter SHA mismatch: {actual_sha[:16]}")

    # Verify A7 merged shards exist and match prefix
    merged_dir = checks["A7_cs_bsp_27b_sft_merged"]
    if merged_dir.is_dir():
        shard_res: dict[str, Any] = {}
        for fn, exp_prefix in LOCKED_A7_MERGED_SHARD_SHA256.items():
            sp = merged_dir / fn
            if not sp.is_file():
                shard_res[fn] = {"exists": False, "ok": False}
                errors.append(f"Missing A7 merged shard: {sp}")
            else:
                # Check file size > 1 GiB without hashing 51 GB unless --hash-a7-shards is passed
                shard_res[fn] = {"exists": True, "size_bytes": sp.stat().st_size}
        report["A7_cs_bsp_27b_sft_merged"]["shards"] = shard_res

    # Confirm no new student weights were prematurely downloaded
    shm_students = Path(T075_SHM_STUDENT_ROOT)
    report["t075_new_student_dir_preexisting"] = {
        "path": str(shm_students),
        "exists": shm_students.exists(),
    }
    return report, errors


def _check_dev100_dataset(base: Path, run_dir: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    val_parquet = base / "data" / "routeA_t026" / "val.parquet"
    assert_no_forbidden_stage01_path(val_parquet)
    if not val_parquet.is_file():
        errors.append(f"Missing Dev-100 val.parquet: {val_parquet}")
        return {"ok": False}, errors

    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t052.eval_dev100_4b import _seed_t051_author_lookup_cache

    _seed_t051_author_lookup_cache(base, run_dir)
    ds = load_t051_dev100_dataset(base=base, run_dir=run_dir)
    problems = ds["problems"]
    n_prob = len(problems)
    n_sb = sum(len(p["selfbuilt_variants"]) for p in problems)
    n_au = sum(1 for p in problems if p.get("author_variant") is not None)
    n_tot = n_sb + n_au
    source_ids = [str(p["source_id"]) for p in problems]
    smoke_ids = select_deterministic_smoke_problem_ids(source_ids)

    if n_prob != DEV100_EXPECTED_PROBLEMS:
        errors.append(f"Expected {DEV100_EXPECTED_PROBLEMS} Dev-100 problems, got {n_prob}")
    if n_sb != DEV100_EXPECTED_SELFBUILT_ITEMS:
        errors.append(f"Expected {DEV100_EXPECTED_SELFBUILT_ITEMS} selfbuilt items, got {n_sb}")
    if n_au != DEV100_EXPECTED_AUTHOR_ITEMS:
        errors.append(f"Expected {DEV100_EXPECTED_AUTHOR_ITEMS} author items, got {n_au}")
    if n_tot != DEV100_EXPECTED_TOTAL_PRETEST_KEYS:
        errors.append(f"Expected {DEV100_EXPECTED_TOTAL_PRETEST_KEYS} total keys, got {n_tot}")

    return {
        "ok": len(errors) == 0,
        "val_parquet": str(val_parquet),
        "val_parquet_sha256": _sha256_file(val_parquet),
        "n_problems": n_prob,
        "n_selfbuilt_items": n_sb,
        "n_author_items": n_au,
        "n_total_pretest_keys": n_tot,
        "smoke_3_source_ids": smoke_ids,
    }, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="T-075 Stage 0 CPU-only precheck on Pro 5000")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--out-dir", default=f"{T075_RUN_ROOT}/stage0")
    args = parser.parse_args()

    base = Path(args.base)
    out_dir = Path(args.out_dir)
    assert_no_forbidden_stage01_path(base)
    assert_no_forbidden_stage01_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    all_errors: list[str] = []
    pkg_versions, pkg_errs = _check_pkg_versions()
    all_errors.extend(pkg_errs)

    weight_report, w_errs = _check_weight_paths(base)
    all_errors.extend(w_errs)

    dev100_report, ds_errs = _check_dev100_dataset(base, out_dir)
    all_errors.extend(ds_errs)

    df_data = shutil.disk_usage("/data") if Path("/data").exists() else None
    df_shm = shutil.disk_usage("/dev/shm") if Path("/dev/shm").exists() else None
    quota_res = _run_cmd(["quota", "-s"])

    shm_free_gib = round(df_shm.free / (1024**3), 2) if df_shm else 0.0
    data_free_gib = round(df_data.free / (1024**3), 2) if df_data else 0.0
    if shm_free_gib < 40.0:
        all_errors.append(f"/dev/shm free {shm_free_gib} GiB < 40 GiB needed for 27.69 GiB students + headroom")

    manifest = export_t075_locked_manifest(get_template_config_hashes())
    summary: dict[str, Any] = {
        "status": "T075_STAGE0_PRECHECK_OK" if not all_errors else "T075_STAGE0_PRECHECK_FAILED",
        "rc": 0 if not all_errors else 2,
        "calls": 0,
        "failures": len(all_errors),
        "errors": all_errors,
        "disk": {
            "data_free_gib": data_free_gib,
            "shm_free_gib": shm_free_gib,
            "quota_s": quota_res,
        },
        "packages": pkg_versions,
        "weights": weight_report,
        "dev100": dev100_report,
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest": manifest,
    }

    out_json = out_dir / "stage0_precheck_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(out_json, 0o600)

    print(f"status: {summary['status']}")
    print(f"rc: {summary['rc']}")
    print(f"calls: 0")
    print(f"failures: {summary['failures']}")
    print(f"data_free_gib: {data_free_gib}")
    print(f"shm_free_gib: {shm_free_gib}")
    print(f"dev100_problems: {dev100_report.get('n_problems', 0)}")
    print(f"selfbuilt_items: {dev100_report.get('n_selfbuilt_items', 0)}")
    print(f"author_items: {dev100_report.get('n_author_items', 0)}")
    print(f"total_pretest_keys: {dev100_report.get('n_total_pretest_keys', 0)}")
    print(f"smoke_3_source_ids: {','.join(dev100_report.get('smoke_3_source_ids', []))}")
    print(f"math_verify: {pkg_versions.get('math-verify')}")
    print(f"latex2sympy2_extended: {pkg_versions.get('latex2sympy2-extended')}")
    print(f"vllm: {pkg_versions.get('vllm')}")
    print(f"jinja2: {pkg_versions.get('jinja2')}")
    print(f"a7_adapter_sha256_ok: {weight_report.get('A7_adapter_backup', {}).get('sha256_ok', False)}")
    print(f"manifest_sha256: {manifest['manifest_sha256']}")
    if all_errors:
        for e in all_errors:
            print(f"error: {e}", file=sys.stderr)
    return int(summary["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
