"""T-076 pre-GPU weight, template, storage, grading-package, and Dev-100 pretest verification.

CPU-only (GPU 0, Model calls 0, Agnes 0).
Per owner 2026-12-26 decision & T-076 Inbox #8:
  - ZERO real file hashing (no md5/sha256 reads of weights, pretest, or dataset files).
  - Weights: verify directory exists (no /dev/shm realpath hard-stop), no quantization_config,
    config architecture/dtype/max_position_embeddings, metadata files exist & non-empty,
    shard count and per-shard byte sizes vs official manifest (Qwen3.8: 18 shards, 55,563,006,776 B;
    Eduardo: 2 shards, 54,713,608,688 B; Qwen4: 33 shards, 113,646,722,552 B).
  - Pretest & datasets: read already-recorded checksums only (never compute file sha256), plus
    verify file existence, byte size, line count, exact 278 unique keys (178 sb + 100 auth),
    T-051 writer invariants (`k_samples==16`, `student_calls==16`, `n_scored==16`,
    `student_failed==0`, `grader_tech_failed==0`), and provenance metadata.
  - Grading packages (Worker Rule #10 & T-074 Inbox #18 pattern): verify versions AND imports
    of math-verify==0.8.0, latex2sympy2-extended==1.10.2, and isolated latex2sympy2==1.5.4.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as importlib_metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import (
    PRO5000_BASE,
    assert_no_forbidden_stage01_path,
)
from training.t070_csbsp_supplement.live_rollout import (
    LOCKED_QWEN4_CONFIG_SHA256,
    LOCKED_QWEN4_INDEX_SHA256,
    LOCKED_QWEN4_SHARD_COUNT,
    LOCKED_QWEN4_TOTAL_SHARD_BYTES,
)
from training.t076_cross_backbone.arm_configs import (
    MODEL_LOCK_SPECS,
    T076_DEFAULT_MODEL_PATHS,
    T076_RUN_ROOT,
)

MIN_DATA_FREE_GIB = 15.0
QWEN38_REQUIRED_GIB = 51.77
EXPECTED_DEV100_PRETEST_SB_KEYS = 178
EXPECTED_DEV100_PRETEST_AUTH_KEYS = 100
EXPECTED_DEV100_PRETEST_TOTAL_KEYS = 278
EXPECTED_PRETEST_K_SAMPLES = 16

REQUIRED_GRADING_PACKAGES: tuple[tuple[str, str, str], ...] = (
    ("math-verify", "math_verify", "0.8.0"),
    ("latex2sympy2-extended", "latex2sympy2_extended", "1.10.2"),
    ("latex2sympy2", "latex2sympy2", "1.5.4"),
)

# Confirmed expected provenance values for frozen Dev-100 pretest reuse
EXPECTED_PRETEST_PROVENANCE: dict[str, tuple[str, ...]] = {
    "student_model": ("Meta-Llama-3.1-8B-Instruct", "student-8b", "meta-llama/Llama-3.1-8B-Instruct"),
    "dtype": ("bfloat16", "bf16"),
    "judge_model": ("Qwen4-35B-A3B", "qwen4-35b-a3b", "Qwen/Qwen4-35B-A3B"),
    "tokenizer": ("Meta-Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"),
    "math_verify_version": ("0.8.0",),
    "latex2sympy2_extended_version": ("1.10.2",),
}

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def is_valid_sha256_hex(val: Optional[str]) -> bool:
    return bool(isinstance(val, str) and _HEX64_RE.match(val.strip().lower()))


def _classify_origin(path_str: Optional[str], base_env_dir: Optional[str], isolated_site_dir: Optional[str]) -> str:
    if not path_str:
        return "missing"
    p = os.path.realpath(path_str)
    if isolated_site_dir:
        iso = os.path.realpath(isolated_site_dir)
        if p == iso or p.startswith(iso + os.sep):
            return "isolated"
    if base_env_dir:
        benv = os.path.realpath(base_env_dir)
        if p == benv or p.startswith(benv + os.sep):
            return "base_env"
    return "other"


def check_grading_packages(
    *,
    base_env_dir: Optional[str] = None,
    isolated_site_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Verify exact versions and importability of all 3 grading packages (no mutation)."""
    added_sys_path = False
    if isolated_site_dir and os.path.isdir(isolated_site_dir):
        iso_real = os.path.realpath(isolated_site_dir)
        if all(os.path.realpath(x) != iso_real for x in sys.path if x):
            sys.path.append(isolated_site_dir)
            added_sys_path = True

    results: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    try:
        for dist_name, mod_name, expected_ver in REQUIRED_GRADING_PACKAGES:
            ver: Optional[str] = None
            dist_origin = "missing"
            mod_origin = "missing"
            import_ok = False
            err: Optional[str] = None
            try:
                dist = importlib_metadata.distribution(dist_name)
                ver = str(dist.version)
                dist_path = str(dist.locate_file(""))
                dist_origin = _classify_origin(dist_path, base_env_dir, isolated_site_dir)
            except importlib_metadata.PackageNotFoundError:
                err = "package_not_found"
            except Exception as exc:
                err = f"metadata_error:{type(exc).__name__}"

            try:
                mod = importlib.import_module(mod_name)
                import_ok = True
                mod_file = getattr(mod, "__file__", None)
                mod_origin = _classify_origin(mod_file, base_env_dir, isolated_site_dir)
            except Exception as exc:
                import_ok = False
                if err is None:
                    err = f"import_error:{type(exc).__name__}"
                else:
                    err = f"{err};import_error:{type(exc).__name__}"

            version_ok = (ver == expected_ver)
            pkg_ok = bool(version_ok and import_ok)
            if not pkg_ok:
                errors.append(
                    f"{dist_name}:expected={expected_ver},got={ver},import_ok={import_ok},err={err}"
                )
            results[dist_name] = {
                "expected_version": expected_ver,
                "version": ver,
                "version_ok": version_ok,
                "import_ok": import_ok,
                "dist_origin": dist_origin,
                "mod_origin": mod_origin,
                "ok": pkg_ok,
                "err": err,
            }
    finally:
        if added_sys_path and isolated_site_dir in sys.path:
            sys.path.remove(isolated_site_dir)

    return {
        "ok": len(errors) == 0,
        "isolated_site_dir": isolated_site_dir,
        "packages": results,
        "errors": errors,
    }


def _read_recorded_checksum(path: Path) -> Optional[str]:
    """Read an ALREADY-RECORDED checksum file (e.g. `<file>.sha256` or sibling metadata); NEVER hashes."""
    candidates = [
        path.with_name(path.name + ".sha256"),
        path.parent / "pretest_meta.json",
    ]
    sha_file = candidates[0]
    if sha_file.is_file() and sha_file.stat().st_size > 0:
        first_tok = sha_file.read_text(encoding="utf-8", errors="ignore").strip().split()[:1]
        if first_tok and is_valid_sha256_hex(first_tok[0]):
            return first_tok[0].lower()
    meta_file = candidates[1]
    if meta_file.is_file() and meta_file.stat().st_size > 0:
        try:
            obj = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(obj, Mapping):
                for k in ("sha256", "pretest_sha256", "file_sha256"):
                    v = obj.get(k)
                    if is_valid_sha256_hex(v):
                        return str(v).strip().lower()
        except Exception:
            pass
    return None


def verify_teacher_weight_lock(
    model_key: str,
    weight_dir: Path,
    *,
    verify_shard_sizes: bool = True,
    verify_lfs_sha256: bool = False,
) -> dict[str, Any]:
    """Verify a teacher model directory WITHOUT real file hashing (shard count & byte sizes only)."""
    if verify_lfs_sha256:
        raise RuntimeError(
            "HARD STOP: Real file hashing (--verify-lfs-sha256) is disabled per owner 2026-12-26 decision."
        )
    if model_key not in MODEL_LOCK_SPECS:
        raise ValueError(f"Unknown model_key: {model_key}")
    assert_no_forbidden_stage01_path(weight_dir)
    lock = MODEL_LOCK_SPECS[model_key]

    wdir = Path(weight_dir)
    is_symlink = wdir.is_symlink()
    realpath = str(Path(os.path.realpath(str(wdir))))
    if not wdir.exists():
        raise FileNotFoundError(
            f"HARD STOP: Teacher {model_key} weight dir missing: {wdir} (realpath={realpath})"
        )

    cfg_path = wdir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"HARD STOP: {model_key} missing/empty config.json under {realpath}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("quantization_config") is not None:
        raise AssertionError(
            f"HARD STOP: {model_key} has quantization_config ({cfg.get('quantization_config')}); "
            "quantized fallback is strictly forbidden by T-076."
        )

    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    arch = cfg.get("architectures")
    if arch != lock["architectures"]:
        raise AssertionError(
            f"HARD STOP: {model_key} architectures mismatch: got {arch}, expected {lock['architectures']}"
        )
    if cfg.get("model_type") != lock["model_type"]:
        raise AssertionError(
            f"HARD STOP: {model_key} model_type mismatch: got {cfg.get('model_type')}, expected {lock['model_type']}"
        )
    dtype = tc.get("dtype") or tc.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype")
    if str(dtype).lower() not in ("bfloat16", "bf16"):
        raise AssertionError(f"HARD STOP: {model_key} dtype must be bfloat16, got {dtype!r}")
    max_pos = tc.get("max_position_embeddings")
    if int(max_pos or 0) != int(lock["max_position_embeddings"]):
        raise AssertionError(
            f"HARD STOP: {model_key} max_position_embeddings mismatch: got {max_pos}, "
            f"expected {lock['max_position_embeddings']}"
        )

    meta_bytes: dict[str, int] = {}
    meta_files = (
        "config.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    )
    for fn in meta_files:
        p = wdir / fn
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"HARD STOP: {model_key} missing/empty {fn} under {realpath}")
        meta_bytes[fn] = int(p.stat().st_size)

    idx_obj = json.loads((wdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set((idx_obj.get("weight_map") or {}).values()))
    if len(shard_names) != int(lock["shard_count"]):
        raise AssertionError(
            f"HARD STOP: {model_key} shard count mismatch: got {len(shard_names)}, "
            f"expected {lock['shard_count']}"
        )

    missing_shards: list[str] = []
    size_mismatches: list[str] = []
    total_shard_bytes = 0
    per_shard_checked = 0
    locked_shards: Mapping[str, Mapping[str, Any]] = lock.get("shards") or {}

    for sname in shard_names:
        sp = wdir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            missing_shards.append(sname)
            continue
        sz = int(sp.stat().st_size)
        total_shard_bytes += sz
        if verify_shard_sizes and sname in locked_shards:
            per_shard_checked += 1
            exp_sz = int(locked_shards[sname]["bytes"])
            if sz != exp_sz:
                size_mismatches.append(f"{sname}:{sz}!={exp_sz}")

    if missing_shards:
        raise FileNotFoundError(
            f"HARD STOP: {model_key} missing/empty shards under {realpath}: {missing_shards[:5]}"
        )
    if size_mismatches:
        raise AssertionError(f"HARD STOP: {model_key} per-shard size mismatch: {size_mismatches[:5]}")
    if verify_shard_sizes and total_shard_bytes != int(lock["total_shard_bytes"]):
        raise AssertionError(
            f"HARD STOP: {model_key} total shard bytes mismatch: got {total_shard_bytes}, "
            f"expected {lock['total_shard_bytes']}"
        )

    rev = str(lock["revision"])
    weight_lock_id = f"rev:{rev}|shards:{len(shard_names)}|bytes:{total_shard_bytes}"
    template_lock_id = f"rev:{rev}|chat_template_bytes:{meta_bytes['chat_template.jinja']}"

    return {
        "ok": True,
        "model_key": model_key,
        "hf_repo": lock["hf_repo"],
        "revision": rev,
        "configured_path": str(wdir),
        "is_symlink": is_symlink,
        "realpath": realpath,
        "dtype": str(dtype),
        "architectures": arch,
        "max_position_embeddings": int(max_pos),
        "shard_count": len(shard_names),
        "per_shard_bytes_checked": per_shard_checked,
        "total_shard_bytes": total_shard_bytes,
        "meta_bytes": meta_bytes,
        "lock_ids": {
            "weight_lock_id": weight_lock_id,
            "template_lock_id": template_lock_id,
        },
        "recorded_manifest_refs": {
            "config_sha256": lock.get("config_sha256"),
            "tokenizer_config_sha256": lock.get("tokenizer_config_sha256"),
            "generation_config_sha256": lock.get("generation_config_sha256"),
            "chat_template_sha256": lock.get("chat_template_sha256"),
            "index_sha256": lock.get("index_sha256"),
        },
        "verification_method": "shard_count_and_bytes_no_hash",
        "computed_file_hash": False,
        "lfs_sha256_verified": False,
    }


def verify_qwen4_weight_lock_no_hash(
    *,
    qwen4_dir: Path = Path(T076_DEFAULT_MODEL_PATHS["qwen4_judge"]),
    expected_shard_count: int = LOCKED_QWEN4_SHARD_COUNT,
    expected_total_shard_bytes: int = LOCKED_QWEN4_TOTAL_SHARD_BYTES,
) -> dict[str, Any]:
    """Verify Qwen4-35B-A3B directory existence, metadata presence, shard count & total bytes (NO hashing)."""
    wdir = Path(qwen4_dir)
    is_symlink = wdir.is_symlink()
    realpath = str(Path(os.path.realpath(str(wdir))))
    if not wdir.exists():
        raise FileNotFoundError(
            f"HARD STOP: Qwen4 weight dir missing: {wdir} (symlink={is_symlink}, realpath={realpath})"
        )
    meta_bytes: dict[str, int] = {}
    for fn in ("config.json", "model.safetensors.index.json"):
        p = wdir / fn
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"HARD STOP: Qwen4 missing/empty {fn} under {realpath}")
        meta_bytes[fn] = int(p.stat().st_size)

    idx_obj = json.loads((wdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set((idx_obj.get("weight_map") or {}).values()))
    if len(shard_names) != int(expected_shard_count):
        raise AssertionError(
            f"HARD STOP: Qwen4 shard count mismatch: got {len(shard_names)}, expected {expected_shard_count}"
        )
    missing: list[str] = []
    total_bytes = 0
    for sname in shard_names:
        sp = wdir / sname
        if not sp.is_file() or sp.stat().st_size == 0:
            missing.append(sname)
            continue
        total_bytes += int(sp.stat().st_size)
    if missing:
        raise FileNotFoundError(f"HARD STOP: Qwen4 missing/empty shards under {realpath}: {missing[:5]}")
    if total_bytes != int(expected_total_shard_bytes):
        raise AssertionError(
            f"HARD STOP: Qwen4 total shard bytes mismatch: got {total_bytes}, expected {expected_total_shard_bytes}"
        )

    return {
        "qwen4_ok": True,
        "ok": True,
        "configured_path": str(wdir),
        "is_symlink": is_symlink,
        "realpath": realpath,
        "shard_count": len(shard_names),
        "total_shard_bytes": total_bytes,
        "meta_bytes": meta_bytes,
        "recorded_manifest_refs": {
            "config_sha256": LOCKED_QWEN4_CONFIG_SHA256,
            "index_sha256": LOCKED_QWEN4_INDEX_SHA256,
        },
        "verification_method": "shard_count_and_bytes_no_hash",
        "computed_file_hash": False,
    }


def verify_storage_budget(
    *,
    data_path: Path = Path(PRO5000_BASE),
    shm_path: Path = Path("/dev/shm"),
    data_quota_remaining_gib: Optional[float] = None,
    qwen38_already_present: bool = False,
) -> dict[str, Any]:
    """Check /data and /dev/shm capacity against Qwen3.8-27B (51.77 GiB) and run output budget."""
    res: dict[str, Any] = {
        "qwen38_required_gib": QWEN38_REQUIRED_GIB,
        "qwen38_already_present": bool(qwen38_already_present),
        "min_data_free_gib": MIN_DATA_FREE_GIB,
    }
    if data_path.exists():
        du = shutil.disk_usage(str(data_path))
        res["data_fs_free_gib"] = round(du.free / (1024 ** 3), 2)
        res["data_fs_total_gib"] = round(du.total / (1024 ** 3), 2)
    else:
        res["data_fs_free_gib"] = None

    if shm_path.exists():
        su = shutil.disk_usage(str(shm_path))
        res["shm_free_gib"] = round(su.free / (1024 ** 3), 2)
        res["shm_total_gib"] = round(su.total / (1024 ** 3), 2)
    else:
        res["shm_free_gib"] = None

    need_shm = 30.0 if qwen38_already_present else (QWEN38_REQUIRED_GIB + 30.0)
    res["data_quota_remaining_gib"] = data_quota_remaining_gib
    res["fits_in_shm_with_buffer"] = bool(
        res["shm_free_gib"] is not None and res["shm_free_gib"] >= need_shm
    )
    res["candidate_qwen38_location"] = "/dev/shm/zhujie_a_group/weights/Qwen3.8-27B"
    return res


def _check_provenance_field(field: str, val: Any, errors: list[str], context: str) -> None:
    if val is None or field not in EXPECTED_PRETEST_PROVENANCE:
        return
    allowed = EXPECTED_PRETEST_PROVENANCE[field]
    s_val = str(val).strip()
    if s_val not in allowed:
        errors.append(f"provenance_mismatch:{context}:{field}={s_val!r} not in {allowed!r}")


def verify_frozen_pretest_ckpt(
    pretest_path: Path,
    *,
    recorded_expected_sha256: Optional[str] = None,
    expected_sb_keys: int = EXPECTED_DEV100_PRETEST_SB_KEYS,
    expected_auth_keys: int = EXPECTED_DEV100_PRETEST_AUTH_KEYS,
    expected_k_samples: int = EXPECTED_PRETEST_K_SAMPLES,
    expected_keys: Optional[Sequence[tuple[str, str]]] = None,
) -> dict[str, Any]:
    """Verify frozen T-051 pretest checkpoint WITHOUT computing any file hash (owner 12-26 rule).

    Checks:
      - Exists, non-empty, byte size, non-empty line count
      - Reads ALREADY-RECORDED checksum sidecar/metadata only (never computes sha256)
      - Exact 278 unique `(source_id, variant_id)` keys (178 selfbuilt + 100 author), zero duplicates
      - T-051 writer fields: `k_samples==16`, `student_calls==16`, `n_scored==16`,
        `student_failed==0`, `grader_tech_failed==0` (and `grader_failures==0` if present),
        `p_pre` consistency, and provenance metadata.
    """
    assert_no_forbidden_stage01_path(pretest_path)
    errors: list[str] = []

    if not pretest_path.is_file() or pretest_path.stat().st_size == 0:
        errors.append(f"pretest_ckpt missing or empty: {pretest_path}")
        return {
            "ok": False,
            "path": str(pretest_path),
            "exists": False,
            "file_bytes": 0,
            "line_count": 0,
            "recorded_sha256": None,
            "computed_file_hash": False,
            "errors": errors,
        }

    file_bytes = int(pretest_path.stat().st_size)
    recorded_sha = _read_recorded_checksum(pretest_path)
    if recorded_expected_sha256 is not None:
        if not is_valid_sha256_hex(recorded_expected_sha256):
            errors.append(f"invalid_recorded_pretest_sha256_format: {recorded_expected_sha256!r}")
        elif recorded_sha is not None and recorded_sha != recorded_expected_sha256.strip().lower():
            errors.append(
                f"recorded_pretest_sha256_mismatch: sidecar={recorded_sha}, expected={recorded_expected_sha256}"
            )

    sibling_meta_path = pretest_path.parent / "pretest_meta.json"
    if sibling_meta_path.is_file():
        try:
            smeta = json.loads(sibling_meta_path.read_text(encoding="utf-8"))
            if isinstance(smeta, Mapping):
                for mf in EXPECTED_PRETEST_PROVENANCE:
                    _check_provenance_field(mf, smeta.get(mf), errors, "pretest_meta.json")
        except Exception as exc:
            errors.append(f"invalid_pretest_meta_json: {exc}")

    seen_keys: set[tuple[str, str]] = set()
    dup_keys: list[list[str]] = []
    sb_count = 0
    auth_count = 0
    other_line_count = 0
    line_count = 0
    bad_field_keys: list[str] = []
    failed_keys: list[str] = []
    meta_values: dict[str, set[str]] = {k: set() for k in EXPECTED_PRETEST_PROVENANCE}

    with pretest_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            line_count += 1
            try:
                rec = json.loads(raw)
            except Exception as exc:
                errors.append(f"invalid_json_line_{line_no}: {exc}")
                continue
            sid = str(rec.get("source_id", ""))
            vid = str(rec.get("variant_id", ""))
            if not sid or not vid:
                errors.append(f"missing_id_line_{line_no}")
                continue
            key = (sid, vid)
            if key in seen_keys:
                dup_keys.append([sid, vid])
            seen_keys.add(key)

            line = str(rec.get("line", "")).strip().lower()
            if line == "selfbuilt":
                sb_count += 1
            elif line == "author":
                auth_count += 1
            else:
                other_line_count += 1

            k_val = rec.get("k_samples")
            sc_val = rec.get("student_calls")
            ns_val = rec.get("n_scored")
            sf_val = rec.get("student_failed")
            gtf_val = rec.get("grader_tech_failed")
            gf_legacy = rec.get("grader_failures")

            if k_val is None or int(k_val) != int(expected_k_samples):
                bad_field_keys.append(f"{sid}::{vid}:k_samples={k_val}")
            if sc_val is None or int(sc_val) != int(expected_k_samples):
                bad_field_keys.append(f"{sid}::{vid}:student_calls={sc_val}")
            if ns_val is None or int(ns_val) != int(expected_k_samples):
                bad_field_keys.append(f"{sid}::{vid}:n_scored={ns_val}")
            if sf_val is None or int(sf_val) != 0:
                failed_keys.append(f"{sid}::{vid}:student_failed={sf_val}")
            if gtf_val is None or int(gtf_val) != 0:
                failed_keys.append(f"{sid}::{vid}:grader_tech_failed={gtf_val}")
            if gf_legacy is not None and int(gf_legacy) != 0:
                failed_keys.append(f"{sid}::{vid}:grader_failures={gf_legacy}")

            if rec.get("n_correct") is not None and ns_val and int(ns_val) > 0 and rec.get("p_pre") is not None:
                exp_p = float(rec["n_correct"]) / float(ns_val)
                if abs(float(rec["p_pre"]) - exp_p) > 1e-6:
                    bad_field_keys.append(f"{sid}::{vid}:p_pre_mismatch")

            for mk in EXPECTED_PRETEST_PROVENANCE:
                if rec.get(mk) is not None:
                    meta_values[mk].add(str(rec[mk]))
                    _check_provenance_field(mk, rec.get(mk), errors, f"line_{line_no}")

    if dup_keys:
        errors.append(f"duplicate_pretest_keys: {len(dup_keys)} (sample={dup_keys[:5]})")
    if sb_count != int(expected_sb_keys):
        errors.append(f"selfbuilt_key_count_mismatch: got {sb_count}, expected {expected_sb_keys}")
    if auth_count != int(expected_auth_keys):
        errors.append(f"author_key_count_mismatch: got {auth_count}, expected {expected_auth_keys}")
    if other_line_count > 0:
        errors.append(f"unexpected_line_values: {other_line_count}")
    if len(seen_keys) != int(expected_sb_keys) + int(expected_auth_keys):
        errors.append(
            f"total_unique_keys_mismatch: got {len(seen_keys)}, "
            f"expected {int(expected_sb_keys) + int(expected_auth_keys)}"
        )
    if expected_keys is not None:
        exp_set = {(str(a), str(b)) for a, b in expected_keys}
        if seen_keys != exp_set:
            errors.append(
                f"expected_key_set_mismatch: missing={len(exp_set - seen_keys)}, extra={len(seen_keys - exp_set)}"
            )
    if bad_field_keys:
        errors.append(f"pretest_field_mismatch: {len(bad_field_keys)} (sample={bad_field_keys[:5]})")
    if failed_keys:
        errors.append(f"pretest_tech_failures_present: {len(failed_keys)} (sample={failed_keys[:5]})")

    return {
        "ok": len(errors) == 0,
        "path": str(pretest_path),
        "exists": True,
        "file_bytes": file_bytes,
        "line_count": line_count,
        "recorded_sha256": recorded_sha or recorded_expected_sha256,
        "recorded_sha256_sidecar": recorded_sha,
        "recorded_sha256_verified_against_sidecar": bool(
            recorded_expected_sha256 is not None
            and recorded_sha is not None
            and recorded_sha == recorded_expected_sha256.strip().lower()
        ),
        "computed_file_hash": False,
        "unique_keys": len(seen_keys),
        "selfbuilt_keys": sb_count,
        "author_keys": auth_count,
        "duplicate_keys_count": len(dup_keys),
        "bad_field_count": len(bad_field_keys),
        "failed_keys_count": len(failed_keys),
        "observed_metadata": {k: sorted(v) for k, v in meta_values.items() if v},
        "errors": errors,
    }


def _count_jsonl_lines_and_keys(path: Path) -> tuple[int, int]:
    """Count non-empty lines and unique (source_id, variant_id) keys if present."""
    line_count = 0
    keys: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            line_count += 1
            try:
                obj = json.loads(s)
                if isinstance(obj, Mapping):
                    sid = str(obj.get("source_id") or "")
                    vid = str(obj.get("variant_id") or obj.get("id") or "")
                    if sid:
                        keys.add((sid, vid))
            except Exception:
                pass
    return line_count, len(keys)


def verify_dev100_pretest_manifest(
    *,
    base_dir: Path = Path(PRO5000_BASE),
    pretest_ckpt_path: Optional[Path] = None,
    recorded_pretest_sha256: Optional[str] = None,
    val_parquet_path: Optional[Path] = None,
    t023_jsonl_path: Optional[Path] = None,
    source_pretest_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Verify frozen Dev-100 dataset AND T-051 pretest WITHOUT real file hashing."""
    from training.cs_bsp_t051.dataset_and_pretest import (
        DEFAULT_SOURCE_PRETEST_JSONL,
        EXPECTED_SOURCE_PRETEST_SHA256,
    )
    from training.routeA_train.prepare_parquet import (
        DEFAULT_T023_JSONL,
        EXPECTED_T023_JSONL_SHA256,
    )
    from training.routeA2_train.prepare_parquet import (
        DEFAULT_T026_VAL_PARQUET,
        EXPECTED_T026_VAL_PARQUET_SHA256,
    )

    checks = [
        ("dev100_val_parquet", Path(val_parquet_path or DEFAULT_T026_VAL_PARQUET), EXPECTED_T026_VAL_PARQUET_SHA256),
        ("t023_variant_meta", Path(t023_jsonl_path or DEFAULT_T023_JSONL), EXPECTED_T023_JSONL_SHA256),
        ("t031_source_pretest", Path(source_pretest_path or DEFAULT_SOURCE_PRETEST_JSONL), EXPECTED_SOURCE_PRETEST_SHA256),
    ]
    errors: list[str] = []
    files_out: dict[str, Any] = {}
    for name, path, recorded_ref in checks:
        assert_no_forbidden_stage01_path(path)
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"{name}_missing_or_empty: {path}")
            files_out[name] = {
                "path": str(path),
                "exists": False,
                "file_bytes": 0,
                "recorded_expected_sha256": recorded_ref,
                "computed_file_hash": False,
            }
            continue
        fbytes = int(path.stat().st_size)
        info: dict[str, Any] = {
            "path": str(path),
            "exists": True,
            "file_bytes": fbytes,
            "recorded_expected_sha256": recorded_ref,
            "sidecar_recorded_sha256": _read_recorded_checksum(path),
            "computed_file_hash": False,
        }
        if path.suffix == ".jsonl":
            lc, uk = _count_jsonl_lines_and_keys(path)
            info["line_count"] = lc
            info["unique_keys"] = uk
            if lc == 0:
                errors.append(f"{name}_empty_jsonl: {path}")
        files_out[name] = info

    pt_path = Path(pretest_ckpt_path or (base_dir / "runs" / "t051_cs_bsp_dev100_v1" / "pretest" / "pretest_ckpt.jsonl"))
    pt_check = verify_frozen_pretest_ckpt(
        pt_path,
        recorded_expected_sha256=recorded_pretest_sha256,
    )
    if not pt_check["ok"]:
        errors.extend(pt_check["errors"])

    return {
        "ok": len(errors) == 0,
        "files": files_out,
        "pretest_ckpt": pt_check,
        "computed_file_hash": False,
        "errors": errors,
    }


def probe_template_serialization(
    tokenizer: Any,
    *,
    model_key: str,
) -> dict[str, Any]:
    """Deterministic 2-turn synthetic probe of native chat_template serialization & stop tokens."""
    from training.cs_bsp_t053.author_render import (
        SENTINEL_OPENING,
        SENTINEL_SYSTEM,
        SENTINEL_THINK,
        SENTINEL_VISIBLE,
        render_teacher_prompt,
        prompt_has_think_prefill,
        prompt_expects_think_open,
    )

    tr_turn1: list[dict[str, str]] = [{"role": "user", "content": SENTINEL_OPENING}]
    r1 = render_teacher_prompt(
        tokenizer, SENTINEL_SYSTEM, tr_turn1, enable_thinking=True, preserve_thinking=True
    )

    tr_turn2: list[dict[str, str]] = [
        {"role": "user", "content": SENTINEL_OPENING},
        {
            "role": "assistant",
            "content": f"{SENTINEL_THINK.format(i=1)}</think>\n\n{SENTINEL_VISIBLE.format(i=1)}",
        },
        {"role": "user", "content": "__T076_SENTINEL_USER_2__"},
    ]
    r2 = render_teacher_prompt(
        tokenizer, SENTINEL_SYSTEM, tr_turn2, enable_thinking=True, preserve_thinking=True
    )

    has_xhigh_prefix = "Reasoning effort is set to xhigh." in r1
    history_think_preserved = SENTINEL_THINK.format(i=1) in r2
    double_think_tag_in_history = "<think>\n\n</think>\n\n" + SENTINEL_THINK.format(i=1) in r2
    return {
        "model_key": model_key,
        "eos_token": getattr(tokenizer, "eos_token", None),
        "pad_token": getattr(tokenizer, "pad_token", None),
        "turn1_has_think_prefill": prompt_has_think_prefill(r1),
        "turn1_expects_think_open": prompt_expects_think_open(r1),
        "turn1_has_xhigh_reasoning_prefix": has_xhigh_prefix,
        "turn2_history_think_preserved": history_think_preserved,
        "turn2_empty_think_wrapper_before_raw_history": double_think_tag_in_history,
        "turn1_len_chars": len(r1),
        "turn2_len_chars": len(r2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-076 pre-GPU weight, grading-pkg & manifest precheck (no file hashing)")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--qwen38-dir", default=T076_DEFAULT_MODEL_PATHS["qwen38_27b"])
    parser.add_argument("--eduardo-dir", default=T076_DEFAULT_MODEL_PATHS["eduardo_27b"])
    parser.add_argument("--qwen4-dir", default=T076_DEFAULT_MODEL_PATHS["qwen4_judge"])
    parser.add_argument("--pretest-ckpt", default=None)
    parser.add_argument("--recorded-pretest-sha256", default=None)
    parser.add_argument("--base-env-dir", default=None)
    parser.add_argument("--isolated-site-dir", default=None)
    parser.add_argument("--check-grading-packages", action="store_true")
    parser.add_argument("--stage0-collect-evidence", action="store_true")
    parser.add_argument("--allow-missing-qwen38", action="store_true")
    parser.add_argument("--verify-lfs-sha256", action="store_true", help="Disabled per 2026-12-26 decision")
    parser.add_argument("--out-json", default=f"{T076_RUN_ROOT}/stage0_precheck_receipt.json")
    args = parser.parse_args(argv)

    if args.verify_lfs_sha256:
        print("status: T076_PRECHECK_FAILED")
        print("rc: 2")
        print("ERROR: --verify-lfs-sha256 is disabled per owner 2026-12-26 decision.", file=sys.stderr)
        return 2

    if args.check_grading_packages:
        pkg_res = check_grading_packages(
            base_env_dir=args.base_env_dir,
            isolated_site_dir=args.isolated_site_dir,
        )
        rc = 0 if pkg_res["ok"] else 2
        status = "T076_GRADING_PACKAGES_OK" if pkg_res["ok"] else "T076_GRADING_PACKAGES_FAILED"
        print(f"status: {status}")
        print(f"rc: {rc}")
        for name, info in pkg_res["packages"].items():
            print(
                f"pkg_{name.replace('-', '_')}: version={info['version']} "
                f"import_ok={info['import_ok']} dist_origin={info['dist_origin']} "
                f"mod_origin={info['mod_origin']} ok={info['ok']}"
            )
        if pkg_res["errors"]:
            for e in pkg_res["errors"]:
                print(f"  ERROR: {e}", file=sys.stderr)
        return rc

    base = Path(args.base)
    hard_errors: list[str] = []
    receipt: dict[str, Any] = {"calls": 0, "failures": 0, "computed_file_hash": False}
    q38_path = Path(args.qwen38_dir)
    receipt["storage"] = verify_storage_budget(
        data_path=base,
        qwen38_already_present=q38_path.exists(),
    )
    receipt["grading_packages"] = check_grading_packages(
        base_env_dir=args.base_env_dir,
        isolated_site_dir=args.isolated_site_dir,
    )
    if not receipt["grading_packages"]["ok"] and not args.stage0_collect_evidence:
        hard_errors.extend(f"grading_pkg:{e}" for e in receipt["grading_packages"]["errors"])

    receipt["dev100_manifest"] = verify_dev100_pretest_manifest(
        base_dir=base,
        pretest_ckpt_path=(Path(args.pretest_ckpt) if args.pretest_ckpt else None),
        recorded_pretest_sha256=args.recorded_pretest_sha256,
    )
    if not receipt["dev100_manifest"]["ok"]:
        hard_errors.extend(receipt["dev100_manifest"]["errors"])

    try:
        receipt["qwen4_lock"] = verify_qwen4_weight_lock_no_hash(qwen4_dir=Path(args.qwen4_dir))
    except Exception as exc:
        receipt["qwen4_lock"] = {"qwen4_ok": False, "ok": False, "error": str(exc)}
        hard_errors.append(f"qwen4_lock_failed: {exc}")

    try:
        receipt["eduardo_lock"] = verify_teacher_weight_lock("eduardo_27b", Path(args.eduardo_dir))
    except Exception as exc:
        receipt["eduardo_lock"] = {"ok": False, "error": str(exc)}
        hard_errors.append(f"eduardo_lock_failed: {exc}")

    if not q38_path.exists() and args.allow_missing_qwen38:
        receipt["qwen38_lock"] = {"ok": False, "status": "MISSING_NOT_DOWNLOADED", "path": str(q38_path)}
    else:
        try:
            receipt["qwen38_lock"] = verify_teacher_weight_lock("qwen38_27b", q38_path)
        except Exception as exc:
            receipt["qwen38_lock"] = {"ok": False, "error": str(exc)}
            hard_errors.append(f"qwen38_lock_failed: {exc}")

    ok_all = len(hard_errors) == 0
    rc = 0 if ok_all else 2
    status = "T076_PRECHECK_OK" if ok_all else "T076_PRECHECK_FAILED"
    receipt["status"] = status
    receipt["rc"] = rc
    receipt["hard_errors"] = hard_errors

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(out_p, 0o600)

    print(f"status: {status}")
    print(f"rc: {rc}")
    print("calls: 0")
    print("failures: 0")
    print("computed_file_hash: False")
    print(f"grading_packages_ok: {receipt['grading_packages']['ok']}")
    print(f"qwen38_present: {receipt['qwen38_lock'].get('ok', False)}")
    print(f"qwen38_shards: {receipt['qwen38_lock'].get('shard_count', 0)}")
    print(f"qwen38_total_bytes: {receipt['qwen38_lock'].get('total_shard_bytes', 0)}")
    print(f"eduardo_ok: {receipt['eduardo_lock'].get('ok', False)}")
    print(f"qwen4_ok: {receipt['qwen4_lock'].get('qwen4_ok', False)}")
    print(f"dev100_manifest_ok: {receipt['dev100_manifest']['ok']}")
    print(f"pretest_unique_keys: {receipt['dev100_manifest']['pretest_ckpt'].get('unique_keys', 0)}")
    print(f"pretest_line_count: {receipt['dev100_manifest']['pretest_ckpt'].get('line_count', 0)}")
    print(f"pretest_file_bytes: {receipt['dev100_manifest']['pretest_ckpt'].get('file_bytes', 0)}")
    print(f"pretest_recorded_sha256: {receipt['dev100_manifest']['pretest_ckpt'].get('recorded_sha256') or 'NONE_RECORDED'}")
    if hard_errors:
        print(f"hard_errors_count: {len(hard_errors)}", file=sys.stderr)
        for e in hard_errors[:10]:
            print(f"  ERROR: {e}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
