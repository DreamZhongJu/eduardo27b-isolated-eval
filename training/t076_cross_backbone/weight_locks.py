"""T-076 pre-GPU weight, template, storage, grading-package, and Dev-100 pretest verification.

CPU-only (GPU 0, Model calls 0, Agnes 0).
Per owner 2026-12-26 decision & T-076 Inbox #8:
  - ZERO real file hashing (no md5/sha256 reads of weights, pretest, or dataset files).
  - Weights: verify directory exists (no /dev/shm realpath hard-stop), no quantization_config,
    config architecture/dtype/max_position_embeddings, metadata files exist & non-empty,
    exact shard-name set and per-shard bytes for Qwen3.8 (18), Eduardo (2) and the student (4);
    Qwen4 by shard count and total bytes (33 shards, 113,646,722,552 B).
  - Recorded values have three states (verified / mismatch / no record) and never imply a computed hash.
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
import importlib.util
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
from training.t076_cross_backbone.path_guards import (
    CONDA, ENV, SITE, atomic_text, grading_path_errors, is_legacy, output_error,
)
from training.t076_cross_backbone.pretest_evidence import (
    FROZEN_VAL_BYTES,
    PRETEST_CKPT_REL,
    is_valid_evidence_mode,
    print_pretest_evidence,
    read_frozen_dev100_keys,
    verify_pretest_evidence,
)

MIN_DATA_FREE_GIB = 15.0
QWEN38_REQUIRED_GIB = 51.77
EXPECTED_DEV100_PRETEST_SB_KEYS = 178
EXPECTED_DEV100_PRETEST_AUTH_KEYS = 100
EXPECTED_DEV100_PRETEST_TOTAL_KEYS = 278
EXPECTED_PRETEST_K_SAMPLES = 16

# (distribution, module, version, required origin)
REQUIRED_GRADING_PACKAGES: tuple[tuple[str, str, str, str], ...] = (
    ("math-verify", "math_verify", "0.8.0", "base_env"),
    ("latex2sympy2-extended", "latex2sympy2_extended", "1.10.2", "base_env"),
    ("latex2sympy2", "latex2sympy2", "1.5.4", "isolated"),
)

# Three states for values that were already recorded somewhere; no state ever implies a computed hash.
STATUS_VERIFIED = "已核"
STATUS_MISMATCH = "不符"
STATUS_NO_RECORD = "无记录"
FILE_HASH_NOT_COMPUTED = "未实算"


class T076HardStop(RuntimeError):
    """Pre-run refusal: entry points print `status` and exit with rc=2."""

    def __init__(self, status: str, detail: str) -> None:
        super().__init__(f"HARD STOP: {detail}")
        self.status = status


def assert_output_tree(base: Path, run: Path) -> None:
    status = output_error(base, run)
    if status:
        raise T076HardStop(status, "refusing to write outside the real v9 output tree or through symlinks")


def assert_not_legacy_run_dir(path: Path) -> None:
    """kit v9 never writes under runs/t076_cross_backbone_v1 (14 kept files from 2026-12-20)."""
    try:
        if not is_legacy(path):
            return
    except (OSError, RuntimeError, ValueError):
        pass
    raise T076HardStop("T076_HARD_STOP_LEGACY_RUN_DIR", "refusing to write under legacy or unresolved path")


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


def _inside(path_str: str, root: str) -> bool:
    p, r = os.path.realpath(path_str), os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


def _classify_origin(path_str: Optional[str], base_env_dir: Optional[str], isolated_site_dir: Optional[str]) -> str:
    """Classify by real path, so a symlink that points outside the required place is `other`."""
    if not path_str or not os.path.exists(path_str):
        return "missing"
    if isolated_site_dir and _inside(path_str, isolated_site_dir):
        return "isolated"
    if base_env_dir and _inside(path_str, base_env_dir):
        return "base_env"
    return "other"


def check_grading_packages(
    *,
    base: Path = Path(PRO5000_BASE),
    base_env_dir: Optional[str] = None,
    isolated_site_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Verify version, import, and ORIGIN of all 3 grading packages (no mutation).

    math-verify and latex2sympy2-extended must come from the `pro5000-fast` env; latex2sympy2 must come
    from this task's already-installed `runs/t076_cross_backbone_v1/deps_l2s154/site`.
    """
    base = Path(base)
    base_env_dir = str(base_env_dir or (base / ENV if (base / ENV).is_dir() else CONDA))
    isolated_site_dir = str(isolated_site_dir or base / SITE)
    try:
        errors = grading_path_errors(base, Path(base_env_dir), Path(isolated_site_dir))
    except (OSError, RuntimeError, ValueError):
        errors = ["invalid grading path"]
    if errors:
        return {
            "ok": False, "interpreter": sys.executable, "interpreter_prefix": sys.prefix,
            "base_env_dir": base_env_dir, "isolated_site_dir": isolated_site_dir, "packages": {}, "errors": errors,
        }

    added_sys_path = False
    if os.path.isdir(isolated_site_dir):
        iso_real = os.path.realpath(isolated_site_dir)
        if all(os.path.realpath(x) != iso_real for x in sys.path if x):
            sys.path.append(isolated_site_dir)
            added_sys_path = True

    results: dict[str, dict[str, Any]] = {}
    try:
        # Only inspect top-level specs here. No package code until all three pass.
        for dist_name, mod_name, expected_ver, required_origin in REQUIRED_GRADING_PACKAGES:
            ver: Optional[str] = None
            dist_path: Optional[str] = None
            mod_file: Optional[str] = None
            err: Optional[str] = None
            try:
                dist = importlib_metadata.distribution(dist_name)
                dist_path = str(dist.locate_file(""))
                metadata_dir = getattr(dist, "_path", None)
                if metadata_dir is not None and not _inside(str(Path(metadata_dir) / "METADATA"), dist_path):
                    raise ValueError("distribution metadata outside site")
                ver = str(dist.version)
            except importlib_metadata.PackageNotFoundError:
                err = "package_not_found"
            except Exception as exc:
                err = f"metadata_error:{type(exc).__name__}"

            locations = ()
            try:
                spec = importlib.util.find_spec(mod_name)
                if spec is not None:
                    mod_file = spec.origin
                    locations = tuple(spec.submodule_search_locations or ())
            except Exception as exc:
                err = f"spec_error:{type(exc).__name__}"

            dist_origin = _classify_origin(dist_path, base_env_dir, isolated_site_dir)
            mod_origin = _classify_origin(mod_file, base_env_dir, isolated_site_dir)
            version_ok = (ver == expected_ver)
            origin_ok = (
                dist_origin == required_origin and mod_origin == required_origin
                and all(_classify_origin(p, base_env_dir, isolated_site_dir) == required_origin for p in locations)
            )
            if not (version_ok and origin_ok and err is None):
                errors.append(
                    f"{dist_name}:expected={expected_ver}@{required_origin},got={ver},import_ok=False,"
                    f"dist_origin={dist_origin},mod_origin={mod_origin},err={err}"
                )
            results[dist_name] = {
                "expected_version": expected_ver,
                "version": ver,
                "version_ok": version_ok,
                "import_ok": False,
                "required_origin": required_origin,
                "dist_origin": dist_origin,
                "mod_origin": mod_origin,
                "origin_ok": origin_ok,
                "dist_path": dist_path,
                "import_path": mod_file,
                "import_realpath": os.path.realpath(mod_file) if mod_file else None,
                "ok": False,
                "err": err,
            }
        if not errors:
            for dist_name, mod_name, _, required_origin in REQUIRED_GRADING_PACKAGES:
                info = results[dist_name]
                try:
                    mod = importlib.import_module(mod_name)
                    actual = getattr(mod, "__file__", None)
                    if (not actual or os.path.realpath(actual) != info["import_realpath"]
                            or _classify_origin(actual, base_env_dir, isolated_site_dir) != required_origin
                            or any(_classify_origin(p, base_env_dir, isolated_site_dir) != required_origin
                                   for p in getattr(mod, "__path__", ()))):
                        raise ValueError("import origin mismatch")
                    info.update(import_ok=True, ok=True, import_path=actual)
                except Exception as exc:
                    info["err"] = f"import_error:{type(exc).__name__}"
                    errors.append(f"{dist_name}:{info['err']}")
                    break
    finally:
        if added_sys_path and isolated_site_dir in sys.path:
            sys.path.remove(isolated_site_dir)

    return {
        "ok": len(errors) == 0,
        "interpreter": sys.executable,
        "interpreter_prefix": sys.prefix,
        "base_env_dir": base_env_dir,
        "isolated_site_dir": isolated_site_dir,
        "packages": results,
        "errors": errors,
    }


def print_grading_packages(res: Mapping[str, Any]) -> None:
    print(f"grading_interpreter: {res['interpreter']}")
    for name, info in res["packages"].items():
        print(
            f"pkg_{name.replace('-', '_')}: version={info['version']} import_ok={info['import_ok']} "
            f"dist_origin={info['dist_origin']} mod_origin={info['mod_origin']} "
            f"required_origin={info['required_origin']} ok={info['ok']} import_path={info['import_path']}"
        )


def compare_recorded(recorded: Optional[str], expected: Optional[str]) -> str:
    """Three states for ON-RECORD values only. This never means that a file was hashed."""
    if not recorded or not expected:
        return STATUS_NO_RECORD
    return STATUS_VERIFIED if recorded.strip().lower() == expected.strip().lower() else STATUS_MISMATCH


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


def _read_hf_download_records(wdir: Path, names: Sequence[str]) -> dict[str, tuple[str, str]]:
    """Read `.cache/huggingface/download/<file>.metadata` (commit, etag) left by the original download."""
    out: dict[str, tuple[str, str]] = {}
    for name in names:
        p = wdir / ".cache" / "huggingface" / "download" / f"{name}.metadata"
        try:
            lines = p.read_text(encoding="utf-8").split("\n")
        except (OSError, UnicodeDecodeError):
            continue
        if len(lines) >= 2 and re.fullmatch(r"[0-9a-f]{40}", lines[0].strip()):
            out[name] = (lines[0].strip(), lines[1].strip().strip('"'))
    return out


def _load_json_object(path: Path, what: str) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AssertionError(f"HARD STOP: {what} unreadable: {type(exc).__name__}") from None
    if not isinstance(obj, dict):
        raise AssertionError(f"HARD STOP: {what} is not a JSON object")
    return obj


def verify_teacher_weight_lock(
    model_key: str,
    weight_dir: Path,
    *,
    verify_lfs_sha256: bool = False,
) -> dict[str, Any]:
    """Verify one locked model directory (teachers and the student) WITHOUT hashing any file.

    Shard names (index AND disk) and per-shard bytes must equal the locked manifest exactly; index,
    config, tokenizer and template files must match the locked bytes and fields. Any mismatch means
    "stop and investigate", never "download the weights again".
    """
    if verify_lfs_sha256:
        raise RuntimeError(
            "HARD STOP: Real file hashing (--verify-lfs-sha256) is disabled per owner 2026-12-26 decision."
        )
    if model_key not in MODEL_LOCK_SPECS:
        raise ValueError(f"Unknown model_key: {model_key}")
    assert_no_forbidden_stage01_path(weight_dir)
    lock = MODEL_LOCK_SPECS[model_key]
    locked_shards: Mapping[str, Mapping[str, Any]] = lock.get("shards") or {}
    if len(locked_shards) != int(lock["shard_count"]):
        raise AssertionError(f"HARD STOP: {model_key} has no complete per-shard lock; refusing to verify")

    wdir = Path(weight_dir)
    is_symlink = wdir.is_symlink()
    realpath = str(Path(os.path.realpath(str(wdir))))
    if not wdir.is_dir():
        raise FileNotFoundError(f"HARD STOP: {model_key} weight dir missing: {wdir} (realpath={realpath})")

    bad: list[str] = []

    def expect(name: str, got: Any, want: Any) -> None:
        if got != want:
            bad.append(f"{name}: got {got!r}, expected {want!r}")

    # 1. Metadata files: present, regular, locked byte size
    meta_bytes: dict[str, int] = {}
    for fn, want_bytes in lock["meta_bytes"].items():
        p = wdir / fn
        if not p.is_file() or p.stat().st_size == 0:
            raise FileNotFoundError(f"HARD STOP: {model_key} missing/empty {fn} under {realpath}")
        meta_bytes[fn] = int(p.stat().st_size)
        expect(f"{fn} bytes", meta_bytes[fn], int(want_bytes))

    # 2. config.json / generation_config.json / tokenizer_config.json fields
    cfg = _load_json_object(wdir / "config.json", f"{model_key} config.json")
    if cfg.get("quantization_config") is not None:
        raise AssertionError(
            f"HARD STOP: {model_key} has quantization_config; quantized fallback is forbidden by T-076."
        )
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    arch = cfg.get("architectures")
    dtype = tc.get("dtype") or tc.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype")
    expect("architectures", arch, lock["architectures"])
    expect("model_type", cfg.get("model_type"), lock["model_type"])
    if str(dtype).lower() not in ("bfloat16", "bf16"):
        bad.append(f"dtype must be bfloat16, got {dtype!r}")
    for f in ("max_position_embeddings", "num_hidden_layers", "hidden_size", "vocab_size"):
        expect(f, tc.get(f), lock[f])
    gen_cfg = _load_json_object(wdir / "generation_config.json", f"{model_key} generation_config.json")
    tok_cfg = _load_json_object(wdir / "tokenizer_config.json", f"{model_key} tokenizer_config.json")
    if "eos_token_id" in lock:
        expect("generation_config eos_token_id", gen_cfg.get("eos_token_id"), lock["eos_token_id"])
        for f in ("eos_token", "pad_token", "bos_token", "tokenizer_class", "model_max_length"):
            expect(f"tokenizer_config {f}", tok_cfg.get(f), lock[f])

    # 3. Index: exact shard-name set, weight count, total_size
    idx = _load_json_object(wdir / "model.safetensors.index.json", f"{model_key} index")
    wmap = idx.get("weight_map")
    if not isinstance(wmap, dict):
        raise AssertionError(f"HARD STOP: {model_key} index has no weight_map")
    index_names = set(wmap.values())
    if index_names != set(locked_shards):
        bad.append(
            f"index shard names: missing={sorted(set(locked_shards) - index_names)[:3]}, "
            f"unexpected={sorted(map(str, index_names - set(locked_shards)))[:3]}"
        )
    if "index_weight_count" in lock:
        expect("index weight count", len(wmap), lock["index_weight_count"])
        total_size = (idx.get("metadata") or {}).get("total_size")
        expect("index total_size", int(total_size or 0), int(lock["index_total_size"]))

    # 4. Disk: exact shard-name set and per-shard bytes
    disk_names = {p.name for p in wdir.glob("*.safetensors")}
    if disk_names != set(locked_shards):
        bad.append(
            f"disk shard names: missing={sorted(set(locked_shards) - disk_names)[:3]}, "
            f"unexpected={sorted(disk_names - set(locked_shards))[:3]}"
        )
    total_shard_bytes = 0
    per_shard_ok = 0
    for sname, info in sorted(locked_shards.items()):
        sp = wdir / sname
        sz = int(sp.stat().st_size) if sp.is_file() else -1
        total_shard_bytes += max(sz, 0)
        if sz == int(info["bytes"]):
            per_shard_ok += 1
        else:
            bad.append(f"shard {sname} bytes: got {sz}, expected {info['bytes']}")
    expect("total shard bytes", total_shard_bytes, int(lock["total_shard_bytes"]))

    # 5. Values recorded on this machine by the original download (read only, never recomputed)
    records = _read_hf_download_records(wdir, sorted(locked_shards))
    recorded_revs = sorted({c for c, _ in records.values()})
    rev = lock.get("revision")
    if rev is None or not records:
        revision_status = STATUS_NO_RECORD
    elif any(c != rev for c in recorded_revs):
        revision_status = STATUS_MISMATCH
    else:
        revision_status = STATUS_VERIFIED if len(records) == len(locked_shards) else STATUS_NO_RECORD
    lfs_states = [
        compare_recorded(records.get(n, ("", ""))[1], info.get("lfs_sha256")) for n, info in locked_shards.items()
    ]
    if STATUS_MISMATCH in lfs_states:
        lfs_record_status = STATUS_MISMATCH
    elif all(x == STATUS_VERIFIED for x in lfs_states):
        lfs_record_status = STATUS_VERIFIED
    else:
        lfs_record_status = STATUS_NO_RECORD
    if revision_status == STATUS_MISMATCH:
        bad.append(f"recorded revision: got {recorded_revs[:3]}, expected {rev}")
    if lfs_record_status == STATUS_MISMATCH:
        bad.append("recorded shard etag differs from the locked LFS value")

    if bad:
        raise AssertionError(
            f"HARD STOP: {model_key} lock mismatch under {realpath} "
            f"(investigate; do not re-download weights): {bad[:6]}"
        )

    tmpl_file = "tokenizer_config.json" if lock.get("embedded_chat_template") else "chat_template.jinja"
    return {
        "ok": True,
        "model_key": model_key,
        "hf_repo": lock["hf_repo"],
        "revision": rev,
        "revision_status": revision_status,
        "recorded_revisions": recorded_revs,
        "revision_record_files": f"{len(records)}/{len(locked_shards)}",
        "recorded_lfs_status": lfs_record_status,
        "owner_receipt": lock.get("owner_receipt"),
        "configured_path": str(wdir),
        "is_symlink": is_symlink,
        "realpath": realpath,
        "dtype": str(dtype),
        "architectures": arch,
        "max_position_embeddings": int(tc["max_position_embeddings"]),
        "shard_count": len(locked_shards),
        "per_shard_bytes_checked": per_shard_ok,
        "total_shard_bytes": total_shard_bytes,
        "meta_bytes": meta_bytes,
        "lock_ids": {
            "weight_lock_id": f"rev:{rev}|shards:{per_shard_ok}|bytes:{total_shard_bytes}",
            "template_lock_id": f"rev:{rev}|chat_template_bytes:{meta_bytes[tmpl_file]}",
        },
        "verification_method": "exact_shard_names_and_bytes_no_hash",
        "file_hash_status": FILE_HASH_NOT_COMPUTED,
        "computed_file_hash": False,
    }


def verify_tokenizer_and_template(model_key: str, weight_dir: Path, tokenizer: Any) -> dict[str, Any]:
    """Loaded teacher tokenizer must use the locked template file, stop tokens, and exact rendering."""
    lock = MODEL_LOCK_SPECS[model_key]
    probe = probe_template_serialization(tokenizer, model_key=model_key)
    errors = list(probe["mismatches"])
    file_tmpl = (Path(weight_dir) / "chat_template.jinja").read_text(encoding="utf-8")
    if getattr(tokenizer, "chat_template", None) != file_tmpl:
        errors.append("tokenizer.chat_template differs from chat_template.jinja")
    im_end, endoftext = lock["eos_token_id"]
    for tok, want in ((lock["eos_token"], im_end), (lock["pad_token"], endoftext)):
        got = tokenizer.convert_tokens_to_ids(tok)
        if got != want:
            errors.append(f"token id of {tok}: got {got}, expected {want}")
    if errors:
        raise AssertionError(
            f"HARD STOP: {model_key} template/stop-token/history probe mismatch "
            f"(investigate; do not re-download weights): {errors[:6]}"
        )
    return probe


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
        errors.append(f"provenance_mismatch:{context}:{field}")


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
            errors.append("invalid_recorded_pretest_sha256_format")
        elif recorded_sha is None:
            errors.append("recorded_pretest_sha256_no_record: a value was given but none is recorded next to the file")
        elif recorded_sha != recorded_expected_sha256.strip().lower():
            errors.append("recorded_pretest_sha256_mismatch")

    sibling_meta_path = pretest_path.parent / "pretest_meta.json"
    if sibling_meta_path.is_file():
        try:
            smeta = json.loads(sibling_meta_path.read_text(encoding="utf-8"))
            if isinstance(smeta, Mapping):
                for mf in EXPECTED_PRETEST_PROVENANCE:
                    _check_provenance_field(mf, smeta.get(mf), errors, "pretest_meta.json")
        except Exception as exc:
            errors.append(f"invalid_pretest_meta_json: {type(exc).__name__}")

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
                if not isinstance(rec, dict):
                    raise TypeError()
            except Exception as exc:
                errors.append(f"invalid_json_line_{line_no}: {type(exc).__name__}")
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

            for field in ("k_samples", "student_calls", "n_scored"):
                if type(rec.get(field)) is not int or rec[field] != expected_k_samples:
                    bad_field_keys.append(field)
            for field in ("student_failed", "grader_tech_failed", "grader_failures"):
                if field == "grader_failures" and field not in rec:
                    continue
                if type(rec.get(field)) is not int or rec[field] != 0:
                    failed_keys.append(field)

            n, scored, prob = rec.get("n_correct"), rec.get("n_scored"), rec.get("p_pre")
            if n is not None and prob is not None and type(scored) is int and scored == expected_k_samples:
                if (type(n) is not int or not 0 <= n <= scored or type(prob) not in (int, float)
                        or not 0 <= prob <= 1 or abs(prob - n / scored) > 1e-6):
                    bad_field_keys.append("p_pre")

            for mk in EXPECTED_PRETEST_PROVENANCE:
                if rec.get(mk) is not None:
                    meta_values[mk].add(str(rec[mk]))
                    _check_provenance_field(mk, rec.get(mk), errors, f"line_{line_no}")

    if dup_keys:
        errors.append(f"duplicate_pretest_keys: {len(dup_keys)}")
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
        errors.append(f"pretest_field_mismatch: {len(bad_field_keys)} fields={sorted(set(bad_field_keys))}")
    if failed_keys:
        errors.append(f"pretest_tech_failures_present: {len(failed_keys)} fields={sorted(set(failed_keys))}")

    return {
        "ok": len(errors) == 0,
        "path": str(pretest_path),
        "exists": True,
        "file_bytes": file_bytes,
        "line_count": line_count,
        "recorded_sha256": recorded_sha,
        "recorded_status": compare_recorded(recorded_sha, recorded_expected_sha256),
        "file_hash_status": FILE_HASH_NOT_COMPUTED,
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


def dev100_data_paths(base_dir: Path) -> dict[str, Path]:
    """Frozen Dev-100 inputs, re-rooted at --base (identical to the module defaults for the default base)."""
    from training.cs_bsp_t051.dataset_and_pretest import DEFAULT_SOURCE_PRETEST_JSONL
    from training.routeA_train.prepare_parquet import DEFAULT_T023_JSONL
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

    def rebase(p: Path) -> Path:
        return Path(base_dir) / Path(p).relative_to(PRO5000_BASE)

    return {
        "val_parquet": rebase(DEFAULT_T026_VAL_PARQUET),
        "t023_jsonl": rebase(DEFAULT_T023_JSONL),
        "source_pretest_jsonl": rebase(DEFAULT_SOURCE_PRETEST_JSONL),
        "pretest_ckpt": Path(base_dir) / PRETEST_CKPT_REL,
        "author_lookup": Path(base_dir) / "runs" / "t051_cs_bsp_dev100_v1" / "author_transfer_lookup.json",
    }


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def load_locked_author_lookup(lookup_path: Path, expected_source_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """T-051 author mapping, locked to exactly the 100 Dev problems. No older mapping, no training data."""
    want = {str(x) for x in expected_source_ids}
    path = Path(lookup_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        if not isinstance(data, dict):
            raise TypeError()
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise T076HardStop("T076_HARD_STOP_AUTHOR_LOOKUP", f"author mapping invalid: {type(exc).__name__}") from None
    bad = 0
    for ent in data.values():
        rate = ent.get("pre_solve_rate_transfer_problem") if isinstance(ent, dict) else None
        if not (
            type(rate) in (float, int) and 0 <= rate <= 1
            and all(isinstance(ent.get(k), str) and ent[k].strip() for k in ("transfer_problem", "transfer_answer"))
        ):
            bad += 1
    if len(want) != EXPECTED_DEV100_PRETEST_AUTH_KEYS or set(data) != want or bad:
        raise T076HardStop(
            "T076_HARD_STOP_AUTHOR_LOOKUP",
            f"author mapping must cover exactly {EXPECTED_DEV100_PRETEST_AUTH_KEYS} Dev problems: got {len(data)}, "
            f"missing={len(want - set(data))}, extra={len(set(data) - want)}, bad_entries={bad}",
        )
    return data


def verify_dev100_pretest_manifest(
    *,
    base_dir: Path = Path(PRO5000_BASE),
    evidence_mode: Optional[str] = None,
    pretest_ckpt_path: Optional[Path] = None,
    recorded_pretest_sha256: Optional[str] = None,
    author_lookup_out: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Verify frozen Dev-100 data, author mapping, 178+100 pretest keys and pretest evidence (no hashing)."""
    from training.cs_bsp_t051.dataset_and_pretest import EXPECTED_SOURCE_PRETEST_SHA256
    from training.routeA_train.prepare_parquet import EXPECTED_T023_JSONL_SHA256
    from training.routeA2_train.prepare_parquet import EXPECTED_T026_VAL_PARQUET_SHA256

    paths = dev100_data_paths(base_dir)
    pt_path = Path(pretest_ckpt_path or paths["pretest_ckpt"])
    evidence = verify_pretest_evidence(
        evidence_mode, pretest_ckpt=pt_path, val_parquet=paths["val_parquet"], expected_ckpt=paths["pretest_ckpt"]
    )
    if not evidence["ok"]:
        # Never reopen a rejected checkpoint (including symlinks refused by the evidence reader).
        return {
            "ok": False, "files": {}, "pretest_ckpt": {}, "pretest_evidence": evidence,
            "author_lookup_entries": 0, "computed_file_hash": False, "errors": evidence["errors"],
        }
    errors: list[str] = []
    files_out: dict[str, Any] = {}
    for name, path, recorded_ref in (
        ("dev100_val_parquet", paths["val_parquet"], EXPECTED_T026_VAL_PARQUET_SHA256),
        ("t023_variant_meta", paths["t023_jsonl"], EXPECTED_T023_JSONL_SHA256),
        ("t031_source_pretest", paths["source_pretest_jsonl"], EXPECTED_SOURCE_PRETEST_SHA256),
    ):
        assert_no_forbidden_stage01_path(path)
        exists = path.is_file() and path.stat().st_size > 0
        sidecar = _read_recorded_checksum(path) if exists else None
        info: dict[str, Any] = {
            "path": str(path),
            "exists": exists,
            "file_bytes": int(path.stat().st_size) if exists else 0,
            "locked_reference_sha256": recorded_ref,
            "recorded_sha256": sidecar,
            "recorded_status": compare_recorded(sidecar, recorded_ref),
            "file_hash_status": FILE_HASH_NOT_COMPUTED,
        }
        files_out[name] = info
        if not exists:
            errors.append(f"{name}_missing_or_empty: {path}")
            continue
        if info["recorded_status"] == STATUS_MISMATCH:
            errors.append(f"{name}_recorded_value_mismatch: {path}")
        if path.suffix == ".jsonl":
            info["line_count"], info["unique_keys"] = _count_jsonl_lines_and_keys(path)
            if info["line_count"] == 0:
                errors.append(f"{name}_empty_jsonl: {path}")

    # Frozen problem list -> exact 178+100 key lock, and the 100-problem author mapping lock
    expected_keys: Optional[list[tuple[str, str]]] = None
    author_lookup: dict[str, dict[str, Any]] = {}
    try:
        fz = read_frozen_dev100_keys(paths["val_parquet"])
        if (
            fz["file_bytes"] != FROZEN_VAL_BYTES
            or len(fz["source_ids"]) != EXPECTED_DEV100_PRETEST_AUTH_KEYS
            or len(fz["variant_keys"]) != EXPECTED_DEV100_PRETEST_SB_KEYS
            or fz["duplicates"] != 0
        ):
            errors.append(
                f"dev100_problem_list_mismatch: bytes={fz['file_bytes']}, problems={len(fz['source_ids'])}, "
                f"variants={len(fz['variant_keys'])}, duplicates={fz['duplicates']}"
            )
        expected_keys = sorted(fz["all_keys"])
        try:
            author_lookup = load_locked_author_lookup(paths["author_lookup"], sorted(fz["source_ids"]))
        except T076HardStop as exc:
            errors.append(str(exc))
    except Exception as exc:
        errors.append(f"dev100_problem_list_unreadable: {type(exc).__name__}")

    pt_check = verify_frozen_pretest_ckpt(
        pt_path,
        recorded_expected_sha256=recorded_pretest_sha256,
        expected_keys=expected_keys,
    )
    errors.extend(pt_check["errors"])
    if not errors and author_lookup_out is not None:
        # Pass validated entries in memory only. Never include author content in the receipt.
        author_lookup_out.update(author_lookup)
    return {
        "ok": len(errors) == 0,
        "files": files_out,
        "pretest_ckpt": pt_check,
        "pretest_evidence": evidence,
        "author_lookup_entries": len(author_lookup),
        "computed_file_hash": False,
        "errors": errors,
    }


def print_dev100_manifest(res: Mapping[str, Any]) -> None:
    print_pretest_evidence(res["pretest_evidence"])
    pt = res["pretest_ckpt"]
    print(f"dev100_manifest_ok: {res['ok']}")
    print(f"author_lookup_entries: {res['author_lookup_entries']}")
    print(f"pretest_unique_keys: {pt.get('unique_keys', 0)}")
    print(f"pretest_line_count: {pt.get('line_count', 0)}")
    print(f"pretest_file_bytes: {pt.get('file_bytes', 0)}")
    print(f"pretest_recorded_value: {pt.get('recorded_status', STATUS_NO_RECORD)}")
    for name, info in res["files"].items():
        print(f"{name}_recorded_value: {info['recorded_status']}")
    print(f"file_hash_status: {FILE_HASH_NOT_COMPUTED}")


def print_weight_lock(res: Mapping[str, Any]) -> None:
    mk = res["model_key"]
    print(f"{mk}_shards: {res['per_shard_bytes_checked']}/{res['shard_count']}")
    print(f"{mk}_total_bytes: {res['total_shard_bytes']}")
    print(f"{mk}_revision_record: {res['revision_status']} ({res['revision_record_files']} files recorded)")
    print(f"{mk}_lfs_record: {res['recorded_lfs_status']}")
    print(f"{mk}_file_hash: {res['file_hash_status']}")
    if res.get("owner_receipt"):
        print(f"{mk}_owner_receipt: {res['owner_receipt']} (historical, not recomputed)")


XHIGH_REASONING_PREFIX = (
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
    "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
)


def probe_template_serialization(
    tokenizer: Any,
    *,
    model_key: str,
) -> dict[str, Any]:
    """Deterministic 2-turn synthetic probe of native chat_template serialization & stop tokens.

    `mismatches` is empty only when both renderings equal the locked text exactly (xhigh prefix, history
    thinking kept behind the empty think wrapper, open think prefill) and the stop tokens match.
    """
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

    head = (
        f"<|im_start|>system\n{XHIGH_REASONING_PREFIX}\n\n{SENTINEL_SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{SENTINEL_OPENING}<|im_end|>\n"
    )
    gen = "<|im_start|>assistant\n<think>\n"
    exp1 = head + gen
    exp2 = (
        head
        + f"<|im_start|>assistant\n<think>\n\n</think>\n\n{tr_turn2[1]['content']}<|im_end|>\n"
        + f"<|im_start|>user\n{tr_turn2[2]['content']}<|im_end|>\n"
        + gen
    )
    lock = MODEL_LOCK_SPECS.get(model_key, {})
    mismatches = [
        name
        for name, bad in (
            ("turn1_rendering", r1 != exp1),
            ("turn2_history_rendering", r2 != exp2),
            ("eos_token", getattr(tokenizer, "eos_token", None) != lock.get("eos_token")),
            ("pad_token", getattr(tokenizer, "pad_token", None) != lock.get("pad_token")),
        )
        if bad
    ]
    return {
        "ok": not mismatches,
        "mismatches": mismatches,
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


def verify_all_model_locks(
    *,
    qwen38_dir: Path,
    eduardo_dir: Path,
    qwen4_dir: Path,
    student_dir: Path,
    load_tokenizers: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """All four model directories + teacher tokenizer/template probes. Returns (locks, tokenizers, errors)."""
    locks: dict[str, Any] = {}
    tokenizers: dict[str, Any] = {}
    errors: list[str] = []
    for mk, d in (("qwen38_27b", qwen38_dir), ("eduardo_27b", eduardo_dir), ("student_llama8b", student_dir)):
        try:
            locks[mk] = verify_teacher_weight_lock(mk, Path(d))
        except Exception as exc:
            locks[mk] = {"ok": False, "model_key": mk, "error": str(exc)}
            errors.append(f"{mk}: {exc}")
            continue
        if mk == "student_llama8b" or not load_tokenizers:
            continue
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(d), trust_remote_code=True, local_files_only=True)
            locks[mk]["template_probe"] = verify_tokenizer_and_template(mk, Path(d), tok)
            tokenizers[mk] = tok
        except Exception as exc:
            locks[mk]["ok"] = False
            errors.append(f"{mk}_tokenizer: {exc}")
    try:
        locks["qwen4_judge"] = verify_qwen4_weight_lock_no_hash(qwen4_dir=Path(qwen4_dir))
    except Exception as exc:
        locks["qwen4_judge"] = {"ok": False, "qwen4_ok": False, "error": str(exc)}
        errors.append(f"qwen4_judge: {exc}")
    return locks, tokenizers, errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-076 pre-GPU weight, grading-pkg & manifest precheck (no file hashing)")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--qwen38-dir", default=T076_DEFAULT_MODEL_PATHS["qwen38_27b"])
    parser.add_argument("--eduardo-dir", default=T076_DEFAULT_MODEL_PATHS["eduardo_27b"])
    parser.add_argument("--qwen4-dir", default=T076_DEFAULT_MODEL_PATHS["qwen4_judge"])
    parser.add_argument("--student-dir", default=T076_DEFAULT_MODEL_PATHS["student_llama8b"])
    parser.add_argument("--pretest-ckpt", default=None)
    parser.add_argument(
        "--pretest-evidence-mode", default=None, help="REQUIRED, no default; only raw_and_report (all three checks) is accepted"
    )
    parser.add_argument("--recorded-pretest-sha256", default=None)
    parser.add_argument("--base-env-dir", default=None)
    parser.add_argument("--isolated-site-dir", default=None)
    parser.add_argument("--check-grading-packages", action="store_true")
    parser.add_argument("--verify-lfs-sha256", action="store_true", help="Disabled per 2026-12-26 decision")
    parser.add_argument("--out-json", default=f"{T076_RUN_ROOT}/stage0_precheck_receipt.json")
    args = parser.parse_args(argv)

    def refuse(status: str, msg: str) -> int:
        print(f"status: {status}")
        print("rc: 2")
        print("calls: 0")
        print("failures: 0")
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    if args.verify_lfs_sha256:
        return refuse("T076_PRECHECK_FAILED", "--verify-lfs-sha256 is disabled per owner 2026-12-26 decision.")

    if not args.check_grading_packages:
        if not is_valid_evidence_mode(args.pretest_evidence_mode):
            return refuse(
                "T076_PRETEST_EVIDENCE_MODE_NOT_SELECTED",
                "--pretest-evidence-mode is required and must be raw_and_report (all three checks; Inbox #16)",
            )
        out_p = Path(args.out_json)
        try:
            assert_output_tree(Path(args.base), out_p.parent)
        except T076HardStop as exc:
            return refuse(exc.status, str(exc))

    pkg_res = check_grading_packages(base=Path(args.base), base_env_dir=args.base_env_dir, isolated_site_dir=args.isolated_site_dir)
    if args.check_grading_packages or not pkg_res["ok"]:
        rc = 0 if pkg_res["ok"] else 2
        print(f"status: {'T076_GRADING_PACKAGES_OK' if pkg_res['ok'] else 'T076_GRADING_PACKAGES_FAILED'}")
        print(f"rc: {rc}")
        print_grading_packages(pkg_res)
        for e in pkg_res["errors"]:
            print(f"  ERROR: {e}", file=sys.stderr)
        return rc

    base = Path(args.base)
    try:
        manifest = verify_dev100_pretest_manifest(
            base_dir=base,
            evidence_mode=args.pretest_evidence_mode,
            pretest_ckpt_path=(Path(args.pretest_ckpt) if args.pretest_ckpt else None),
            recorded_pretest_sha256=args.recorded_pretest_sha256,
        )
    except Exception as exc:
        return refuse("T076_PRECHECK_FAILED", f"pretest/data: {type(exc).__name__}")
    if not manifest["ok"]:
        print_dev100_manifest(manifest)
        return refuse("T076_PRECHECK_FAILED", f"pretest/data errors: {len(manifest['errors'])}")
    locks, _toks, hard_errors = verify_all_model_locks(
        qwen38_dir=Path(args.qwen38_dir),
        eduardo_dir=Path(args.eduardo_dir),
        qwen4_dir=Path(args.qwen4_dir),
        student_dir=Path(args.student_dir),
    )

    rc = 2 if hard_errors else 0
    status = "T076_PRECHECK_FAILED" if hard_errors else "T076_PRECHECK_OK"
    receipt: dict[str, Any] = {
        "status": status,
        "rc": rc,
        "calls": 0,
        "failures": 0,
        "computed_file_hash": False,
        "storage": verify_storage_budget(data_path=base, qwen38_already_present=Path(args.qwen38_dir).exists()),
        "grading_packages": pkg_res,
        "dev100_manifest": manifest,
        "model_locks": locks,
        "hard_errors": hard_errors,
    }
    try:
        assert_output_tree(base, out_p.parent)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with atomic_text(out_p) as f:
            f.write(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    except (T076HardStop, OSError, ValueError, RuntimeError) as exc:
        return refuse("T076_PRECHECK_FAILED", f"receipt: {type(exc).__name__}")

    print(f"status: {status}")
    print(f"rc: {rc}")
    print("calls: 0")
    print("failures: 0")
    print(f"grading_packages_ok: {pkg_res['ok']}")
    print_grading_packages(pkg_res)
    print_dev100_manifest(manifest)
    for mk in ("qwen38_27b", "eduardo_27b", "student_llama8b"):
        print(f"{mk}_ok: {locks[mk]['ok']}")
        if "shard_count" in locks[mk]:
            print_weight_lock(locks[mk])
    print(f"qwen4_ok: {locks['qwen4_judge'].get('qwen4_ok', False)}")
    if hard_errors:
        print(f"hard_errors_count: {len(hard_errors)}", file=sys.stderr)
        for e in hard_errors[:20]:
            print(f"  ERROR: {e}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
