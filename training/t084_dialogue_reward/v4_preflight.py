"""T-084 v4 read-only CPU preflight for Qwen3.8-27B teacher, Qwen4-35B-A3B judge, and Llama-3.1-8B student.

Key v4 changes per Task Card v4 & Inbox #13:
- Judge defaults to $BASE/weights/Qwen4-35B-A3B (accepts symlink per Worker Guide #25;
  NEVER asserts realpath under /dev/shm).
- Shard verification dynamically reads model.safetensors.index.json weight_map
  (removes v3's hardcoded 15-shard assumption for Qwen3.6-27B).
- Strictly rejects wrong models (e.g. dense 27B or Llama in Qwen4 slot), broken symlinks,
  missing/empty shards, and mismatched math-verify / latex2sympy2-extended versions.
- Does NOT re-run the already-verified 1,389 / 1,080 dataset overlap audit.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .v4_config import (
    DEFAULT_BASE_DIR,
    DEFAULT_JUDGE_WEIGHT_DIR,
    DEFAULT_STUDENT_WEIGHT_DIR,
    DEFAULT_TEACHER_WEIGHT_DIR,
    PROTOCOL_LABEL,
    REQUIRED_LATEX2SYMPY2_EXTENDED_VERSION,
    REQUIRED_MATH_VERIFY_VERSION,
    get_grader_package_versions,
)

_DOWNLOAD_SUFFIXES = (".incomplete", ".part", ".download", ".tmp")


def _extract_dtype(cfg: dict[str, Any]) -> str | None:
    val = (
        cfg.get("torch_dtype")
        or cfg.get("dtype")
        or (cfg.get("text_config") or {}).get("torch_dtype")
        or (cfg.get("text_config") or {}).get("dtype")
    )
    return str(val).lower() if val is not None else None


def _check_role_identity(role: str, model_dir: Path, resolved: Path, cfg: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate that config.json + directory metadata match the required role model."""
    model_type = str(cfg.get("model_type") or "").lower()
    text_cfg = cfg.get("text_config") or {}
    text_model_type = str(text_cfg.get("model_type") or "").lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    archs_low = [a.lower() for a in archs]
    num_experts = (
        cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or text_cfg.get("num_experts")
        or text_cfg.get("num_local_experts")
        or 0
    )
    names_low = f"{model_dir.name.lower()} {resolved.name.lower()}"

    if role == "judge":
        # Must be Qwen4-35B-A3B (MoE / qwen4); strictly forbid 27B dense or Llama.
        for bad in ("qwen3.6", "qwen3_6", "qwen3.8", "qwen3_8", "27b", "llama"):
            if bad in names_low:
                return False, f"wrong_model_name_for_qwen4_judge:{bad}"
        if "llama" in model_type or any("llama" in a for a in archs_low):
            return False, f"wrong_model_type_for_qwen4_judge:{model_type}"
        is_qwen = (
            "qwen" in model_type
            or "qwen" in text_model_type
            or any("qwen" in a for a in archs_low)
        )
        is_qwen4_or_moe = (
            "qwen4" in model_type
            or "qwen4" in text_model_type
            or "moe" in model_type
            or "moe" in text_model_type
            or any(("qwen4" in a or "moe" in a) for a in archs_low)
            or (isinstance(num_experts, int) and num_experts > 1)
        )
        if not (is_qwen and is_qwen4_or_moe):
            return (
                False,
                f"wrong_model_architecture_for_qwen4_judge:model_type={model_type!r},text_model_type={text_model_type!r},archs={archs!r},num_experts={num_experts!r}",
            )
        return True, None

    if role == "teacher":
        for bad in ("qwen3.6", "qwen3_6", "qwen4", "llama", "eduardo-27b", "4b"):
            if bad in names_low:
                return False, f"wrong_model_name_for_qwen38_teacher:{bad}"
        if "llama" in model_type or any("llama" in a for a in archs_low):
            return False, f"wrong_model_type_for_qwen38_teacher:{model_type}"
        if "moe" in model_type or (isinstance(num_experts, int) and num_experts > 1):
            return False, f"unexpected_moe_for_qwen38_teacher:model_type={model_type!r}"
        is_qwen = (
            "qwen" in model_type
            or "qwen" in text_model_type
            or any("qwen" in a for a in archs_low)
        )
        if not is_qwen:
            return False, f"wrong_model_architecture_for_qwen38_teacher:model_type={model_type!r},archs={archs!r}"
        return True, None

    if role == "student":
        if "llama" not in model_type and not any("llama" in a for a in archs_low):
            return False, f"wrong_model_architecture_for_llama_student:model_type={model_type!r},archs={archs!r}"
        return True, None

    raise ValueError(f"Unknown role: {role!r}")


def inspect_model_dir_v4(
    role: str,
    model_dir: Path,
    *,
    fallback_expected_shards: int | None = None,
) -> dict[str, Any]:
    """Read-only verification of model dir, symlink health, config identity, bf16 dtype, and index shards."""
    p = Path(model_dir)
    is_symlink = p.is_symlink()
    if is_symlink and not p.exists():
        return {
            "role": role,
            "path": str(p),
            "is_symlink": True,
            "exists": False,
            "ready": False,
            "status": "BROKEN_SYMLINK",
            "reason": f"broken_symlink:{p}",
            "resolved": None,
        }
    if not p.exists() or not p.is_dir():
        return {
            "role": role,
            "path": str(p),
            "is_symlink": is_symlink,
            "exists": False,
            "ready": False,
            "status": "MISSING",
            "reason": f"missing_dir:{p}",
            "resolved": None,
        }

    resolved = p.resolve()
    downloading_markers = sorted(
        f.name
        for f in resolved.iterdir()
        if f.is_file() and f.name.lower().endswith(_DOWNLOAD_SUFFIXES)
    )

    cfg_path = resolved / "config.json"
    tok_cfg_path = resolved / "tokenizer_config.json"
    idx_path = resolved / "model.safetensors.index.json"
    gen_cfg_path = resolved / "generation_config.json"
    tpl_path = resolved / "chat_template.jinja"

    if not cfg_path.is_file():
        return {
            "role": role,
            "path": str(p),
            "is_symlink": is_symlink,
            "exists": True,
            "ready": False,
            "status": "INCOMPLETE",
            "reason": "missing_config_json",
            "resolved": str(resolved),
        }

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "role": role,
            "path": str(p),
            "is_symlink": is_symlink,
            "exists": True,
            "ready": False,
            "status": "INVALID_CONFIG",
            "reason": f"invalid_config_json:{exc}",
            "resolved": str(resolved),
        }

    identity_ok, identity_err = _check_role_identity(role, p, resolved, cfg)
    dtype = _extract_dtype(cfg)
    dtype_ok = (dtype == "bfloat16") if dtype is not None else True

    # Shard verification: ALWAYS prefer model.safetensors.index.json weight_map
    missing_shards: list[str] = []
    empty_shards: list[str] = []
    index_used = False
    if idx_path.is_file():
        index_used = True
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx_obj.get("weight_map") or {}
        expected_shard_names = sorted(set(wmap.values()))
        expected_shards = len(expected_shard_names)
        present_shards = 0
        for sname in expected_shard_names:
            sp = resolved / sname
            if not sp.is_file():
                missing_shards.append(sname)
            elif sp.stat().st_size <= 0:
                empty_shards.append(sname)
            else:
                present_shards += 1
    else:
        found = sorted(f for f in resolved.glob("*.safetensors") if f.is_file())
        empty_shards = [f.name for f in found if f.stat().st_size <= 0]
        present_shards = len(found) - len(empty_shards)
        expected_shards = fallback_expected_shards

    shards_ok = (
        present_shards > 0
        and not missing_shards
        and not empty_shards
        and (expected_shards is None or present_shards == expected_shards)
    )

    tpl_has_enable_thinking = False
    tpl_has_think_tag = False
    if tpl_path.is_file():
        tpl_txt = tpl_path.read_text(encoding="utf-8", errors="ignore")
        tpl_has_enable_thinking = "enable_thinking" in tpl_txt
        tpl_has_think_tag = "<think>" in tpl_txt
    elif tok_cfg_path.is_file():
        try:
            tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            ct = str(tcfg.get("chat_template") or "")
            tpl_has_enable_thinking = "enable_thinking" in ct
            tpl_has_think_tag = "<think>" in ct
        except Exception:
            pass

    reasons: list[str] = []
    if downloading_markers:
        reasons.append(f"downloading_markers:{downloading_markers}")
    if not tok_cfg_path.is_file():
        reasons.append("missing_tokenizer_config_json")
    if not identity_ok and identity_err:
        reasons.append(identity_err)
    if not dtype_ok:
        reasons.append(f"dtype_mismatch:{dtype!r}")
    if missing_shards:
        reasons.append(f"missing_shards:{len(missing_shards)}")
    if empty_shards:
        reasons.append(f"empty_shards:{len(empty_shards)}")
    if expected_shards is not None and present_shards != expected_shards:
        reasons.append(f"shard_count_mismatch:{present_shards}/{expected_shards}")
    if present_shards == 0:
        reasons.append("no_safetensors_shards")

    ready = (
        not downloading_markers
        and tok_cfg_path.is_file()
        and identity_ok
        and dtype_ok
        and shards_ok
    )
    if downloading_markers:
        status = "DOWNLOADING_NOT_READY"
    elif not identity_ok:
        status = "WRONG_MODEL"
    elif not dtype_ok:
        status = "WRONG_DTYPE"
    elif ready:
        status = "OK"
    else:
        status = "INCOMPLETE"

    return {
        "role": role,
        "path": str(p),
        "is_symlink": is_symlink,
        "exists": True,
        "ready": ready,
        "status": status,
        "reasons": reasons,
        "resolved": str(resolved),
        "downloading_markers": downloading_markers,
        "config_json": True,
        "tokenizer_config_json": tok_cfg_path.is_file(),
        "generation_config_json": gen_cfg_path.is_file(),
        "index_json": index_used,
        "chat_template_jinja": tpl_path.is_file(),
        "tpl_has_enable_thinking": tpl_has_enable_thinking,
        "tpl_has_think_tag": tpl_has_think_tag,
        "dtype": dtype,
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "safetensors_shards_present": present_shards,
        "safetensors_shards_expected": expected_shards,
        "missing_shards": missing_shards,
        "empty_shards": empty_shards,
    }


def run_v4_preflight(
    base_dir: Path,
    *,
    teacher_model_dir: Path | None = None,
    judge_model_dir: Path | None = None,
    student_model_dir: Path | None = None,
) -> dict[str, Any]:
    """Run read-only v4 CPU preflight (Qwen3.8-27B + Qwen4-35B-A3B + Llama-3.1-8B + graders)."""
    t_dir = teacher_model_dir or Path(DEFAULT_TEACHER_WEIGHT_DIR)
    j_dir = judge_model_dir or (base_dir / "weights" / "Qwen4-35B-A3B")
    s_dir = student_model_dir or (base_dir / "weights" / "Meta-Llama-3.1-8B-Instruct")

    models = {
        "Qwen3.8-27B": inspect_model_dir_v4("teacher", t_dir, fallback_expected_shards=18),
        "Qwen4-35B-A3B": inspect_model_dir_v4("judge", j_dir, fallback_expected_shards=None),
        "Meta-Llama-3.1-8B-Instruct": inspect_model_dir_v4("student", s_dir, fallback_expected_shards=4),
    }

    packages = get_grader_package_versions()
    graders_ok = (
        packages["math-verify"] == REQUIRED_MATH_VERIFY_VERSION
        and packages["latex2sympy2-extended"] == REQUIRED_LATEX2SYMPY2_EXTENDED_VERSION
    )
    env_status = "OK" if graders_ok else "FAIL"
    weights_status = "OK" if all(m["ready"] for m in models.values()) else "FAIL"

    data_usage = shutil.disk_usage(str(base_dir)) if base_dir.exists() else None
    shm_usage = shutil.disk_usage("/dev/shm") if Path("/dev/shm").exists() else None
    quota_line = ""
    try:
        out = subprocess.check_output(["quota", "-s"], text=True, stderr=subprocess.STDOUT)
        quota_line = " | ".join(ln.strip() for ln in out.splitlines()[-2:])
    except Exception:
        quota_line = "unavailable"

    overall_ok = (env_status == "OK") and (weights_status == "OK")
    return {
        "protocol_label": PROTOCOL_LABEL,
        "env_status": env_status,
        "weights_status": weights_status,
        "pool_status": "SKIPPED_ALREADY_VERIFIED_1389_1080",
        "overall_status": "V4_PREFLIGHT_OK" if overall_ok else "V4_PREFLIGHT_FAIL",
        "rc": 0 if overall_ok else 2,
        "models": models,
        "packages": packages,
        "graders_match_author": graders_ok,
        "disk_data_free_gib": round(data_usage.free / (1024**3), 2) if data_usage else None,
        "disk_shm_free_gib": round(shm_usage.free / (1024**3), 2) if shm_usage else None,
        "quota_summary": quota_line,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-084 v4 Stage 0 read-only CPU preflight")
    parser.add_argument("--base", default=DEFAULT_BASE_DIR)
    parser.add_argument("--teacher-model-dir", default=DEFAULT_TEACHER_WEIGHT_DIR)
    parser.add_argument("--judge-model-dir", default=DEFAULT_JUDGE_WEIGHT_DIR)
    parser.add_argument("--student-model-dir", default=DEFAULT_STUDENT_WEIGHT_DIR)
    args = parser.parse_args(argv)
    res = run_v4_preflight(
        Path(args.base),
        teacher_model_dir=Path(args.teacher_model_dir),
        judge_model_dir=Path(args.judge_model_dir),
        student_model_dir=Path(args.student_model_dir),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"status: {res['overall_status']}")
    print(f"rc: {res['rc']}")
    print("calls: 0")
    print("failures: 0")
    print(f"env_status: {res['env_status']}")
    print(f"weights_status: {res['weights_status']}")
    return int(res["rc"])


if __name__ == "__main__":
    sys.exit(main())
