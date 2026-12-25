"""Pro 5000 read-only CPU preflight for T-084 Stage 0 (v3: strict frozen-field validation, non-zero exit on fail)."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_JUDGE_WEIGHT_DIR,
    DEFAULT_STUDENT_WEIGHT_DIR,
    DEFAULT_TEACHER_WEIGHT_DIR,
    QWEN38_27B_EXPECTED_SHARDS,
)

_DOWNLOAD_MARKER_SUFFIXES = (".incomplete", ".part", ".tmp", ".lock")
_ALLOWED_ORIGINS = {"paper_transfer", "self_generated"}
DEFAULT_EXPECTED_POOL_SIZE = 1389


def _pkg_ver(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _check_model_dir(path: Path, *, expected_shards: int | None = None) -> dict[str, Any]:
    exists = path.exists()
    if not exists:
        return {
            "path": str(path),
            "exists": False,
            "ready": False,
            "status": "MISSING",
            "resolved": None,
            "safetensors_shards": 0,
            "expected_shards": expected_shards,
        }

    resolved = str(path.resolve())
    downloading_markers = [
        p.name for p in path.iterdir()
        if any(p.name.endswith(suf) for suf in _DOWNLOAD_MARKER_SUFFIXES)
    ]
    cfg_path = path / "config.json"
    tok_cfg_path = path / "tokenizer_config.json"
    gen_cfg_path = path / "generation_config.json"
    tpl_path = path / "chat_template.jinja"
    shards = sorted(path.glob("model-*.safetensors"))
    if not shards:
        shards = sorted(path.glob("*.safetensors"))

    cfg_meta: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            c = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_meta = {
                "model_type": c.get("model_type"),
                "architectures": c.get("architectures"),
                "torch_dtype": c.get("torch_dtype") or c.get("dtype"),
                "max_position_embeddings": c.get("max_position_embeddings"),
            }
        except Exception:
            cfg_meta = {"parse_error": True}

    tpl_has_enable_thinking = None
    tpl_has_think_tag = None
    if tpl_path.exists():
        try:
            t_txt = tpl_path.read_text(encoding="utf-8")
            tpl_has_enable_thinking = "enable_thinking" in t_txt
            tpl_has_think_tag = "<think>" in t_txt
        except Exception:
            pass
    elif tok_cfg_path.exists():
        try:
            tc = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            ct = str(tc.get("chat_template") or "")
            if ct:
                tpl_has_enable_thinking = "enable_thinking" in ct
                tpl_has_think_tag = "<think>" in ct
        except Exception:
            pass

    shard_ok = True if expected_shards is None else (len(shards) == expected_shards)
    ready = (
        not downloading_markers
        and cfg_path.exists()
        and tok_cfg_path.exists()
        and shard_ok
        and len(shards) > 0
    )
    status = "DOWNLOADING_NOT_READY" if downloading_markers else ("OK" if ready else "INCOMPLETE")
    return {
        "path": str(path),
        "exists": True,
        "ready": ready,
        "status": status,
        "resolved": resolved,
        "downloading_markers": downloading_markers,
        "config_json": cfg_path.exists(),
        "generation_config_json": gen_cfg_path.exists(),
        "tokenizer_config_json": tok_cfg_path.exists(),
        "chat_template_jinja": tpl_path.exists(),
        "tpl_has_enable_thinking": tpl_has_enable_thinking,
        "tpl_has_think_tag": tpl_has_think_tag,
        "config_meta": cfg_meta,
        "safetensors_shards": len(shards),
        "expected_shards": expected_shards,
    }


def _audit_training_pool(
    base_dir: Path,
    *,
    expected_pool_size: int | None = DEFAULT_EXPECTED_POOL_SIZE,
    require_dev500_manifest: bool = True,
) -> dict[str, Any]:
    """Strict read-only audit against actual frozen T-023 fields (variant_id, origin, n_scored, n_correct_hybrid)."""
    pool_ids_path = base_dir / "runs/t061_graph_rl_v1/pool/pool_ids.jsonl"
    t023_path = base_dir / "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl"
    dev500_path = base_dir / "runs/t054_w2_inventory_v1/dev500_ids.jsonl"

    missing_required_files: list[str] = []
    if not pool_ids_path.exists():
        missing_required_files.append("pool_ids.jsonl")
    if not t023_path.exists():
        missing_required_files.append("routeA_stage2_measured.jsonl")
    if require_dev500_manifest and not dev500_path.exists():
        missing_required_files.append("dev500_ids.jsonl")

    if missing_required_files:
        return {
            "status": "UNVERIFIED",
            "ok": False,
            "missing_required_files": missing_required_files,
            "pool_ids_exists": pool_ids_path.exists(),
            "t023_measured_exists": t023_path.exists(),
            "dev500_exists": dev500_path.exists(),
        }

    pool_ids_raw: list[str] = []
    for ln in pool_ids_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        sid = obj.get("source_id") or obj.get("id") or obj.get("problem_id")
        if sid is not None and str(sid).strip():
            pool_ids_raw.append(str(sid))
    pool_ids = set(pool_ids_raw)
    pool_whitelist_duplicates = len(pool_ids_raw) - len(pool_ids)

    dev500_ids: set[str] = set()
    if dev500_path.exists():
        for ln in dev500_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            sid = obj.get("source_id") or obj.get("id")
            if sid is not None and str(sid).strip():
                dev500_ids.add(str(sid))

    seen_sources: set[str] = set()
    duplicate_sources_in_t023 = 0
    seen_variant_ids_global: dict[str, str] = {}
    missing_variant_id_variants = 0
    invalid_origin_variants = 0
    cross_source_duplicate_variants = 0
    within_source_duplicate_variants = 0
    missing_pretest_numerator_variants = 0
    missing_pretest_denom_variants = 0
    invalid_pre_denom_variants = 0
    out_of_range_pretest_variants = 0

    var_count_dist: Counter[int] = Counter()
    paper_count_dist: Counter[int] = Counter()
    selfgen_count_dist: Counter[int] = Counter()
    range_buckets: Counter[str] = Counter()
    tie_groups = 0
    author_single_available = 0
    pairable_author_plus_selfgen = 0
    triple_plus_groups = 0

    for ln in t023_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        sid = str(row.get("source_id") or "")
        if sid not in pool_ids:
            continue
        if sid in seen_sources:
            duplicate_sources_in_t023 += 1
            continue
        seen_sources.add(sid)

        variants = row.get("variants") or []
        var_count_dist[len(variants)] += 1
        seen_local_vids: set[str] = set()
        n_paper = 0
        n_self = 0
        corrects: list[int] = []
        row_valid = True

        for v in variants:
            # 1. Strict variant_id presence & dedup
            vid = v.get("variant_id")
            if vid is None or not str(vid).strip():
                missing_variant_id_variants += 1
                row_valid = False
            else:
                vstr = str(vid).strip()
                if vstr in seen_local_vids:
                    within_source_duplicate_variants += 1
                    row_valid = False
                else:
                    seen_local_vids.add(vstr)
                prev_sid = seen_variant_ids_global.get(vstr)
                if prev_sid is not None and prev_sid != sid:
                    cross_source_duplicate_variants += 1
                    row_valid = False
                else:
                    seen_variant_ids_global[vstr] = sid

            # 2. Strict origin check
            origin = str(v.get("origin") or "")
            if origin not in _ALLOWED_ORIGINS:
                invalid_origin_variants += 1
                row_valid = False
            elif origin == "paper_transfer":
                n_paper += 1
            elif origin == "self_generated":
                n_self += 1

            # 3. Strict pretest denominator (actual T-023 field `n_scored`; NEVER default to 16!)
            nd_raw = v.get("n_scored")
            if nd_raw is None:
                missing_pretest_denom_variants += 1
                row_valid = False
                nd = None
            else:
                nd = int(nd_raw)
                if nd != 16:
                    invalid_pre_denom_variants += 1
                    row_valid = False

            # 4. Strict pretest numerator `n_correct_hybrid` in [0, n_scored]
            nc_raw = v.get("n_correct_hybrid")
            if nc_raw is None:
                missing_pretest_numerator_variants += 1
                row_valid = False
            else:
                nc = int(nc_raw)
                upper = nd if nd is not None else 16
                if nc < 0 or nc > upper:
                    out_of_range_pretest_variants += 1
                    row_valid = False
                else:
                    corrects.append(nc)

        paper_count_dist[n_paper] += 1
        selfgen_count_dist[n_self] += 1
        if row_valid and n_paper >= 1:
            author_single_available += 1
        if row_valid and n_paper >= 1 and n_self >= 1:
            pairable_author_plus_selfgen += 1
        if row_valid and len(variants) >= 3:
            triple_plus_groups += 1

        if row_valid and len(corrects) >= 2:
            span = max(corrects) - min(corrects)
            if len(set(corrects)) < len(corrects):
                tie_groups += 1
            if span == 0:
                range_buckets["0"] += 1
            elif span == 1:
                range_buckets["1"] += 1
            elif span <= 3:
                range_buckets["2-3"] += 1
            elif span <= 7:
                range_buckets["4-7"] += 1
            else:
                range_buckets["8+"] += 1

    missing_sources = len(pool_ids - seen_sources)
    overlap_dev500 = len(pool_ids & dev500_ids)
    pool_size_ok = (expected_pool_size is None) or (len(pool_ids) == expected_pool_size)

    unverified_fields = (missing_pretest_denom_variants > 0) or (missing_variant_id_variants > 0)
    has_errors = (
        not pool_size_ok
        or pool_whitelist_duplicates > 0
        or duplicate_sources_in_t023 > 0
        or missing_sources > 0
        or missing_variant_id_variants > 0
        or invalid_origin_variants > 0
        or cross_source_duplicate_variants > 0
        or within_source_duplicate_variants > 0
        or missing_pretest_numerator_variants > 0
        or missing_pretest_denom_variants > 0
        or invalid_pre_denom_variants > 0
        or out_of_range_pretest_variants > 0
        or overlap_dev500 > 0
    )
    if not has_errors:
        status = "OK"
    elif unverified_fields and not (
        not pool_size_ok or duplicate_sources_in_t023 > 0 or missing_sources > 0
        or cross_source_duplicate_variants > 0 or out_of_range_pretest_variants > 0 or overlap_dev500 > 0
    ):
        status = "UNVERIFIED"
    else:
        status = "FAIL"

    return {
        "status": status,
        "ok": status == "OK",
        "expected_pool_size": expected_pool_size,
        "pool_size_ok": pool_size_ok,
        "pool_ids_unique": len(pool_ids),
        "pool_whitelist_duplicates": pool_whitelist_duplicates,
        "unique_matched_in_t023": len(seen_sources),
        "duplicate_sources_in_t023": duplicate_sources_in_t023,
        "missing_sources_in_t023": missing_sources,
        "missing_variant_id_variants": missing_variant_id_variants,
        "invalid_origin_variants": invalid_origin_variants,
        "cross_source_duplicate_variants": cross_source_duplicate_variants,
        "within_source_duplicate_variants": within_source_duplicate_variants,
        "missing_pretest_numerator_variants": missing_pretest_numerator_variants,
        "missing_pretest_denom_variants": missing_pretest_denom_variants,
        "invalid_pre_denom_variants": invalid_pre_denom_variants,
        "out_of_range_pretest_variants": out_of_range_pretest_variants,
        "overlap_dev500": overlap_dev500,
        "author_single_available": author_single_available,
        "pairable_author_plus_selfgen": pairable_author_plus_selfgen,
        "triple_plus_groups": triple_plus_groups,
        "triple_author_selection_rule": "sort paper_transfer variants by variant_id ascending, pick index 0 for single/pair; retain both for 5/6/5",
        "variant_count_dist": dict(sorted(var_count_dist.items())),
        "paper_transfer_count_dist": dict(sorted(paper_count_dist.items())),
        "self_generated_count_dist": dict(sorted(selfgen_count_dist.items())),
        "multi_variant_tie_groups": tie_groups,
        "multi_variant_pretest_span_dist": dict(sorted(range_buckets.items())),
    }


def _check_t017_history(base_dir: Path) -> dict[str, Any]:
    run_dir = base_dir / "runs/stage3_formal_20261121_144311"
    if not run_dir.exists():
        return {"exists": False}
    conv_files = list(run_dir.rglob("conversations*.jsonl"))
    step_stats = list((run_dir / "step-statistics").glob("*.json")) if (run_dir / "step-statistics").exists() else []
    return {
        "exists": True,
        "conversation_jsonl_files": len(conv_files),
        "step_statistics_files": len(step_stats),
    }


def run_preflight(
    base_dir: Path,
    *,
    teacher_model_dir: Path | None = None,
    judge_model_dir: Path | None = None,
    student_model_dir: Path | None = None,
    expected_pool_size: int | None = DEFAULT_EXPECTED_POOL_SIZE,
    require_dev500_manifest: bool = True,
) -> dict[str, Any]:
    t_dir = teacher_model_dir or Path(DEFAULT_TEACHER_WEIGHT_DIR)
    j_dir = judge_model_dir or (base_dir / "weights/Qwen3.6-27B")
    s_dir = student_model_dir or (base_dir / "weights/Meta-Llama-3.1-8B-Instruct")

    models = {
        "Qwen3.8-27B": _check_model_dir(t_dir, expected_shards=QWEN38_27B_EXPECTED_SHARDS),
        "Qwen3.6-27B": _check_model_dir(j_dir, expected_shards=15),
        "Meta-Llama-3.1-8B-Instruct": _check_model_dir(s_dir, expected_shards=4),
    }
    packages = {
        "math-verify": _pkg_ver("math-verify"),
        "latex2sympy2-extended": _pkg_ver("latex2sympy2-extended"),
        "verl": _pkg_ver("verl"),
        "vllm": _pkg_ver("vllm"),
        "torch": _pkg_ver("torch"),
        "transformers": _pkg_ver("transformers"),
    }
    graders_ok = (
        packages["math-verify"] == "0.8.0" and packages["latex2sympy2-extended"] == "1.10.2"
    )
    env_status = "OK" if graders_ok else "FAIL"
    weights_status = "OK" if all(m["ready"] for m in models.values()) else "FAIL"
    pool_audit = _audit_training_pool(
        base_dir,
        expected_pool_size=expected_pool_size,
        require_dev500_manifest=require_dev500_manifest,
    )
    pool_status = pool_audit["status"]

    data_usage = shutil.disk_usage(str(base_dir)) if base_dir.exists() else None
    shm_usage = shutil.disk_usage("/dev/shm") if Path("/dev/shm").exists() else None

    quota_line = ""
    try:
        out = subprocess.check_output(["quota", "-s"], text=True, stderr=subprocess.STDOUT)
        quota_line = " | ".join(ln.strip() for ln in out.splitlines()[-2:])
    except Exception:
        quota_line = "unavailable"

    overall_ok = (env_status == "OK") and (weights_status == "OK") and (pool_status == "OK")
    rc = 0 if overall_ok else 2
    return {
        "env_status": env_status,
        "weights_status": weights_status,
        "pool_status": pool_status,
        "overall_status": "PREFLIGHT_OK" if overall_ok else "PREFLIGHT_FAIL",
        "rc": rc,
        "models": models,
        "packages": packages,
        "graders_match_author": graders_ok,
        "disk_data_free_gib": round(data_usage.free / (1024**3), 2) if data_usage else None,
        "disk_shm_free_gib": round(shm_usage.free / (1024**3), 2) if shm_usage else None,
        "quota_summary": quota_line,
        "pool_audit": pool_audit,
        "t017_history": _check_t017_history(base_dir),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-084 Stage 0 Pro 5000 read-only CPU preflight (v3)")
    parser.add_argument("--base", default="/data/users/zhujie/bzhang/a_group_pro5000")
    parser.add_argument("--teacher-model-dir", default=DEFAULT_TEACHER_WEIGHT_DIR)
    parser.add_argument("--judge-model-dir", default=DEFAULT_JUDGE_WEIGHT_DIR)
    parser.add_argument("--student-model-dir", default=DEFAULT_STUDENT_WEIGHT_DIR)
    parser.add_argument("--expected-pool-size", type=int, default=DEFAULT_EXPECTED_POOL_SIZE)
    args = parser.parse_args(argv)
    res = run_preflight(
        Path(args.base),
        teacher_model_dir=Path(args.teacher_model_dir),
        judge_model_dir=Path(args.judge_model_dir),
        student_model_dir=Path(args.student_model_dir),
        expected_pool_size=args.expected_pool_size,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"status: {res['overall_status']}")
    print(f"rc: {res['rc']}")
    print("calls: 0")
    print("failures: 0")
    print(f"env_status: {res['env_status']}")
    print(f"weights_status: {res['weights_status']}")
    print(f"pool_status: {res['pool_status']}")
    print(f"qwen38_27b_ready: {res['models']['Qwen3.8-27B']['ready']}")
    return int(res["rc"])


if __name__ == "__main__":
    sys.exit(main())
