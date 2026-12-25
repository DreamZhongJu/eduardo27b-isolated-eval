"""Pro 5000 read-only CPU preflight for T-084 Stage 0 (summary numbers ONLY; zero text output)."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any


def _pkg_ver(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _check_model_dir(path: Path) -> dict[str, Any]:
    exists = path.exists()
    resolved = str(path.resolve()) if exists else None
    cfg_exists = (path / "config.json").exists() if exists else False
    tpl_exists = (path / "chat_template.jinja").exists() if exists else False
    tok_cfg = (path / "tokenizer_config.json").exists() if exists else False
    shards = len(list(path.glob("*.safetensors"))) if exists else 0
    return {
        "path": str(path),
        "exists": exists,
        "resolved": resolved,
        "config_json": cfg_exists,
        "tokenizer_config_json": tok_cfg,
        "chat_template_jinja": tpl_exists,
        "safetensors_shards": shards,
    }


def _audit_training_pool(base_dir: Path) -> dict[str, Any]:
    """Read-only summary of T-061 1,389 pool_ids joined with T-023 measured variants (ZERO text printed)."""
    pool_ids_path = base_dir / "runs/t061_graph_rl_v1/pool/pool_ids.jsonl"
    t023_path = base_dir / "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl"
    dev500_path = base_dir / "runs/t054_w2_inventory_v1/dev500_ids.jsonl"
    if not pool_ids_path.exists() or not t023_path.exists():
        return {
            "ok": False,
            "pool_ids_exists": pool_ids_path.exists(),
            "t023_measured_exists": t023_path.exists(),
        }

    pool_ids: set[str] = set()
    for ln in pool_ids_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        sid = obj.get("source_id") or obj.get("id") or obj.get("problem_id")
        if sid is not None:
            pool_ids.add(str(sid))

    dev500_ids: set[str] = set()
    if dev500_path.exists():
        for ln in dev500_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            sid = obj.get("source_id") or obj.get("id")
            if sid is not None:
                dev500_ids.add(str(sid))

    # Join with T-023 measured jsonl (read only metadata fields: source_id, origin, n_correct_hybrid/p_new)
    var_count_dist: Counter[int] = Counter()
    paper_count_dist: Counter[int] = Counter()
    selfgen_count_dist: Counter[int] = Counter()
    range_buckets: Counter[str] = Counter()
    tie_groups = 0
    matched_sources = 0
    pairable_author_plus_selfgen = 0
    triple_plus_groups = 0
    author_single_available = 0

    for ln in t023_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        sid = str(row.get("source_id") or "")
        if sid not in pool_ids:
            continue
        matched_sources += 1
        variants = row.get("variants") or []
        n_var = len(variants)
        var_count_dist[n_var] += 1

        n_paper = 0
        n_self = 0
        corrects: list[int] = []
        for v in variants:
            origin = str(v.get("origin") or v.get("source_type") or "")
            if origin == "paper_transfer":
                n_paper += 1
            elif origin == "self_generated":
                n_self += 1
            nc = v.get("n_correct_hybrid")
            if nc is not None:
                corrects.append(int(nc))

        paper_count_dist[n_paper] += 1
        selfgen_count_dist[n_self] += 1
        if n_paper >= 1:
            author_single_available += 1
        if n_paper >= 1 and n_self >= 1:
            pairable_author_plus_selfgen += 1
        if n_var >= 3:
            triple_plus_groups += 1

        if len(corrects) >= 2:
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

    return {
        "ok": True,
        "pool_ids_count": len(pool_ids),
        "matched_in_t023": matched_sources,
        "overlap_dev500": len(pool_ids & dev500_ids),
        "author_single_available": author_single_available,
        "pairable_author_plus_selfgen": pairable_author_plus_selfgen,
        "triple_plus_groups": triple_plus_groups,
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


def run_preflight(base_dir: Path) -> dict[str, Any]:
    weights_dir = base_dir / "weights"
    models = {
        "Qwen3.8-27B": _check_model_dir(weights_dir / "Qwen3.8-27B"),
        "Qwen3.6-27B": _check_model_dir(weights_dir / "Qwen3.6-27B"),
        "Meta-Llama-3.1-8B-Instruct": _check_model_dir(weights_dir / "Meta-Llama-3.1-8B-Instruct"),
    }
    packages = {
        "math-verify": _pkg_ver("math-verify"),
        "latex2sympy2-extended": _pkg_ver("latex2sympy2-extended"),
        "verl": _pkg_ver("verl"),
        "vllm": _pkg_ver("vllm"),
        "torch": _pkg_ver("torch"),
    }
    data_usage = shutil.disk_usage(str(base_dir)) if base_dir.exists() else None
    shm_usage = shutil.disk_usage("/dev/shm") if Path("/dev/shm").exists() else None

    quota_line = ""
    try:
        out = subprocess.check_output(["quota", "-s"], text=True, stderr=subprocess.STDOUT)
        quota_line = " | ".join(ln.strip() for ln in out.splitlines()[-2:])
    except Exception:
        quota_line = "unavailable"

    return {
        "models": models,
        "packages": packages,
        "graders_match_author": (
            packages["math-verify"] == "0.8.0" and packages["latex2sympy2-extended"] == "1.10.2"
        ),
        "disk_data_free_gib": round(data_usage.free / (1024**3), 2) if data_usage else None,
        "disk_shm_free_gib": round(shm_usage.free / (1024**3), 2) if shm_usage else None,
        "quota_summary": quota_line,
        "pool_audit": _audit_training_pool(base_dir),
        "t017_history": _check_t017_history(base_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T-084 Stage 0 Pro 5000 read-only CPU preflight")
    parser.add_argument("--base", default="/data/users/zhujie/bzhang/a_group_pro5000")
    args = parser.parse_args()
    res = run_preflight(Path(args.base))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    q38_ok = res["models"]["Qwen3.8-27B"]["exists"]
    print(f"status: {'PREFLIGHT_OK' if res['graders_match_author'] else 'PREFLIGHT_CHECK_NEEDED'}")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"qwen38_27b_present: {q38_ok}")


if __name__ == "__main__":
    main()
