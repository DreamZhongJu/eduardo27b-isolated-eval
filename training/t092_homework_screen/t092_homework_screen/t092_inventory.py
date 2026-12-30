"""Read-only Pro 5000 / local synthetic deep inventory for J-001 (org T-092).

Strictly read-only:
- Zero GPU allocation, zero model loading.
- Zero test-set access (hard-rejects forbidden tokens + symlink resolve).
- Zero student score reads or logging (missing `extra_info` raises; NEVER falls back to all columns!).
- Zero raw problem/solution text printed or written to summary.
- Zero file hashing (md5/sha256) or byte-by-byte verification.
- Missing `verified` field NEVER counts as verified (must be explicit bool True).
- Any `load_error` produces `status: T092_INVENTORY_FAILED`, `rc: 1`, `failures >= 1`.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_core import (
    EXPECTED_GRADING_VERSIONS,
    GPU_IDLE_MAX_MEM_MIB,
    OPTIONAL_FAST_IMPORTS,
    REQUIRED_FAST_IMPORTS,
    REQUIRED_QWEN4_IMPORTS,
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    is_answer_only_solution,
    parse_variants_field,
    read_jsonl,
)

ESTIMATED_J001_WRITE_MB = 50


def _file_meta(path: Path) -> Dict[str, Any]:
    assert_not_test_path(path)
    if not path.exists():
        return {"exists": False, "readable": False, "kind": "missing", "bytes": 0, "items": 0}
    readable = os.access(str(path), os.R_OK)
    if path.is_dir():
        try:
            items = len(list(path.iterdir())) if readable else 0
        except OSError:
            items = -1
        return {"exists": True, "readable": readable, "kind": "dir", "bytes": 0, "items": items}
    try:
        size = int(path.stat().st_size)
    except OSError:
        size = -1
    return {"exists": True, "readable": readable, "kind": "file", "bytes": size, "items": 1}


def _check_gpu_idle() -> Dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {"available": False, "total_gpus": 0, "idle_gpus": [], "compute_apps": -1}
    try:
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
    except Exception:
        return {"available": False, "total_gpus": 0, "idle_gpus": [], "compute_apps": -1}

    busy_uuids: Set[str] = set()
    app_lines = [ln.strip() for ln in apps_out.splitlines() if ln.strip()]
    for ln in app_lines:
        parts = [p.strip() for p in ln.split(",")]
        if parts and parts[0]:
            busy_uuids.add(parts[0])
    rows = []
    idle: List[int] = []
    for ln in gpu_out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            uuid = parts[1]
            used_mib = int(float(parts[2]))
            total_mib = int(float(parts[3]))
        except ValueError:
            continue
        rows.append({"idx": idx, "used_mib": used_mib, "total_mib": total_mib})
        if used_mib < GPU_IDLE_MAX_MEM_MIB and uuid not in busy_uuids:
            idle.append(idx)
    return {
        "available": True,
        "total_gpus": len(rows),
        "idle_gpus": idle,
        "compute_apps": len(app_lines),
    }


def _parse_size_gib(tok: str) -> Optional[float]:
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?)(?:i?B)?\*?$", tok.strip(), re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "T":
        return val * 1024.0
    if unit == "G":
        return val
    if unit == "M":
        return val / 1024.0
    if unit == "K":
        return val / (1024.0 ** 2)
    return val / (1024.0 ** 3)


def parse_quota_net_free_gib(quota_text: str) -> Dict[str, Any]:
    """Parse `quota -s` for /data filesystem soft/hard net remaining GiB."""
    for ln in quota_text.splitlines():
        parts = ln.strip().split()
        if len(parts) >= 4 and ("nvme" in parts[0] or "data" in parts[0] or parts[0].startswith("/")):
            used = _parse_size_gib(parts[1])
            soft = _parse_size_gib(parts[2])
            hard = _parse_size_gib(parts[3])
            if used is not None and soft is not None and hard is not None:
                soft_free = round(soft - used, 2) if soft > 0 else None
                hard_free = round(hard - used, 2) if hard > 0 else None
                return {
                    "parsed": True,
                    "device": parts[0],
                    "used_gib": round(used, 2),
                    "soft_limit_gib": round(soft, 2),
                    "hard_limit_gib": round(hard, 2),
                    "soft_net_free_gib": soft_free,
                    "hard_net_free_gib": hard_free,
                    "under_15gib_soft_warn": (soft_free is not None and soft_free < 15.0),
                }
    return {"parsed": False, "soft_net_free_gib": None, "hard_net_free_gib": None, "under_15gib_soft_warn": None}


def _check_disk(paths: Sequence[str] = ("/data", "/dev/shm")) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for p in paths:
        if os.path.exists(p):
            usage = shutil.disk_usage(p)
            out[p] = {
                "total_gib": round(usage.total / (1024 ** 3), 2),
                "free_gib": round(usage.free / (1024 ** 3), 2),
            }
        else:
            out[p] = {"exists": False}
    quota_raw = ""
    if shutil.which("quota") is not None:
        try:
            quota_raw = subprocess.check_output(["quota", "-s"], stderr=subprocess.DEVNULL, text=True, timeout=10)
        except Exception:
            quota_raw = ""
    df_dev = None
    if shutil.which("df") is not None:
        try:
            df_out = subprocess.check_output(["df", "-P", "/data"], stderr=subprocess.DEVNULL, text=True, timeout=10)
            lines = [ln.strip() for ln in df_out.splitlines() if ln.strip()]
            if len(lines) >= 2:
                df_dev = lines[-1].split()[0]
        except Exception:
            df_dev = None
    qp = parse_quota_net_free_gib(quota_raw) if quota_raw else {"parsed": False}
    qp["data_df_device"] = df_dev
    qp["device_match_data"] = bool(qp.get("parsed") and df_dev and qp.get("device") == df_dev)
    out["quota_parsed"] = qp
    out["estimated_j001_write_mb"] = ESTIMATED_J001_WRITE_MB
    return out


def collect_package_versions(target_packages: Optional[Sequence[str]] = None) -> Dict[str, Optional[str]]:
    pkgs = list(
        target_packages
        or (
            "torch",
            "vllm",
            "transformers",
            "peft",
            "verl",
            "pyarrow",
            "math-verify",
            "latex2sympy2-extended",
            "latex2sympy2",
        )
    )
    installed: Dict[str, str] = {}
    for dist in importlib_metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            installed[name.lower().replace("_", "-")] = dist.version
    return {p: installed.get(p.lower().replace("_", "-")) for p in pkgs}


def _check_real_imports(modules: Sequence[str], *, py_exe: Optional[Path] = None) -> Dict[str, str]:
    """Actually import modules to verify availability (without loading GPU models)."""
    if py_exe is not None:
        if not py_exe.exists() or not os.access(str(py_exe), os.X_OK):
            return {m: "python_missing" for m in modules}
        code = (
            "import importlib,json;res={};"
            f"mods={list(modules)!r}\n"
            "for mn in mods:\n"
            " try: importlib.import_module(mn); res[mn]='ok'\n"
            " except Exception as e: res[mn]=type(e).__name__\n"
            "print(json.dumps(res))"
        )
        try:
            out = subprocess.check_output(
                [str(py_exe), "-B", "-c", code],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=30,
            )
            return dict(json.loads(out.strip()))
        except Exception as exc:
            return {m: f"probe_err:{type(exc).__name__}" for m in modules}
    import importlib

    res: Dict[str, str] = {}
    for mn in modules:
        try:
            importlib.import_module(mn)
            res[mn] = "ok"
        except Exception as exc:
            res[mn] = type(exc).__name__
    return res


def _probe_other_env_versions(py_exe: Path, pkgs: Sequence[str]) -> Dict[str, Any]:
    if not py_exe.exists() or not os.access(str(py_exe), os.X_OK):
        return {"exists": False, "versions": {}}
    code = (
        "import importlib.metadata as m,json;"
        "s={d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions() if d.metadata.get('Name')};"
        f"print(json.dumps({{k:s.get(k) for k in {list(pkgs)!r}}}))"
    )
    try:
        out = subprocess.check_output([str(py_exe), "-B", "-c", code], stderr=subprocess.DEVNULL, text=True, timeout=15)
        return {"exists": True, "versions": json.loads(out.strip())}
    except Exception as exc:
        return {"exists": True, "error": type(exc).__name__, "versions": {}}


def _extract_safe_rows(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    """Load parquet or jsonl rows strictly from allowed fields (NEVER falls back to all parquet columns!)."""
    assert_not_test_path(path)
    if not path.exists():
        return [], 0
    suffix = path.suffix.lower()
    raw_rows: List[Mapping[str, Any]] = []
    if suffix == ".parquet":
        import pyarrow.parquet as pq  # imported lazily for stdlib-only environments

        schema_names = pq.read_schema(str(path)).names
        if "extra_info" not in schema_names:
            raise ValueError("missing_extra_info_column_in_parquet")
        tbl = pq.read_table(str(path), columns=["extra_info"])
        pylist = tbl.to_pylist()
        for item in pylist:
            ei = item.get("extra_info") if isinstance(item, Mapping) else None
            if isinstance(ei, str):
                ei = json.loads(ei)
            if not isinstance(ei, Mapping):
                raise ValueError("extra_info_row_not_mapping")
            raw_rows.append(ei)
    elif suffix in (".jsonl", ".ndjson"):
        raw_rows = read_jsonl(path)
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            raw_rows = [r for r in data if isinstance(r, Mapping)]
        elif isinstance(data, Mapping):
            raw_rows = [{"source_id": str(k), **v} for k, v in data.items() if isinstance(v, Mapping)]
    else:
        raise ValueError(f"unsupported_table_format:{suffix}")

    safe: List[Dict[str, Any]] = []
    for r in raw_rows:
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid:
            continue
        variants = parse_variants_field(r.get("variants"))
        safe_vars = []
        for v in variants:
            sol = v.get("solution") or v.get("ref_solution") or ""
            ans = v.get("answer")
            safe_vars.append(
                {
                    "variant_id": str(v.get("variant_id") or ""),
                    "has_problem": bool(str(v.get("problem") or "").strip()),
                    "has_answer": ans is not None and str(ans).strip() != "",
                    "has_complete_sol": bool(str(sol).strip()) and not is_answer_only_solution(sol, ans),
                    "has_answer_only_sol": bool(str(sol).strip()) and is_answer_only_solution(sol, ans),
                    "origin_raw": str(v.get("origin") or v.get("source") or ""),
                }
            )
        ref_sol = r.get("ref_solution") or r.get("solution") or ""
        ans = r.get("answer") or r.get("source_answer")
        safe.append(
            {
                "source_id": sid,
                "has_problem": bool(str(r.get("problem") or r.get("source_problem") or "").strip()),
                "has_answer": ans is not None and str(ans).strip() != "",
                "has_complete_sol": bool(str(ref_sol).strip()) and not is_answer_only_solution(ref_sol, ans),
                "variants": safe_vars,
            }
        )
    return safe, len(raw_rows)


def _inspect_ref_solutions_jsonl(path: Path) -> Tuple[Dict[str, Any], Set[str]]:
    """Inspect ref-solutions JSONL strictly requiring explicit `verified is True`."""
    assert_not_test_path(path)
    if not path.exists() or not os.access(str(path), os.R_OK):
        return {
            "exists": False,
            "rows": 0,
            "verified_true_rows": 0,
            "verified_false_rows": 0,
            "missing_verified_rows": 0,
            "verified_complete_sids": 0,
            "answer_only_rows": 0,
        }, set()
    rows = read_jsonl(path)
    verified_complete: Set[str] = set()
    answer_only = 0
    verified_true = 0
    verified_false = 0
    missing_verified = 0
    for r in rows:
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid:
            continue
        payload = r.get("_solution_payload") if isinstance(r.get("_solution_payload"), Mapping) else {}
        sol = r.get("ref_solution") or payload.get("ground_truth_solution") or r.get("selected_solution") or r.get("solution") or ""
        ans = r.get("source_answer") or r.get("answer")
        if "verified" not in r or r.get("verified") is None:
            missing_verified += 1
            ver = False
        elif r.get("verified") is True:
            verified_true += 1
            ver = True
        else:
            verified_false += 1
            ver = False
        if ver and str(sol).strip():
            if is_answer_only_solution(sol, ans):
                answer_only += 1
            else:
                verified_complete.add(sid)
    return {
        "exists": True,
        "rows": len(rows),
        "verified_true_rows": verified_true,
        "verified_false_rows": verified_false,
        "missing_verified_rows": missing_verified,
        "verified_complete_sids": len(verified_complete),
        "answer_only_rows": answer_only,
    }, verified_complete


def run_inventory(
    *,
    base_dir: Optional[Path] = None,
    shm_dir: Optional[Path] = None,
    train_path: Optional[Path] = None,
    val_path: Optional[Path] = None,
    t065_ref_path: Optional[Path] = None,
    dev_ref_path: Optional[Path] = None,
    author_lookup_path: Optional[Path] = None,
    t023_measured_path: Optional[Path] = None,
    dev500_ids_path: Optional[Path] = None,
    check_imports: bool = False,
) -> Dict[str, Any]:
    """Run safe 0-GPU read-only inventory returning counts-only dict."""
    base = base_dir or Path("/data/users/zhujie/bzhang/a_group_pro5000")
    shm = shm_dir or Path("/dev/shm/zhujie_a_group")

    train_candidates = (
        base / "data" / "routeA2_t035" / "train.parquet",
        base / "runs" / "t061_graph_rl_v1" / "data" / "train.parquet",
        base / "data" / "routeA_t026" / "train.parquet",
    )
    train_candidates_meta = {str(p): _file_meta(p)["exists"] for p in train_candidates}
    if train_path is None:
        train_path = next((c for c in train_candidates if c.exists()), train_candidates[0])
    val_path = val_path or (base / "data" / "routeA_t026" / "val.parquet")
    t065_ref_path = t065_ref_path or (base / "runs" / "t065_explainer_rl_v1" / "selfsolve" / "ref_solutions_300.jsonl")
    dev_ref_path = dev_ref_path or (base / "runs" / "t042_smoke_run2" / "selfsolve" / "ref_solutions.jsonl")
    author_lookup_path = author_lookup_path or (base / "runs" / "t042_method_split_dev94" / "author_transfer_lookup.json")
    t023_measured_path = t023_measured_path or (base / "runs" / "t023_stage2_20261125_163319" / "routeA_stage2_measured.jsonl")
    dev500_ids_path = dev500_ids_path or (base / "runs" / "t054_w2_inventory_v1" / "dev500_ids.jsonl")

    for p in (base, shm, train_path, val_path, t065_ref_path, dev_ref_path, author_lookup_path, t023_measured_path, dev500_ids_path):
        assert_not_test_path(p)

    qwen4_py = base / "envs" / "vllm-qwen4" / "bin" / "python"
    interfaces = {
        "vllm_qwen4_py": _file_meta(qwen4_py),
        "pro5000_fast_py": _file_meta(base / "envs" / "pro5000-fast" / "bin" / "python"),
        "qwen4_weights": _file_meta(base / "weights" / "Qwen4-35B-A3B"),
        "qwen36_weights": _file_meta(base / "weights" / "Qwen3.6-27B"),
        "llama8b_weights": _file_meta(base / "weights" / "Meta-Llama-3.1-8B-Instruct"),
        "t065_explanations_dir": _file_meta(base / "runs" / "t065_explainer_rl_v1" / "explanations"),
        "t065_posttest_dir": _file_meta(base / "runs" / "t065_explainer_rl_v1" / "posttest"),
        "t065_sft_data_dir": _file_meta(base / "runs" / "t065_explainer_rl_v1" / "sft_data"),
        "t065_shm_dir": _file_meta(shm / "t053_work" / "t065_explainer_rl_v1"),
        "t053_lora_trainer": _file_meta(base / "code" / "t053_code_v5" / "training" / "cs_bsp_t053" / "sft_train_27b.py"),
        "t074_verl_run_dir": _file_meta(base / "runs" / "t074_grpo27b_v1"),
    }

    pkg_versions = collect_package_versions()
    qwen4_env_probe = _probe_other_env_versions(qwen4_py, ("torch", "vllm", "transformers"))
    grading_match = {k: (pkg_versions.get(k) == v) for k, v in EXPECTED_GRADING_VERSIONS.items()}

    import_checks: Dict[str, Any] = {"enabled": bool(check_imports)}
    load_errors: List[str] = []
    if check_imports:
        fast_imp = _check_real_imports(REQUIRED_FAST_IMPORTS)
        fast_opt = _check_real_imports(OPTIONAL_FAST_IMPORTS)
        qwen4_imp = _check_real_imports(REQUIRED_QWEN4_IMPORTS, py_exe=qwen4_py)
        import_checks["fast_env"] = fast_imp
        import_checks["fast_env_optional"] = fast_opt
        import_checks["qwen4_env"] = qwen4_imp
        for mn, st in fast_imp.items():
            if st != "ok":
                load_errors.append(f"fast_import:{mn}:{st}")
        for mn, st in qwen4_imp.items():
            if st != "ok":
                load_errors.append(f"qwen4_import:{mn}:{st}")

    try:
        t065_ref_stats, t065_ref_sids = _inspect_ref_solutions_jsonl(t065_ref_path)
    except Exception as exc:
        t065_ref_stats, t065_ref_sids = {"exists": True, "load_error": type(exc).__name__}, set()
        load_errors.append(f"t065_ref:{type(exc).__name__}")

    try:
        dev_ref_stats, dev_ref_sids = _inspect_ref_solutions_jsonl(dev_ref_path)
    except Exception as exc:
        dev_ref_stats, dev_ref_sids = {"exists": True, "load_error": type(exc).__name__}, set()
        load_errors.append(f"dev_ref:{type(exc).__name__}")

    train_stats: Dict[str, Any] = {"meta": _file_meta(train_path), "rows": 0, "unique_sids": 0}
    dev_stats: Dict[str, Any] = {"meta": _file_meta(val_path), "rows": 0, "unique_sids": 0}
    train_sids: Set[str] = set()
    dev_sids: Set[str] = set()

    if train_path.exists() and os.access(str(train_path), os.R_OK):
        try:
            t_rows, t_raw_n = _extract_safe_rows(train_path)
            train_sids = {r["source_id"] for r in t_rows}
            var_hist = Counter(len(r["variants"]) for r in t_rows)
            var_with_sol = sum(1 for r in t_rows for v in r["variants"] if v["has_complete_sol"])
            var_with_ans = sum(1 for r in t_rows for v in r["variants"] if v["has_answer"])
            var_total = sum(len(r["variants"]) for r in t_rows)
            train_stats.update(
                {
                    "rows": t_raw_n,
                    "unique_sids": len(train_sids),
                    "variant_count_hist": {str(k): int(v) for k, v in sorted(var_hist.items())},
                    "total_variants": var_total,
                    "variants_with_answer": var_with_ans,
                    "variants_with_complete_sol": var_with_sol,
                    "joinable_with_t065_ref": len(train_sids & t065_ref_sids),
                }
            )
        except Exception as exc:
            train_stats["load_error"] = type(exc).__name__
            load_errors.append(f"train_pool:{type(exc).__name__}")

    if val_path.exists() and os.access(str(val_path), os.R_OK):
        try:
            d_rows, d_raw_n = _extract_safe_rows(val_path)
            dev_sids = {r["source_id"] for r in d_rows}
            var_total = sum(len(r["variants"]) for r in d_rows)
            var_with_ans = sum(1 for r in d_rows for v in r["variants"] if v["has_answer"])
            var_with_sol = sum(1 for r in d_rows for v in r["variants"] if v["has_complete_sol"])
            dev_stats.update(
                {
                    "rows": d_raw_n,
                    "unique_sids": len(dev_sids),
                    "total_variants": var_total,
                    "variants_with_answer": var_with_ans,
                    "variants_with_complete_sol": var_with_sol,
                    "joinable_with_dev_ref": len(dev_sids & dev_ref_sids),
                }
            )
        except Exception as exc:
            dev_stats["load_error"] = type(exc).__name__
            load_errors.append(f"dev_pool:{type(exc).__name__}")

    author_stats: Dict[str, Any] = {"meta": _file_meta(author_lookup_path), "entries": 0, "with_problem": 0, "with_answer": 0, "with_complete_sol": 0}
    if author_lookup_path.exists() and os.access(str(author_lookup_path), os.R_OK):
        try:
            adata = json.loads(author_lookup_path.read_text(encoding="utf-8"))
            if isinstance(adata, Mapping):
                author_stats["entries"] = len(adata)
                for v in adata.values():
                    if not isinstance(v, Mapping):
                        continue
                    if str(v.get("transfer_problem") or "").strip():
                        author_stats["with_problem"] += 1
                    ans = v.get("transfer_answer")
                    if ans is not None and str(ans).strip() != "":
                        author_stats["with_answer"] += 1
                    sol = v.get("transfer_solution") or v.get("solution") or ""
                    if str(sol).strip() and not is_answer_only_solution(sol, ans):
                        author_stats["with_complete_sol"] += 1
        except Exception as exc:
            author_stats["load_error"] = type(exc).__name__
            load_errors.append(f"author_lookup:{type(exc).__name__}")

    t023_stats: Dict[str, Any] = {"meta": _file_meta(t023_measured_path), "rows": 0, "origin_counts": {}}
    if t023_measured_path.exists() and os.access(str(t023_measured_path), os.R_OK):
        try:
            rows = read_jsonl(t023_measured_path)
            oc: Counter = Counter()
            for r in rows:
                for v in parse_variants_field(r.get("variants")):
                    raw_o = str(v.get("origin") or "unknown").strip().lower()
                    if "paper" in raw_o and "transfer" in raw_o:
                        oc["paper_transfer"] += 1
                    elif "self" in raw_o:
                        oc["self_generated"] += 1
                    else:
                        oc["other"] += 1
            t023_stats["rows"] = len(rows)
            t023_stats["origin_counts"] = dict(sorted(oc.items()))
        except Exception as exc:
            t023_stats["load_error"] = type(exc).__name__
            load_errors.append(f"t023_origins:{type(exc).__name__}")

    dev500_stats: Dict[str, Any] = {"meta": _file_meta(dev500_ids_path), "count": 0}
    if dev500_ids_path.exists() and os.access(str(dev500_ids_path), os.R_OK):
        try:
            d5_rows = read_jsonl(dev500_ids_path)
            d5_ids = {str(r.get("source_id") or r.get("problem_id") or "").strip() for r in d5_rows}
            d5_ids.discard("")
            dev500_stats["count"] = len(d5_ids)
        except Exception as exc:
            dev500_stats["load_error"] = type(exc).__name__
            load_errors.append(f"dev500_ids:{type(exc).__name__}")

    disk_info = _check_disk()
    if check_imports:
        qp = disk_info.get("quota_parsed") or {}
        if not qp.get("parsed"):
            load_errors.append("quota:unparsed")
        elif qp.get("device_match_data") is not True:
            load_errors.append(f"quota:device_mismatch:{qp.get('device')}!={qp.get('data_df_device')}")
        elif qp.get("soft_net_free_gib") is not None and float(qp["soft_net_free_gib"]) < 0.5:
            load_errors.append(f"quota:soft_net_low:{qp['soft_net_free_gib']}")
    ok = (len(load_errors) == 0)
    result = {
        "status": "T092_INVENTORY_OK" if ok else "T092_INVENTORY_FAILED",
        "rc": 0 if ok else 1,
        "calls": 0,
        "failures": len(load_errors),
        "load_errors": load_errors,
        "gpu": _check_gpu_idle(),
        "disk": disk_info,
        "package_versions": pkg_versions,
        "qwen4_env_packages": qwen4_env_probe,
        "import_checks": import_checks,
        "train_candidates_exists": train_candidates_meta,
        "grading_versions_exact_match": grading_match,
        "interfaces": interfaces,
        "t065_ref_solutions": t065_ref_stats,
        "dev_ref_solutions": dev_ref_stats,
        "train_pool": train_stats,
        "dev_pool": dev_stats,
        "author_lookup": author_stats,
        "t023_origins": t023_stats,
        "dev500_ids": dev500_stats,
    }
    assert_no_text_leak_in_summary(result)
    return result
