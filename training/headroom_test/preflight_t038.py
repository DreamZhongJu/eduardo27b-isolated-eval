"""Card-free Stage 1 preflight for T-038 on Pro 5000 (CUDA_VISIBLE_DEVICES='').

Checks:
  1. math-verify==0.8.0 & latex2sympy2-extended==1.10.2 (plus vllm/torch/openai).
  2. hybrid_grader.py SHA-256 (7d2a5f46...).
  3. val.parquet (9a6808ea..., 100 rows, numeric schema/counts only — zero text printed).
  4. Base 4B, Student 8B, Qwen3.6-27B directories.
  5. Eduardo-27b (3bbf17e) 9 files in /dev/shm/zhujie_a_group/ against T-022 SHA-256.
  6. A-2 Step-100 export & SHA-256 manifest in T-035 Stage 4 run dir.
  7. Unit tests in pro5000-fast.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.headroom_test.author_overlap import check_author_overlap
from training.headroom_test.eduardo27b_weights import (
    DEFAULT_DEST as DEFAULT_EDUARDO27B_DIR,
    verify_eduardo27b_dir,
)
from training.headroom_test.headroom_runner import (
    DEFAULT_A2_RUN_DIR,
    load_val_problems,
)
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.routeA_reward.hybrid_grader import verify_hybrid_grader_sha256
from training.routeA_reward.stage2_dev_sim import (
    DEFAULT_BASE,
    DEFAULT_BASE_TUTOR,
    EXPECTED_HYBRID_GRADER_SHA256,
    resolve_local_model,
    verify_model_dir,
    verify_packages,
    verify_step100_sha_manifest,
)


def check_a2_step100(a2_run_dir: Path) -> dict[str, Any]:
    step_dir = a2_run_dir / "exports" / "step_100"
    sha_file = a2_run_dir / "export_step100_sha256.txt"
    if not step_dir.is_dir() or not sha_file.is_file():
        return {
            "status": "MISSING_OR_PENDING",
            "step_dir": str(step_dir),
            "sha_file": str(sha_file),
            "verified_files": 0,
        }
    verify_model_dir("a2_step100", step_dir)
    verified = verify_step100_sha_manifest(step_dir, sha_file)
    return {
        "status": "PRESENT_VERIFIED",
        "step_dir": str(step_dir),
        "sha_file": str(sha_file),
        "verified_files": len(verified),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="T-038 card-free Stage 1 preflight.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_T026_VAL_PARQUET)
    ap.add_argument("--base-tutor", type=Path, default=DEFAULT_BASE_TUTOR)
    ap.add_argument("--a2-run-dir", type=Path, default=DEFAULT_A2_RUN_DIR)
    ap.add_argument("--eduardo27b-dir", type=Path, default=DEFAULT_EDUARDO27B_DIR)
    ap.add_argument("--require-ready-weights", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    eduardo_repo = base / "source" / "EduardoRL"
    if str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    pkgs = verify_packages()
    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )
    verify_model_dir("base_4b", args.base_tutor)
    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    _, val_meta = load_val_problems(args.val_parquet, num_problems=100, verify_sha256=True)
    ed_status = verify_eduardo27b_dir(args.eduardo27b_dir)
    a2_status = check_a2_step100(args.a2_run_dir)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    overlap_res = check_author_overlap(
        dev_val_parquet=args.val_parquet,
        author_val_parquet=base / "data" / "author_prepared" / "val.parquet",
        author_train_parquet=base / "data" / "author_prepared" / "train.parquet",
        load_hf_train=True,
        lookup_out=run_dir / "author_transfer_lookup.json",
    )
    overlap_path = run_dir / "author_overlap_summary.json"
    import json as _json
    overlap_path.write_text(_json.dumps(overlap_res, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[t038_preflight] pkgs={pkgs} hg={hg_sha[:8]} "
        f"val_rows={val_meta['total_val_rows']} val_sha={val_meta['val_parquet_sha256'][:12]} "
        f"student={student_model} judge27b={grader_model}",
        flush=True,
    )
    print(f"[t038_preflight] eduardo27b={ed_status}", flush=True)
    print(f"[t038_preflight] a2_step100={a2_status}", flush=True)
    print(f"[t038_preflight] author_overlap={_json.dumps(overlap_res, ensure_ascii=False)}", flush=True)

    ut_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    ut_env["PYTHONPATH"] = f"{CODE_ROOT}:{PRO5000_DIR}:{eduardo_repo}"
    ut_cmd = [
        sys.executable, "-B", "-m", "unittest",
        "training.headroom_test.test_headroom_test", "-v",
    ]
    ut = subprocess.run(ut_cmd, cwd=CODE_ROOT, env=ut_env, check=False)
    ut_ok = ut.returncode == 0

    weights_ok = (
        ed_status["status"] == "PRESENT_VERIFIED"
        and a2_status["status"] == "PRESENT_VERIFIED"
    )
    if args.require_ready_weights and not weights_ok:
        rc = 2
        status = "STAGE1_PREFLIGHT_WEIGHTS_NOT_READY"
    elif not ut_ok:
        rc = 1
        status = "STAGE1_PREFLIGHT_UNITTEST_FAILED"
    else:
        rc = 0
        status = "STAGE1_PREFLIGHT_DONE"

    comb = overlap_res["combined_train_val"]
    print(f"status: {status}")
    print(f"rc: {rc}")
    print(f"calls: 1")
    print(f"failures: {0 if rc == 0 else 1}")
    print(f"math_verify_version: {pkgs.get('math-verify')}")
    print(f"latex2sympy2_extended_version: {pkgs.get('latex2sympy2-extended')}")
    print(f"eduardo27b_status: {ed_status['status']}")
    print(f"a2_step100_status: {a2_status['status']}")
    print(f"author_overlap_matched: {comb['matched']}/{comb['dev_total']}")
    print(f"author_overlap_with_transfer: {comb['matched_with_both']}/{comb['dev_total']}")
    print(f"author_line_mode: {overlap_res['author_line_mode']}")
    print(f"unittest_passed: {ut_ok}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
