"""Card-free Stage 3 preflight for T-037 on Pro 5000 (CUDA_VISIBLE_DEVICES='').

Verifies:
  1. math-verify==0.8.0, latex2sympy2-extended==1.10.2, hybrid_grader.py SHA-256.
  2. val.parquet SHA-256 and 40/96 deterministic dev sample (seed 42).
  3. All 4 tutor weights & SHA-256 manifests:
     - a2_step100 (T-035 exports/step_100)
     - routea_step100 (T-026 exports/step_100)
     - reproa_step100 (T-017 exports/step_100)
     - eduardo_27b (/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e via T-038 verifier)
  4. Student 8B & Judge 27B in /dev/shm/zhujie_a_group/.
  5. Full-run disk estimate (~2,560 dialogues in transcripts/) & runtime/GPU layout estimate.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.headroom_test.eduardo27b_weights import (  # noqa: E402
    DEFAULT_DEST as DEFAULT_EDUARDO27B_DIR,
    verify_eduardo27b_dir,
)
from training.headroom_test.headroom_runner import (  # noqa: E402
    DEFAULT_A2_RUN_DIR,
    allocate_gpu_layout_t038,
)
from training.routeA2_train.stage2_dev_sim import (  # noqa: E402
    DEFAULT_VAL_PARQUET,
    EXPECTED_ROUTEA_STEP100_WEIGHTS_SHA256,
    NUM_DEV_SAMPLE,
    SAMPLE_SEED,
    load_and_sample_dev_problems,
)
from training.routeA_reward.hybrid_grader import verify_hybrid_grader_sha256  # noqa: E402
from training.routeA_reward.stage2_dev_sim import (  # noqa: E402
    DEFAULT_BASE,
    EXPECTED_HYBRID_GRADER_SHA256,
    file_sha256,
    resolve_local_model,
    verify_model_dir,
    verify_packages,
    verify_step100_sha_manifest,
    write_json_atomic,
)
from training.routeF_feasibility.stage3_generate import (  # noqa: E402
    DEFAULT_REPROA_RUN_DIR,
    DEFAULT_ROUTEA_RUN_DIR,
    EXPECTED_REPROA_STEP100_WEIGHTS_SHA256,
    FULL_DIALOGUES_PER_PROBLEM,
)


def _check_4b_export(
    name: str,
    run_dir: Path,
    tutor_override: Optional[Path] = None,
    expected_weights_sha: Optional[str] = None,
) -> dict[str, Any]:
    step_dir = tutor_override or (run_dir / "exports" / "step_100")
    sha_file = run_dir / "export_step100_sha256.txt"
    if not step_dir.is_dir() or not sha_file.is_file():
        return {
            "status": "MISSING_OR_PENDING",
            "step_dir": str(step_dir),
            "sha_file": str(sha_file),
            "verified_files": 0,
            "weights_sha256": None,
        }
    verify_model_dir(name, step_dir)
    manifest = verify_step100_sha_manifest(step_dir, sha_file)
    w_sha = file_sha256(step_dir / "model.safetensors")
    if expected_weights_sha is not None and w_sha != expected_weights_sha:
        return {
            "status": "SHA_MISMATCH",
            "step_dir": str(step_dir),
            "sha_file": str(sha_file),
            "verified_files": len(manifest),
            "weights_sha256": w_sha,
            "expected_weights_sha256": expected_weights_sha,
        }
    return {
        "status": "PRESENT_VERIFIED",
        "step_dir": str(step_dir),
        "sha_file": str(sha_file),
        "verified_files": len(manifest),
        "weights_sha256": w_sha,
    }


def estimate_full_resources(
    *,
    num_problems: int = NUM_DEV_SAMPLE,
    dlgs_per_problem: int = FULL_DIALOGUES_PER_PROBLEM,
) -> dict[str, Any]:
    """Estimate disk footprint & wall-clock hours from T-035 Stage 2 & T-022 empirical timings."""
    n_4b_dlgs = 3 * num_problems * dlgs_per_problem  # 1,920
    n_27b_dlgs = 1 * num_problems * dlgs_per_problem  # 640
    total_dlgs = n_4b_dlgs + n_27b_dlgs  # 2,560

    # Empirical disk: ~20 KB per reward_view transcript + outcomes JSONL line + ~1 KB ckpt
    est_transcript_mb = round((total_dlgs * 22.0) / 1024.0, 2)
    est_total_disk_mb = round(est_transcript_mb + 25.0, 2)

    # Empirical timing:
    # - T-035 Stage 2: 640 4B dialogues (662 tok/turn, 16 post-test) in 4,754.7s on 5 GPUs (2 student) -> 7.43s/dlg
    # - T-022: 494 27B dialogues (4192 tok/turn) in 6,230.8s on 5 GPUs -> 12.61s/dlg;
    #   with 662 tok/turn cap (same as training), 27B rollout is shorter (~8-11s/dlg on 2 student, ~6-9s/dlg on 4 student).
    sec_per_4b_5gpu = 4754.7 / 640.0
    sec_per_27b_6gpu = 10.5
    est_6gpu_s = n_4b_dlgs * sec_per_4b_5gpu + n_27b_dlgs * sec_per_27b_6gpu + 300.0
    # With 8 GPUs (4 student DP instead of 2), student + posttest throughput ~1.4x-1.6x faster
    est_8gpu_s = est_6gpu_s / 1.45

    return {
        "total_dialogues": total_dlgs,
        "dialogues_4b": n_4b_dlgs,
        "dialogues_27b": n_27b_dlgs,
        "est_transcript_mb": est_transcript_mb,
        "est_total_disk_mb": est_total_disk_mb,
        "est_full_hours_6gpu": round(est_6gpu_s / 3600.0, 2),
        "est_full_hours_8gpu": round(est_8gpu_s / 3600.0, 2),
        "layout_6gpu": allocate_gpu_layout_t038(list(range(6)), need_eduardo27b=True, need_4b=True),
        "layout_8gpu": allocate_gpu_layout_t038(list(range(8)), need_eduardo27b=True, need_4b=True),
    }


def run_preflight(
    *,
    base: Path,
    run_dir: Path,
    val_parquet: Path,
    a2_run_dir: Path,
    routea_run_dir: Path,
    reproa_run_dir: Path,
    eduardo27b_dir: Path,
    a2_tutor: Optional[Path] = None,
    routea_tutor: Optional[Path] = None,
    reproa_tutor: Optional[Path] = None,
    skip_pkg_check: bool = False,
) -> dict[str, Any]:
    pkgs = (
        {"math-verify": "skipped", "latex2sympy2-extended": "skipped"}
        if skip_pkg_check
        else verify_packages()
    )
    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )
    _, sample_meta = load_and_sample_dev_problems(
        val_parquet, num_sample=NUM_DEV_SAMPLE, seed=SAMPLE_SEED, verify_sha256=True
    )

    a2_info = _check_4b_export("a2_step100", a2_run_dir, a2_tutor, None)
    ra_info = _check_4b_export(
        "routea_step100", routea_run_dir, routea_tutor, EXPECTED_ROUTEA_STEP100_WEIGHTS_SHA256
    )
    repro_info = _check_4b_export(
        "reproa_step100", reproa_run_dir, reproa_tutor, EXPECTED_REPROA_STEP100_WEIGHTS_SHA256
    )
    ed_info = verify_eduardo27b_dir(eduardo27b_dir)

    student_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct"), ("llama", "3.1", "8b")
    )
    grader_model = resolve_local_model(
        base, Path("/dev/shm/zhujie_a_group/Qwen3.6-27B"), ("qwen3.6", "27b")
    )
    verify_model_dir("student_8b", student_model)
    verify_model_dir("judge_27b", grader_model)

    disk_target = Path("/data") if Path("/data").exists() else base
    disk_free_gb = round(shutil.disk_usage(disk_target).free / 1e9, 2)
    estimates = estimate_full_resources()

    tutors = {
        "a2_step100": a2_info,
        "routea_step100": ra_info,
        "reproa_step100": repro_info,
        "eduardo_27b": ed_info,
    }
    ready_cnt = sum(1 for v in tutors.values() if v.get("status") == "PRESENT_VERIFIED")
    mirror_cmd = (
        None
        if ed_info.get("status") == "PRESENT_VERIFIED"
        else f"python -B -m training.headroom_test.eduardo27b_weights --dest {eduardo27b_dir}"
    )

    report = {
        "packages": pkgs,
        "hybrid_grader_sha256": hg_sha,
        "sample_meta": sample_meta,
        "tutors": tutors,
        "weights_ready_count": ready_cnt,
        "student_model_dir": str(student_model),
        "judge_model_dir": str(grader_model),
        "disk_free_gb": disk_free_gb,
        "estimates": estimates,
        "eduardo27b_mirror_download_cmd": mirror_cmd,
    }
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_json_atomic(run_dir / "preflight_stage3.json", report)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="T-037 Stage 3 card-free preflight.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, default=DEFAULT_VAL_PARQUET)
    ap.add_argument("--a2-run-dir", type=Path, default=DEFAULT_A2_RUN_DIR)
    ap.add_argument("--routea-run-dir", type=Path, default=DEFAULT_ROUTEA_RUN_DIR)
    ap.add_argument("--reproa-run-dir", type=Path, default=DEFAULT_REPROA_RUN_DIR)
    ap.add_argument("--a2-tutor", type=Path, default=None)
    ap.add_argument("--routea-tutor", type=Path, default=None)
    ap.add_argument("--reproa-tutor", type=Path, default=None)
    ap.add_argument("--eduardo27b-dir", type=Path, default=DEFAULT_EDUARDO27B_DIR)
    args = ap.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    eduardo_repo = base / "source" / "EduardoRL"
    if eduardo_repo.is_dir() and str(eduardo_repo) not in sys.path:
        sys.path.insert(0, str(eduardo_repo))

    rep = run_preflight(
        base=base,
        run_dir=args.run_dir.resolve(),
        val_parquet=args.val_parquet,
        a2_run_dir=args.a2_run_dir,
        routea_run_dir=args.routea_run_dir,
        reproa_run_dir=args.reproa_run_dir,
        eduardo27b_dir=args.eduardo27b_dir,
        a2_tutor=args.a2_tutor,
        routea_tutor=args.routea_tutor,
        reproa_tutor=args.reproa_tutor,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    t = rep["tutors"]
    est = rep["estimates"]
    print("status: ROUTEF_STAGE3_PREFLIGHT_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"weights_ready_count: {rep['weights_ready_count']}/4")
    print(f"a2_step100_status: {t['a2_step100']['status']}")
    print(f"routea_step100_status: {t['routea_step100']['status']}")
    print(f"reproa_step100_status: {t['reproa_step100']['status']}")
    print(f"eduardo27b_status: {t['eduardo_27b']['status']}")
    print(f"disk_free_gb: {rep['disk_free_gb']}")
    print(f"est_transcript_mb: {est['est_transcript_mb']}")
    print(f"est_full_hours_6gpu: {est['est_full_hours_6gpu']}")
    print(f"est_full_hours_8gpu: {est['est_full_hours_8gpu']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
