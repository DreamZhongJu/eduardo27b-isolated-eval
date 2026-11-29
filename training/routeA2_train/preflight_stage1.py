"""Pro 5000 card-free Stage 1 preflight for T-035 Route A-2 training.

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="", does NOT require idle GPUs and
does NOT touch T-026 / T-033 / T-034 run directories):
  1. math-verify==0.8.0 and latex2sympy2_extended==1.10.2 versions
  2. SHA-256 of hybrid_grader.py (7d2a5f46...), EduardoRL@e8c89b7 clean commit,
     /dev/shm Student & 27B models, Tutor Qwen3.5-4B shards, /data free GB
  3. SHA-256 of T-023 retest pack (9ff8449b...), T-026 train.parquet (1e85fd0f...),
     and T-026 val.parquet (9a6808ea...)
  4. Row-by-row p_pre vs b verification (b = ln((1-p)/p), p = (n+0.5)/17) and
     parquet generation into $BASE/data/routeA2_t035/{train,val}.parquet
  5. Offline data-order dry-run: veRL RLHFDataset + create_rl_sampler on T-026
     train.parquet vs routeA2_t035/train.parquet for Steps 1-3
  6. Hydra --check-only with reward_mode=simple (lambda_leak=0.05, lambda_len=0.1)
  7. Bit-for-bit comparison of author / author_hybrid / ladder_rasch vs T-026 kit (c32def48...)
  8. All 6 unit test suites in pro5000-fast (real math-verify==0.8.0, skipped=0)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pro5000_config as pcfg
from stage1_collect import find_local_model
from stage2_pilot import (
    base_subprocess_env,
    build_trainer_env,
    default_base,
    ensure_eduardo_repo,
    make_ray_tmp,
    write_interaction_yaml,
)
from stage3_formal import STAGE3_CKPT_HINT_BYTES
from training.routeA_reward.hybrid_grader import verify_hybrid_grader_sha256
from training.routeA_train.preflight_stage1 import (
    EXPECTED_HYBRID_GRADER_SHA256,
    verify_grading_packages,
    verify_model_shards_and_sha,
)
from training.routeA_train.prepare_parquet import atomic_write_json
from training.routeA2_train.compare_reward_vs_t026 import (
    EXPECTED_T026_KIT_SHA256,
    compare_reward_against_t026_kit,
)
from training.routeA2_train.prepare_parquet import (
    DEFAULT_T023_JSONL,
    DEFAULT_T026_TRAIN_PARQUET,
    DEFAULT_T026_VAL_PARQUET,
    prepare_routea2_parquets,
)

UNITTEST_MODULES = (
    "training/routeA_reward/test_routeA_reward.py",
    "training/routeA_reward/test_stage2_dev_sim.py",
    "training/a_group_pro5000/test_stage3_formal.py",
    "training/a_group_pro5000/test_stage2_pilot.py",
    "training/routeA_train/test_routeA_train.py",
    "training/routeA2_train/test_routeA2_train.py",
)


def _resolve_existing(primary: Path, fallback: Path) -> Path:
    return primary if primary.is_file() else fallback


def _compose_verl_data_config(
    *,
    base: Path,
    repo: Path,
    tutor_model: Path,
    data_dir: Path,
    reward_mode: str = "ladder_rasch",
) -> Any:
    """Compose the exact T-026 Hydra config used during training."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    tmp_parent = base / "tmp"
    tmp_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=tmp_parent, prefix=".t035_sampler_"))
    raytmp = make_ray_tmp(base)
    prev_env = {
        k: os.environ.get(k)
        for k in (
            "WORK_DIR",
            "EDUARDO_RECIPE_DIR",
            "EXPERIMENT",
            "MODEL_PATH",
            "STUDENT_API_BASE",
            "JUDGE_API_BASE",
            "SERVING_API_KEY",
        )
    }
    try:
        interaction = write_interaction_yaml(
            repo, work, "Llama-3.1-8B-Instruct-preflight", "http://127.0.0.1:18861/v1", 32
        )
        os.environ.update(
            {
                "WORK_DIR": str(work),
                "EDUARDO_RECIPE_DIR": str(repo / "eduardo"),
                "EXPERIMENT": "routeA2-t035-sampler-check",
                "MODEL_PATH": str(tutor_model),
                "STUDENT_API_BASE": "http://127.0.0.1:18861/v1",
                "JUDGE_API_BASE": "http://127.0.0.1:18862/v1",
                "SERVING_API_KEY": "preflight-placeholder",
            }
        )
        overrides = pcfg.build_overrides(
            base=base,
            work=work,
            ckpt_dir=work / "checkpoints",
            raytmp=raytmp,
            student_name="Llama-3.1-8B-Instruct-preflight",
            interaction=interaction,
            total_steps=100,
            save_freq=5,
            test_freq=25,
            tutor_gpus=4,
            optimizer_offload=True,
            student_concurrency=32,
            judge_concurrency=16,
            max_actor_ckpt_to_keep=1,
            reward_mode=reward_mode,
            data_dir=data_dir,
            theta_scale=0.25,
            ladder_num_climbs=8,
            grader_max_concurrency=32,
            lambda_leak=0.05,
            lambda_len=0.1,
            simple_total_attempts=16,
            code_root=CODE_ROOT,
        )
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        with initialize_config_dir(
            config_dir=str(repo / "eduardo" / "configs"),
            version_base=None,
        ):
            cfg = compose(config_name="eduardo_base", overrides=overrides)
        return cfg
    finally:
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(raytmp, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


def _dry_run_verl_sampler_one(
    *,
    base: Path,
    repo: Path,
    tutor_model: Path,
    data_dir: Path,
    tokenizer: Any,
    processor: Any,
    num_steps: int = 3,
) -> Dict[str, Any]:
    import pandas as pd
    from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

    parquet_path = data_dir / "train.parquet"
    raw_rows = len(pd.read_parquet(parquet_path))
    cfg = _compose_verl_data_config(
        base=base, repo=repo, tutor_model=tutor_model, data_dir=data_dir
    )
    dataset = create_rl_dataset(
        data_paths=[str(parquet_path)],
        data_config=cfg.data,
        tokenizer=tokenizer,
        processor=processor,
        is_train=True,
    )
    sampler = create_rl_sampler(cfg.data, dataset)
    batch_size = int(cfg.data.train_batch_size)
    all_indices = list(iter(sampler))

    steps_indices: Dict[int, List[int]] = {}
    steps_source_ids: Dict[int, List[str]] = {}
    for step_idx in range(1, num_steps + 1):
        start = (step_idx - 1) * batch_size
        end = start + batch_size
        idxs = [int(i) for i in all_indices[start:end]]
        sids: List[str] = []
        for idx in idxs:
            row = dataset.dataframe[idx]
            ei = row["extra_info"]
            sids.append(str(ei.get("source_id") or ""))
        steps_indices[step_idx] = idxs
        steps_source_ids[step_idx] = sids

    return {
        "raw_rows": raw_rows,
        "kept_rows": len(dataset),
        "sampler_class": type(sampler).__name__,
        "data_seed": cfg.data.get("seed", None),
        "batch_size": batch_size,
        "steps_indices": steps_indices,
        "steps_source_ids": steps_source_ids,
    }


def verify_sampler_order_parity(
    *,
    base: Path,
    repo: Path,
    tutor_model: Path,
    t026_data_dir: Path,
    routea2_data_dir: Path,
    num_steps: int = 3,
) -> Dict[str, Any]:
    from verl.utils import hf_processor, hf_tokenizer

    tokenizer = hf_tokenizer(str(tutor_model), trust_remote_code=False)
    processor = hf_processor(str(tutor_model), trust_remote_code=False, use_fast=True)

    res_t026 = _dry_run_verl_sampler_one(
        base=base,
        repo=repo,
        tutor_model=tutor_model,
        data_dir=t026_data_dir,
        tokenizer=tokenizer,
        processor=processor,
        num_steps=num_steps,
    )
    res_a2 = _dry_run_verl_sampler_one(
        base=base,
        repo=repo,
        tutor_model=tutor_model,
        data_dir=routea2_data_dir,
        tokenizer=tokenizer,
        processor=processor,
        num_steps=num_steps,
    )

    indices_match = res_t026["steps_indices"] == res_a2["steps_indices"]
    source_ids_match = res_t026["steps_source_ids"] == res_a2["steps_source_ids"]
    if not indices_match or not source_ids_match:
        raise RuntimeError(
            f"Data order mismatch vs T-026! indices_match={indices_match}, "
            f"source_ids_match={source_ids_match}"
        )

    return {
        "t026_kept_rows": f"{res_t026['kept_rows']}/{res_t026['raw_rows']}",
        "routea2_kept_rows": f"{res_a2['kept_rows']}/{res_a2['raw_rows']}",
        "sampler_class": res_a2["sampler_class"],
        "data_seed": str(res_a2["data_seed"]),
        "sampler_step1_3_indices_match": indices_match,
        "sampler_step1_3_source_ids_match": source_ids_match,
        "steps_indices": res_a2["steps_indices"],
        "steps_source_ids": res_a2["steps_source_ids"],
    }


def run_hydra_check_only(
    *,
    py_exe: Path,
    base: Path,
    repo: Path,
    tutor_model: Path,
    data_dir: Path,
    judge_concurrency: int,
    grader_max_concurrency: int,
) -> str:
    tmp_parent = base / "tmp"
    tmp_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=tmp_parent, prefix=".t035_hydra_"))
    raytmp = make_ray_tmp(base)
    try:
        interaction = write_interaction_yaml(
            repo, work, "Llama-3.1-8B-Instruct-preflight", "http://127.0.0.1:18861/v1", 32
        )
        overrides = pcfg.build_overrides(
            base=base,
            work=work,
            ckpt_dir=work / "checkpoints",
            raytmp=raytmp,
            student_name="Llama-3.1-8B-Instruct-preflight",
            interaction=interaction,
            total_steps=100,
            save_freq=5,
            test_freq=25,
            tutor_gpus=4,
            optimizer_offload=True,
            student_concurrency=32,
            judge_concurrency=judge_concurrency,
            max_actor_ckpt_to_keep=1,
            reward_mode="simple",
            data_dir=data_dir,
            theta_scale=0.25,
            ladder_num_climbs=8,
            grader_max_concurrency=grader_max_concurrency,
            lambda_leak=0.05,
            lambda_len=0.1,
            simple_total_attempts=16,
            code_root=CODE_ROOT,
        )
        env = build_trainer_env(
            base=base,
            work=work,
            ckpt_dir=work / "checkpoints",
            raytmp=raytmp,
            tutor_gpus=[0, 1, 2, 3],
            all_gpus=[0, 1, 2, 3, 4, 5, 6, 7],
            student_gpus=[4, 6],
            layout={"student_concurrency": 32, "judge_concurrency": judge_concurrency},
            repo=repo,
            tutor_model=tutor_model,
            student_api_base="http://127.0.0.1:18861/v1",
            judge_api_base="http://127.0.0.1:18862/v1",
            start_step=0,
            total_steps=100,
            save_freq=5,
            test_freq=25,
            max_ckpt_keep=1,
            experiment="routeA2-t035-preflight",
            ckpt_hint=STAGE3_CKPT_HINT_BYTES,
        )
        env.update(
            {
                "PRO5000_REWARD_MODE": "simple",
                "PRO5000_DATA_DIR": str(data_dir),
                "PRO5000_THETA_SCALE": "0.25",
                "PRO5000_LADDER_CLIMBS": "8",
                "PRO5000_GRADER_CONC": str(grader_max_concurrency),
                "PRO5000_LAMBDA_LEAK": "0.05",
                "PRO5000_LAMBDA_LEN": "0.1",
                "PRO5000_SIMPLE_ATTEMPTS": "16",
                "ROUTEA_STEP_METRICS_DIR": str(work / "routeA-metrics"),
                "PYTHONPATH": f"{CODE_ROOT}:{PRO5000_DIR}:{repo}",
                "CUDA_VISIBLE_DEVICES": "",
            }
        )
        pcfg.run_preflight(
            python_exe=py_exe,
            trainer_entry=PRO5000_DIR / "pro5000_trainer_entry.py",
            repo=repo,
            work=work,
            tutor_model=tutor_model,
            student_api_base="http://127.0.0.1:18861/v1",
            judge_api_base="http://127.0.0.1:18862/v1",
            overrides=overrides,
            check_env=env,
            code_root=CODE_ROOT,
        )
        return "PRO5000_PRECHECK_OK"
    finally:
        shutil.rmtree(raytmp, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


def run_all_unittests(py_exe: Path, repo: Path) -> Dict[str, Any]:
    env = dict(
        os.environ,
        PYTHONPATH=f"{CODE_ROOT}:{PRO5000_DIR}:{repo}",
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    results: List[Dict[str, Any]] = []
    for rel_test in UNITTEST_MODULES:
        tpath = CODE_ROOT / rel_test
        cmd = [str(py_exe), "-B", "-m", "unittest", str(tpath), "-v"]
        proc = subprocess.run(cmd, cwd=CODE_ROOT, env=env, capture_output=True, text=True, timeout=300)
        tail_lines = [ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()][-6:]
        if proc.returncode != 0:
            raise RuntimeError(f"Unit test failed {rel_test} rc={proc.returncode}:\n" + "\n".join(tail_lines))
        if "skipped=" in "\n".join(tail_lines):
            raise RuntimeError(f"Skipped tests are disallowed in pro5000-fast ({rel_test}):\n" + "\n".join(tail_lines))
        results.append({"test_file": rel_test, "rc": proc.returncode, "tail": tail_lines})
    return {"passed_files": len(results), "files": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="T-035 Stage 1 CPU-only preflight on Pro 5000.")
    parser.add_argument("--base", type=Path, default=default_base())
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--t023-jsonl", type=Path, default=None)
    parser.add_argument("--t026-train-parquet", type=Path, default=None)
    parser.add_argument("--t026-val-parquet", type=Path, default=None)
    parser.add_argument("--t026-kit-zip", type=Path, default=None)
    parser.add_argument("--tutor-model", type=Path, default=pcfg.TEACHER_MODEL_DEFAULT)
    parser.add_argument("--judge-concurrency", type=int, default=16)
    parser.add_argument("--grader-max-concurrency", type=int, default=32)
    args = parser.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    py_exe = Path(sys.executable).resolve()

    t023_jsonl = args.t023_jsonl or _resolve_existing(
        base / "runs" / "t023_stage2_20261125_163319" / "routeA_stage2_measured.jsonl",
        DEFAULT_T023_JSONL,
    )
    t026_train = args.t026_train_parquet or _resolve_existing(
        base / "data" / "routeA_t026" / "train.parquet",
        DEFAULT_T026_TRAIN_PARQUET,
    )
    t026_val = args.t026_val_parquet or _resolve_existing(
        base / "data" / "routeA_t026" / "val.parquet",
        DEFAULT_T026_VAL_PARQUET,
    )
    t026_kit_zip = args.t026_kit_zip or (
        CODE_ROOT / "training" / "routeA_train" / "routeA-train-stage3-kit-v1.zip"
    )

    pkg_versions = verify_grading_packages()
    print(f"[preflight] packages={pkg_versions}", flush=True)

    hg_reward = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        expected_sha256=EXPECTED_HYBRID_GRADER_SHA256,
    )
    print(f"[preflight] hybrid_grader_sha256={hg_reward}", flush=True)

    repo = ensure_eduardo_repo(base)
    model_info = verify_model_shards_and_sha(base, args.tutor_model)
    shm_student = (Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct")).is_dir()
    shm_judge = (Path("/dev/shm/zhujie_a_group/Qwen3.6-27B")).is_dir()
    if not (shm_student and shm_judge):
        raise RuntimeError(
            f"/dev/shm models missing: student={shm_student}, judge27b={shm_judge}"
        )
    print(f"[preflight] shm_student={shm_student} shm_judge27b={shm_judge}", flush=True)

    out_data_dir = base / "data" / "routeA2_t035"
    prep = prepare_routea2_parquets(
        t023_jsonl=t023_jsonl,
        t026_train_parquet=t026_train,
        t026_val_parquet=t026_val,
        out_dir=out_data_dir,
        verify_input_sha256=True,
    )
    print(
        f"[preflight] parquets_ok train_rows={prep['train']['rows']} "
        f"train_vars={prep['train']['variants_checked']} "
        f"val_rows={prep['val']['rows']} val_vars={prep['val']['variants_checked']} "
        f"max_b_err={max(prep['train']['max_b_abs_err'], prep['val']['max_b_abs_err']):.2e}",
        flush=True,
    )

    sampler_info = verify_sampler_order_parity(
        base=base,
        repo=repo,
        tutor_model=args.tutor_model,
        t026_data_dir=t026_train.parent,
        routea2_data_dir=out_data_dir,
        num_steps=3,
    )
    print(
        f"[preflight] sampler_ok t026={sampler_info['t026_kept_rows']} "
        f"routea2={sampler_info['routea2_kept_rows']} "
        f"indices_match={sampler_info['sampler_step1_3_indices_match']} "
        f"source_ids_match={sampler_info['sampler_step1_3_source_ids_match']}",
        flush=True,
    )

    hydra_res = run_hydra_check_only(
        py_exe=py_exe,
        base=base,
        repo=repo,
        tutor_model=args.tutor_model,
        data_dir=out_data_dir,
        judge_concurrency=args.judge_concurrency,
        grader_max_concurrency=args.grader_max_concurrency,
    )
    print(f"[preflight] hydra={hydra_res}", flush=True)

    cmp_res = compare_reward_against_t026_kit(
        t026_kit_zip=t026_kit_zip,
        routea2_code_root=CODE_ROOT,
        eduardo_repo=repo,
        python_exe=py_exe,
        verify_kit_sha256=True,
    )
    print(
        f"[preflight] reward_vs_t026 bit_identical={cmp_res['bit_identical']} "
        f"scenarios={cmp_res['scenarios_compared']} modes={cmp_res['modes_compared']}",
        flush=True,
    )

    ut_res = run_all_unittests(py_exe, repo)
    disk_free_gb = round(shutil.disk_usage(base).free / 1e9, 2)

    summary = {
        "packages": pkg_versions,
        "hybrid_grader_sha256": hg_reward,
        "model_info": model_info,
        "shm_student_present": shm_student,
        "shm_judge27b_present": shm_judge,
        "prepare_parquet": prep,
        "sampler_order_check": sampler_info,
        "hydra_preflight": hydra_res,
        "reward_vs_t026": cmp_res,
        "unittests": ut_res,
        "disk_free_gb": disk_free_gb,
    }
    atomic_write_json(run_dir / "stage1_preflight_summary.json", summary)

    print("status: STAGE1_PREFLIGHT_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"math_verify: {pkg_versions.get('math-verify')}")
    print(
        f"latex2sympy2_extended: "
        f"{pkg_versions.get('latex2sympy2-extended') or pkg_versions.get('latex2sympy2_extended')}"
    )
    print(f"hybrid_grader_sha256: {hg_reward}")
    print(f"t023_sha256: {prep['t023_sha256']}")
    print(f"t026_train_sha256: {prep['t026_train_sha256']}")
    print(f"t026_val_sha256: {prep['t026_val_sha256']}")
    print(f"train_rows: {prep['train']['rows']}")
    print(f"train_variants_checked: {prep['train']['variants_checked']}")
    print(f"val_rows: {prep['val']['rows']}")
    print(f"val_variants_checked: {prep['val']['variants_checked']}")
    print(f"p_pre_b_mismatch_count: {prep['train']['b_mismatch_count'] + prep['val']['b_mismatch_count']}")
    print(f"p_pre_b_max_abs_err: {max(prep['train']['max_b_abs_err'], prep['val']['max_b_abs_err']):.3e}")
    print(f"t026_kept_rows: {sampler_info['t026_kept_rows']}")
    print(f"routea2_kept_rows: {sampler_info['routea2_kept_rows']}")
    print(f"sampler_step1_3_indices_match: {sampler_info['sampler_step1_3_indices_match']}")
    print(f"sampler_step1_3_source_ids_match: {sampler_info['sampler_step1_3_source_ids_match']}")
    print(f"step1_indices: {','.join(str(x) for x in sampler_info['steps_indices'][1])}")
    print(f"step2_indices: {','.join(str(x) for x in sampler_info['steps_indices'][2])}")
    print(f"step3_indices: {','.join(str(x) for x in sampler_info['steps_indices'][3])}")
    print(f"t026_kit_sha256: {cmp_res['t026_kit_sha256']}")
    print(f"reward_vs_t026_scenarios: {cmp_res['scenarios_compared']}")
    print(f"reward_vs_t026_bit_identical: {cmp_res['bit_identical']}")
    print(f"hydra_preflight: {hydra_res}")
    print(f"unittests_passed: {ut_res['passed_files']}/{len(UNITTEST_MODULES)}")
    print(f"shm_student_present: {shm_student}")
    print(f"shm_judge27b_present: {shm_judge}")
    print(f"disk_free_gb: {disk_free_gb}")
    print(f"train_parquet_sha256: {prep['train']['output_sha256']}")
    print(f"val_parquet_sha256: {prep['val']['output_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
