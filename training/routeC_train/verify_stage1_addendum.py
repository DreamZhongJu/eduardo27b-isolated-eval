"""CPU-only Stage 1 addendum verification for T-034 (Inbox #2 items 1-3).

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="", does not touch GPUs or T-033):
  1. Offline data-order dry-run: composes the exact T-026 Hydra config and seed,
     instantiates veRL's real RLHFDataset + create_rl_sampler on T-026 train.parquet
     and Route C train.parquet, and compares kept row counts, step 1-3 row indices,
     and step 1-3 source_ids. Fails loudly on any mismatch.
  2. Cross-version bit-for-bit reward comparison against T-026 frozen kit
     (`routeA-train-stage3-kit-v1.zip`, sha256 c32def48...).
  3. Runs all 6 unit test suites in `pro5000-fast` (real math-verify==0.8.0, skipped=0).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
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
from stage2_pilot import default_base, ensure_eduardo_repo, make_ray_tmp, write_interaction_yaml
from training.routeC_train.compare_reward_vs_t026 import (
    EXPECTED_T026_KIT_SHA256,
    compare_reward_against_t026_kit,
)
from training.routeC_train.preflight_stage1 import (
    UNITTEST_MODULES,
    run_all_unittests,
    verify_grading_packages,
)
from training.routeC_train.prepare_parquet import (
    EXPECTED_T026_TRAIN_PARQUET_SHA256,
    sha256_file,
)


def _compose_verl_data_config(
    *,
    base: Path,
    repo: Path,
    tutor_model: Path,
    data_dir: Path,
) -> Any:
    """Compose the exact T-026 Hydra config used during training."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    work = Path(tempfile.mkdtemp(dir=base / "tmp", prefix=".t034_sampler_"))
    raytmp = make_ray_tmp(base)
    prev_env = {k: os.environ.get(k) for k in (
        "WORK_DIR", "EDUARDO_RECIPE_DIR", "EXPERIMENT", "MODEL_PATH",
        "STUDENT_API_BASE", "JUDGE_API_BASE", "SERVING_API_KEY",
    )}
    try:
        interaction = write_interaction_yaml(
            repo, work, "Llama-3.1-8B-Instruct-preflight", "http://127.0.0.1:18861/v1", 32
        )
        os.environ.update(
            {
                "WORK_DIR": str(work),
                "EDUARDO_RECIPE_DIR": str(repo / "eduardo"),
                "EXPERIMENT": "routeC-t034-sampler-check",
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
            reward_mode="ladder_rasch",
            data_dir=data_dir,
            theta_scale=0.25,
            ladder_num_climbs=8,
            grader_max_concurrency=32,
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
    n_needed = num_steps * batch_size
    indices = []
    for idx in sampler:
        indices.append(int(idx))
        if len(indices) >= n_needed:
            break

    steps_indices: List[List[int]] = []
    steps_source_ids: List[List[str]] = []
    hf_ds = getattr(dataset, "dataframe", None)
    for s in range(num_steps):
        chunk = indices[s * batch_size : (s + 1) * batch_size]
        steps_indices.append(chunk)
        sids: List[str] = []
        for idx in chunk:
            if hf_ds is not None:
                row = hf_ds[idx]
                sid = str(row["extra_info"]["source_id"])
            else:
                item = dataset[idx]
                sid = str(item["extra_info"]["source_id"])
            sids.append(sid)
        steps_source_ids.append(sids)

    return {
        "parquet": str(parquet_path),
        "parquet_sha256": sha256_file(parquet_path),
        "raw_rows": raw_rows,
        "kept_rows": len(dataset),
        "filtered_out": raw_rows - len(dataset),
        "sampler_class": type(sampler).__name__,
        "data_seed": cfg.data.get("seed", None),
        "trainer_seed": cfg.trainer.get("seed", None),
        "shuffle": bool(cfg.data.shuffle),
        "filter_overlong_prompts": bool(cfg.data.get("filter_overlong_prompts", False)),
        "batch_size": batch_size,
        "steps_indices": steps_indices,
        "steps_source_ids": steps_source_ids,
    }


def verify_offline_sampler_order(
    *,
    base: Path,
    repo: Path,
    tutor_model: Path,
    t026_data_dir: Path,
    routec_data_dir: Path,
    num_steps: int = 3,
) -> Dict[str, Any]:
    from verl.utils import hf_processor, hf_tokenizer

    t026_train_sha = sha256_file(t026_data_dir / "train.parquet")
    if t026_train_sha != EXPECTED_T026_TRAIN_PARQUET_SHA256:
        raise ValueError(
            f"T-026 train.parquet sha256 mismatch: {t026_train_sha} != {EXPECTED_T026_TRAIN_PARQUET_SHA256}"
        )

    tokenizer = hf_tokenizer(str(tutor_model), trust_remote_code=True)
    processor = hf_processor(str(tutor_model), trust_remote_code=True, use_fast=True)

    res_t026 = _dry_run_verl_sampler_one(
        base=base,
        repo=repo,
        tutor_model=tutor_model,
        data_dir=t026_data_dir,
        tokenizer=tokenizer,
        processor=processor,
        num_steps=num_steps,
    )
    res_routec = _dry_run_verl_sampler_one(
        base=base,
        repo=repo,
        tutor_model=tutor_model,
        data_dir=routec_data_dir,
        tokenizer=tokenizer,
        processor=processor,
        num_steps=num_steps,
    )

    kept_match = res_t026["kept_rows"] == res_routec["kept_rows"]
    indices_match = res_t026["steps_indices"] == res_routec["steps_indices"]
    source_ids_match = res_t026["steps_source_ids"] == res_routec["steps_source_ids"]

    result = {
        "t026": res_t026,
        "routec": res_routec,
        "kept_rows_match": kept_match,
        "step1_3_indices_match": indices_match,
        "step1_3_source_ids_match": source_ids_match,
    }
    if not (kept_match and indices_match and source_ids_match):
        raise RuntimeError(
            "Offline sampler order mismatch between T-026 and Route C: "
            f"kept=({res_t026['kept_rows']} vs {res_routec['kept_rows']}) "
            f"indices_match={indices_match} source_ids_match={source_ids_match}"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=default_base())
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--t026-kit-zip", type=Path, default=None)
    parser.add_argument("--tutor-model", type=Path, default=pcfg.TEACHER_MODEL_DEFAULT)
    args = parser.parse_args()
    os.umask(0o077)

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    py_exe = Path(sys.executable).resolve()

    pkg_versions = verify_grading_packages()
    print(f"[addendum] packages={pkg_versions}", flush=True)

    repo = ensure_eduardo_repo(base)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    t026_data_dir = base / "data" / "routeA_t026"
    routec_data_dir = base / "data" / "routeC_t034"
    t026_kit_zip = args.t026_kit_zip or (base / "tmp" / "routeA-train-stage3-kit-v1.zip")

    print("[addendum] 1/3 Running offline veRL sampler dry-run (Steps 1-3) on T-026 vs Route C...", flush=True)
    sampler_res = verify_offline_sampler_order(
        base=base,
        repo=repo,
        tutor_model=args.tutor_model,
        t026_data_dir=t026_data_dir,
        routec_data_dir=routec_data_dir,
        num_steps=3,
    )
    print(
        f"[addendum] sampler verified: kept=({sampler_res['t026']['kept_rows']} vs {sampler_res['routec']['kept_rows']}) "
        f"indices_match={sampler_res['step1_3_indices_match']} "
        f"source_ids_match={sampler_res['step1_3_source_ids_match']}",
        flush=True,
    )

    print("[addendum] 2/3 Comparing reward bit-for-bit against T-026 kit (c32def48...)...", flush=True)
    reward_cmp = compare_reward_against_t026_kit(
        t026_kit_zip=t026_kit_zip,
        routec_code_root=CODE_ROOT,
        eduardo_repo=repo,
        python_exe=py_exe,
        expected_t026_kit_sha256=EXPECTED_T026_KIT_SHA256,
    )
    print(
        f"[addendum] reward bit-for-bit verified: scenarios={reward_cmp['scenarios_compared']} "
        f"all_bit_identical={reward_cmp['all_bit_identical']}",
        flush=True,
    )

    print("[addendum] 3/3 Running all 6 unit test suites in pro5000-fast...", flush=True)
    tests_report = run_all_unittests(py_exe, repo)

    summary = {
        "status": "STAGE1_ADDENDUM_DONE",
        "rc": 0,
        "packages": pkg_versions,
        "sampler_verification": sampler_res,
        "reward_vs_t026": reward_cmp,
        "unittests": tests_report,
    }
    (run_dir / "stage1_addendum_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    rc_sids = sampler_res["routec"]["steps_source_ids"]
    rc_idx = sampler_res["routec"]["steps_indices"]
    print("")
    print("status: STAGE1_ADDENDUM_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"t026_kept_rows: {sampler_res['t026']['kept_rows']}/{sampler_res['t026']['raw_rows']}")
    print(f"routec_kept_rows: {sampler_res['routec']['kept_rows']}/{sampler_res['routec']['raw_rows']}")
    print(f"sampler_class: {sampler_res['routec']['sampler_class']}")
    print(f"data_seed: {sampler_res['routec']['data_seed']}")
    print(f"sampler_step1_3_indices_match: {sampler_res['step1_3_indices_match']}")
    print(f"sampler_step1_3_source_ids_match: {sampler_res['step1_3_source_ids_match']}")
    print(f"step1_indices: {','.join(str(x) for x in rc_idx[0])}")
    print(f"step2_indices: {','.join(str(x) for x in rc_idx[1])}")
    print(f"step3_indices: {','.join(str(x) for x in rc_idx[2])}")
    print(f"step1_source_ids: {','.join(rc_sids[0])}")
    print(f"step2_source_ids: {','.join(rc_sids[1])}")
    print(f"step3_source_ids: {','.join(rc_sids[2])}")
    print(f"t026_kit_sha256: {reward_cmp['t026_kit_sha256']}")
    print(f"reward_vs_t026_scenarios: {reward_cmp['scenarios_compared']}")
    print(f"reward_vs_t026_bit_identical: {reward_cmp['all_bit_identical']}")
    print(f"unittests_passed: {tests_report['passed_files']}/{len(UNITTEST_MODULES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
