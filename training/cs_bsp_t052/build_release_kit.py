"""Build strict code-only whitelist release ZIP for T-052 Pro 5000 execution."""
from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile

KIT_NAME = "cs-bsp-t052-kit-v14.zip"

# Strict code-only whitelist (zero data, logs, transcripts, or secrets)
WHITELIST_PATHS = [
    # T-052 core package
    "training/cs_bsp_t052/__init__.py",
    "training/cs_bsp_t052/batch_n_clients.py",
    "training/cs_bsp_t052/dataset_train_pool.py",
    "training/cs_bsp_t052/audit_t051_hard46.py",
    "training/cs_bsp_t052/think_causal_normalizer.py",
    "training/cs_bsp_t052/sft_train_4b.py",
    "training/cs_bsp_t052/eval_dev100_4b.py",
    "training/cs_bsp_t052/eval_dev100_v3.py",
    "training/cs_bsp_t052/synth_runner.py",
    "training/cs_bsp_t052/build_sft_v2_data.py",
    "training/cs_bsp_t052/build_sft_v3_data.py",
    "training/cs_bsp_t052/stage4_rl_runner.py",
    "training/cs_bsp_t052/stage4_cpu_attribution_and_cleanup.py",
    "training/cs_bsp_t052/check_weights_and_vllm_smoke.py",
    "training/cs_bsp_t052/run_stage1.sh",
    "training/cs_bsp_t052/run_stage2_3.sh",
    "training/cs_bsp_t052/run_stage3_v2.sh",
    "training/cs_bsp_t052/run_stage3_v3.sh",
    "training/cs_bsp_t052/run_stage4_rl.sh",
    "training/cs_bsp_t052/run_stage4_cpu_wrapup.sh",
    "training/cs_bsp_t052/test_cs_bsp_t052.py",
    "training/cs_bsp_t052/README.md",
    # T-051 dependencies (reused read-only)
    "training/cs_bsp_t051/__init__.py",
    "training/cs_bsp_t051/prompts_and_protocol.py",
    "training/cs_bsp_t051/qwen4_judges.py",
    "training/cs_bsp_t051/dataset_and_pretest.py",
    "training/cs_bsp_t051/analysis_t051.py",
    "training/cs_bsp_t051/runner.py",
    "training/cs_bsp_t051/qwen36_27b_chat_template.jinja",
    # Unmodified author prompts (SHA-256 verified at runtime)
    "evaluation/official/eduardo/configs/prompts/teacher_prompt.txt",
    "evaluation/official/eduardo/configs/prompts/student_prompt.txt",
    "evaluation/official/eduardo/configs/prompts/judge_leakage.txt",
    "evaluation/official/eduardo/configs/prompts/judge_quality.txt",
    # Shared code dependencies (no nested zips, no data)
    "evaluation/agnes_eval_v3/agnes_judge.py",
    "training/headroom_test/__init__.py",
    "training/headroom_test/analysis.py",
    "training/headroom_test/author_overlap.py",
    "training/headroom_test/eduardo27b_weights.py",
    "training/headroom_test/followup_judge.py",
    "training/headroom_test/headroom_runner.py",
    "training/headroom_test/prompts.py",
    "training/headroom_test/replay_5field_judge.py",
    "training/routeA_reward/__init__.py",
    "training/routeA_reward/hybrid_grader.py",
    "training/routeA_reward/ladder.py",
    "training/routeA_reward/rasch.py",
    "training/routeA_reward/reward_function.py",
    "training/routeA_reward/simple_reward.py",
    "training/routeA_reward/stage2_analysis.py",
    "training/routeA_reward/stage2_dev_sim.py",
    "training/a_group_pro5000/cleanup_checkpoints.py",
    "training/a_group_pro5000/compare_pro5000.py",
    "training/a_group_pro5000/memory_pro5000.py",
    "training/a_group_pro5000/monitor.py",
    "training/a_group_pro5000/pro5000_config.py",
    "training/a_group_pro5000/pro5000_trainer_entry.py",
    "training/a_group_pro5000/queue_metrics.py",
    "training/a_group_pro5000/serving_proxy.py",
    "training/a_group_pro5000/stage1_collect.py",
    "training/a_group_pro5000/stage2_pilot.py",
    "training/a_group_pro5000/stage2_precheck.py",
    "training/a_group_pro5000/stage3_formal.py",
    "training/a_group_pro5000/step_review_v4.py",
    "training/a_group_pro5000/telemetry.py",
    "training/routeA_train/__init__.py",
    "training/routeA_train/prepare_parquet.py",
    "training/routeA2_train/__init__.py",
    "training/routeA2_train/prepare_parquet.py",
    "training/routeA2_train/stage2_analysis.py",
    "training/routeA2_train/stage2_dev_sim.py",
    "training/schema_grounded/__init__.py",
    "training/schema_grounded/probe_runner.py",
    "training/schema_grounded/schema_prompts.py",
    "training/schema_grounded/schema_validator.py",
    "training/schema_grounded/shard_worker.py",
    "training/t049_test_sw/__init__.py",
    "training/t049_test_sw/pretest.py",
    "training/t049_test_sw/prompts_t049.py",
]


def main() -> None:
    here = Path(__file__).resolve().parent
    code_root = here.parents[1]
    zip_path = here / KIT_NAME
    sha_path = here / f"{KIT_NAME}.sha256"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in WHITELIST_PATHS:
            fp = code_root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing whitelist file: {fp}")
            zf.write(fp, arcname=rel)

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{digest}  {KIT_NAME}\n", encoding="utf-8")
    print(f"kit={zip_path}")
    print(f"files={len(WHITELIST_PATHS)}")
    print(f"bytes={zip_path.stat().st_size}")
    print(f"sha256={digest}")


if __name__ == "__main__":
    main()
