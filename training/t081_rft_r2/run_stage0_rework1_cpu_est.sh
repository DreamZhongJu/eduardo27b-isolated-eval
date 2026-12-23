#!/usr/bin/env bash
# T-081 Stage 0 Rework 1 (Inbox #5 Item 1): Strictly read-only CPU Criterion 1 estimation on Pro 5000.
# GPU=0, model calls=0, Agnes=0, zero test set access, zero plaintext output.
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T081_RUN_DIR:-${BASE}/runs/t081_rft_r2_v1/stage0_rework1}"

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
mkdir -p "${RUN_DIR}"

nice -n 19 "${PY_EXE}" -m training.t081_rft_r2.split_half_cpu_estimator \
  --synth-jsonl "${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl" \
  --t052-run-dir "${BASE}/runs/t052_cs_bsp_4b_v1" \
  --n-bootstrap 10000 \
  --seed 42 \
  --out-json "${RUN_DIR}/split_half_cpu_est_summary.json"
