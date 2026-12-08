#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Pure-CPU Option-B Wrap-up for T-052 (Inbox #7, kit-v13):
#   - 0 GPU enforced (CUDA_VISIBLE_DEVICES=""), nice -n 19, zero vLLM/Ray, zero LLM calls
#   - Deterministic CPU error-turn & thinking-length attribution on stage3_v2_optc/transcripts/dev100_4b_eval.jsonl
#   - Strict whitelist cleanup of /dev/shm/zhujie_a_group/t052_work/ temp checkpoints only

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T052_RUN_DIR:-${BASE}/runs/t052_cs_bsp_4b_v1}"
SHM_WORK_DIR="${T052_SHM_WORK_DIR:-/dev/shm/zhujie_a_group/t052_work}"

umask 077
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"

echo "[t052_cpu_wrapup] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) kit=kit-v13 gpu=0"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd ' | ' -
nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/stage4_cpu_attribution_and_cleanup.py" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --shm-work-dir "${SHM_WORK_DIR}"
echo "[t052_cpu_wrapup] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
