#!/usr/bin/env bash
set -euo pipefail

# T-085 Pre-GPU Read-Only CPU Check on All 1,200 Dialogues (Audit Section 3 Item 4).
# - 0 GPU (CUDA_VISIBLE_DEVICES=""), 0 model calls, 0 Agnes, 0 hashes, 0 writes to /dev/shm.
# - Low priority (nice -n 19, ionice -c3). Never touches T-074, t081_work, t053_work, or t070 writes.
# - Outputs COUNTS ONLY (zero problem text, zero dialogue content).

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_DIR="${ENV_DIR:-${BASE}/envs/pro5000-fast}"
if [[ ! -x "${ENV_DIR}/bin/python" ]] && [[ -x "/data/users/zhujie/miniconda3/envs/pro5000-fast/bin/python" ]]; then
  ENV_DIR="/data/users/zhujie/miniconda3/envs/pro5000-fast"
fi
PY_EXE="${PY_EXE:-${ENV_DIR}/bin/python}"

export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"

echo "[t085_preflight_1200] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

nice -n 19 ionice -c3 "${PY_EXE}" -B -m unittest training.t085_attribution.test_preflight_1200

nice -n 19 ionice -c3 "${PY_EXE}" -B -m training.t085_attribution.preflight_1200_check \
  --base "${BASE}"

echo "[t085_preflight_1200] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
