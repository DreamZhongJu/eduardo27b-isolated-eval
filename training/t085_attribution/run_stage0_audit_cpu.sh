#!/usr/bin/env bash
set -euo pipefail

# T-085 Stage 0 Read-Only CPU Audit on Pro 5000.
# - 0 GPU (CUDA_VISIBLE_DEVICES=""), 0 model calls, 0 Agnes, 0 hashes, 0 writes to /dev/shm.
# - Low priority (nice -n 19, ionice -c3). Never touches T-074, t081_work, t053_work, or t070.
# - Outputs counts, key alignment, and config consistency ONLY (zero raw text).

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_DIR="${ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PY_EXE:-${ENV_DIR}/bin/python}"

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"

echo "[t085_stage0_audit] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Run unit tests read-only first on Pro 5000 env (zero writes, zero GPU)
nice -n 19 ionice -c3 "${PY_EXE}" -B -m unittest training.t085_attribution.test_t085_stage0

# Run read-only CPU data & config audit
nice -n 19 ionice -c3 "${PY_EXE}" -B -m training.t085_attribution.audit_data \
  --base "${BASE}"

echo "[t085_stage0_audit] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
