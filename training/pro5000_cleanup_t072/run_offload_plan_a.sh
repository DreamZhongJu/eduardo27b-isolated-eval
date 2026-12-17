#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 T-072 Stage 2 (Plan A) safe offload entrypoint.
# Copies Qwen4-35B-A3B and t035_ckpt from /data to /dev/shm with full SHA-256
# verification, removes /data originals, and leaves compat symlinks at /data.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SHM_ROOT="${PRO5000_SHM_ROOT:-/dev/shm/zhujie_a_group}"
PY_EXE="${PRO5000_PY:-$(command -v python3)}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${T072_OFFLOAD_RUN_DIR:-${SHM_ROOT}/t072_offload_plan_a_${TS}}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/offload.log"

unset CUDA_VISIBLE_DEVICES || true
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}"

set +e
if command -v ionice >/dev/null 2>&1; then
  nice -n 19 ionice -c3 "${PY_EXE}" -B "${SCRIPT_DIR}/offload_plan_a.py" \
    --run-dir "${RUN_DIR}" \
    --workers 4 \
    "$@" 2>&1 | tee "${LOG}"
  RC="${PIPESTATUS[0]}"
else
  nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/offload_plan_a.py" \
    --run-dir "${RUN_DIR}" \
    --workers 4 \
    "$@" 2>&1 | tee "${LOG}"
  RC="${PIPESTATUS[0]}"
fi
set -e

if [[ "${RC}" -ne 0 ]]; then
  echo "status: OFFLOAD_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  exit "${RC}"
fi
