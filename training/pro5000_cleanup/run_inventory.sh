#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 read-only disk inventory entrypoint for T-043 Stage 1.
# Runs with nice -n 19 and ionice -c3; uses zero GPUs and performs zero deletions.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
BZHANG_ROOT="${PRO5000_BZHANG_ROOT:-/data/users/zhujie/bzhang}"
SHM_ROOT="${PRO5000_SHM_ROOT:-/dev/shm/zhujie_a_group}"
PY_EXE="${PRO5000_PY:-$(command -v python3)}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${T043_RUN_DIR:-${BASE}/runs/t043_inventory_${TS}}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/inventory.log"

unset CUDA_VISIBLE_DEVICES || true
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}"

set +e
if command -v ionice >/dev/null 2>&1; then
  nice -n 19 ionice -c3 "${PY_EXE}" -B "${SCRIPT_DIR}/disk_inventory.py" \
    --bzhang-root "${BZHANG_ROOT}" \
    --base "${BASE}" \
    --shm-root "${SHM_ROOT}" \
    --run-dir "${RUN_DIR}" \
    "$@" 2>&1 | tee "${LOG}"
  RC="${PIPESTATUS[0]}"
else
  nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/disk_inventory.py" \
    --bzhang-root "${BZHANG_ROOT}" \
    --base "${BASE}" \
    --shm-root "${SHM_ROOT}" \
    --run-dir "${RUN_DIR}" \
    "$@" 2>&1 | tee "${LOG}"
  RC="${PIPESTATUS[0]}"
fi
set -e

if [[ "${RC}" -ne 0 ]]; then
  echo "status: INVENTORY_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  exit "${RC}"
fi
