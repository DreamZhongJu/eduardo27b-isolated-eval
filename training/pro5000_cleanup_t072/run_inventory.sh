#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 read-only disk inventory entrypoint for T-072 Stage 1.
# Runs with nice -n 19 and ionice -c3; uses zero GPUs and performs zero deletions.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
HOME_ROOT="${PRO5000_HOME_ROOT:-/data/users/zhujie}"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
SHM_ROOT="${PRO5000_SHM_ROOT:-/dev/shm/zhujie_a_group}"
PY_EXE="${PRO5000_PY:-$(command -v python3)}"
TS="$(date +%Y%m%d_%H%M%S)"
# /data quota is currently exceeded; write read-only inventory outputs to /dev/shm (never /data)
RUN_DIR="${T072_RUN_DIR:-${SHM_ROOT}/t072_inventory_${TS}}"
GIT_INDEX="${SCRIPT_DIR}/cu04_git_index.json"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/inventory.log"

unset CUDA_VISIBLE_DEVICES || true
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}"

EXTRA_ARGS=()
if [[ -f "${GIT_INDEX}" ]]; then
  EXTRA_ARGS+=(--git-index "${GIT_INDEX}")
fi

set +e
if command -v ionice >/dev/null 2>&1; then
  nice -n 19 ionice -c3 "${PY_EXE}" -B "${SCRIPT_DIR}/disk_inventory.py" \
    --home-root "${HOME_ROOT}" \
    --base "${BASE}" \
    --shm-root "${SHM_ROOT}" \
    --run-dir "${RUN_DIR}" \
    "${EXTRA_ARGS[@]}" \
    "$@" 2>&1 | tee "${LOG}"
  RC="${PIPESTATUS[0]}"
else
  nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/disk_inventory.py" \
    --home-root "${HOME_ROOT}" \
    --base "${BASE}" \
    --shm-root "${SHM_ROOT}" \
    --run-dir "${RUN_DIR}" \
    "${EXTRA_ARGS[@]}" \
    "$@" 2>&1 | tee "${LOG}"
  RC="${PIPESTATUS[0]}"
fi
set -e

if [[ "${RC}" -ne 0 ]]; then
  echo "status: INVENTORY_FAILED" | tee -a "${LOG}"
  echo "rc: ${RC}" | tee -a "${LOG}"
  exit "${RC}"
fi
