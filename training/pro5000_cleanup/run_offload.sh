#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 2 entrypoint: offload 6 cache dirs from /data to /dev/shm with symlinks.
# Runs with nice -n 19 and ionice -c3; stops immediately on any failed pre-check or verify mismatch.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_EXE="${PRO5000_PY:-$(command -v python3)}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${T043_RUN_DIR:-${BASE}/runs/t043_offload_${TS}}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/offload.log"

unset CUDA_VISIBLE_DEVICES || true
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}"

set +e
if command -v ionice >/dev/null 2>&1; then
  nice -n 19 ionice -c3 "${PY_EXE}" -B "${SCRIPT_DIR}/offload_caches.py" \
    --run-dir "${RUN_DIR}" \
    "$@" 2>&1 | tee "${LOG}"
  RC="${PIPESTATUS[0]}"
else
  nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/offload_caches.py" \
    --run-dir "${RUN_DIR}" \
    "$@" 2>&1 | tee "${LOG}"
  RC="${PIPESTATUS[0]}"
fi
set -e

exit "${RC}"
