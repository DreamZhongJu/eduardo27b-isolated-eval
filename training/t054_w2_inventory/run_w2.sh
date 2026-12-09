#!/usr/bin/env bash
# T-054 W2 inventory (CPU only, 0 GPU, ids/counts/statistics only).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_EXE="${PRO5000_PY:-${BASE}/envs/pro5000-fast/bin/python}"
RUN_DIR="${T054_W2_RUN_DIR:-${BASE}/runs/t054_w2_inventory_v1}"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${RUN_DIR}/logs"
LOG="${RUN_DIR}/logs/w2_inventory.log"
set +e
nice -n 19 "${PY_EXE}" -B -m training.t054_w2_inventory.w2_cli --out-dir "${RUN_DIR}" "$@" >"${LOG}" 2>&1
RC=$?
set -e
echo "w2_rc: ${RC}"
grep -E '^(status|rc|calls|failures|stop_line|gpu_processes|cuda_visible_devices|jobs|out_dir|elapsed_seconds|math_verify|latex2sympy2_extended|task[0-9])' "${LOG}" || tail -n 30 "${LOG}"
echo "log: ${LOG}"
exit "${RC}"
