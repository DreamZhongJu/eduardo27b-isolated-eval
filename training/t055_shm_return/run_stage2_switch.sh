#!/usr/bin/env bash
set -euo pipefail

# T-055 Stage 2 entrypoint: atomic symlink switch + pure-CPU smoke + install restore_shm_links.sh.
# 0 GPU (CUDA_VISIBLE_DEVICES=""), Agnes 0, nice -n 19, ionice -c3.
# Stage 2 ONLY: NEVER deletes .old_* directories, NEVER touches t053_work or t036_a2_merged.

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${T055_RUN_DIR:-${BASE}/runs/t055_shm_return_v1}"

if [[ -n "${PRO5000_PY:-}" ]]; then
  PY_EXE="${PRO5000_PY}"
elif [[ -x "${BASE}/envs/pro5000-fast/bin/python" ]]; then
  PY_EXE="${BASE}/envs/pro5000-fast/bin/python"
else
  PY_EXE="$(command -v python3)"
fi

umask 077
mkdir -p "${RUN_DIR}"
chmod 700 "${RUN_DIR}"

LOG="${RUN_DIR}/stage2_switch.log"
touch "${LOG}"
chmod 600 "${LOG}"

export PYTHONPATH="${CODE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

{
  echo "[t055_stage2] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) pid=$$ gpus=0"
  echo "restate: 按 T-055 卡第 1 版、收件箱读到第 3 条：0 卡、Agnes 0、加速关、纯 CPU+磁盘（nice -n 19、ionice -c3）、阶段 2 切换与 CPU 冒烟（严禁删 .old_*、不碰 t053_work）"
  echo "python_exe: ${PY_EXE}"
  echo "run_dir: ${RUN_DIR}"
} | tee -a "${LOG}"

set +e
if command -v ionice >/dev/null 2>&1; then
  nice -n 19 ionice -c3 "${PY_EXE}" -B "${SCRIPT_DIR}/shm_migrate.py" switch \
    --run-dir "${RUN_DIR}" \
    "$@" 2>&1 | tee -a "${LOG}"
  RC="${PIPESTATUS[0]}"
else
  nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/shm_migrate.py" switch \
    --run-dir "${RUN_DIR}" \
    "$@" 2>&1 | tee -a "${LOG}"
  RC="${PIPESTATUS[0]}"
fi
set -e

echo "[t055_stage2] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC}" | tee -a "${LOG}"
chmod 600 "${LOG}"
exit "${RC}"
