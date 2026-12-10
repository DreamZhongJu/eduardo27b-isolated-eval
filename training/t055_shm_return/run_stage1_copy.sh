#!/usr/bin/env bash
set -euo pipefail

# T-055 Stage 1 entrypoint: copy hardcoded 9 items from /dev/shm back to /data and SHA-256 verify.
# 0 GPU, Agnes 0, CPU + disk only, nice -n 19, ionice -c3, max 4 hash workers.
# Stage 1 ONLY: no delete, no source rename, no symlink switch.

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${T055_RUN_DIR:-${BASE}/runs/t055_shm_return_v1}"
WORKERS="${T055_WORKERS:-4}"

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

LOG="${RUN_DIR}/stage1_copy.log"
PID_FILE="${RUN_DIR}/stage1_copy.pid"
echo "$$" > "${PID_FILE}"
chmod 600 "${PID_FILE}"

export PYTHONPATH="${CODE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

touch "${LOG}"
chmod 600 "${LOG}"
{
  echo "[t055_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) pid=$$ gpus=0 workers=${WORKERS}"
  echo "restate: 按 T-055 卡第 1 版、收件箱读到第 2 条：0 卡、Agnes 0、加速关、纯 CPU+磁盘（nice -n 19、ionice -c3、哈希最多 4 进程）、仅阶段 1 复制与核对（Qwen3.6-27B 最先）"
  echo "python_exe: ${PY_EXE}"
  echo "run_dir: ${RUN_DIR}"
} >> "${LOG}"

set +e
if command -v ionice >/dev/null 2>&1; then
  nice -n 19 ionice -c3 "${PY_EXE}" -B "${SCRIPT_DIR}/shm_migrate.py" copy \
    --run-dir "${RUN_DIR}" \
    --workers "${WORKERS}" \
    "$@" >> "${LOG}" 2>&1
  RC=$?
else
  nice -n 19 "${PY_EXE}" -B "${SCRIPT_DIR}/shm_migrate.py" copy \
    --run-dir "${RUN_DIR}" \
    --workers "${WORKERS}" \
    "$@" >> "${LOG}" 2>&1
  RC=$?
fi
set -e

echo "[t055_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC}" >> "${LOG}"
chmod 600 "${LOG}"
exit "${RC}"
