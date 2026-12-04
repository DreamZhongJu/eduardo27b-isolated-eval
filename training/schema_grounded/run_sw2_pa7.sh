#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 SW-2 + PA-7 runner for T-042:
#   5-problem smoke (<=1% fail, 0 turn-marker/PA-7 leaks, >=50% <=6 rewrite)
#   -> Full SW-2 (100 probs x 4 dlgs = 400 dlgs) + PA-7 (verified ref_solutions intersection).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${T042_RUN_DIR:-${BASE}/runs/t042_sw2_pa7_${TS}}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/sw2_pa7.log"

cleanup() {
  local pids
  pids="$(jobs -p 2>/dev/null || true)"
  if [[ -n "${pids}" ]]; then
    kill -TERM ${pids} 2>/dev/null || true
    sleep 2
    kill -KILL ${pids} 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"

if [[ "${1:-}" == "--check-gpus-only" ]]; then
  df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'
  exec "${PY_EXE}" -B "${SCRIPT_DIR}/smoke_runner.py" --run-dir "${RUN_DIR}" --check-gpus-only
fi

{
  echo "[t042_sw2_pa7] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'
  "${PY_EXE}" -B "${SCRIPT_DIR}/smoke_runner.py" --run-dir "${RUN_DIR}" --check-gpus-only
} 2>&1 | tee -a "${LOG}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/probe_runner.py" \
  --mode sw2_pa7 \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --num-problems 100 \
  --sw2-smoke-problems 5 \
  --dialogues-per-problem 4 \
  --seed 42 \
  --bootstrap-draws 10000 \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

echo "[t042_sw2_pa7] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC}" | tee -a "${LOG}"
exit "${RC}"
