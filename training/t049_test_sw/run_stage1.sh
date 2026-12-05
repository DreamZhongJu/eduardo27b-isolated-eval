#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 1 runner for T-049:
#   1. Verify 8 free GPUs (<500 MiB, no compute apps), exit immediately if not.
#   2. Run T-049 unit tests (incl. math-verify==0.8.0) card-free.
#   3. Match author494 & t021_bundle, run bf16 pretest (16 samples/item),
#      verify SW-disabled == C3 on real data, run 5-problem interleaved smoke
#      across C3/SW/C7, release GPUs, and print machine summary.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T049_STAGE1_DIR:-${BASE}/runs/t049_stage1_v1}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/stage1.log"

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

for d in "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"; do
  if [[ -L "${d}" ]]; then
    if [[ ! -e "${d}" ]]; then
      echo "ERROR: dangling cache symlink ${d} -> $(readlink "${d}") (run T-043 symlink restore first)" | tee -a "${LOG}"
      exit 2
    fi
  else
    mkdir -p "${d}"
  fi
done

{
  echo "[t049_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  df -BG /data /dev/shm | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4} NR==3{printf "shm_disk_avail_gb: %s\n", $4}'
  "${PY_EXE}" -B "${SCRIPT_DIR}/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest "${SCRIPT_DIR}/test_t049_test_sw.py"
} 2>&1 | tee -a "${LOG}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/runner.py" \
  --mode stage1 \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --seed 42 \
  --bootstrap-draws 10000 \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

echo "[t049_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC}" | tee -a "${LOG}"
exit "${RC}"
