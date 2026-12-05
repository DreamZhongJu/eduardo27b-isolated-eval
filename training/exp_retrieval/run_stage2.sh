#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 2 runner for T-044 (T-041 prune -> Dev-100 x 4 Condition R).
# Fixed run directory: ${BASE}/runs/t044_retrieval_dev100

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
EXTRA_SITE="${BASE}/envs/t044_extra_pkgs"
STAGE1_DIR="${T044_STAGE1_DIR:-${BASE}/runs/t044_library_train800}"
RUN_DIR="${T044_RUN_DIR:-${BASE}/runs/t044_retrieval_dev100}"
T041_MATCHED_IDS="${T041_MATCHED_IDS:-${BASE}/runs/t041_overlap_20261205_v1/matched_ids_private.json}"

umask 077
mkdir -p "${RUN_DIR}"
LOG="${RUN_DIR}/stage2.log"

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
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"
export PIP_CACHE_DIR="${BASE}/cache/pip"
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}"

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL${EXTRA_SITE:+:${EXTRA_SITE}}"

if [[ "${1:-}" == "--check-gpus-only" ]]; then
  df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'
  exec "${PY_EXE}" -B "${SCRIPT_DIR}/stage2_runner.py" \
    --base "${BASE}" \
    --stage1-dir "${STAGE1_DIR}" \
    --run-dir "${RUN_DIR}" \
    --t041-matched-ids "${T041_MATCHED_IDS}" \
    --check-gpus-only
fi

{
  echo "[t044_stage2] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'
  "${PY_EXE}" -B "${SCRIPT_DIR}/stage2_runner.py" \
    --base "${BASE}" \
    --stage1-dir "${STAGE1_DIR}" \
    --run-dir "${RUN_DIR}" \
    --t041-matched-ids "${T041_MATCHED_IDS}" \
    --check-gpus-only
} 2>&1 | tee -a "${LOG}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/stage2_runner.py" \
  --base "${BASE}" \
  --stage1-dir "${STAGE1_DIR}" \
  --run-dir "${RUN_DIR}" \
  --t041-matched-ids "${T041_MATCHED_IDS}" \
  --num-problems 100 \
  --smoke-problems 5 \
  --dialogues-per-problem 4 \
  --seed 42 \
  --bootstrap-draws 10000 \
  --beta-std 0.0 \
  --tau-novelty 0.95 \
  --concurrency 24 \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

echo "[t044_stage2] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC}" | tee -a "${LOG}"
exit "${RC}"
