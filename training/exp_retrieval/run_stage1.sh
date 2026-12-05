#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 1 runner for T-044 (Doctor-R1 experience library from train-800).
# Fixed run directory: ${BASE}/runs/t044_library_train800

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
EXTRA_SITE="${BASE}/envs/t044_extra_pkgs"
RUN_DIR="${T044_RUN_DIR:-${BASE}/runs/t044_library_train800}"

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

# Install pure-Python einops into an isolated target dir (NEVER modifying envs/pro5000-fast)
# so jina-embeddings-v3 can load if supported; on any failure HFEmbeddingEncoder falls back to BAAI/bge-m3.
if ! "${PY_EXE}" -B -c "import einops" >/dev/null 2>&1; then
  if [[ ! -d "${EXTRA_SITE}/einops" ]]; then
    mkdir -p "${EXTRA_SITE}"
    "${PY_EXE}" -B -m pip install --no-deps --target "${EXTRA_SITE}" \
      -i https://pypi.tuna.tsinghua.edu.cn/simple einops >/dev/null 2>&1 || true
  fi
fi

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL${EXTRA_SITE:+:${EXTRA_SITE}}"

if [[ "${1:-}" == "--check-gpus-only" ]]; then
  df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'
  exec "${PY_EXE}" -B "${SCRIPT_DIR}/stage1_runner.py" --base "${BASE}" --run-dir "${RUN_DIR}" --check-gpus-only
fi

{
  echo "[t044_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'
  "${PY_EXE}" -B "${SCRIPT_DIR}/stage1_runner.py" --base "${BASE}" --run-dir "${RUN_DIR}" --check-gpus-only
} 2>&1 | tee -a "${LOG}"

set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/stage1_runner.py" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --num-train-problems 800 \
  --smoke-problems 5 \
  --seed 42 \
  --top-frac 0.30 \
  --min-entries 300 \
  --concurrency 24 \
  "$@" 2>&1 | tee -a "${LOG}"
RC="${PIPESTATUS[0]}"
set -e

echo "[t044_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC}" | tee -a "${LOG}"
exit "${RC}"
