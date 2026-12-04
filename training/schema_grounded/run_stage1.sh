#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 1 runner for T-042 (Dev-94 verified):
#   1A (4x TP=2 Schema extraction) -> gate check -> 1B (Probe A) -> auto A-line -> 1C (Probe B)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${T042_RUN_DIR:-${BASE}/runs/t042_stage1_${TS}}"
SEED_REF="${T042_SEED_REF:-${BASE}/runs/t042_smoke_run2/selfsolve/ref_solutions.jsonl}"
EXPECTED_REF_SHA256="2816082b0eb4136b5716c2d217e46e7aeedf84a90900ea25e07636ad08a35279"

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
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"

if [[ "${1:-}" == "--check-gpus-only" ]]; then
  df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'
  exec "${PY_EXE}" -B "${SCRIPT_DIR}/smoke_runner.py" --run-dir "${RUN_DIR}" --check-gpus-only
fi

{
  echo "[t042_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'
  test -f "${SEED_REF}"
  echo "${EXPECTED_REF_SHA256}  ${SEED_REF}" | sha256sum -c -
  "${PY_EXE}" -B "${SCRIPT_DIR}/smoke_runner.py" --run-dir "${RUN_DIR}" --check-gpus-only
} 2>&1 | tee -a "${LOG}"

# Step 1A: 94 verified dev problems -> 4x TP=2 Schema extraction (>= 85 qualified & 0 leak proceeds)
set +e
T042_RUN_DIR="${RUN_DIR}/stage1a" PRO5000_BASE="${BASE}" bash "${SCRIPT_DIR}/run_4x_27b_schema.sh" \
  --ref-solutions-jsonl "${SEED_REF}" \
  --num-problems 100 \
  --seed 42 \
  --min-verified 94 \
  --min-qualified-records 85 \
  --concurrency 24 \
  --max-tokens 2048 2>&1 | tee -a "${LOG}"
RC_1A="${PIPESTATUS[0]}"
set -e

if [[ "${RC_1A}" -ne 0 ]]; then
  {
    echo "status: T042_STAGE1_STOPPED_AT_1A"
    echo "rc: ${RC_1A}"
  } 2>&1 | tee -a "${LOG}"
  exit "${RC_1A}"
fi

# Ensure all 8 GPUs have cleared CUDA allocations before 1B/1C vLLM launch
GPU_READY=0
for _ in $(seq 1 12); do
  if "${PY_EXE}" -B "${SCRIPT_DIR}/smoke_runner.py" --run-dir "${RUN_DIR}" --check-gpus-only >/dev/null 2>&1; then
    GPU_READY=1
    break
  fi
  sleep 5
done
if [[ "${GPU_READY}" -ne 1 ]]; then
  {
    echo "status: T042_STAGE1_GPUS_NOT_CLEARED_AFTER_1A"
    echo "rc: 3"
  } 2>&1 | tee -a "${LOG}"
  exit 3
fi

# Step 1B (+ auto A-line check -> 1C): Probe A -> Probe B on 1A-qualified subset
set +e
T042_RUN_DIR="${RUN_DIR}/stage1bc" PRO5000_BASE="${BASE}" bash "${SCRIPT_DIR}/run_probe.sh" \
  --mode pipeline \
  --schemas-jsonl "${RUN_DIR}/stage1a/qualified_schemas.jsonl" \
  --ref-solutions-jsonl "${SEED_REF}" \
  --num-problems 100 \
  --dialogues-per-problem 4 \
  --seed 42 \
  --bootstrap-draws 10000 2>&1 | tee -a "${LOG}"
RC_BC="${PIPESTATUS[0]}"
set -e

{
  echo "[t042_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "stage1_final_rc: ${RC_BC}"
} 2>&1 | tee -a "${LOG}"
exit "${RC_BC}"
