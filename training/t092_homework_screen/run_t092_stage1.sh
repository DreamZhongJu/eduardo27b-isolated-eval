#!/usr/bin/env bash
# J-001 (org T-092) Stage 1 launcher on Pro 5000 (inventory / smoke / calibrate / screen).
# - Stops immediately if nvidia-smi fails (no masked errors).
# - Requires a FRESH run directory for each run (never truncates old logs; only --resume reuses).
# - Uses ONLY idle GPUs (VRAM < 500 MiB and no compute app on that GPU UUID; ignores GPU 6 util).
# - Max 8 GPUs (up to 4 x TP=2 Qwen4-35B-A3B replicas).
# - Shared total wall-time budget <= 10,800s (smoke <= 600s) covering startup + run + bounded cleanup.
# - Cleanup signals ALL spawned process groups together (TERM -> max 20s wait -> KILL), verifies PGID exit & USED GPUs freed.
set -euo pipefail

MODE="${1:-inventory}"
shift || true

BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
QWEN4_ENV_DIR="${T092_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
FAST_PY="${PRO5000_PY:-${BASE}/envs/pro5000-fast/bin/python}"
QWEN4_MODEL_DIR="${T092_QWEN4_MODEL_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${T092_RUN_DIR:-}"
BASE_PORT="${T092_BASE_PORT:-18410}"
MAX_WALL_S="${T092_MAX_WALL_S:-10800}"
PRIOR_ELAPSED_S="${T092_PRIOR_ELAPSED_S:-0}"
MAX_REPLICAS="${T092_MAX_REPLICAS:-4}"
CLEANUP_RESERVE_S=60

if [[ -z "${RUN_DIR}" ]]; then
  echo "status: T092_RUN_DIR_REQUIRED"
  echo "rc: 4"
  exit 4
fi

# Check whether --resume is passed (only valid for screen mode).
IS_RESUME=0
for arg in "$@"; do
  if [[ "${arg}" == "--resume" ]]; then
    IS_RESUME=1
  fi
done

if [[ -e "${RUN_DIR}" ]]; then
  if [[ "${MODE}" == "screen" && "${IS_RESUME}" -eq 1 ]]; then
    true
  elif [[ -d "${RUN_DIR}" && -z "$(ls -A "${RUN_DIR}")" ]]; then
    true
  else
    echo "status: T092_RUN_DIR_NOT_FRESH"
    echo "rc: 4"
    exit 4
  fi
fi

DEPS_L2S="${BASE}/runs/t074_grpo27b_v1/deps_l2s154/site"
export PYTHONPATH="${CODE_ROOT}${DEPS_L2S:+:${DEPS_L2S}}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export TMPDIR="${BASE}/tmp"
mkdir -p "${VLLM_CACHE_ROOT}" "${TMPDIR}"

if [[ "${MODE}" == "smoke" ]]; then
  if [[ "${MAX_WALL_S}" -gt 600 ]]; then
    MAX_WALL_S=600
  fi
  if [[ "${MAX_REPLICAS}" -gt 1 ]]; then
    MAX_REPLICAS=1
  fi
fi

if [[ "${MAX_WALL_S}" -gt 10800 || "${MAX_WALL_S}" -lt 90 || "${PRIOR_ELAPSED_S}" -lt 0 ]]; then
  echo "status: T092_WALL_LIMIT_EXCEEDED"
  echo "rc: 4"
  exit 4
fi
if (( MAX_WALL_S + PRIOR_ELAPSED_S > 10800 )); then
  MAX_WALL_S=$(( 10800 - PRIOR_ELAPSED_S ))
  if (( MAX_WALL_S < 90 )); then
    echo "status: T092_TOTAL_3H_BUDGET_EXHAUSTED"
    echo "rc: 2"
    exit 2
  fi
fi
if [[ "${MAX_REPLICAS}" -gt 4 || "${MAX_REPLICAS}" -lt 1 ]]; then
  echo "status: T092_GPU_LIMIT_EXCEEDED"
  echo "rc: 4"
  exit 4
fi

SCRIPT_START_EPOCH="$(date +%s)"
mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"

# Mode: 0-GPU read-only deep inventory (always writes to fresh RUN_DIR, GPU masked explicitly)
if [[ "${MODE}" == "inventory" ]]; then
  exec env CUDA_VISIBLE_DEVICES="" "${FAST_PY}" -B -m t092_homework_screen.t092_cli inventory \
    --base-dir "${BASE}" \
    --check-imports \
    --out-json "${RUN_DIR}/inventory_summary.json" \
    "$@"
fi

case "${MODE}" in
  smoke|calibrate|screen) ;;
  *)
    echo "status: T092_UNKNOWN_MODE"
    echo "rc: 5"
    exit 5
    ;;
esac

# Fail loudly if nvidia-smi fails (NEVER mask GPU query errors!)
if ! APPS_RAW="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"; then
  echo "status: T092_GPU_QUERY_FAILED"
  echo "rc: 4"
  exit 4
fi
if ! GPU_RAW="$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)"; then
  echo "status: T092_GPU_QUERY_FAILED"
  echo "rc: 4"
  exit 4
fi
BUSY_UUIDS="$(printf '%s\n' "${APPS_RAW}" | sed 's/ //g' | awk 'NF' | sort -u)"

IDLE_GPUS=()
while IFS=',' read -r gidx guuid gmem; do
  gidx="${gidx// /}"
  guuid="${guuid// /}"
  gmem="${gmem// /}"
  if [[ -z "${gidx}" ]]; then
    continue
  fi
  if (( gmem < 500 )) && ! grep -qxF "${guuid}" <<< "${BUSY_UUIDS}"; then
    IDLE_GPUS+=("${gidx}")
  fi
done <<< "${GPU_RAW}"

AVAIL_N="${#IDLE_GPUS[@]}"
NEED_N=$((MAX_REPLICAS * 2))
if [[ "${AVAIL_N}" -lt "${NEED_N}" ]]; then
  MAX_REPLICAS=$((AVAIL_N / 2))
fi
if [[ "${MAX_REPLICAS}" -lt 1 ]]; then
  echo "status: T092_NO_TP2_PAIR_FREE"
  echo "rc: 4"
  echo "idle_gpus: ${AVAIL_N}"
  exit 4
fi
if [[ "${MAX_REPLICAS}" -gt 4 ]]; then
  MAX_REPLICAS=4
fi
USED_GPUS=$((MAX_REPLICAS * 2))
USED_GPU_LIST=()
USED_GPU_UUID_LIST=()
for i in $(seq 0 $((USED_GPUS - 1))); do
  gidx_sel="${IDLE_GPUS[$i]}"
  USED_GPU_LIST+=("${gidx_sel}")
  guuid_sel="$(printf '%s\n' "${GPU_RAW}" | awk -F',' -v idx="${gidx_sel}" '{gsub(/ /,""); if ($1==idx) print $2}')"
  USED_GPU_UUID_LIST+=("${guuid_sel}")
done
DEFAULT_CONC="${T092_CONCURRENCY:-$((MAX_REPLICAS * 16))}"

PIDS=()
CLEANED=0
cleanup() {
  local exit_rc=$?
  if [[ "${CLEANED}" -eq 1 ]]; then
    exit "${exit_rc}"
  fi
  CLEANED=1
  # Send TERM to ALL spawned process groups simultaneously
  for pid in "${PIDS[@]}"; do
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  done
  # Bounded 20s wait across ALL process groups (not 4x20s!)
  local wait_end=$(( $(date +%s) + 20 ))
  while (( $(date +%s) < wait_end )); do
    local any_alive=0
    for pid in "${PIDS[@]}"; do
      if kill -0 -- "-${pid}" 2>/dev/null || kill -0 "${pid}" 2>/dev/null; then
        any_alive=1
      fi
    done
    if [[ "${any_alive}" -eq 0 ]]; then
      break
    fi
    sleep 1
  done
  local survived_pgids=0
  for pid in "${PIDS[@]}"; do
    if kill -0 -- "-${pid}" 2>/dev/null || kill -0 "${pid}" 2>/dev/null; then
      kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    fi
  done
  sleep 2
  for pid in "${PIDS[@]}"; do
    if kill -0 -- "-${pid}" 2>/dev/null || kill -0 "${pid}" 2>/dev/null; then
      survived_pgids=$((survived_pgids + 1))
    fi
  done
  echo "survived_pgids: ${survived_pgids}"
  local release_bad=0
  if [[ "${survived_pgids}" -gt 0 ]]; then
    release_bad=1
  fi
  if AFTER_RAW="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null)" && \
     AFTER_APPS="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null)"; then
    local used_after=""
    local leaked=0
    local app_leaked=0
    for i in "${!USED_GPU_LIST[@]}"; do
      local ug="${USED_GPU_LIST[$i]}"
      local uu="${USED_GPU_UUID_LIST[$i]:-}"
      local m
      m="$(printf '%s\n' "${AFTER_RAW}" | awk -F',' -v idx="${ug}" '{gsub(/ /,""); if ($1==idx) print $2}')"
      used_after="${used_after}${ug}:${m:-err}MiB "
      if [[ -z "${m}" || "${m}" -ge 500 ]]; then
        leaked=$((leaked + 1))
      fi
      if [[ -n "${uu}" ]] && printf '%s\n' "${AFTER_APPS}" | sed 's/ //g' | grep -qxF "${uu}"; then
        app_leaked=$((app_leaked + 1))
      fi
    done
    echo "used_gpus_after_release: ${used_after}"
    echo "used_gpus_leaked: ${leaked}"
    echo "used_gpu_apps_leaked: ${app_leaked}"
    if [[ "${leaked}" -gt 0 || "${app_leaked}" -gt 0 ]]; then
      release_bad=1
    fi
  else
    echo "used_gpus_after_release: query_failed"
    release_bad=1
  fi
  if [[ "${release_bad}" -ne 0 && "${exit_rc}" -eq 0 ]]; then
    exit 6
  fi
  exit "${exit_rc}"
}
trap cleanup EXIT INT TERM

EXTRA_Q4_FLAGS=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4_FLAGS+=("--language-model-only")
fi

URLS=""
for r in $(seq 0 $((MAX_REPLICAS - 1))); do
  g0="${IDLE_GPUS[$((r * 2))]}"
  g1="${IDLE_GPUS[$((r * 2 + 1))]}"
  port=$((BASE_PORT + r))
  logf="${RUN_DIR}/logs/vllm_qwen4_r${r}.log"
  setsid env CUDA_VISIBLE_DEVICES="${g0},${g1}" \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN4_MODEL_DIR}" \
    --served-model-name "qwen4-35b-a3b" \
    --host 127.0.0.1 --port "${port}" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 32768 \
    --max-num-seqs 256 \
    --tensor-parallel-size 2 \
    --trust-remote-code \
    --enable-prefix-caching \
    --reasoning-parser qwen4 \
    --moe-backend triton \
    --disable-flashinfer-autotune \
    "${EXTRA_Q4_FLAGS[@]}" \
    >"${logf}" 2>&1 < /dev/null &
  PIDS+=("$!")
  URLS="${URLS:+${URLS},}http://127.0.0.1:${port}"
done

# Wait for all replicas healthy within shared total wall-clock budget (reserve 60s cleanup).
for r in $(seq 0 $((MAX_REPLICAS - 1))); do
  port=$((BASE_PORT + r))
  pid="${PIDS[$r]}"
  ok=0
  while true; do
    ELAPSED=$(( $(date +%s) - SCRIPT_START_EPOCH ))
    if (( ELAPSED >= MAX_WALL_S - CLEANUP_RESERVE_S || ELAPSED >= 600 )); then
      break
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "status: T092_VLLM_EXITED_EARLY"
      echo "rc: 5"
      exit 5
    fi
    if "${FAST_PY}" -B -c "import urllib.request as u; u.urlopen('http://127.0.0.1:${port}/v1/models', timeout=5)" >/dev/null 2>&1; then
      ok=1
      break
    fi
    sleep 5
  done
  if [[ "${ok}" -ne 1 ]]; then
    echo "status: T092_VLLM_HEALTH_TIMEOUT"
    echo "rc: 5"
    exit 5
  fi
done

ELAPSED=$(( $(date +%s) - SCRIPT_START_EPOCH ))
REM_WALL_S=$(( MAX_WALL_S - ELAPSED - CLEANUP_RESERVE_S ))
if (( REM_WALL_S <= 10 )); then
  echo "status: T092_WALL_BUDGET_EXHAUSTED_IN_STARTUP"
  echo "rc: 2"
  exit 2
fi

if [[ "${MODE}" == "smoke" ]]; then
  timeout --signal=TERM "${REM_WALL_S}" "${FAST_PY}" -B -m t092_homework_screen.t092_cli calibrate \
    --run-dir "${RUN_DIR}" \
    --vllm-urls "${URLS}" \
    --concurrency "${DEFAULT_CONC}" \
    --num-gpus "${USED_GPUS}" \
    --max-wall-seconds "${REM_WALL_S}" \
    --smoke \
    "$@"
else
  timeout --signal=TERM "${REM_WALL_S}" "${FAST_PY}" -B -m t092_homework_screen.t092_cli "${MODE}" \
    --run-dir "${RUN_DIR}" \
    --vllm-urls "${URLS}" \
    --concurrency "${DEFAULT_CONC}" \
    --num-gpus "${USED_GPUS}" \
    --max-wall-seconds "${REM_WALL_S}" \
    "$@"
fi
