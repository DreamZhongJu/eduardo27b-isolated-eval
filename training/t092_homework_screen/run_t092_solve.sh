#!/usr/bin/env bash
# J-001 local Qwen3.6-27B supplement solver (up to 4 x TP=2 = 8 idle GPUs, <= 10,800s total).
# - Strictly NO proxy modifications.
# - Read-only deps_l2s154/site added to PYTHONPATH for latex2sympy2==1.5.4 if present.
# - Fails loudly on nvidia-smi error, requires fresh RUN_DIR (unless --resume), verifies PGID & used GPU release.
set -euo pipefail

BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
FAST_PY="${PRO5000_PY:-${BASE}/envs/pro5000-fast/bin/python}"
MODEL_DIR="${T092_SOLVER_MODEL_DIR:-${BASE}/weights/Qwen3.6-27B}"
DEPS_L2S="${BASE}/runs/t074_grpo27b_v1/deps_l2s154/site"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${T092_RUN_DIR:-}"
QUEUE_PATH="${T092_QUEUE_PATH:-}"
OUT_PATH="${T092_OUT_PATH:-}"
BASE_PORT="${T092_SOLVER_BASE_PORT:-18510}"
MAX_WALL_S="${T092_MAX_WALL_S:-10800}"
PRIOR_ELAPSED_S="${T092_PRIOR_ELAPSED_S:-0}"
MAX_REPLICAS="${T092_MAX_REPLICAS:-4}"
CLEANUP_RESERVE_S=60

if [[ "${MAX_WALL_S}" -gt 10800 || "${MAX_WALL_S}" -lt 90 || "${PRIOR_ELAPSED_S}" -lt 0 ]]; then
  echo "status: T092_WALL_LIMIT_EXCEEDED"; echo "rc: 4"; exit 4
fi
if (( MAX_WALL_S + PRIOR_ELAPSED_S > 10800 )); then
  MAX_WALL_S=$(( 10800 - PRIOR_ELAPSED_S ))
  if (( MAX_WALL_S < 90 )); then
    echo "status: T092_TOTAL_3H_BUDGET_EXHAUSTED"; echo "rc: 2"; exit 2
  fi
fi
if [[ "${MAX_REPLICAS}" -gt 4 || "${MAX_REPLICAS}" -lt 1 ]]; then
  echo "status: T092_GPU_LIMIT_EXCEEDED"; echo "rc: 4"; exit 4
fi

if [[ -z "${RUN_DIR}" || -z "${QUEUE_PATH}" || -z "${OUT_PATH}" ]]; then
  echo "status: T092_SOLVE_ARGS_REQUIRED"
  echo "rc: 4"
  exit 4
fi
IS_RESUME=0
for arg in "$@"; do
  [[ "${arg}" == "--resume" ]] && IS_RESUME=1
done
if [[ -e "${RUN_DIR}" && "${IS_RESUME}" -eq 0 ]]; then
  if [[ ! -d "${RUN_DIR}" || -n "$(ls -A "${RUN_DIR}")" ]]; then
    echo "status: T092_RUN_DIR_NOT_FRESH"
    echo "rc: 4"
    exit 4
  fi
fi

export LD_LIBRARY_PATH="${BASE}/envs/pro5000-fast/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${CODE_ROOT}${DEPS_L2S:+:${DEPS_L2S}}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export TMPDIR="${BASE}/tmp"
mkdir -p "${VLLM_CACHE_ROOT}" "${TMPDIR}" "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"

SCRIPT_START_EPOCH="$(date +%s)"

if ! APPS_RAW="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"; then
  echo "status: T092_GPU_QUERY_FAILED"; echo "rc: 4"; exit 4
fi
if ! GPU_RAW="$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)"; then
  echo "status: T092_GPU_QUERY_FAILED"; echo "rc: 4"; exit 4
fi
BUSY_UUIDS="$(printf '%s\n' "${APPS_RAW}" | sed 's/ //g' | awk 'NF' | sort -u)"
IDLE_GPUS=()
while IFS=',' read -r gidx guuid gmem; do
  gidx="${gidx// /}"; guuid="${guuid// /}"; gmem="${gmem// /}"
  [[ -z "${gidx}" ]] && continue
  if (( gmem < 500 )) && ! grep -qxF "${guuid}" <<< "${BUSY_UUIDS}"; then
    IDLE_GPUS+=("${gidx}")
  fi
done <<< "${GPU_RAW}"

AVAIL_N="${#IDLE_GPUS[@]}"
if (( AVAIL_N < MAX_REPLICAS * 2 )); then
  MAX_REPLICAS=$(( AVAIL_N / 2 ))
fi
if (( MAX_REPLICAS < 1 )); then
  echo "status: T092_NO_TP2_PAIR_FREE"; echo "rc: 4"; exit 4
fi
USED_GPUS=$(( MAX_REPLICAS * 2 ))
USED_GPU_LIST=()
USED_GPU_UUID_LIST=()
for i in $(seq 0 $(( USED_GPUS - 1 ))); do
  gidx_sel="${IDLE_GPUS[$i]}"
  USED_GPU_LIST+=("${gidx_sel}")
  guuid_sel="$(printf '%s\n' "${GPU_RAW}" | awk -F',' -v idx="${gidx_sel}" '{gsub(/ /,""); if ($1==idx) print $2}')"
  USED_GPU_UUID_LIST+=("${guuid_sel}")
done

PIDS=()
CLEANED=0
cleanup() {
  local exit_rc=$?
  [[ "${CLEANED}" -eq 1 ]] && exit "${exit_rc}"
  CLEANED=1
  for pid in "${PIDS[@]}"; do
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  done
  local wait_end=$(( $(date +%s) + 20 ))
  while (( $(date +%s) < wait_end )); do
    local any_alive=0
    for pid in "${PIDS[@]}"; do
      if kill -0 -- "-${pid}" 2>/dev/null || kill -0 "${pid}" 2>/dev/null; then
        any_alive=1
      fi
    done
    [[ "${any_alive}" -eq 0 ]] && break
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
      survived_pgids=$(( survived_pgids + 1 ))
    fi
  done
  echo "survived_pgids: ${survived_pgids}"
  local release_bad=0
  [[ "${survived_pgids}" -gt 0 ]] && release_bad=1
  if AFTER_RAW="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null)" && \
     AFTER_APPS="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null)"; then
    local used_after="" leaked=0 app_leaked=0
    for i in "${!USED_GPU_LIST[@]}"; do
      local ug="${USED_GPU_LIST[$i]}" uu="${USED_GPU_UUID_LIST[$i]:-}" m
      m="$(printf '%s\n' "${AFTER_RAW}" | awk -F',' -v idx="${ug}" '{gsub(/ /,""); if ($1==idx) print $2}')"
      used_after="${used_after}${ug}:${m:-err}MiB "
      [[ -z "${m}" || "${m}" -ge 500 ]] && leaked=$(( leaked + 1 ))
      if [[ -n "${uu}" ]] && printf '%s\n' "${AFTER_APPS}" | sed 's/ //g' | grep -qxF "${uu}"; then
        app_leaked=$(( app_leaked + 1 ))
      fi
    done
    echo "used_gpus_after_release: ${used_after}"
    echo "used_gpus_leaked: ${leaked}"
    echo "used_gpu_apps_leaked: ${app_leaked}"
    [[ "${leaked}" -gt 0 || "${app_leaked}" -gt 0 ]] && release_bad=1
  else
    echo "used_gpus_after_release: query_failed"
    release_bad=1
  fi
  [[ "${release_bad}" -ne 0 && "${exit_rc}" -eq 0 ]] && exit 6
  exit "${exit_rc}"
}
trap cleanup EXIT INT TERM

URLS=""
for r in $(seq 0 $(( MAX_REPLICAS - 1 ))); do
  g0="${IDLE_GPUS[$(( r * 2 ))]}"
  g1="${IDLE_GPUS[$(( r * 2 + 1 ))]}"
  port=$(( BASE_PORT + r ))
  logf="${RUN_DIR}/logs/vllm_qwen36_r${r}.log"
  setsid env CUDA_VISIBLE_DEVICES="${g0},${g1}" \
    "${FAST_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_DIR}" \
    --served-model-name "qwen3.6-27b" \
    --host 127.0.0.1 --port "${port}" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 16384 \
    --max-num-seqs 256 \
    --tensor-parallel-size 2 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    >"${logf}" 2>&1 < /dev/null &
  PIDS+=("$!")
  URLS="${URLS:+${URLS},}http://127.0.0.1:${port}"
done

for r in $(seq 0 $(( MAX_REPLICAS - 1 ))); do
  port=$(( BASE_PORT + r ))
  pid="${PIDS[$r]}"
  ok=0
  while true; do
    ELAPSED=$(( $(date +%s) - SCRIPT_START_EPOCH ))
    if (( ELAPSED >= MAX_WALL_S - CLEANUP_RESERVE_S || ELAPSED >= 600 )); then
      break
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "status: T092_SOLVER_VLLM_EXITED_EARLY"; echo "rc: 5"; exit 5
    fi
    if "${FAST_PY}" -B -c "import urllib.request as u; u.urlopen('http://127.0.0.1:${port}/v1/models', timeout=5)" >/dev/null 2>&1; then
      ok=1; break
    fi
    sleep 5
  done
  if [[ "${ok}" -ne 1 ]]; then
    echo "status: T092_SOLVER_VLLM_HEALTH_TIMEOUT"; echo "rc: 5"; exit 5
  fi
done

ELAPSED=$(( $(date +%s) - SCRIPT_START_EPOCH ))
REM_WALL_S=$(( MAX_WALL_S - ELAPSED - CLEANUP_RESERVE_S ))
if (( REM_WALL_S <= 10 )); then
  echo "status: T092_WALL_BUDGET_EXHAUSTED_IN_STARTUP"; echo "rc: 2"; exit 2
fi

CONC="${T092_SOLVE_CONCURRENCY:-$(( MAX_REPLICAS * 16 ))}"
SUPP_TARGETS="${T092_SUPP_TARGETS_PATH:-}"
SUPP_OUT="${T092_SUPP_OUT_PATH:-}"
SUPP_EXCL="${T092_SUPP_EXCLUDE_SIDS:-}"
SUPP_CANDS="${T092_SUPP_CANDIDATES:-3}"

if [[ "${T092_SKIP_BATCH_SOLVE:-0}" != "1" ]]; then
  BS_RC=0
  timeout --signal=TERM "${REM_WALL_S}" "${FAST_PY}" -B -m t092_homework_screen.t092_cli batch-solve \
    --queue "${QUEUE_PATH}" \
    --out-jsonl "${OUT_PATH}" \
    --summary-json "${RUN_DIR}/batch_solve_summary.json" \
    --solver-vllm-urls "${URLS}" \
    --solver-model "qwen3.6-27b" \
    --solver-max-tokens "${T092_SOLVE_MAX_TOKENS:-2048}" \
    --concurrency "${CONC}" \
    --max-wall-seconds "${REM_WALL_S}" \
    "$@" || BS_RC=$?
  echo "batch_solve_rc: ${BS_RC}"
  echo "batch_solve_elapsed_s: $(( $(date +%s) - SCRIPT_START_EPOCH ))"
  [[ "${BS_RC}" -ne 0 ]] && exit "${BS_RC}"
fi

if [[ -n "${SUPP_TARGETS}" && -n "${SUPP_OUT}" ]]; then
  ELAPSED2=$(( $(date +%s) - SCRIPT_START_EPOCH ))
  REM_WALL2=$(( MAX_WALL_S - ELAPSED2 - CLEANUP_RESERVE_S ))
  if (( REM_WALL2 <= 30 )); then
    echo "status: T092_WALL_BUDGET_EXHAUSTED_BEFORE_SUPP_GEN"; echo "rc: 2"; exit 2
  fi
  SUPP_EXCL_ARGS=()
  if [[ -n "${SUPP_EXCL}" ]]; then
    SUPP_EXCL_ARGS=(--exclude-sids "${SUPP_EXCL}")
  fi
  SUPP_RESUME_ARGS=()
  [[ "${IS_RESUME}" -eq 1 ]] && SUPP_RESUME_ARGS=(--resume)
  timeout --signal=TERM "${REM_WALL2}" "${FAST_PY}" -B -m t092_homework_screen.t092_cli supp-hw-gen \
    --targets "${SUPP_TARGETS}" \
    --out-jsonl "${SUPP_OUT}" \
    --summary-json "${RUN_DIR}/supp_hw_gen_summary.json" \
    --solver-vllm-urls "${URLS}" \
    --solver-model "qwen3.6-27b" \
    --solver-max-tokens "${T092_SOLVE_MAX_TOKENS:-2048}" \
    --drafter-max-tokens "${T092_DRAFTER_MAX_TOKENS:-1536}" \
    --candidates-per-problem "${SUPP_CANDS}" \
    --concurrency "${CONC}" \
    --max-wall-seconds "${REM_WALL2}" \
    ${SUPP_EXCL_ARGS[@]+"${SUPP_EXCL_ARGS[@]}"} \
    ${SUPP_RESUME_ARGS[@]+"${SUPP_RESUME_ARGS[@]}"}
  echo "supp_hw_gen_elapsed_s: $(( $(date +%s) - SCRIPT_START_EPOCH ))"
fi
echo "solve_total_elapsed_s: $(( $(date +%s) - SCRIPT_START_EPOCH ))"
