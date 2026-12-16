#!/usr/bin/env bash
# T-069 runner (Pro 5000):
#   --cpu-check-only : Stage 0 pure-CPU check (CUDA_VISIBLE_DEVICES="", nice -n 19,
#                      no GPU check, no servers): hashes, 94x8 clean-explanation
#                      cut/rejudge/pair counts, RAW/CLEAN/SFT checks, variant/seed/
#                      budget assertions, and both unit-test suites.
#   --preflight-only : same CPU checks without starting GPU servers.
#   --wait-for-gpus  : run CPU checks in foreground, then detach waiter (8 GPUs
#                      < 500 MiB & no compute apps for 10 min) -> smoke -> full
#                      post-test -> statistics -> release GPUs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_FILE="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T069_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
TEACHER_DIR="${T069_TEACHER_DIR:-${BASE}/weights/Qwen3.6-27B}"
STUDENT_DIR="${T069_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${T069_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"

T053_CODE_ROOT="${T069_T053_CODE_ROOT:-${BASE}/code/t053_code_v5}"

RUN_DIR="${T069_RUN_DIR:-${BASE}/runs/t069_clean_explain_v1}"
T063_RUN_DIR="${T069_T063_RUN_DIR:-${BASE}/runs/t063_example_homework_v1}"
T053_RUN_DIR="${T069_T053_RUN_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1}"
VAL_PARQUET="${T069_VAL_PARQUET:-${BASE}/data/routeA_t026/val.parquet}"
REF_SOLUTIONS="${T069_REF_SOLUTIONS:-${BASE}/runs/t042_smoke_run2/selfsolve/ref_solutions.jsonl}"
AUTHOR_LOOKUP="${T069_AUTHOR_LOOKUP:-${BASE}/runs/t042_method_split_dev94/author_transfer_lookup.json}"
SFT_TRANSCRIPT="${T069_SFT_TRANSCRIPT:-${T053_RUN_DIR}/stage3_eval/transcripts/dev100_27b_eval.jsonl}"
T064_POSTTEST="${T069_T064_POSTTEST:-${BASE}/runs/t064_same_batch_sft_v1/posttest/records.jsonl}"
T023_MEASURED="${T069_T023_MEASURED:-${BASE}/runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl}"

POSTTEST_CONCURRENCY="${T069_POSTTEST_CONCURRENCY:-24}"

WAIT_LOG="${RUN_DIR}/wait.log"
STAGE_LOG="${RUN_DIR}/stage1.log"
LOCK_FILE="${RUN_DIR}/wait.lock"

CPU_CHECK_ONLY=0
PREFLIGHT_ONLY=0
WAIT_FOR_GPUS=0
AFTER_WAIT=0
for arg in "$@"; do
  case "${arg}" in
    --cpu-check-only) CPU_CHECK_ONLY=1 ;;
    --preflight-only) PREFLIGHT_ONLY=1 ;;
    --wait-for-gpus) WAIT_FOR_GPUS=1 ;;
    --after-wait) AFTER_WAIT=1 ;;
    *) echo "unknown argument: ${arg}"; exit 64 ;;
  esac
done

umask 077
mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${T053_CODE_ROOT}:${CODE_ROOT}:${BASE}/source/EduardoRL"
export T069_T053_CODE_ROOT="${T053_CODE_ROOT}"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/cache/hf"
export TRITON_CACHE_DIR="${BASE}/cache/triton" TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm" XDG_CACHE_HOME="${BASE}/cache/xdg"
mkdir -p "${TMPDIR}"

PIDS=()
ACTIVE_PORTS=()
FINAL_STATUS="T069_STAGE1_ABORTED"
FINAL_RC=1

gpu_mem() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F', *' '{printf "%s,%s ", $1, $2}'
}

gpus_idle() {
  local m
  for m in $(gpu_mem); do [[ "${m#*,}" -le 50 ]] || return 1; done
}

stop_servers() {
  local pid alive p
  for p in ${ACTIVE_PORTS[@]+"${ACTIVE_PORTS[@]}"}; do
    pkill -f -- "--port ${p}( |$)" 2>/dev/null || true
  done
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  for _ in $(seq 1 30); do
    alive=0
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do
      if kill -0 "${pid}" 2>/dev/null; then alive=1; fi
    done
    [[ "${alive}" -eq 0 ]] && break
    sleep 1
  done
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    kill -KILL -- "-${pid}" 2>/dev/null || true
  done
  PIDS=()
  ACTIVE_PORTS=()
}

alloc_ports() {
  "${PY_EXE}" -B -c "
import socket, sys
n = int(sys.argv[1])
socks = []
for _ in range(n):
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    socks.append(s)
print(' '.join(str(s.getsockname()[1]) for s in socks))
for s in socks:
    s.close()
" "$1"
}

wait_ready() {
  local port="$1" pid="$2" name="$3"
  for _ in $(seq 1 450); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "server_died: ${name}"
      return 1
    fi
    if "${PY_EXE}" -B -c "import urllib.request as u; u.urlopen('http://127.0.0.1:${port}/v1/models', timeout=5)" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "server_timeout: ${name}"
  return 1
}

SERVER_ENV=(
  "LD_LIBRARY_PATH=${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  HF_HUB_OFFLINE=1
  HF_DATASETS_OFFLINE=1
  TRANSFORMERS_OFFLINE=1
  HF_HUB_DISABLE_TELEMETRY=1
  VLLM_NO_USAGE_STATS=1
  NO_PROXY=127.0.0.1,localhost,::1
  no_proxy=127.0.0.1,localhost,::1
)

start_student() {
  local gpus="$1" port="$2" idx="$3"
  setsid env CUDA_VISIBLE_DEVICES="${gpus}" "${SERVER_ENV[@]}" \
    "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-local --host 127.0.0.1 \
    --port "${port}" --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 32768 \
    --max-num-seqs 256 --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/vllm_student_${idx}.log" 2>&1 < /dev/null &
  PIDS+=("$!")
  ACTIVE_PORTS+=("${port}")
}

start_judge() {
  local gpus="$1" port="$2"
  local extra=()
  if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
    extra+=("--language-model-only")
  fi
  setsid env CUDA_VISIBLE_DEVICES="${gpus}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN4_DIR}" --served-model-name judge-local --host 127.0.0.1 --port "${port}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
    --moe-backend triton --disable-flashinfer-autotune "${extra[@]}" \
    > "${RUN_DIR}/logs/vllm_judge.log" 2>&1 < /dev/null &
  PIDS+=("$!")
  ACTIVE_PORTS+=("${port}")
}

urls_from_ports() {
  local out=""
  local p
  for p in "$@"; do
    if [[ -n "${out}" ]]; then out="${out},"; fi
    out="${out}http://127.0.0.1:${p}/v1"
  done
  echo "${out}"
}

run_phase() {
  local phase="$1"
  shift
  "${PY_EXE}" -B -m training.t069_clean_explain.t069_stage1 \
    --phase "${phase}" \
    --run-dir "${RUN_DIR}" \
    --t063-run-dir "${T063_RUN_DIR}" \
    --val-parquet "${VAL_PARQUET}" \
    --ref-solutions-jsonl "${REF_SOLUTIONS}" \
    --author-lookup-json "${AUTHOR_LOOKUP}" \
    --t053-sft-transcript "${SFT_TRANSCRIPT}" \
    --t064-posttest-records "${T064_POSTTEST}" \
    --t023-measured-jsonl "${T023_MEASURED}" \
    --t053-code-root "${T053_CODE_ROOT}" \
    --teacher-model-dir "${TEACHER_DIR}" \
    --student-model-dir "${STUDENT_DIR}" \
    --posttest-concurrency "${POSTTEST_CONCURRENCY}" \
    "$@"
}

cpu_checks() {
  for p in "${PY_EXE}" "${T053_CODE_ROOT}/training/cs_bsp_t052/batch_n_clients.py" \
           "${VAL_PARQUET}" "${REF_SOLUTIONS}" "${AUTHOR_LOOKUP}" \
           "${T063_RUN_DIR}/explanations/rejudge.jsonl" "${SFT_TRANSCRIPT}"; do
    if [[ ! -e "${p}" ]]; then
      echo "missing_input: ${p}"
      FINAL_STATUS="T069_STAGE1_STOP_INPUT_MISSING"; FINAL_RC=2; return 2
    fi
  done
  if [[ "${CPU_CHECK_ONLY}" -eq 0 && "${PREFLIGHT_ONLY}" -eq 0 ]]; then
    for p in "${QWEN4_PY}" "${STUDENT_DIR}" "${QWEN4_DIR}"; do
      if [[ ! -e "${p}" ]]; then
        echo "missing_gpu_dep: ${p}"
        FINAL_STATUS="T069_STAGE1_STOP_INPUT_MISSING"; FINAL_RC=2; return 2
      fi
    done
  fi
  cd "${CODE_ROOT}"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest \
    training.t069_clean_explain.test_t069_stage0 \
    training.t069_clean_explain.test_t069_stage1 \
    || { FINAL_STATUS="T069_STAGE1_STOP_UNITTEST"; FINAL_RC=2; return 2; }
  CUDA_VISIBLE_DEVICES="" run_phase inputs \
    || { FINAL_STATUS="T069_STAGE1_STOP_INPUTS"; FINAL_RC=2; return 2; }
  CUDA_VISIBLE_DEVICES="" run_phase clean_audit \
    || { FINAL_STATUS="T069_STAGE1_STOP_CLEAN_AUDIT"; FINAL_RC=2; return 2; }
  CUDA_VISIBLE_DEVICES="" run_phase preflight \
    || { FINAL_STATUS="T069_STAGE1_STOP_PREFLIGHT"; FINAL_RC=2; return 2; }
  CUDA_VISIBLE_DEVICES="" run_phase checks \
    || { FINAL_STATUS="T069_STAGE1_STOP_CHECKS"; FINAL_RC=2; return 2; }
  CUDA_VISIBLE_DEVICES="" run_phase old_batch \
    || { FINAL_STATUS="T069_STAGE1_STOP_OLD_BATCH"; FINAL_RC=2; return 2; }
  return 0
}

on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  local had_servers=0
  [[ ${#PIDS[@]} -gt 0 ]] && had_servers=1
  stop_servers
  local released="ok"
  if [[ "${had_servers}" -eq 1 ]]; then
    released="timeout"
    for _ in $(seq 1 90); do
      if gpus_idle; then released="ok"; break; fi
      sleep 2
    done
  fi
  if [[ -f "${LOCK_FILE}" && "$(cat "${LOCK_FILE}" 2>/dev/null || true)" == "$$" ]]; then
    rm -f "${LOCK_FILE}"
  fi
  echo "==== T069 STAGE1 FINAL ===="
  echo "status: ${FINAL_STATUS}"
  echo "rc: ${FINAL_RC:-$rc}"
  if [[ "${had_servers}" -eq 1 ]]; then
    echo "gpu_release: ${released} / gpus_after: $(gpu_mem)"
  fi
  echo "finished: $(date -Is)"
  exit "${FINAL_RC:-$rc}"
}

echo "restate: T-069 card v3 + inbox #3: clean vs raw retest of T-063 rejudge.jsonl vs CS-BSP-27B-SFT, bf16, Agnes 0, Qwen4 judge, math-verify==0.8.0 / latex2sympy2_extended==1.10.2, seed prefix t069|, 16 attempts/context/line, no training"
echo "code_root: ${CODE_ROOT}"
echo "t053_code_root: ${T053_CODE_ROOT}"
echo "run_dir: ${RUN_DIR}"
echo "started: $(date -Is)"

# ── pure CPU modes (never touch or query GPUs) ───────────────────────────────
if [[ "${CPU_CHECK_ONLY}" -eq 1 || "${PREFLIGHT_ONLY}" -eq 1 ]]; then
  export CUDA_VISIBLE_DEVICES=""
  if cpu_checks; then
    echo "==== T069 CPU CHECK FINAL ===="
    echo "status: T069_CPU_CHECK_OK"
    echo "rc: 0"
    echo "calls: 0"
    echo "failures: 0"
    exit 0
  else
    echo "==== T069 CPU CHECK FINAL ===="
    echo "status: ${FINAL_STATUS:-T069_STAGE1_STOP_CPU_CHECKS}"
    echo "rc: ${FINAL_RC:-2}"
    echo "calls: 0"
    echo "failures: 1"
    exit "${FINAL_RC:-2}"
  fi
fi

echo "gpus_before: $(gpu_mem)"

# ── wait mode: CPU checks first, then hang in the background ─────────────────
if [[ "${WAIT_FOR_GPUS}" -eq 1 && "${AFTER_WAIT}" -eq 0 ]]; then
  trap - EXIT INT TERM
  if [[ -f "${LOCK_FILE}" ]]; then
    owner="$(cat "${LOCK_FILE}" 2>/dev/null || true)"
    if [[ -n "${owner}" ]] && kill -0 "${owner}" 2>/dev/null; then
      echo "status: T069_WAIT_ALREADY_RUNNING"
      echo "waiter_pid: ${owner}"
      exit 3
    fi
    rm -f "${LOCK_FILE}"
  fi
  cpu_checks || { echo "status: ${FINAL_STATUS:-T069_STAGE1_STOP_CPU_CHECKS}"; exit 2; }
  cd "${BASE}"
  [[ -f "${SCRIPT_FILE}" ]] || { echo "status: T069_WAIT_SCRIPT_MISSING"; exit 2; }
  setsid nohup bash "${SCRIPT_FILE}" --after-wait >> "${WAIT_LOG}" 2>&1 < /dev/null &
  child=$!
  echo "${child}" > "${LOCK_FILE}"
  echo "==== T069 WAIT ARM $(date -Is) pid=${child}" >> "${WAIT_LOG}"
  echo "status: T069_WAIT_ARMED"
  echo "waiter_pid: ${child}"
  echo "wait_log: ${WAIT_LOG}"
  echo "lock_file: ${LOCK_FILE}"
  exit 0
fi

if [[ "${AFTER_WAIT}" -eq 1 ]]; then
  trap on_exit EXIT INT TERM
  if [[ -f "${LOCK_FILE}" ]]; then
    owner="$(cat "${LOCK_FILE}" 2>/dev/null || true)"
    if [[ -n "${owner}" && "${owner}" != "$$" ]] && kill -0 "${owner}" 2>/dev/null; then
      echo "status: T069_WAIT_ALREADY_RUNNING"
      exit 3
    fi
  fi
  echo "$$" > "${LOCK_FILE}"
  echo "waiter_started: $(date -Is)"
  set +e
  "${PY_EXE}" -B -m training.t069_clean_explain.t069_wait \
    --wait-log "${WAIT_LOG}" --interval 60 --consecutive 10 --mem-limit-mib 500 --max-hours 48
  wait_rc=$?
  set -e
  if [[ "${wait_rc}" -eq 4 ]]; then
    FINAL_STATUS="T069_WAIT_TIMEOUT"; FINAL_RC=4; exit 4
  fi
  if [[ "${wait_rc}" -eq 5 ]]; then
    FINAL_STATUS="T069_WAIT_SMI_FAILED"; FINAL_RC=5; exit 5
  fi
  if [[ "${wait_rc}" -ne 0 ]]; then
    FINAL_STATUS="T069_WAIT_FAILED"; FINAL_RC="${wait_rc}"; exit "${wait_rc}"
  fi
  echo "wait_ready: $(date -Is)"
  exec > >(tee -a "${STAGE_LOG}") 2>&1
else
  trap on_exit EXIT INT TERM
  if ! gpus_idle; then
    FINAL_STATUS="T069_STAGE1_STOP_GPU_BUSY"; FINAL_RC=2; exit 2
  fi
  cpu_checks || { echo "status: ${FINAL_STATUS:-T069_STAGE1_STOP_CPU_CHECKS}"; exit 2; }
fi

# ── GPU stage: judge (GPU 0-1) + 6 students (GPU 2-7), smoke, posttest, stats
read -r -a PORTS <<< "$(alloc_ports 7)"
start_judge "0,1" "${PORTS[0]}"
for i in 0 1 2 3 4 5; do
  start_student "$((i + 2))" "${PORTS[$((i + 1))]}" "${i}"
done
wait_ready "${PORTS[0]}" "${PIDS[0]}" judge || { FINAL_STATUS="T069_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
for i in 0 1 2 3 4 5; do
  wait_ready "${PORTS[$((i + 1))]}" "${PIDS[$((i + 1))]}" "student${i}" \
    || { FINAL_STATUS="T069_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
done
echo "posttest_servers_ready: True"

STUDENT_URLS="$(urls_from_ports "${PORTS[1]}" "${PORTS[2]}" "${PORTS[3]}" "${PORTS[4]}" "${PORTS[5]}" "${PORTS[6]}")"
JUDGE_URL="http://127.0.0.1:${PORTS[0]}/v1"

SMOKE_TAG="$(date +%Y%m%d_%H%M%S)"
echo "smoke_tag: ${SMOKE_TAG}"
if ! run_phase smoke --smoke-tag "${SMOKE_TAG}" \
  --student-urls "${STUDENT_URLS}" --judge-url "${JUDGE_URL}"; then
  FINAL_STATUS="T069_STAGE1_STOP_SMOKE"; FINAL_RC=2; exit 2
fi

if ! run_phase posttest --student-urls "${STUDENT_URLS}" --judge-url "${JUDGE_URL}"; then
  FINAL_STATUS="T069_STAGE1_STOP_POSTTEST"; FINAL_RC=2; exit 2
fi

if ! run_phase stats; then
  FINAL_STATUS="T069_STAGE1_STOP_STATS"; FINAL_RC=2; exit 2
fi

FINAL_STATUS="T069_STAGE1_DONE"; FINAL_RC=0
exit 0
