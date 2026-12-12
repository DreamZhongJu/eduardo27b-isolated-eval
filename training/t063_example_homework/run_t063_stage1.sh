#!/usr/bin/env bash
# T-063 Stage 1 runner (Pro 5000, 8 GPUs, est. 2-2.5 h, STOP afterwards).
#
# One command runs download -> preflight -> smoke -> explanations -> post-test ->
# RLT forward pass -> statistics.  The download segment lives in the caller's
# command line because this script is inside the package:
#
#   cd "$BASE" && wget -O tmp/t063_stage1.zip "<zip url>" \
#     && echo "<zip sha256>  tmp/t063_stage1.zip" | sha256sum -c - \
#     && rm -rf code/t063_example_homework_v1 \
#     && unzip -q tmp/t063_stage1.zip -d code/t063_example_homework_v1 \
#     && bash code/t063_example_homework_v1/training/t063_example_homework/run_t063_stage1.sh
#
# Phases (each one is resumable, records land 0600 under the run directory):
#   0. preflight: prompt sha256, ref_solutions sha256, grader packages, 8 idle GPUs,
#      both unit-test modules.
#   1. smoke: 3 problems x 2 explanations x PA-0 / PA-3 / EX on 2 teacher replicas
#      (GPU 0-3) + Qwen4 judge (GPU 4-5) + 2 students (GPU 6-7); any technical
#      failure or hash mismatch stops the run.
#   2. explanations: 4 x Qwen3.6-27B TP=2 on GPU 0-7, 94 problems x 8 slots.
#   3. post-test: Qwen4 judge (GPU 0-1) + 6 students (GPU 2-7), both lines, 16 answers.
#   4. RLT forward pass: one student without prefix caching (GPU 0).  D7 is
#      descriptive only, so a failure here is recorded (d7_status: failed) and the
#      run continues; the final status becomes T063_STAGE1_DONE_D7_MISSING.
#   5. statistics: CPU only, main judge + D1-D10, machine receipt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T063_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
TEACHER_DIR="${T063_TEACHER_DIR:-${BASE}/weights/Qwen3.6-27B}"
STUDENT_DIR="${T063_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${T063_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"

RUN_DIR="${BASE}/runs/t063_example_homework_v1"
VAL_PARQUET="${T063_VAL_PARQUET:-${BASE}/data/routeA_t026/val.parquet}"
REF_SOLUTIONS="${T063_REF_SOLUTIONS:-${BASE}/runs/t042_smoke_run2/selfsolve/ref_solutions.jsonl}"
METHOD_SPLIT_LABELS="${T063_METHOD_SPLIT_LABELS:-${BASE}/runs/t042_method_split_dev94/method_split_pass_labels.jsonl}"
AUTHOR_LOOKUP="${T063_AUTHOR_LOOKUP:-}"
if [[ -z "${AUTHOR_LOOKUP}" ]]; then
  for d in t042_stage1_dev94_v2 t042_stage1_dev94 t042_method_split_dev94 t042_smoke_run2; do
    if [[ -f "${BASE}/runs/${d}/author_transfer_lookup.json" ]]; then
      AUTHOR_LOOKUP="${BASE}/runs/${d}/author_transfer_lookup.json"
      break
    fi
  done
fi

EXPLAIN_CONCURRENCY="${T063_EXPLAIN_CONCURRENCY:-16}"
POSTTEST_CONCURRENCY="${T063_POSTTEST_CONCURRENCY:-24}"
RLT_CONCURRENCY="${T063_RLT_CONCURRENCY:-8}"

umask 077
mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"
LOG="${RUN_DIR}/stage1.log"
exec > >(tee -a "${LOG}") 2>&1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/cache/hf"
export TRITON_CACHE_DIR="${BASE}/cache/triton" TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm" XDG_CACHE_HOME="${BASE}/cache/xdg"
mkdir -p "${TMPDIR}"

PIDS=()
ACTIVE_PORTS=()
FINAL_STATUS="T063_STAGE1_ABORTED"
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

wait_release() {
  local label="$1"
  for _ in $(seq 1 90); do
    if gpus_idle; then
      echo "gpu_release_${label}: ok"
      return 0
    fi
    sleep 2
  done
  echo "gpu_release_${label}: timeout"
  return 1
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

# pro5000-fast servers need the env's own libstdc++ (libicui18n.so.79 wants CXXABI_1.3.15)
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

start_teacher() {
  local gpus="$1" port="$2" idx="$3"
  setsid env CUDA_VISIBLE_DEVICES="${gpus}" "${SERVER_ENV[@]}" \
    "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${TEACHER_DIR}" --served-model-name t063-teacher --host 127.0.0.1 --port "${port}" \
    --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 32768 --max-num-seqs 128 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/vllm_teacher_${idx}.log" 2>&1 < /dev/null &
  PIDS+=("$!")
  ACTIVE_PORTS+=("${port}")
}

start_student() {
  local gpus="$1" port="$2" idx="$3" extra="${4:-}"
  local args=(--model "${STUDENT_DIR}" --served-model-name student-local --host 127.0.0.1
    --port "${port}" --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 32768
    --max-num-seqs 256 --tensor-parallel-size 1 --enable-chunked-prefill)
  if [[ "${extra}" != "no-prefix-cache" ]]; then
    args+=(--enable-prefix-caching)
  else
    args+=(--max-num-seqs 16)
  fi
  setsid env CUDA_VISIBLE_DEVICES="${gpus}" "${SERVER_ENV[@]}" \
    "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server "${args[@]}" \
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
  printf '%s' "${out}"
}

run_phase() {
  local phase="$1"
  shift
  set +e
  "${PY_EXE}" -B -m training.t063_example_homework.t063_stage1 --phase "${phase}" \
    --run-dir "${RUN_DIR}" --val-parquet "${VAL_PARQUET}" --ref-solutions-jsonl "${REF_SOLUTIONS}" \
    --author-lookup-json "${AUTHOR_LOOKUP}" --method-split-labels-jsonl "${METHOD_SPLIT_LABELS}" \
    --teacher-model-dir "${TEACHER_DIR}" --student-model-dir "${STUDENT_DIR}" \
    --expect-problems 94 --seed 42 --bootstrap-draws 10000 \
    --explain-concurrency "${EXPLAIN_CONCURRENCY}" \
    --posttest-concurrency "${POSTTEST_CONCURRENCY}" \
    --rlt-concurrency "${RLT_CONCURRENCY}" \
    "$@"
  local rc=$?
  set -e
  return "${rc}"
}

on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  stop_servers
  local released="timeout"
  for _ in $(seq 1 90); do
    if gpus_idle; then released="ok"; break; fi
    sleep 2
  done
  echo "==== T063 STAGE1 FINAL ===="
  echo "status: ${FINAL_STATUS}"
  echo "rc: ${FINAL_RC:-$rc}"
  echo "gpu_release: ${released} / gpus_after: $(gpu_mem)"
  echo "finished: $(date -Is)"
  exit "${FINAL_RC:-$rc}"
}
trap on_exit EXIT INT TERM

echo "restate: T-063 card v2 + inbox #10 (D'): all 94 dev problems, visible cap 8192, rejudge existing explanations + resample only short slots, then post-test / RLT / stats, cross-line main judge, bf16, Agnes 0, Qwen4 judge, math-verify==0.8.0 / latex2sympy2_extended==1.10.2, no training, speedup n/a"
echo "code_root: ${CODE_ROOT}"
echo "run_dir: ${RUN_DIR}"
echo "started: $(date -Is)"
echo "gpus_before: $(gpu_mem)"
echo "author_lookup: ${AUTHOR_LOOKUP:-MISSING}"

for f in "${VAL_PARQUET}" "${REF_SOLUTIONS}" "${TEACHER_DIR}/config.json" "${STUDENT_DIR}/config.json" "${QWEN4_DIR}/config.json"; do
  [[ -e "${f}" ]] || { echo "missing_input: ${f}"; FINAL_STATUS="T063_STAGE1_STOP_INPUT_MISSING"; FINAL_RC=2; exit 2; }
done
[[ -n "${AUTHOR_LOOKUP}" ]] || { echo "author_lookup_missing"; FINAL_STATUS="T063_STAGE1_STOP_AUTHOR_LOOKUP"; FINAL_RC=2; exit 2; }
if ! gpus_idle; then
  FINAL_STATUS="T063_STAGE1_STOP_GPU_BUSY"; FINAL_RC=2; exit 2
fi

cd "${CODE_ROOT}"
set +e
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t063_example_homework.test_t063_stage0 2>&1 | tail -n 4
UT0=${PIPESTATUS[0]}
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t063_example_homework.test_t063_stage1 2>&1 | tail -n 4
UT1=${PIPESTATUS[0]}
set -e
if [[ "${UT0}" -ne 0 || "${UT1}" -ne 0 ]]; then
  FINAL_STATUS="T063_STAGE1_STOP_UNITTEST"; FINAL_RC=2; exit 2
fi

if ! run_phase preflight; then
  FINAL_STATUS="T063_STAGE1_STOP_PREFLIGHT"; FINAL_RC=2; exit 2
fi
if [[ "${1:-}" == "--preflight-only" ]]; then
  FINAL_STATUS="T063_STAGE1_PREFLIGHT_ONLY"; FINAL_RC=0; exit 0
fi

# ── phase 1: smoke (teacher x2 + judge + students x2) ────────────────────────
SMOKE_TAG="$(date +%Y%m%d_%H%M%S)"
echo "smoke_tag: ${SMOKE_TAG}"
read -r -a SMOKE_PORTS <<< "$(alloc_ports 5)"
start_teacher "0,1" "${SMOKE_PORTS[0]}" 0
start_teacher "2,3" "${SMOKE_PORTS[1]}" 1
start_judge "4,5" "${SMOKE_PORTS[2]}"
start_student "6" "${SMOKE_PORTS[3]}" 0
start_student "7" "${SMOKE_PORTS[4]}" 1
wait_ready "${SMOKE_PORTS[0]}" "${PIDS[0]}" teacher0 || { FINAL_STATUS="T063_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
wait_ready "${SMOKE_PORTS[1]}" "${PIDS[1]}" teacher1 || { FINAL_STATUS="T063_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
wait_ready "${SMOKE_PORTS[2]}" "${PIDS[2]}" judge || { FINAL_STATUS="T063_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
wait_ready "${SMOKE_PORTS[3]}" "${PIDS[3]}" student0 || { FINAL_STATUS="T063_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
wait_ready "${SMOKE_PORTS[4]}" "${PIDS[4]}" student1 || { FINAL_STATUS="T063_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
echo "smoke_servers_ready: True"
if ! run_phase smoke --smoke-tag "${SMOKE_TAG}" \
  --teacher-urls "$(urls_from_ports "${SMOKE_PORTS[0]}" "${SMOKE_PORTS[1]}")" \
  --student-urls "$(urls_from_ports "${SMOKE_PORTS[3]}" "${SMOKE_PORTS[4]}")" \
  --judge-url "http://127.0.0.1:${SMOKE_PORTS[2]}/v1"; then
  FINAL_STATUS="T063_STAGE1_STOP_SMOKE"; FINAL_RC=2; exit 2
fi
stop_servers
wait_release smoke || { FINAL_STATUS="T063_STAGE1_STOP_GPU_RELEASE"; FINAL_RC=2; exit 2; }

# ── phase 2: explanations (teacher x4 on all 8 GPUs); rejudge when records exist ─
EXPLAIN_MODE=explain
if [[ -s "${RUN_DIR}/explanations/explanations.jsonl" ]]; then
  EXPLAIN_MODE=rejudge
fi
echo "explain_mode: ${EXPLAIN_MODE} / max_visible_tokens: 8192"
read -r -a TEACHER_PORTS <<< "$(alloc_ports 4)"
start_teacher "0,1" "${TEACHER_PORTS[0]}" 0
start_teacher "2,3" "${TEACHER_PORTS[1]}" 1
start_teacher "4,5" "${TEACHER_PORTS[2]}" 2
start_teacher "6,7" "${TEACHER_PORTS[3]}" 3
for i in 0 1 2 3; do
  wait_ready "${TEACHER_PORTS[$i]}" "${PIDS[$i]}" "teacher${i}" || { FINAL_STATUS="T063_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
done
echo "explain_servers_ready: True"
if ! run_phase "${EXPLAIN_MODE}" --teacher-urls "$(urls_from_ports "${TEACHER_PORTS[@]}")"; then
  FINAL_STATUS="T063_STAGE1_STOP_EXPLAIN"; FINAL_RC=2; exit 2
fi
stop_servers
wait_release explain || { FINAL_STATUS="T063_STAGE1_STOP_GPU_RELEASE"; FINAL_RC=2; exit 2; }

# ── phase 3: post-test (judge + 6 students) ──────────────────────────────────
read -r -a POST_PORTS <<< "$(alloc_ports 7)"
start_judge "0,1" "${POST_PORTS[0]}"
for i in 1 2 3 4 5 6; do
  start_student "$((i + 1))" "${POST_PORTS[$i]}" "${i}"
done
wait_ready "${POST_PORTS[0]}" "${PIDS[0]}" judge || { FINAL_STATUS="T063_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
for i in 1 2 3 4 5 6; do
  wait_ready "${POST_PORTS[$i]}" "${PIDS[$i]}" "student${i}" || { FINAL_STATUS="T063_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
done
echo "posttest_servers_ready: True"
if ! run_phase posttest \
  --student-urls "$(urls_from_ports "${POST_PORTS[1]}" "${POST_PORTS[2]}" "${POST_PORTS[3]}" "${POST_PORTS[4]}" "${POST_PORTS[5]}" "${POST_PORTS[6]}")" \
  --judge-url "http://127.0.0.1:${POST_PORTS[0]}/v1"; then
  FINAL_STATUS="T063_STAGE1_STOP_POSTTEST"; FINAL_RC=2; exit 2
fi
stop_servers
wait_release posttest || { FINAL_STATUS="T063_STAGE1_STOP_GPU_RELEASE"; FINAL_RC=2; exit 2; }

# ── phase 4: RLT forward pass (one student, no prefix caching) ───────────────
# D7 is descriptive only: any failure here is recorded and the run continues.
D7_STATUS="failed"
read -r -a RLT_PORTS <<< "$(alloc_ports 1)"
start_student "0" "${RLT_PORTS[0]}" rlt no-prefix-cache
if wait_ready "${RLT_PORTS[0]}" "${PIDS[0]}" rlt_student; then
  echo "rlt_server_ready: True"
  run_phase rlt --rlt-url "http://127.0.0.1:${RLT_PORTS[0]}/v1" || true
  D7_STATUS="$(grep -E '^d7_status: (computed|failed)$' "${LOG}" | tail -n 1 | awk '{print $2}' || true)"
  D7_STATUS="${D7_STATUS:-failed}"
  echo "d7_status_from_receipt: ${D7_STATUS}"
fi
stop_servers
wait_release rlt || { FINAL_STATUS="T063_STAGE1_STOP_GPU_RELEASE"; FINAL_RC=2; exit 2; }

# ── phase 5: statistics (CPU only) ───────────────────────────────────────────
if ! run_phase stats --d7-status "${D7_STATUS}"; then
  FINAL_STATUS="T063_STAGE1_STOP_STATS"; FINAL_RC=2; exit 2
fi
DRIVER_STATUS="$(grep -E '^status: T063_STAGE1_' "${LOG}" 2>/dev/null | tail -n 1 | awk '{print $2}')" || DRIVER_STATUS=""
FINAL_STATUS="${DRIVER_STATUS:-T063_STAGE1_DONE}"
FINAL_RC=0
echo "stage1_stop: Stage 1 finished, STOP for dual review"
exit 0
