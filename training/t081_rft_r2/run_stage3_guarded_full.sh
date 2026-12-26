#!/usr/bin/env bash
# T-081 Stage 3 Guarded Dev-500 Full Launcher (Inbox #19 B.2):
#   - Does NOT modify kit v10 files; invokes kit v10's untouched eval_r2_dev500.py.
#   - Locks RUN_DIR to fixed default (${WORK}/run_v1) and refuses --run-dir / --mode overrides.
#   - Atomically creates single-launch marker (O_CREAT|O_EXCL) before creating stage3_full/
#     or starting any vLLM server; stops immediately if any formal artifact or marker exists.
#   - Compares all 3 measured merged-weight manifest SHA-256s against locked Stage 2 values.
#   - Enforces same-batch Wave 1 -> Wave 2 gate (refuses wrong/duplicate/missing keys).
set -euo pipefail

EXPECTED_AUTHOR_ARG=""
EXPECTED_A7_SHA="${T081_EXPECTED_A7_SHA256:-79cc4dc9579fc971acf7f393f5b129f335ba9ce23110a8faad2a6cc1a7e6fb3c}"
EXPECTED_SEL_SHA="${T081_EXPECTED_R2_SEL_SHA256:-0ae1b9b868f8c07e14df05b82b921fcc85664db7609b77a831638450c8c37c4b}"
EXPECTED_RAND_SHA="${T081_EXPECTED_R2_RAND_SHA256:-71639116fac1926b08fa237287238b20a1c21c20b02d3bf8049e7bf8078acca1}"

while [ $# -gt 0 ]; do
  case "$1" in
    --expected-author-problems) EXPECTED_AUTHOR_ARG="${2:-}"; shift 2;;
    --expected-a7-weight-sha256) EXPECTED_A7_SHA="${2:-}"; shift 2;;
    --expected-r2-sel-weight-sha256) EXPECTED_SEL_SHA="${2:-}"; shift 2;;
    --expected-r2-rand-weight-sha256) EXPECTED_RAND_SHA="${2:-}"; shift 2;;
    --run-dir|--mode)
      echo "ERROR: $1 override is forbidden; run_stage3_guarded_full.sh is locked to fixed default RUN_DIR and mode=full" >&2
      exit 2;;
    *) echo "ERROR unknown arg: $1" >&2; exit 2;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T081_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T081_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
SHM="${T081_SHM_ROOT:-/dev/shm/zhujie_a_group}"

QWEN_BASE="${T081_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
STUDENT_DIR="${T081_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${T081_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
A7_ADAPTER_DIR="${T081_A7_ADAPTER_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup}"
A7_MERGED_DIR="${T081_A7_MERGED_DIR:-${SHM}/t053_work/cs_bsp_27b_sft_merged}"
WORK="${T081_WORK_ROOT:-${SHM}/t081_work}"
SEL_MERGED_DIR="${T081_SEL_MERGED_DIR:-${WORK}/r2_sel_27b_merged}"
RAND_MERGED_DIR="${T081_RAND_MERGED_DIR:-${WORK}/r2_rand_27b_merged}"
EXPECTED_AUTHOR="${EXPECTED_AUTHOR_ARG:-${T081_EXPECTED_AUTHOR_PROBLEMS:-394}}"

# Fixed default RUN_DIR and OUT_DIR (never overridden)
if [ -n "${T081_RUN_DIR:-}" ] && [ "${T081_RUN_DIR}" != "${WORK}/run_v1" ]; then
  echo "ERROR: T081_RUN_DIR override is forbidden; expected ${WORK}/run_v1, got ${T081_RUN_DIR}" >&2
  exit 2
fi
RUN_DIR="${WORK}/run_v1"
OUT_DIR="${RUN_DIR}/stage3_full"
MODE="full"

for p in "${RUN_DIR}" "${OUT_DIR}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*|*t056_test*) echo "ERROR forbidden test path: ${p}" >&2; exit 2;; esac
done

umask 077
export TMPDIR="${WORK}/tmp"
export VLLM_CACHE_ROOT="${WORK}/cache/vllm"
export TRITON_CACHE_DIR="${WORK}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${WORK}/cache/inductor"
export XDG_CACHE_HOME="${WORK}/cache/xdg"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== [0/6] Single-launch atomic guard (fixed RUN_DIR=${RUN_DIR}; refuses existing marker or formal artifacts) ==="
GUARD_OUT="$("${PY_EXE}" -m training.t081_rft_r2.stage3_launch_guard --work-root "${WORK}" acquire)"
echo "${GUARD_OUT}"
BATCH_ID="$(echo "${GUARD_OUT}" | "${PY_EXE}" -c 'import json, sys; raw="\n".join(l for l in sys.stdin if not l.startswith(("status:","rc:"))); print(json.loads(raw)["batch_id"])')"
[ -n "${BATCH_ID}" ] || { echo "ERROR: failed to acquire batch_id" >&2; exit 2; }
echo "batch_id: ${BATCH_ID}"

mkdir -p "${WORK}" "${RUN_DIR}" "${OUT_DIR}/logs" "${TMPDIR}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${XDG_CACHE_HOME}"
chmod 700 "${WORK}" "${RUN_DIR}"

echo "=== [1/6] Verify grader versions, /dev/shm write-dir lock, 8 idle GPUs & /dev/shm gate BEFORE launching services ==="
"${PY_EXE}" -c "
import importlib.metadata as md, json, sys
from training.t081_rft_r2.runtime_guards import compute_required_shm_gib, run_preflight_guards
assert md.version('math-verify') == '0.8.0'
assert md.version('latex2sympy2-extended') == '1.10.2'
req_shm = compute_required_shm_gib(3, a7_merged_dir='${A7_MERGED_DIR}')
res = run_preflight_guards(
    required_gpus=8,
    min_shm_free_gib=req_shm,
    write_dirs=[
        '${WORK}', '${RUN_DIR}', '${OUT_DIR}',
        '${TMPDIR}', '${VLLM_CACHE_ROOT}', '${TRITON_CACHE_DIR}',
        '${TORCHINDUCTOR_CACHE_DIR}', '${XDG_CACHE_HOME}',
    ],
    merged_dirs=['${A7_MERGED_DIR}', '${SEL_MERGED_DIR}', '${RAND_MERGED_DIR}'],
)
print(json.dumps(res, indent=2, sort_keys=True))
sys.exit(0 if res['ok'] else 2)
"

echo "=== [2/6] Verify/auto-remerge A7, measure ALL 3 merged weights & verify against locked hashes ==="
WEIGHT_JSON="${OUT_DIR}/stage3_weight_preflight.json"
"${PY_EXE}" -m training.t081_rft_r2.weight_preflight \
  --base-model "${QWEN_BASE}" \
  --a7-merged-dir "${A7_MERGED_DIR}" \
  --a7-adapter-dir "${A7_ADAPTER_DIR}" \
  --allow-a7-remerge \
  --r2-sel-merged-dir "${SEL_MERGED_DIR}" \
  --r2-rand-merged-dir "${RAND_MERGED_DIR}" \
  --out-json "${WEIGHT_JSON}"

A7_SHA="$("${PY_EXE}" -c "import json; print(json.load(open('${WEIGHT_JSON}'))['a7_weight_sha256'])")"
R2_SEL_SHA="$("${PY_EXE}" -c "import json; print(json.load(open('${WEIGHT_JSON}'))['r2_sel_weight_sha256'])")"
R2_RAND_SHA="$("${PY_EXE}" -c "import json; print(json.load(open('${WEIGHT_JSON}'))['r2_rand_weight_sha256'])")"
[ "${A7_SHA}" = "${EXPECTED_A7_SHA}" ] || { echo "ERROR: A7 manifest SHA-256 mismatch: ${A7_SHA} != ${EXPECTED_A7_SHA}" >&2; exit 2; }
[ "${R2_SEL_SHA}" = "${EXPECTED_SEL_SHA}" ] || { echo "ERROR: R2-sel manifest SHA-256 mismatch: ${R2_SEL_SHA} != ${EXPECTED_SEL_SHA}" >&2; exit 2; }
[ "${R2_RAND_SHA}" = "${EXPECTED_RAND_SHA}" ] || { echo "ERROR: R2-rand manifest SHA-256 mismatch: ${R2_RAND_SHA} != ${EXPECTED_RAND_SHA}" >&2; exit 2; }
echo "status: THREE_ARM_MANIFEST_SHA256_LOCKED_MATCH"

echo "=== [3/6] Prepare Dev-500 problem list & bind same-batch spec ==="
DEV500_JSON="${OUT_DIR}/dev500_ids.json"
PROBS_JSONL="${OUT_DIR}/stage3_dev500_problems.jsonl"
"${PY_EXE}" -m training.t081_rft_r2.prepare_problem_lists stage3-dev500 \
  --dev500-jsonl "${BASE}/runs/t054_w2_inventory_v1/dev500_ids.jsonl" \
  --expected-author-problems "${EXPECTED_AUTHOR}" \
  --out-jsonl "${PROBS_JSONL}" --out-ids-json "${DEV500_JSON}"

"${PY_EXE}" -m training.t081_rft_r2.stage3_launch_guard --work-root "${WORK}" bind-batch \
  --batch-id "${BATCH_ID}" \
  --weight-preflight-json "${WEIGHT_JSON}" \
  --problems-jsonl "${PROBS_JSONL}" \
  --tokenizer-dir "${QWEN_BASE}" \
  --expected-a7-weight-sha256 "${EXPECTED_A7_SHA}" \
  --expected-r2-sel-weight-sha256 "${EXPECTED_SEL_SHA}" \
  --expected-r2-rand-weight-sha256 "${EXPECTED_RAND_SHA}"

PIDS=()
PID_SLOT23=""
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 5
  for pid in "${PIDS[@]:-}"; do
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  done
  sleep 2
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true
}
trap cleanup EXIT

read -r P_A7 P_SEL P_RAND P_Q4 P_S0 P_S1 <<< "$("${PY_EXE}" -c '
import socket
socks, ports = [], []
for _ in range(6):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); ports.append(str(s.getsockname()[1])); socks.append(s)
for s in socks: s.close()
print(" ".join(ports))
')"

EXTRA_27B=()
if "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_27B+=("--language-model-only")
fi
EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi

wait_health() {
  local port="$1" name="$2" pid="$3"
  for _ in $(seq 1 240); do
    if "${PY_EXE}" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=3).read()" >/dev/null 2>&1; then
      echo "READY: ${name} (port ${port})"
      return 0
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "ERROR: ${name} (pid=${pid}) exited before becoming healthy" >&2
      return 2
    fi
    sleep 3
  done
  echo "ERROR: timeout waiting for ${name} on port ${port}" >&2
  return 2
}

wait_gpus_2_3_released() {
  for _ in $(seq 1 30); do
    local busy
    busy="$(nvidia-smi -i 2,3 --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F',' '$2+0 >= 500 {print $0}')"
    local procs
    procs="$(nvidia-smi -i 2,3 --query-compute-apps=pid --format=csv,noheader | grep -v '^[[:space:]]*$' || true)"
    if [ -z "${busy}" ] && [ -z "${procs}" ]; then
      echo "RELEASED: GPUs 2,3 memory < 500 MiB and 0 compute apps"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: GPUs 2,3 did not release memory within 60s before Wave 2" >&2
  nvidia-smi -i 2,3 --query-gpu=index,memory.used --format=csv,noheader || true
  return 2
}

echo "=== [4/6] Wave 1 servers: A7(0-1) + R2-sel(2-3) + Qwen4(4-5) + Student(6,7) ==="
setsid env CUDA_VISIBLE_DEVICES=0,1 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${A7_MERGED_DIR}" --tokenizer "${QWEN_BASE}" --served-model-name tutor-a7-cs-bsp-27b-sft --host 127.0.0.1 --port "${P_A7}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching "${EXTRA_27B[@]}" \
  > "${OUT_DIR}/logs/vllm_a7.log" 2>&1 < /dev/null &
PID_A7=$!; PIDS+=("${PID_A7}")

setsid env CUDA_VISIBLE_DEVICES=2,3 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${SEL_MERGED_DIR}" --tokenizer "${QWEN_BASE}" --served-model-name tutor-r2-sel-27b-sft --host 127.0.0.1 --port "${P_SEL}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching "${EXTRA_27B[@]}" \
  > "${OUT_DIR}/logs/vllm_r2_sel.log" 2>&1 < /dev/null &
PID_SLOT23=$!; PIDS+=("${PID_SLOT23}")

setsid env CUDA_VISIBLE_DEVICES=4,5 VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${OUT_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
PID_Q4=$!; PIDS+=("${PID_Q4}")

setsid env CUDA_VISIBLE_DEVICES=6 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${STUDENT_DIR}" --served-model-name Meta-Llama-3.1-8B-Instruct --host 127.0.0.1 --port "${P_S0}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 256 \
  --enable-chunked-prefill --enable-prefix-caching > "${OUT_DIR}/logs/vllm_s0.log" 2>&1 < /dev/null &
PID_S0=$!; PIDS+=("${PID_S0}")

setsid env CUDA_VISIBLE_DEVICES=7 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${STUDENT_DIR}" --served-model-name Meta-Llama-3.1-8B-Instruct --host 127.0.0.1 --port "${P_S1}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 256 \
  --enable-chunked-prefill --enable-prefix-caching > "${OUT_DIR}/logs/vllm_s1.log" 2>&1 < /dev/null &
PID_S1=$!; PIDS+=("${PID_S1}")

wait_health "${P_S0}" "student_0" "${PID_S0}"
wait_health "${P_S1}" "student_1" "${PID_S1}"
wait_health "${P_A7}" "tutor_a7" "${PID_A7}"
wait_health "${P_SEL}" "tutor_r2_sel" "${PID_SLOT23}"
wait_health "${P_Q4}" "qwen4_judge" "${PID_Q4}"

echo "=== [5/6] Run Wave 1 (A7,R2-sel) & verify same-batch Wave 1 gate before Wave 2 ==="
"${PY_EXE}" -m training.t081_rft_r2.eval_r2_dev500 \
  --mode "${MODE}" --arms "A7,R2-sel" --out-dir "${OUT_DIR}" \
  --eval-problems-jsonl "${PROBS_JSONL}" --dev500-ids-json "${DEV500_JSON}" \
  --expected-author-problems "${EXPECTED_AUTHOR}" \
  --a7-weight-sha256 "${A7_SHA}" --r2-sel-weight-sha256 "${R2_SEL_SHA}" --r2-rand-weight-sha256 "${R2_RAND_SHA}" \
  --a7-model-path "${A7_MERGED_DIR}" --r2-sel-model-path "${SEL_MERGED_DIR}" --r2-rand-model-path "${RAND_MERGED_DIR}" \
  --a7-api-base "http://127.0.0.1:${P_A7}/v1" --r2-sel-api-base "http://127.0.0.1:${P_SEL}/v1" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --student-model-name "Meta-Llama-3.1-8B-Instruct" --tokenizer-dir "${QWEN_BASE}" \
  --concurrency "${T081_CONCURRENCY:-32}"

"${PY_EXE}" -m training.t081_rft_r2.stage3_launch_guard --work-root "${WORK}" verify-wave1-for-wave2 \
  --batch-id "${BATCH_ID}"

echo "=== [6/6] Stop R2-sel, verify GPU 2,3 released, launch R2-rand, run Wave 2 & finalize batch ==="
kill -TERM -- "-${PID_SLOT23}" 2>/dev/null || kill -TERM "${PID_SLOT23}" 2>/dev/null || true
sleep 5
kill -KILL -- "-${PID_SLOT23}" 2>/dev/null || kill -KILL "${PID_SLOT23}" 2>/dev/null || true
wait_gpus_2_3_released

setsid env CUDA_VISIBLE_DEVICES=2,3 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${RAND_MERGED_DIR}" --tokenizer "${QWEN_BASE}" --served-model-name tutor-r2-rand-27b-sft --host 127.0.0.1 --port "${P_RAND}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching "${EXTRA_27B[@]}" \
  > "${OUT_DIR}/logs/vllm_r2_rand.log" 2>&1 < /dev/null &
PID_RAND=$!; PIDS+=("${PID_RAND}")
wait_health "${P_RAND}" "tutor_r2_rand" "${PID_RAND}"

"${PY_EXE}" -m training.t081_rft_r2.eval_r2_dev500 \
  --mode "${MODE}" --arms "R2-rand" --out-dir "${OUT_DIR}" \
  --eval-problems-jsonl "${PROBS_JSONL}" --dev500-ids-json "${DEV500_JSON}" \
  --expected-author-problems "${EXPECTED_AUTHOR}" \
  --a7-weight-sha256 "${A7_SHA}" --r2-sel-weight-sha256 "${R2_SEL_SHA}" --r2-rand-weight-sha256 "${R2_RAND_SHA}" \
  --a7-model-path "${A7_MERGED_DIR}" --r2-sel-model-path "${SEL_MERGED_DIR}" --r2-rand-model-path "${RAND_MERGED_DIR}" \
  --r2-rand-api-base "http://127.0.0.1:${P_RAND}/v1" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --student-model-name "Meta-Llama-3.1-8B-Instruct" --tokenizer-dir "${QWEN_BASE}" \
  --concurrency "${T081_CONCURRENCY:-32}"

"${PY_EXE}" -m training.t081_rft_r2.stage3_launch_guard --work-root "${WORK}" finalize-batch \
  --batch-id "${BATCH_ID}"
