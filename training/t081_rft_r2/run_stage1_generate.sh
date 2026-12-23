#!/usr/bin/env bash
# T-081 Stage 1 launcher (Inbox #7 Item 1 + Inbox #8 Items 4, 5):
#   - Verifies 8 idle GPUs + storage/quota BEFORE launching vLLM servers.
#   - Verifies/auto-remerges A7 merged weights on /dev/shm via T-077 and measures real A7 SHA-256.
#   - Rebuilds Stage 1 problem list via T-053 build_examples -> split_train_val (722 probs / 1,226 segs).
#   - Checks server process liveness (kill -0) while polling /health.
set -euo pipefail

MODE=""
K_PER_PROB="4"
RUN_DIR_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2;;
    --k) K_PER_PROB="${2:-4}"; shift 2;;
    --run-dir) RUN_DIR_ARG="${2:-}"; shift 2;;
    *) echo "ERROR unknown arg: $1" >&2; exit 2;;
  esac
done
if [ "${MODE}" != "smoke" ] && [ "${MODE}" != "full" ]; then
  echo "ERROR must pass --mode smoke or --mode full" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T081_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T081_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
SHM="${T081_SHM_ROOT:-/dev/shm/zhujie_a_group}"
WORK="${T081_WORK_ROOT:-${SHM}/t081_work}"

QWEN_BASE="${T081_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
STUDENT_DIR="${T081_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${T081_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
A7_ADAPTER_DIR="${T081_A7_ADAPTER_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup}"
A7_MERGED_DIR="${T081_A7_MERGED_DIR:-${SHM}/t053_work/cs_bsp_27b_sft_merged}"
T053_VAL_JSONL="${T081_T053_VAL_JSONL:-${SHM}/t053_work/sft_data/val_full.jsonl}"
RUN_DIR="${RUN_DIR_ARG:-${T081_RUN_DIR:-${WORK}/run_v1}}"
OUT_DIR="${RUN_DIR}/stage1_${MODE}"

for p in "${RUN_DIR}" "${OUT_DIR}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*|*t056_test*) echo "ERROR forbidden test path: ${p}"; exit 2;; esac
done

umask 077
export TMPDIR="${WORK}/tmp"
export VLLM_CACHE_ROOT="${WORK}/cache/vllm"
export TRITON_CACHE_DIR="${WORK}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${WORK}/cache/inductor"
export XDG_CACHE_HOME="${WORK}/cache/xdg"
mkdir -p "${WORK}" "${RUN_DIR}" "${OUT_DIR}/logs" "${TMPDIR}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${XDG_CACHE_HOME}"
chmod 700 "${WORK}" "${RUN_DIR}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== [1/5] Verify grader versions, /dev/shm write-dir lock, 8 idle GPUs & /dev/shm gate BEFORE launching services ==="
"${PY_EXE}" -c "
import importlib.metadata as md, json, sys
from training.t081_rft_r2.runtime_guards import compute_required_shm_gib, run_preflight_guards
assert md.version('math-verify') == '0.8.0'
assert md.version('latex2sympy2-extended') == '1.10.2'
req_shm = compute_required_shm_gib(1, a7_merged_dir='${A7_MERGED_DIR}')
res = run_preflight_guards(
    required_gpus=8,
    min_shm_free_gib=req_shm,
    write_dirs=[
        '${WORK}', '${RUN_DIR}', '${OUT_DIR}',
        '${TMPDIR}', '${VLLM_CACHE_ROOT}', '${TRITON_CACHE_DIR}',
        '${TORCHINDUCTOR_CACHE_DIR}', '${XDG_CACHE_HOME}',
    ],
    merged_dirs=['${A7_MERGED_DIR}'],
)
print(json.dumps(res, indent=2, sort_keys=True))
sys.exit(0 if res['ok'] else 2)
"

echo "=== [2/5] Verify / auto-remerge A7 on /dev/shm & measure real SHA-256 ==="
WEIGHT_JSON="${OUT_DIR}/stage1_weight_preflight.json"
"${PY_EXE}" -m training.t081_rft_r2.weight_preflight \
  --base-model "${QWEN_BASE}" \
  --a7-merged-dir "${A7_MERGED_DIR}" \
  --a7-adapter-dir "${A7_ADAPTER_DIR}" \
  --allow-a7-remerge \
  --out-json "${WEIGHT_JSON}"
A7_SHA="$("${PY_EXE}" -c "import json; print(json.load(open('${WEIGHT_JSON}'))['a7_weight_sha256'])")"
[ -n "${A7_SHA}" ] || { echo "ERROR empty A7_SHA" >&2; exit 2; }

echo "=== [3/5] Rebuild Stage 1 problem list via T-053 build_examples -> split_train_val & real-tokenizer request parity ==="
"${PY_EXE}" -m training.t081_rft_r2.pro5000_cpu_preflight \
  --only-request-parity \
  --tokenizer-dir "${QWEN_BASE}" \
  --run-dir "${OUT_DIR}"
PROBS_JSONL="${OUT_DIR}/stage1_train_problems.jsonl"
IDS_JSON="${OUT_DIR}/stage1_problem_ids.json"
"${PY_EXE}" -m training.t081_rft_r2.prepare_problem_lists stage1 \
  --t052-synth-jsonl "${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl" \
  --tokenizer-dir "${QWEN_BASE}" \
  --dev500-jsonl "${BASE}/runs/t054_w2_inventory_v1/dev500_ids.jsonl" \
  --t053-val-jsonl "${T053_VAL_JSONL}" \
  --out-jsonl "${PROBS_JSONL}" \
  --out-ids-json "${IDS_JSON}"

PIDS=()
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

read -r P_A7 P_Q4 P_S0 P_S1 <<< "$("${PY_EXE}" -c '
import socket
socks, ports = [], []
for _ in range(4):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); ports.append(str(s.getsockname()[1])); socks.append(s)
for s in socks: s.close()
print(" ".join(ports))
')"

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

echo "=== [4/5] Launch vLLM servers (A7:0-1 TP=2, Qwen4:4-5 TP=2, Student:6,7) ==="
EXTRA_27B=()
if "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_27B+=("--language-model-only")
fi
setsid env CUDA_VISIBLE_DEVICES=0,1 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${A7_MERGED_DIR}" --tokenizer "${QWEN_BASE}" --served-model-name tutor-a7-cs-bsp-27b-sft --host 127.0.0.1 --port "${P_A7}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching "${EXTRA_27B[@]}" \
  > "${OUT_DIR}/logs/vllm_a7.log" 2>&1 < /dev/null &
PID_A7=$!; PIDS+=("${PID_A7}")

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi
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
wait_health "${P_Q4}" "qwen4_judge" "${PID_Q4}"

echo "=== [5/5] Run Stage 1 generate_and_score.py (${MODE}, K=${K_PER_PROB}) ==="
"${PY_EXE}" -m training.t081_rft_r2.generate_and_score \
  --mode "${MODE}" \
  --run-dir "${OUT_DIR}" \
  --train-problems-jsonl "${PROBS_JSONL}" \
  --problem-ids-json "${IDS_JSON}" \
  --a7-weight-sha256 "${A7_SHA}" \
  --k-per-problem "${K_PER_PROB}" \
  --model-path "${A7_MERGED_DIR}" \
  --tokenizer-dir "${QWEN_BASE}" \
  --tutor-api-base "http://127.0.0.1:${P_A7}/v1" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --student-model-name "Meta-Llama-3.1-8B-Instruct" \
  --concurrency "${T081_CONCURRENCY:-32}"
