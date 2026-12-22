#!/usr/bin/env bash
# T-077 Stage 3 same-batch Dev-100 evaluation entry (A7 vs B3).
# Strictly separates --mode smoke (default 3 problems x 1 dlg x 2 arms = 6 dlgs) and --mode full (800 dlgs).
# Never auto-chains smoke into full. Supports T077_PREFLIGHT_ONLY=1 (0 GPU).
set -euo pipefail

MODE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2;;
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
QWEN4_ENV_DIR="${T077_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T077_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
SHM="${T077_SHM_ROOT:-/dev/shm/zhujie_a_group}"

QWEN_BASE="${T077_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
STUDENT_DIR="${T077_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${T077_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
A7_ADAPTER_DIR="${T077_A7_ADAPTER_DIR:-${BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup}"
A7_MERGED_DIR="${T077_A7_MERGED_DIR:-${SHM}/t053_work/cs_bsp_27b_sft_merged}"
B3_ADAPTER_DIR="${T077_B3_ADAPTER_DIR:-${BASE}/runs/t077_state_sft_v1/b3_best_adapter_backup}"
B3_MERGED_DIR="${T077_B3_MERGED_DIR:-${SHM}/t077_work/b3_27b_sft_merged}"
PRETEST_CKPT="${T077_PRETEST_CKPT:-${BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl}"
T070_A7_JSONL="${T077_T070_A7_JSONL:-${BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl}"

RUN_ROOT="${T077_RUN_DIR:-${BASE}/runs/t077_state_sft_v1}"
BASE_MANIFEST_LOCK="${RUN_ROOT}/b3_base_qwen36_manifest_lock.json"
OUT_DIR="${RUN_ROOT}/stage3_${MODE}"
SMOKE_PROBLEMS="${T077_SMOKE_PROBLEMS:-3}"
SMOKE_DIALOGUES="${T077_SMOKE_DIALOGUES:-1}"
CONCURRENCY="${T077_CONCURRENCY:-48}"

# Guard: forbid test-set paths
for p in "${RUN_ROOT}" "${OUT_DIR}" "${PRETEST_CKPT}" "${T070_A7_JSONL}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*|*t056_test*) echo "ERROR forbidden test path: ${p}"; exit 2;; esac
done

umask 077
mkdir -p "${OUT_DIR}/logs"
LOG="${OUT_DIR}/stage3_${MODE}.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"

echo "=== [1/4] Package versions & Stage 3 preflight (weights + auto-remerge + config parity + G/W parity) ==="
"${PY_EXE}" -c '
import importlib.metadata as md
mv = md.version("math-verify")
l2 = md.version("latex2sympy2-extended")
print(f"grader_versions: math-verify={mv} latex2sympy2-extended={l2}")
assert mv == "0.8.0", f"expected math-verify==0.8.0, got {mv}"
assert l2 == "1.10.2", f"expected latex2sympy2-extended==1.10.2, got {l2}"
'

PREFLIGHT_JSON="${OUT_DIR}/stage3_preflight.json"
"${PY_EXE}" -m training.t077_state_sft.stage3_runner preflight \
  --base "${BASE}" \
  --base-model "${QWEN_BASE}" \
  --base-manifest-lock "${BASE_MANIFEST_LOCK}" \
  --a7-merged-dir "${A7_MERGED_DIR}" \
  --a7-adapter-dir "${A7_ADAPTER_DIR}" \
  --b3-merged-dir "${B3_MERGED_DIR}" \
  --b3-adapter-dir "${B3_ADAPTER_DIR}" \
  --qwen4-dir "${QWEN4_DIR}" \
  --student-dir "${STUDENT_DIR}" \
  --pretest-ckpt "${PRETEST_CKPT}" \
  --expect-pretest-keys 278 \
  --t070-a7-jsonl "${T070_A7_JSONL}" \
  --allow-remerge \
  --out-json "${PREFLIGHT_JSON}"

if [ "${T077_PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "status: T077_STAGE3_PREFLIGHT_ONLY_PASS"
  echo "rc: 0"
  exit 0
fi

echo "=== [2/4] Verify 8 free GPUs (< 500 MiB, 0 compute apps) ==="
PROCS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -v '^[[:space:]]*$' || true)"
[ -z "${PROCS}" ] || { echo "ABORT: active GPU processes: ${PROCS}"; exit 2; }
BUSY="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F',' '$2+0 >= 500 {print $0}')"
[ -z "${BUSY}" ] || { echo "ABORT: GPUs >= 500 MiB: ${BUSY}"; exit 2; }

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 5
  for pid in "${PIDS[@]:-}"; do
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  done
  sleep 3
  echo "=== GPUS AFTER RELEASE ==="
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true
}
trap cleanup EXIT

pick_ports() {
  "${PY_EXE}" -c '
import socket
socks, ports = [], []
for _ in range(5):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ports.append(str(s.getsockname()[1]))
    socks.append(s)
for s in socks: s.close()
print(" ".join(ports))
'
}
read -r P_A7 P_B3 P_Q4 P_S0 P_S1 <<< "$(pick_ports)"

A7_SHA="$("${PY_EXE}" -c "import json; print(json.load(open('${PREFLIGHT_JSON}'))['a7_weight']['manifest_sha256'])")"
B3_SHA="$("${PY_EXE}" -c "import json; print(json.load(open('${PREFLIGHT_JSON}'))['b3_weight']['manifest_sha256'])")"

echo "=== [3/4] Launch 8-GPU vLLM servers (A7:0-1 B3:2-3 Qwen4:4-5 Student:6,7) ==="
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

setsid env CUDA_VISIBLE_DEVICES=2,3 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${B3_MERGED_DIR}" --tokenizer "${QWEN_BASE}" --served-model-name tutor-b3-state-stripped-27b-sft --host 127.0.0.1 --port "${P_B3}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching "${EXTRA_27B[@]}" \
  > "${OUT_DIR}/logs/vllm_b3.log" 2>&1 < /dev/null &
PID_B3=$!; PIDS+=("${PID_B3}")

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
  --enable-chunked-prefill --enable-prefix-caching \
  > "${OUT_DIR}/logs/vllm_student_0.log" 2>&1 < /dev/null &
PID_S0=$!; PIDS+=("${PID_S0}")

setsid env CUDA_VISIBLE_DEVICES=7 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${STUDENT_DIR}" --served-model-name Meta-Llama-3.1-8B-Instruct --host 127.0.0.1 --port "${P_S1}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 256 \
  --enable-chunked-prefill --enable-prefix-caching \
  > "${OUT_DIR}/logs/vllm_student_1.log" 2>&1 < /dev/null &
PID_S1=$!; PIDS+=("${PID_S1}")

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
wait_health "${P_S0}" "student_0" "${PID_S0}"
wait_health "${P_S1}" "student_1" "${PID_S1}"
wait_health "${P_A7}" "tutor_a7" "${PID_A7}"
wait_health "${P_B3}" "tutor_b3" "${PID_B3}"
wait_health "${P_Q4}" "qwen4_judge" "${PID_Q4}"

echo "=== [4/4] Run Stage 3 ${MODE} evaluation ==="
"${PY_EXE}" -m training.t077_state_sft.stage3_runner eval \
  --mode "${MODE}" \
  --base "${BASE}" \
  --out-dir "${OUT_DIR}" \
  --pretest-ckpt "${PRETEST_CKPT}" \
  --expect-pretest-keys 278 \
  --a7-merged-dir "${A7_MERGED_DIR}" \
  --b3-merged-dir "${B3_MERGED_DIR}" \
  --a7-api-base "http://127.0.0.1:${P_A7}/v1" \
  --b3-api-base "http://127.0.0.1:${P_B3}/v1" \
  --a7-weight-sha256 "${A7_SHA}" \
  --b3-weight-sha256 "${B3_SHA}" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --run-version "t077_stage3_${MODE}_v1" \
  --smoke-problems "${SMOKE_PROBLEMS}" \
  --smoke-dialogues "${SMOKE_DIALOGUES}" \
  --dialogues-per-problem 4 \
  --concurrency "${CONCURRENCY}" \
  --bootstrap-draws 10000 \
  --seed 42
