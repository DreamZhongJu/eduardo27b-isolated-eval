#!/usr/bin/env bash
# T-081 Stage 1 launcher (Inbox #7 Item 1): checks 8 idle GPUs BEFORE launching vLLM servers,
# starts 2x A7 (GPU 0-3, TP=2 each) + Qwen4 (GPU 4-5, TP=2) + 2x Llama-8B (GPU 6,7),
# builds Stage 1 problem list, runs generate_and_score.py, and releases all GPUs on exit.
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

QWEN_BASE="${T081_QWEN_DIR:-${BASE}/weights/Qwen3.6-27B}"
STUDENT_DIR="${T081_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${T081_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
A7_MERGED_DIR="${T081_A7_MERGED_DIR:-${SHM}/t053_work/cs_bsp_27b_sft_merged}"
RUN_DIR="${RUN_DIR_ARG:-${T081_RUN_DIR:-${BASE}/runs/t081_rft_r2_v1}}"
OUT_DIR="${RUN_DIR}/stage1_${MODE}"

for p in "${RUN_DIR}" "${OUT_DIR}"; do
  case "${p}" in *author494*|*t021_bundle*|*t049_test*|*t056_test*) echo "ERROR forbidden test path: ${p}"; exit 2;; esac
done

umask 077
mkdir -p "${OUT_DIR}/logs"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export HF_HUB_DISABLE_TELEMETRY=1

echo "=== [1/4] Verify grader versions & 8 idle GPUs + storage/quota BEFORE launching services ==="
"${PY_EXE}" -c '
import importlib.metadata as md, json, sys
from training.t081_rft_r2.runtime_guards import run_preflight_guards
assert md.version("math-verify") == "0.8.0"
assert md.version("latex2sympy2-extended") == "1.10.2"
res = run_preflight_guards(required_gpus=8, min_shm_free_gib=60.0)
print(json.dumps(res, indent=2, sort_keys=True))
sys.exit(0 if res["ok"] else 2)
'

echo "=== [2/4] Build & verify Stage 1 problem list (zero overlap with A7 val / Dev-100 / Dev-500) ==="
PROBS_JSONL="${OUT_DIR}/stage1_train_problems.jsonl"
IDS_JSON="${OUT_DIR}/stage1_problem_ids.json"
"${PY_EXE}" -m training.t081_rft_r2.prepare_problem_lists stage1 \
  --t052-synth-jsonl "${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl" \
  --dev500-jsonl "${BASE}/runs/t054_w2_inventory_v1/dev500_ids.jsonl" \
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

echo "=== [3/4] Launch vLLM servers (A7:0-3 TP=4 or 0-1 TP=2, Qwen4:4-5 TP=2, Student:6,7) ==="
EXTRA_27B=()
if "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_27B+=("--language-model-only")
fi
setsid env CUDA_VISIBLE_DEVICES=0,1 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${A7_MERGED_DIR}" --tokenizer "${QWEN_BASE}" --served-model-name tutor-a7-cs-bsp-27b-sft --host 127.0.0.1 --port "${P_A7}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching "${EXTRA_27B[@]}" \
  > "${OUT_DIR}/logs/vllm_a7.log" 2>&1 < /dev/null &
PIDS+=("$!")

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
PIDS+=("$!")

setsid env CUDA_VISIBLE_DEVICES=6 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${STUDENT_DIR}" --served-model-name Meta-Llama-3.1-8B-Instruct --host 127.0.0.1 --port "${P_S0}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 256 \
  --enable-chunked-prefill --enable-prefix-caching > "${OUT_DIR}/logs/vllm_s0.log" 2>&1 < /dev/null &
PIDS+=("$!")

setsid env CUDA_VISIBLE_DEVICES=7 "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${STUDENT_DIR}" --served-model-name Meta-Llama-3.1-8B-Instruct --host 127.0.0.1 --port "${P_S1}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 256 \
  --enable-chunked-prefill --enable-prefix-caching > "${OUT_DIR}/logs/vllm_s1.log" 2>&1 < /dev/null &
PIDS+=("$!")

for pair in "${P_A7}:a7" "${P_Q4}:qwen4" "${P_S0}:s0" "${P_S1}:s1"; do
  PORT="${pair%%:*}"; NAME="${pair##*:}"
  for _ in $(seq 1 240); do
    if "${PY_EXE}" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=3).read()" >/dev/null 2>&1; then
      echo "READY: ${NAME} (port ${PORT})"; break
    fi
    sleep 3
  done
done

echo "=== [4/4] Run Stage 1 generate_and_score.py (${MODE}, K=${K_PER_PROB}) ==="
"${PY_EXE}" -m training.t081_rft_r2.generate_and_score \
  --mode "${MODE}" \
  --run-dir "${OUT_DIR}" \
  --train-problems-jsonl "${PROBS_JSONL}" \
  --problem-ids-json "${IDS_JSON}" \
  --k-per-problem "${K_PER_PROB}" \
  --model-path "${A7_MERGED_DIR}" \
  --tokenizer-dir "${QWEN_BASE}" \
  --tutor-api-base "http://127.0.0.1:${P_A7}/v1" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --student-model-name "Meta-Llama-3.1-8B-Instruct" \
  --concurrency "${T081_CONCURRENCY:-32}"
