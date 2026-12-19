#!/usr/bin/env bash
set -euo pipefail

# T-076 Stage 1 compatibility smoke on Pro 5000 (8 GPUs, bf16, Agnes 0, local Qwen4 judge).
# Scope: 3 fixed Dev-100 problems x 7 arms x 1 rollout = 21 rollouts (isolated stage1_smoke dir).
# Layout:
#   Group 1 (C1, C2, C3, A4): GPUs 0-1 Qwen3.8-27B TP2 | GPUs 2-3 Eduardo-27B TP2 | GPUs 4-5 Qwen4 TP2 | GPUs 6-7 2x Student 8B
#   Group 2 (A1, A3, A6):     GPUs 0-3 2x Qwen3.6-27B TP2 (swap tutors only)     | GPUs 4-5 Qwen4 TP2 | GPUs 6-7 2x Student 8B

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/t076_cross_backbone_v1/stage1_smoke}"
QWEN38_DIR="${QWEN38_DIR:-/dev/shm/zhujie_a_group/weights/Qwen3.8-27B}"
QWEN36_DIR="${QWEN36_DIR:-${BASE}/weights/Qwen3.6-27B}"
EDUARDO_DIR="${EDUARDO_DIR:-${BASE}/weights/Eduardo-27b-3bbf17e}"
QWEN4_DIR="${QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
STUDENT_DIR="${STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
CONCURRENCY="${CONCURRENCY:-12}"
CODE_ROOT="$(pwd)"

if [[ -z "${EXPECTED_PRETEST_SHA256:-}" ]]; then
  echo "HARD STOP: EXPECTED_PRETEST_SHA256 must be explicitly set to the confirmed 64-hex frozen pretest SHA-256." >&2
  exit 2
fi


unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"

ENV_DIR="${BASE}/envs/pro5000-fast"
[[ -d "${ENV_DIR}" ]] || ENV_DIR="/data/users/zhujie/miniconda3/envs/pro5000-fast"
PY_EXE="${ENV_DIR}/bin/python"
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"

QWEN4_ENV_DIR="${BASE}/envs/vllm-qwen4"
[[ -d "${QWEN4_ENV_DIR}" ]] || QWEN4_ENV_DIR="/data/users/zhujie/miniconda3/envs/vllm-qwen4"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"

mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"

PIDS=()
TUTOR_PIDS=()
kill_pids() {
  for pid in "$@"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  sleep 5
  for pid in "$@"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    fi
  done
}
cleanup() {
  kill_pids "${TUTOR_PIDS[@]:-}" "${PIDS[@]:-}"
  sleep 3
  echo -n "gpus_after_release: "
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' '|' | sed 's/|$//'
  echo ""
}
trap cleanup EXIT

pick_ports() {
  "${PY_EXE}" -B - "$1" <<'PY'
import socket, sys
n = int(sys.argv[1])
socks, ports = [], []
for _ in range(n):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ports.append(str(s.getsockname()[1]))
    socks.append(s)
for s in socks:
    s.close()
print(" ".join(ports))
PY
}

wait_url() {
  local url="$1" timeout="$2" pid="$3" name="$4"
  local t0; t0=$(date +%s)
  while true; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "ERROR: vLLM server ${name} (pid=${pid}) exited prematurely!" >&2
      tail -n 30 "${RUN_DIR}/logs/vllm_${name}.log" >&2 || true
      return 1
    fi
    if "${PY_EXE}" -B -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5).read()" "${url}" >/dev/null 2>&1; then
      echo "[t076_stage1_smoke] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t076_stage1_smoke] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# 1. Pre-GPU package, unit test, and strict weight lock checks
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t076_cross_backbone.test_t076_stage0
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t076_cross_backbone.weight_locks \
  --base "${BASE}" --qwen38-dir "${QWEN38_DIR}" --qwen36-dir "${QWEN36_DIR}" \
  --eduardo-dir "${EDUARDO_DIR}" --qwen4-dir "${QWEN4_DIR}" --verify-lfs-sha256 --expected-pretest-sha256 "${EXPECTED_PRETEST_SHA256}" \
  --out-json "${RUN_DIR}/stage1_weight_locks.json"

# 2. Check 8 free GPUs (< 500 MiB, no processes)
FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#G[@]}" >&2
  exit 3
fi

# 3. Launch resident Qwen4 TP2 (GPUs 4-5) + 2x Student 8B (GPUs 6, 7)
read -r P_Q38 P_EDU P_Q36_0 P_Q36_1 P_4 P_S0 P_S1 <<< "$(pick_ports 7)"

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi
setsid env CUDA_VISIBLE_DEVICES="${G[4]},${G[5]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${RUN_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
PID_4=$!; PIDS+=("${PID_4}")

SPORTS=("${P_S0}" "${P_S1}")
SPIDS=()
for i in 0 1; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$((6 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/vllm_student${i}.log" 2>&1 < /dev/null &
  SPIDS+=("$!"); PIDS+=("$!")
done

# 4. Group 1: Qwen3.8-27B TP2 (GPUs 0-1) + Eduardo-27B TP2 (GPUs 2-3)
setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN38_DIR}" --served-model-name tutor-qwen38-27b --host 127.0.0.1 --port "${P_Q38}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_qwen38.log" 2>&1 < /dev/null &
PID_Q38=$!; TUTOR_PIDS+=("${PID_Q38}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${EDUARDO_DIR}" --served-model-name tutor-eduardo-27b --host 127.0.0.1 --port "${P_EDU}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_eduardo.log" 2>&1 < /dev/null &
PID_EDU=$!; TUTOR_PIDS+=("${PID_EDU}")

wait_url "http://127.0.0.1:${P_4}/v1/models" 900 "${PID_4}" qwen4
for i in 0 1; do wait_url "http://127.0.0.1:${SPORTS[$i]}/v1/models" 900 "${SPIDS[$i]}" "student${i}"; done
wait_url "http://127.0.0.1:${P_Q38}/v1/models" 900 "${PID_Q38}" qwen38
wait_url "http://127.0.0.1:${P_EDU}/v1/models" 900 "${PID_EDU}" eduardo

"${PY_EXE}" -B -m training.t076_cross_backbone.runner \
  --mode smoke --group qwen38_eduardo_group --base "${BASE}" --run-dir "${RUN_DIR}" --expected-pretest-sha256 "${EXPECTED_PRETEST_SHA256}" \
  --qwen38-dir "${QWEN38_DIR}" --eduardo-dir "${EDUARDO_DIR}" --qwen36-dir "${QWEN36_DIR}" \
  --qwen38-api-bases "http://127.0.0.1:${P_Q38}/v1" \
  --eduardo-api-bases "http://127.0.0.1:${P_EDU}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --concurrency "${CONCURRENCY}"

# 5. Swap ONLY tutor TP2 slots (GPUs 0-3) to 2x Qwen3.6-27B TP2 for Group 2
kill_pids "${TUTOR_PIDS[@]}"
TUTOR_PIDS=()
sleep 5

setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN36_DIR}" --served-model-name tutor-qwen36-27b --host 127.0.0.1 --port "${P_Q36_0}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_qwen36_0.log" 2>&1 < /dev/null &
PID_Q36_0=$!; TUTOR_PIDS+=("${PID_Q36_0}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN36_DIR}" --served-model-name tutor-qwen36-27b --host 127.0.0.1 --port "${P_Q36_1}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_qwen36_1.log" 2>&1 < /dev/null &
PID_Q36_1=$!; TUTOR_PIDS+=("${PID_Q36_1}")

wait_url "http://127.0.0.1:${P_Q36_0}/v1/models" 900 "${PID_Q36_0}" qwen36_0
wait_url "http://127.0.0.1:${P_Q36_1}/v1/models" 900 "${PID_Q36_1}" qwen36_1

"${PY_EXE}" -B -m training.t076_cross_backbone.runner \
  --mode smoke --group qwen36_group --base "${BASE}" --run-dir "${RUN_DIR}" --expected-pretest-sha256 "${EXPECTED_PRETEST_SHA256}" \
  --qwen38-dir "${QWEN38_DIR}" --eduardo-dir "${EDUARDO_DIR}" --qwen36-dir "${QWEN36_DIR}" \
  --qwen36-api-bases "http://127.0.0.1:${P_Q36_0}/v1,http://127.0.0.1:${P_Q36_1}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --concurrency "${CONCURRENCY}"

echo "[t076_stage1_smoke] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
