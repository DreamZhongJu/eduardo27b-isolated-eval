#!/usr/bin/env bash
set -euo pipefail

# T-078 standalone shared Dev-100 bf16 + Qwen4 pretest on Pro 5000 (8 GPUs, bf16, Agnes 0).
# Scope: 278 Dev-100 items (178 selfbuilt + 100 author) x 16 = 4,448 student attempts.
# Writes ONLY to isolated `${BASE}/runs/t078_state_prompt_v1/pretest_dev100` (NEVER touches T-051).
# Layout: GPUs 0-1: Qwen4-35B-A3B TP=2 | GPUs 2-7: 6x Meta-Llama-3.1-8B-Instruct TP=1.

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
PRETEST_DIR="${PRETEST_DIR:-${BASE}/runs/t078_state_prompt_v1/pretest_dev100}"
QWEN4_DIR="${QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
STUDENT_DIR="${STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
ITEM_CONCURRENCY="${ITEM_CONCURRENCY:-16}"
STUDENT_CONCURRENCY="${STUDENT_CONCURRENCY:-48}"
CODE_ROOT="$(pwd)"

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

mkdir -p "${PRETEST_DIR}/logs"
chmod 700 "${PRETEST_DIR}"

PIDS=()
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
  kill_pids "${PIDS[@]:-}"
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
      tail -n 30 "${PRETEST_DIR}/logs/vllm_${name}.log" >&2 || true
      return 1
    fi
    if "${PY_EXE}" -B -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5).read()" "${url}" >/dev/null 2>&1; then
      echo "[t078_dev100_pretest] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t078_dev100_pretest] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# 1. Pre-GPU package, unit test, Qwen4 symlink, quota, and weight/manifest lock checks
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<'PY'
import importlib.metadata as md
assert md.version("math-verify") == "0.8.0"
assert md.version("latex2sympy2-extended") == "1.10.2"
PY
[[ -e "${QWEN4_DIR}/config.json" ]] || { echo "HARD STOP: Qwen4 symlink/target missing: ${QWEN4_DIR}" >&2; exit 2; }
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t078_state_prompt.test_t078_stage0
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t078_state_prompt.pretest_runner \
  --mode precheck \
  --base "${BASE}" --pretest-dir "${PRETEST_DIR}" \
  --student-dir "${STUDENT_DIR}" --qwen4-dir "${QWEN4_DIR}"

# 2. Check 8 free GPUs (< 500 MiB, no processes)
FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${PRETEST_DIR}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#G[@]}" >&2
  exit 2
fi

read -r P_4 P_S0 P_S1 P_S2 P_S3 P_S4 P_S5 <<< "$(pick_ports 7)"

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi

setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${PRETEST_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
PID_4=$!; PIDS+=("${PID_4}")

SPORTS=("${P_S0}" "${P_S1}" "${P_S2}" "${P_S3}" "${P_S4}" "${P_S5}")
SPIDS=()
STU_BASES=""
for i in 0 1 2 3 4 5; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$((2 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${PRETEST_DIR}/logs/vllm_student${i}.log" 2>&1 < /dev/null &
  SPIDS+=("$!"); PIDS+=("$!")
  STU_BASES+="${STU_BASES:+,}http://127.0.0.1:${SPORTS[$i]}/v1"
done

wait_url "http://127.0.0.1:${P_4}/v1/models" 900 "${PID_4}" qwen4
for i in 0 1 2 3 4 5; do wait_url "http://127.0.0.1:${SPORTS[$i]}/v1/models" 900 "${SPIDS[$i]}" "student${i}"; done

"${PY_EXE}" -B -m training.t078_state_prompt.pretest_runner \
  --mode run \
  --base "${BASE}" --pretest-dir "${PRETEST_DIR}" \
  --student-dir "${STUDENT_DIR}" --qwen4-dir "${QWEN4_DIR}" \
  --student-api-bases "${STU_BASES}" \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --item-concurrency "${ITEM_CONCURRENCY}" \
  --student-concurrency "${STUDENT_CONCURRENCY}"

echo "[t078_dev100_pretest] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
