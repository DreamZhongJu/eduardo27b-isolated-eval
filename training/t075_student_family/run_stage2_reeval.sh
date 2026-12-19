#!/usr/bin/env bash
set -euo pipefail

# T-075 Stage 2 Frozen-Transcript Re-Evaluation (Posttest + Stripped-<think> Qwen4 Gates).
# Does NOT re-run any classroom dialogue!
# Per student (first mistral_7b_v03, then qwen25_7b):
#   8 GPUs = 4x Student 7B (GPU 0-3, TP=1) + 2x Qwen4-35B-A3B (GPU 4-5, 6-7, TP=2 each).
#   All 3 teachers (A7, A4, A1) frozen dialogues re-evaluated in ONE same batch (53,376 attempts/student;
#   106,752 total across both students). Always releases all 8 GPUs on exit.

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_ROOT="${BASE}/runs/t075_student_family_v1/stage2_reeval_v10"
CONCURRENCY="${CONCURRENCY:-32}"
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
QWEN4_DIR="${BASE}/weights/Qwen4-35B-A3B"

mkdir -p "${RUN_ROOT}/logs"
chmod 700 "${RUN_ROOT}"

PIDS=()
stop_pids() {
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
  sleep 3
}
cleanup() {
  stop_pids "${PIDS[@]:-}"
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
  local url="$1" timeout="$2" pid="$3" name="$4" logf="$5"
  local t0; t0=$(date +%s)
  while true; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "ERROR: vLLM server ${name} (pid=${pid}) exited prematurely!" >&2
      tail -n 30 "${logf}" >&2 || true
      return 1
    fi
    if "${PY_EXE}" -B -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5).read()" "${url}" >/dev/null 2>&1; then
      echo "[t075_reeval] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t075_reeval] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) concurrency=${CONCURRENCY}"

# 1. Verify grading packages, unit tests, student weights, and Qwen4 weight lock BEFORE touching GPUs
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<'PY'
import importlib.metadata as md, json
pkgs = {p: md.version(p) for p in ("math-verify", "latex2sympy2-extended", "vllm", "torch", "jinja2")}
print("grading_packages:", json.dumps(pkgs, sort_keys=True))
assert pkgs["math-verify"] == "0.8.0"
assert pkgs["latex2sympy2-extended"] == "1.10.2"
PY
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t075_student_family.test_t075_stage0
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t075_student_family.download_and_verify_students \
  --students mistral_7b_v03,qwen25_7b \
  --out-json "${RUN_ROOT}/weights_verification_receipt.json"
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t075_student_family.weight_locks \
  --base "${BASE}" \
  --out-json "${RUN_ROOT}/core_weights_lock_receipt.json"

# 2. Check 8 free GPUs
FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_ROOT}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#G[@]}"
  exit 3
fi

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi

run_one_student_reeval() {
  local SLUG="$1"
  local WDIR="$2"
  local SERVED_NAME="$3"
  local TOK_MODE="$4"
  local SRC_DIR="${BASE}/runs/t075_student_family_v1/${SLUG}/stage2_dev100"
  local OUT_DIR="${BASE}/runs/t075_student_family_v1/${SLUG}/stage2_reeval_v10"
  mkdir -p "${OUT_DIR}/logs"
  chmod 700 "${OUT_DIR}"

  echo "[t075_reeval] === Starting student: ${SLUG} ==="
  read -r P_S0 P_S1 P_S2 P_S3 P_Q0 P_Q1 <<< "$(pick_ports 6)"
  local SP=("${P_S0}" "${P_S1}" "${P_S2}" "${P_S3}")
  local LPIDS=()
  for i in 0 1 2 3; do
    setsid env CUDA_VISIBLE_DEVICES="${G[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
      --model "${WDIR}" --served-model-name "${SERVED_NAME}" --host 127.0.0.1 --port "${SP[$i]}" \
      --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 256 \
      --tensor-parallel-size 1 --tokenizer-mode "${TOK_MODE}" --enable-chunked-prefill --enable-prefix-caching \
      > "${OUT_DIR}/logs/vllm_student${i}.log" 2>&1 < /dev/null &
    local spid=$!; LPIDS+=("${spid}"); PIDS+=("${spid}")
  done
  setsid env CUDA_VISIBLE_DEVICES="${G[4]},${G[5]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q0}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
    --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
    > "${OUT_DIR}/logs/vllm_qwen4_0.log" 2>&1 < /dev/null &
  local PID_Q0=$!; LPIDS+=("${PID_Q0}"); PIDS+=("${PID_Q0}")
  setsid env CUDA_VISIBLE_DEVICES="${G[6]},${G[7]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q1}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
    --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
    > "${OUT_DIR}/logs/vllm_qwen4_1.log" 2>&1 < /dev/null &
  local PID_Q1=$!; LPIDS+=("${PID_Q1}"); PIDS+=("${PID_Q1}")

  for i in 0 1 2 3; do
    wait_url "http://127.0.0.1:${SP[$i]}/v1/models" 900 "${LPIDS[$i]}" "student${i}" "${OUT_DIR}/logs/vllm_student${i}.log"
  done
  wait_url "http://127.0.0.1:${P_Q0}/v1/models" 900 "${PID_Q0}" "qwen4_0" "${OUT_DIR}/logs/vllm_qwen4_0.log"
  wait_url "http://127.0.0.1:${P_Q1}/v1/models" 900 "${PID_Q1}" "qwen4_1" "${OUT_DIR}/logs/vllm_qwen4_1.log"

  "${PY_EXE}" -B -m training.t075_student_family.reeval_frozen_stage2 \
    --base "${BASE}" \
    --src-stage2-dir "${SRC_DIR}" \
    --out-dir "${OUT_DIR}" \
    --student-slug "${SLUG}" \
    --student-weight-dir "${WDIR}" \
    --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1,http://127.0.0.1:${P_S2}/v1,http://127.0.0.1:${P_S3}/v1" \
    --student-model-name "${SERVED_NAME}" \
    --qwen4-api-bases "http://127.0.0.1:${P_Q0}/v1,http://127.0.0.1:${P_Q1}/v1" \
    --concurrency "${CONCURRENCY}"

  stop_pids "${LPIDS[@]}"
  PIDS=()
}

run_one_student_reeval "mistral_7b_v03" "/dev/shm/zhujie_a_group/t075_students/Mistral-7B-Instruct-v0.3" "mistralai/Mistral-7B-Instruct-v0.3" "hf"
run_one_student_reeval "qwen25_7b" "/dev/shm/zhujie_a_group/t075_students/Qwen2.5-7B-Instruct" "Qwen/Qwen2.5-7B-Instruct" "auto"

echo "status: T075_STAGE2_REEVAL_ALL_DONE"
echo "rc: 0"
echo "[t075_reeval] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
