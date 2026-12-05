#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T046_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
RUN_DIR="${T046_RUN_DIR:-${BASE}/runs/t046_qwen4_datagen}"
QWEN4_MODEL_DIR="${T046_QWEN4_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen4-35B-A3B}"
STUDENT_MODEL_DIR="${T046_STUDENT_MODEL_DIR:-/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct}"

umask 077
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/full_merged"
LOG="${RUN_DIR}/stage2.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"
export PIP_CACHE_DIR="${BASE}/cache/pip"
export AGNES_API_KEY="local-qwen4"
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"

QWEN4_PIDS=()
QWEN4_PROXY_PID=""
STUDENT_PIDS=()
STUDENT_PROXY_PID=""

kill_pids() {
  local pid
  for pid in "$@"; do
    [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid in "$@"; do
    [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && kill -KILL "${pid}" 2>/dev/null || true
  done
}
stop_all() {
  kill_pids "${STUDENT_PROXY_PID}" "${STUDENT_PIDS[@]}" "${QWEN4_PROXY_PID}" "${QWEN4_PIDS[@]}" || true
}
trap stop_all EXIT INT TERM

pick_ports() {
  "${PY_EXE}" -B - "$1" <<'PY'
import socket, sys
n = int(sys.argv[1])
socks = [socket.socket() for _ in range(n)]
for s in socks: s.bind(("127.0.0.1", 0))
ports = [str(s.getsockname()[1]) for s in socks]
for s in socks: s.close()
print(" ".join(ports))
PY
}

wait_url() {
  "${PY_EXE}" -B - "$1" "$2" "$3" <<'PY'
import os, sys, time, urllib.request
url, timeout_s, pid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deadline = time.time() + timeout_s
while time.time() < deadline:
    os.kill(pid, 0)
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            if r.status == 200: sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
sys.exit(3)
PY
}

STATUS_FILE="${RUN_DIR}/.stage2_status"
rm -f "${STATUS_FILE}"
STATUS="T046_STAGE2_FAILED"
FINAL_RC=1
: > "${LOG}"
exec > >(tee -a "${LOG}") 2>&1
run_body() {
  "${PY_EXE}" -B "${SCRIPT_DIR}/qwen4_model_setup.py" check --model-dir "${QWEN4_MODEL_DIR}"
  read -r Q4_P0 Q4_P1 Q4_PROXY_P STU_P0 STU_P1 STU_P2 STU_P3 STU_PROXY_P <<<"$(pick_ports 8)"
  EXTRA_Q4_FLAGS=()
  if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
    EXTRA_Q4_FLAGS+=("--language-model-only")
  fi
  for pair_idx in 0 1; do
    if [[ "${pair_idx}" -eq 0 ]]; then GPUS="0,1"; PORT="${Q4_P0}"; else GPUS="2,3"; PORT="${Q4_P1}"; fi
    CUDA_VISIBLE_DEVICES="${GPUS}" VLLM_USE_FLASHINFER_SAMPLER=0 LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
      "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
      --model "${QWEN4_MODEL_DIR}" --served-model-name "qwen4-35b-a3b" \
      --host 127.0.0.1 --port "${PORT}" --dtype bfloat16 --gpu-memory-utilization 0.90 \
      --max-model-len 32768 --max-num-seqs 256 --tensor-parallel-size 2 \
      --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4_FLAGS[@]}" \
      >"${RUN_DIR}/logs/s2_vllm_qwen4_${pair_idx}.log" 2>&1 &
    QWEN4_PIDS+=("$!")
  done
  "${QWEN4_PY}" -B "${SCRIPT_DIR}/serving_proxy.py" --host 127.0.0.1 --port "${Q4_PROXY_P}" \
    --backends "http://127.0.0.1:${Q4_P0}" "http://127.0.0.1:${Q4_P1}" \
    --log-jsonl "${RUN_DIR}/logs/s2_qwen4_proxy.jsonl" >"${RUN_DIR}/logs/s2_qwen4_proxy.log" 2>&1 &
  QWEN4_PROXY_PID="$!"

  STU_PORTS=("${STU_P0}" "${STU_P1}" "${STU_P2}" "${STU_P3}")
  STU_BACKENDS=()
  for s_idx in 0 1 2 3; do
    GPU_ID=$((4 + s_idx)); PORT="${STU_PORTS[$s_idx]}"
    STU_BACKENDS+=("http://127.0.0.1:${PORT}")
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
      --model "${STUDENT_MODEL_DIR}" --served-model-name "student-8b" \
      --host 127.0.0.1 --port "${PORT}" --dtype bfloat16 --gpu-memory-utilization 0.90 \
      --max-model-len 32768 --max-num-seqs 256 --tensor-parallel-size 1 \
      --enable-chunked-prefill --enable-prefix-caching \
      >"${RUN_DIR}/logs/s2_vllm_student_${s_idx}.log" 2>&1 &
    STUDENT_PIDS+=("$!")
  done
  "${QWEN4_PY}" -B "${SCRIPT_DIR}/serving_proxy.py" --host 127.0.0.1 --port "${STU_PROXY_P}" \
    --backends "${STU_BACKENDS[@]}" --log-jsonl "${RUN_DIR}/logs/s2_student_proxy.jsonl" \
    >"${RUN_DIR}/logs/s2_student_proxy.log" 2>&1 &
  STUDENT_PROXY_PID="$!"

  wait_url "http://127.0.0.1:${Q4_P0}/v1/models" 900 "${QWEN4_PIDS[0]}"
  wait_url "http://127.0.0.1:${Q4_P1}/v1/models" 900 "${QWEN4_PIDS[1]}"
  wait_url "http://127.0.0.1:${Q4_PROXY_P}/v1/models" 60 "${QWEN4_PROXY_PID}"
  for s_idx in 0 1 2 3; do wait_url "http://127.0.0.1:${STU_PORTS[$s_idx]}/v1/models" 600 "${STUDENT_PIDS[$s_idx]}"; done
  wait_url "http://127.0.0.1:${STU_PROXY_P}/v1/models" 60 "${STUDENT_PROXY_PID}"

  "${PY_EXE}" -B "${SCRIPT_DIR}/runner.py" \
    --base "${BASE}" --run-dir "${RUN_DIR}/full" \
    --easier-input "${RUN_DIR}/stage0_gaps/inputs/sources_easier.jsonl" \
    --mixed-input "${RUN_DIR}/stage0_gaps/inputs/sources_mixed.jsonl" \
    --harder-input "${RUN_DIR}/stage0_gaps/inputs/sources_harder.jsonl" \
    --api-base "http://127.0.0.1:${Q4_PROXY_P}/v1" --api-model "qwen4-35b-a3b" \
    --student-base "http://127.0.0.1:${STU_PROXY_P}/v1" --student-model "student-8b" \
    --gaps-summary "${RUN_DIR}/stage0_gaps/gaps_summary.json" \
    --qwen4-proxy-log "${RUN_DIR}/logs/s2_qwen4_proxy.jsonl" \
    --student-proxy-log "${RUN_DIR}/logs/s2_student_proxy.jsonl"

  "${PY_EXE}" -B "${SCRIPT_DIR}/merge_and_dedup.py" \
    --base "${BASE}" \
    --easier-export "${RUN_DIR}/full/easier/export_easier.jsonl" \
    --mixed-export "${RUN_DIR}/full/mixed/export_mixed.jsonl" \
    --harder-export "${RUN_DIR}/full/harder/export_harder.jsonl" \
    --easier-input "${RUN_DIR}/stage0_gaps/inputs/sources_easier.jsonl" \
    --mixed-input "${RUN_DIR}/stage0_gaps/inputs/sources_mixed.jsonl" \
    --harder-input "${RUN_DIR}/stage0_gaps/inputs/sources_harder.jsonl" \
    --out-jsonl "${RUN_DIR}/full_merged/merged_qwen4_candidates.jsonl" \
    --summary-json "${RUN_DIR}/full_merged/merge_summary.json"

  echo "T046_STAGE2_DONE 0" > "${STATUS_FILE}"
}
set +e
( set -e; run_body )
BODY_RC=$?
set -e
if [[ -f "${STATUS_FILE}" ]]; then
  read -r STATUS FINAL_RC < "${STATUS_FILE}"
elif [[ "${BODY_RC}" -ne 0 ]]; then
  FINAL_RC="${BODY_RC}"
fi
stop_all
exit "${FINAL_RC}"
