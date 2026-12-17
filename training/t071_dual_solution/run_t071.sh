#!/usr/bin/env bash
# T-071 runner (Pro 5000, max 3 GPUs: Qwen4 TP=2 + 1 Llama-3.1-8B student; NO auto-wait):
#   --phase preflight : CPU-only checks (CUDA_VISIBLE_DEVICES="")
#   --phase smoke     : Stage 1 external synthetic smoke (2 x 6 x 1 = 12 draws), STOP after
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
WORK_BASE="${T071_WORK_BASE:-${BASE}}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T071_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
STUDENT_DIR="${T071_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${T071_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
DATA_DIR="${T071_DATA_DIR:-${CODE_ROOT}/data/t071_pilot_v1}"
RUN_DIR="${T071_RUN_DIR:-${WORK_BASE}/runs/t071_dual_solution_v1}"
CONCURRENCY="${T071_CONCURRENCY:-24}"

PHASE="preflight"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    *) echo "unknown arg: $1"; exit 64 ;;
  esac
done

umask 077
mkdir -p "${WORK_BASE}" "${RUN_DIR}/logs"
chmod 700 "${WORK_BASE}" "${RUN_DIR}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"
export TMPDIR="${T071_TMPDIR:-${WORK_BASE}/tmp}"
export HF_HOME="${T071_HF_HOME:-${WORK_BASE}/cache/hf}"
export TRITON_CACHE_DIR="${T071_TRITON_CACHE_DIR:-${WORK_BASE}/cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${T071_TORCHINDUCTOR_CACHE_DIR:-${WORK_BASE}/cache/inductor}"
export VLLM_CACHE_ROOT="${T071_VLLM_CACHE_ROOT:-${WORK_BASE}/cache/vllm}"
export XDG_CACHE_HOME="${T071_XDG_CACHE_HOME:-${WORK_BASE}/cache/xdg}"
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"

PIDS=()
ACTIVE_PORTS=()
SELECTED_GPUS=""
FINAL_STATUS="T071_ABORTED"
FINAL_RC=1

selected_gpus_idle() {
  local target="${SELECTED_GPUS}"
  [[ -z "${target}" ]] && return 0
  "${PY_EXE}" -B - "${target}" <<'PY'
import subprocess, sys
target = {x.strip() for x in sys.argv[1].split(",") if x.strip()}
g_out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
a_out = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
    text=True,
)
busy_uuids = {line.split(",")[0].strip() for line in a_out.splitlines() if line.strip()}
for line in g_out.splitlines():
    if not line.strip():
        continue
    idx, uuid, mem = [x.strip() for x in line.split(",")]
    if idx in target and (int(mem) >= 500 or uuid in busy_uuids):
        sys.exit(1)
sys.exit(0)
PY
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  local pid p had_servers=0
  [[ ${#PIDS[@]} -gt 0 || ${#ACTIVE_PORTS[@]} -gt 0 ]] && had_servers=1
  for p in ${ACTIVE_PORTS[@]+"${ACTIVE_PORTS[@]}"}; do
    pkill -f -- "--port ${p}( |$)" 2>/dev/null || true
  done
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  for _ in $(seq 1 30); do
    local alive=0
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do
      if kill -0 "${pid}" 2>/dev/null; then alive=1; fi
    done
    [[ "${alive}" -eq 0 ]] && break
    sleep 1
  done
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  done
  if [[ "${had_servers}" -eq 1 ]]; then
    local rel="timeout"
    for _ in $(seq 1 90); do
      if selected_gpus_idle; then rel="ok"; break; fi
      sleep 2
    done
    echo "selected_gpus_release: ${rel}"
    echo -n "gpus_after_release: "
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' '|' | sed 's/|$//'
    echo ""
  fi
  echo "status: ${FINAL_STATUS}"
  echo "rc: ${FINAL_RC:-$rc}"
  exit "${FINAL_RC:-$rc}"
}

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
      echo "[t071] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

find_3_free_gpus() {
  "${PY_EXE}" -B - <<'PY'
import subprocess, sys
g_out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
a_out = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
    text=True,
)
busy_uuids = {line.split(",")[0].strip() for line in a_out.splitlines() if line.strip()}
free = []
for line in g_out.splitlines():
    if not line.strip():
        continue
    idx, uuid, mem = [x.strip() for x in line.split(",")]
    if int(mem) < 500 and uuid not in busy_uuids:
        free.append(idx)
print(",".join(free[:3]))
if len(free) < 3:
    sys.exit(3)
PY
}

cpu_preflight() {
  cd "${CODE_ROOT}"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t071_dual_solution.test_t071_stage0
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<'PY'
import eduardo
from openai import AsyncOpenAI
from transformers import AutoTokenizer
from training.routeA_reward.hybrid_grader import HybridGrader
print("runtime_imports_check: OK")
PY
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t071_dual_solution.t071_stage1_2 \
    --phase preflight --data-dir "${DATA_DIR}" --run-dir "${RUN_DIR}"
}

if [[ "${PHASE}" == "preflight" ]]; then
  cpu_preflight
  FINAL_STATUS="T071_PREFLIGHT_OK"; FINAL_RC=0
  exit 0
fi

if [[ "${PHASE}" != "smoke" ]]; then
  echo "ERROR: phase ${PHASE} is not authorized in Stage 1 (only preflight / smoke)." >&2
  exit 64
fi

trap cleanup EXIT INT TERM
echo "restate: T-071 card v2 + inbox #4: Stage 1 smoke (2 external families x 6 x 1 = 12 draws), bf16, Agnes 0, Qwen4 TP=2 + Llama-3.1-8B 1 GPU (max 3 GPUs), no auto-wait"
echo "started_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

cpu_preflight

if ! FREE_3="$(find_3_free_gpus)"; then
  echo "ERROR: fewer than 3 free GPUs (< 500 MiB and zero compute apps); not waiting or preempting." >&2
  FINAL_STATUS="T071_STAGE1_STOP_NO_3_FREE_GPUS"; FINAL_RC=3
  exit 3
fi
IFS=',' read -r -a G <<< "${FREE_3}"
SELECTED_GPUS="${FREE_3}"
echo "selected_free_gpus: ${G[0]},${G[1]},${G[2]}"

read -r P_Q4 P_ST <<< "$(pick_ports 2)"

SERVER_ENV=(
  HF_HUB_OFFLINE=1
  HF_DATASETS_OFFLINE=1
  TRANSFORMERS_OFFLINE=1
  HF_HUB_DISABLE_TELEMETRY=1
  VLLM_NO_USAGE_STATS=1
  NO_PROXY=127.0.0.1,localhost,::1
  no_proxy=127.0.0.1,localhost,::1
)

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi

setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${SERVER_ENV[@]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name judge-local --host 127.0.0.1 --port "${P_Q4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${RUN_DIR}/logs/vllm_judge.log" 2>&1 < /dev/null &
PID_Q4=$!; PIDS+=("${PID_Q4}"); ACTIVE_PORTS+=("${P_Q4}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]}" "${SERVER_ENV[@]}" \
  LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${STUDENT_DIR}" --served-model-name student-local --host 127.0.0.1 --port "${P_ST}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_student.log" 2>&1 < /dev/null &
PID_ST=$!; PIDS+=("${PID_ST}"); ACTIVE_PORTS+=("${P_ST}")

wait_url "http://127.0.0.1:${P_Q4}/v1/models" 900 "${PID_Q4}" judge || { FINAL_STATUS="T071_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }
wait_url "http://127.0.0.1:${P_ST}/v1/models" 900 "${PID_ST}" student || { FINAL_STATUS="T071_STAGE1_STOP_SERVER"; FINAL_RC=2; exit 2; }

set +e
"${PY_EXE}" -B -m training.t071_dual_solution.t071_stage1_2 \
  --phase smoke --data-dir "${DATA_DIR}" --run-dir "${RUN_DIR}" \
  --student-urls "http://127.0.0.1:${P_ST}/v1" \
  --judge-url "http://127.0.0.1:${P_Q4}/v1" \
  --student-model-dir "${STUDENT_DIR}" \
  --concurrency "${CONCURRENCY}"
smoke_rc=$?
set -e

if [[ "${smoke_rc}" -ne 0 ]]; then
  FINAL_STATUS="T071_STAGE1_STOP_SMOKE_FAILED"; FINAL_RC="${smoke_rc}"
  exit "${smoke_rc}"
fi
FINAL_STATUS="T071_STAGE1_SMOKE_DONE"; FINAL_RC=0
exit 0
