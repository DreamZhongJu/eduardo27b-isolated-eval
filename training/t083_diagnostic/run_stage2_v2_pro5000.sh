#!/usr/bin/env bash
# T-083 v2 Stage 2 Entrypoint on Pro 5000:
#   3-problem pilot -> automatic verification gate -> resumable full run (<= 2,000 logical slots)
#   + local Qwen4 7-class blind action classification + 60-item human blind sheet export.
#
# GATE NOTICE:
#   - REQUIRES dual-review approval, Stage 1 lock passing (>= 60 prefixes), and explicit GPU handoff.
#   - Set CONFIRM_STAGE2_APPROVED=1 only after approval.
#   - Default GPU layout (8 GPUs, bf16, Agnes 0):
#       3x Qwen3.6-27B (TP=2 = 6 GPUs) + 1x Qwen4-35B-A3B (TP=2 = 2 GPUs).
#     (Set NUM_TEACHER_REPLICAS=1 for 4-GPU layout: 1x Qwen3.6 TP=2 + 1x Qwen4 TP=2.)
#   - Obeys 2026-12-26 rule: NO file md5/sha256 recomputation.
#   - Obeys Worker Rule #25: NEVER asserts realpath under /dev/shm.
#   - Always kills vLLM servers and reports `gpus_after_release` on EXIT.
set -euo pipefail

BASE="${BASE:-${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}}"
STAGE1_DIR="${STAGE1_DIR:-${BASE}/runs/t083_diagnostic_v2/stage1_inventory}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/t083_diagnostic_v2/stage2_v2}"
PROBLEMS_FILE="${PROBLEMS_FILE:-${BASE}/data/routeA_t026/val.parquet}"
QWEN36_DIR="${QWEN36_DIR:-${BASE}/weights/Qwen3.6-27B}"
QWEN4_DIR="${QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
MODE="${MODE:-pilot_then_full}"
NUM_TEACHER_REPLICAS="${NUM_TEACHER_REPLICAS:-3}"
TEACHER_CONCURRENCY="${TEACHER_CONCURRENCY:-18}"
JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-16}"
MIN_PREFIXES="${MIN_PREFIXES:-60}"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "${CONFIRM_STAGE2_APPROVED:-0}" != "1" ]]; then
  echo "HARD STOP: Set CONFIRM_STAGE2_APPROVED=1 only after Stage 1 lock & dual-review approval and GPU handoff." >&2
  exit 2
fi

MANIFEST_JSON="${STAGE1_DIR}/t083_v2_locked_manifest.json"
PAYLOADS_JSONL="${STAGE1_DIR}/server_only_v2_prefix_payloads.jsonl"
if [[ ! -f "${MANIFEST_JSON}" || ! -f "${PAYLOADS_JSONL}" ]]; then
  echo "HARD STOP: Missing Stage 1 manifest or payloads under ${STAGE1_DIR}" >&2
  exit 2
fi

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="false"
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
      tail -n 30 "${RUN_DIR}/logs/vllm_${name}.log" >&2 || true
      return 1
    fi
    if "${PY_EXE}" -B -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5).read()" "${url}" >/dev/null 2>&1; then
      echo "[t083_v2_stage2] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t083_v2_stage2] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Preflight: grading library versions (Worker Rule #10) + fast unit tests (CPU-only, no file hashing)
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<'PY'
import importlib.metadata as md
assert md.version("math-verify") == "0.8.0", f"math-verify={md.version('math-verify')}"
assert md.version("latex2sympy2-extended") == "1.10.2", f"latex2sympy2-extended={md.version('latex2sympy2-extended')}"
print("preflight_packages: OK (math-verify==0.8.0, latex2sympy2-extended==1.10.2)")
PY

CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t083_diagnostic.test_t083_v2

# Free GPU detection (Resource Ledger rule: memory < 500 MiB and zero compute apps; ignores GPU 6 util sensor)
NEED_GPUS=$(( NUM_TEACHER_REPLICAS * 2 + 2 ))
FREE_LINE="$("${PY_EXE}" -B - <<'PY'
import subprocess
gpu_out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
app_out = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
    text=True,
)
uuid_out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
    text=True,
)
uuid_to_idx = {}
for ln in uuid_out.splitlines():
    if "," in ln:
        idx, u = [x.strip() for x in ln.split(",", 1)]
        uuid_to_idx[u] = idx
busy_idxs = set()
for ln in app_out.splitlines():
    if "," in ln:
        u = ln.split(",", 1)[0].strip()
        if u in uuid_to_idx:
            busy_idxs.add(uuid_to_idx[u])
free = []
for ln in gpu_out.splitlines():
    if "," in ln:
        idx, mem = [x.strip() for x in ln.split(",", 1)]
        if int(mem) < 500 and idx not in busy_idxs:
            free.append(idx)
print("free_gpus: " + ",".join(free))
PY
)"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt "${NEED_GPUS}" ]]; then
  echo "HARD STOP: expected ${NEED_GPUS} free GPUs, got ${#G[@]}" >&2
  exit 2
fi

read -r -a PORTS <<< "$(pick_ports $(( NUM_TEACHER_REPLICAS + 1 )))"
P_Q4="${PORTS[0]}"

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi

# Launch 1x Qwen4-35B-A3B (TP=2, bf16, vllm-qwen4 env — exact T-046/T-078 flags)
Q4_G0="${G[$(( NUM_TEACHER_REPLICAS * 2 ))]}"
Q4_G1="${G[$(( NUM_TEACHER_REPLICAS * 2 + 1 ))]}"
setsid env CUDA_VISIBLE_DEVICES="${Q4_G0},${Q4_G1}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${RUN_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
PID_Q4=$!; PIDS+=("${PID_Q4}")

# Launch N x Qwen3.6-27B (TP=2 each, bf16 — exact T-078 flags)
T_PIDS=()
T_BASES=()
for (( i=0; i<NUM_TEACHER_REPLICAS; i++ )); do
  P_T="${PORTS[$(( i + 1 ))]}"
  G0="${G[$(( i * 2 ))]}"
  G1="${G[$(( i * 2 + 1 ))]}"
  setsid env CUDA_VISIBLE_DEVICES="${G0},${G1}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN36_DIR}" --served-model-name tutor-qwen36-27b --host 127.0.0.1 --port "${P_T}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/vllm_qwen36_${i}.log" 2>&1 < /dev/null &
  T_PIDS+=("$!"); PIDS+=("$!")
  T_BASES+=("http://127.0.0.1:${P_T}/v1")
done

wait_url "http://127.0.0.1:${P_Q4}/v1/models" 900 "${PID_Q4}" qwen4
for (( i=0; i<NUM_TEACHER_REPLICAS; i++ )); do
  wait_url "${T_BASES[$i]}/models" 900 "${T_PIDS[$i]}" "qwen36_${i}"
done

T_BASES_CSV="$(IFS=','; echo "${T_BASES[*]}")"

"${PY_EXE}" -B -m training.t083_diagnostic.stage2_v2_runner \
  --manifest "${MANIFEST_JSON}" \
  --payloads "${PAYLOADS_JSONL}" \
  --problems-file "${PROBLEMS_FILE}" \
  --run-dir "${RUN_DIR}" \
  --mode "${MODE}" \
  --tokenizer-dir "${QWEN36_DIR}" \
  --qwen36-dir "${QWEN36_DIR}" \
  --qwen4-dir "${QWEN4_DIR}" \
  --qwen36-api-bases "${T_BASES_CSV}" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
  --min-prefixes "${MIN_PREFIXES}" \
  --teacher-concurrency "${TEACHER_CONCURRENCY}" \
  --judge-concurrency "${JUDGE_CONCURRENCY}"

echo "[t083_v2_stage2] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
