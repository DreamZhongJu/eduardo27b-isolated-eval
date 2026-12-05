#!/usr/bin/env bash
set -euo pipefail

# T-048 Stage 1: Qwen4 gate judge calibration (smoke 5 -> gold 100 -> dev C3 400).
# Uses <= 4 idle GPUs (2x Qwen4 TP=2 + 2x 27B TP=2). Never modifies /dev/shm or vllm-qwen4.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T046_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T046_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
QWEN4_MODEL_DIR="${T046_QWEN4_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen4-35B-A3B}"
JUDGE27B_MODEL_DIR="${T046_JUDGE27B_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen3.6-27B}"
T038_DIR="${T048_T038_DIR:-${BASE}/runs/t038_stage3_full_20261203_233618}"
VAL_PARQUET="${T048_VAL_PARQUET:-${BASE}/data/t026_train_val/val.parquet}"
RUN_DIR="${T048_RUN_DIR:-${BASE}/runs/t048_qwen4_gate_v1}"

umask 077
mkdir -p "${RUN_DIR}/logs"
LOG="${RUN_DIR}/stage1.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"

Q4_PID=""
J27_PID=""
ALLOC_GPUS=""
CLEANED=0

kill_pgid() {
  local pid="$1"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      if ! kill -0 "${pid}" 2>/dev/null; then
        return 0
      fi
      sleep 1
    done
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  fi
}

wait_gpus_released() {
  local gpus_csv="$1"
  [[ -z "${gpus_csv}" ]] && return 0
  "${PY_EXE}" -B - "${gpus_csv}" <<'PY'
import subprocess, sys, time
targets = {int(x) for x in sys.argv[1].split(",") if x.strip()}
deadline = time.monotonic() + 60.0
while time.monotonic() < deadline:
    out_m = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,gpu_uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    out_a = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    uuid_to_idx = {}
    mem_by_idx = {}
    for ln in out_m.strip().splitlines():
        if not ln.strip():
            continue
        i, u, m = [p.strip() for p in ln.split(",")]
        uuid_to_idx[u] = int(i)
        mem_by_idx[int(i)] = int(m)
    busy_apps = 0
    for ln in out_a.strip().splitlines():
        if not ln.strip():
            continue
        u = ln.split(",")[0].strip()
        if uuid_to_idx.get(u) in targets:
            busy_apps += 1
    if busy_apps == 0 and all(mem_by_idx.get(g, 999999) < 500 for g in targets):
        summary = " | ".join(f"{g},{mem_by_idx[g]}" for g in sorted(mem_by_idx))
        print(f"gpus_after_release: {summary}")
        sys.exit(0)
    time.sleep(1.0)
print("gpus_after_release: TIMEOUT")
sys.exit(1)
PY
}

cleanup() {
  if [[ "${CLEANED}" -eq 1 ]]; then
    return 0
  fi
  CLEANED=1
  kill_pgid "${Q4_PID}"
  kill_pgid "${J27_PID}"
  wait_gpus_released "${ALLOC_GPUS}" || true
}
trap cleanup EXIT INT TERM

pick_two_ports() {
  "${PY_EXE}" -B - <<'PY'
import socket
socks = []
ports = []
for _ in range(2):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1])
    socks.append(s)
for s in socks:
    s.close()
print(f"{ports[0]} {ports[1]}")
PY
}

wait_url() {
  local url="$1"
  local timeout_s="$2"
  local pid="$3"
  "${PY_EXE}" -B - "${url}" "${timeout_s}" "${pid}" <<'PY'
import os, sys, time, urllib.request
url, timeout_s, pid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deadline = time.monotonic() + timeout_s
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        raise SystemExit(f"Server process {pid} exited before ready: {url}")
    try:
        with opener.open(url, timeout=3) as resp:
            if resp.status == 200:
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"Timed out waiting for {url}")
PY
}

exec > >(tee -a "${LOG}") 2>&1

echo "[t048_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
df -BG /data | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4}'

# 0. Run unit tests on CPU first
"${PY_EXE}" -B -m unittest "${SCRIPT_DIR}/test_qwen4_gate_t048.py"

# 1. Preflight check (4 idle GPUs, >=55 GiB RAM, models, packages, inputs)
set +e
"${PY_EXE}" -B -m training.qwen4_gate_t048.calibration_runner preflight \
  --base "${BASE}" \
  --qwen4-dir "${QWEN4_MODEL_DIR}" \
  --judge27b-dir "${JUDGE27B_MODEL_DIR}" \
  --qwen4-python "${QWEN4_PY}" \
  --t038-dir "${T038_DIR}" \
  --val-parquet "${VAL_PARQUET}" \
  --required-gpus 4 \
  --min-ram-avail-gib 55.0 \
  --out-json "${RUN_DIR}/preflight.json"
PRE_RC=$?
set -e
if [[ "${PRE_RC}" -ne 0 ]]; then
  echo "status: T048_PREFLIGHT_FAIL"
  echo "rc: 2"
  echo "calls: 0"
  echo "failures: 0"
  exit 2
fi

read -r Q4_GPUS J27_GPUS ALLOC_GPUS <<<"$("${PY_EXE}" -B - "${RUN_DIR}/preflight.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
q4 = ",".join(str(x) for x in d["selected_qwen4_gpus"])
j27 = ",".join(str(x) for x in d["selected_27b_gpus"])
print(f"{q4} {j27} {q4},{j27}")
PY
)"
read -r Q4_PORT J27_PORT <<<"$(pick_two_ports)"
echo "[t048_stage1] q4_gpus=${Q4_GPUS} q4_port=${Q4_PORT} j27_gpus=${J27_GPUS} j27_port=${J27_PORT}"

# 2. Launch Qwen4 TP=2 (read-only vllm-qwen4 & /dev/shm) and 27B TP=2 (pro5000-fast)
EXTRA_Q4_FLAGS=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4_FLAGS+=("--language-model-only")
fi

setsid env CUDA_VISIBLE_DEVICES="${Q4_GPUS}" \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_MODEL_DIR}" \
  --served-model-name "qwen4-35b-a3b" \
  --host 127.0.0.1 --port "${Q4_PORT}" \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --max-num-seqs 256 \
  --tensor-parallel-size 2 \
  --trust-remote-code \
  --enable-prefix-caching \
  --reasoning-parser qwen4 \
  --moe-backend triton \
  --disable-flashinfer-autotune \
  "${EXTRA_Q4_FLAGS[@]}" \
  >"${RUN_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
Q4_PID="$!"

setsid env CUDA_VISIBLE_DEVICES="${J27_GPUS}" \
  "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${JUDGE27B_MODEL_DIR}" \
  --served-model-name "judge-local" \
  --host 127.0.0.1 --port "${J27_PORT}" \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --max-num-seqs 256 \
  --tensor-parallel-size 2 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  >"${RUN_DIR}/logs/vllm_27b.log" 2>&1 < /dev/null &
J27_PID="$!"

wait_url "http://127.0.0.1:${Q4_PORT}/v1/models" 600 "${Q4_PID}"
wait_url "http://127.0.0.1:${J27_PORT}/v1/models" 600 "${J27_PID}"
echo "[t048_stage1] both vLLM servers healthy"

# 3. Run smoke (5) -> gold (100) -> dev C3 (400)
set +e
"${PY_EXE}" -B -m training.qwen4_gate_t048.calibration_runner run \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --qwen4-api-base "http://127.0.0.1:${Q4_PORT}/v1" \
  --judge27b-api-base "http://127.0.0.1:${J27_PORT}/v1" \
  --t038-dir "${T038_DIR}" \
  --val-parquet "${VAL_PARQUET}" \
  --concurrency 16 \
  --bootstrap-draws 10000 \
  --bootstrap-seed 42
RUN_RC=$?
set -e

# 4. Release GPUs explicitly before final timestamp
cleanup

if [[ "${RUN_RC}" -ne 0 ]] && [[ ! -f "${RUN_DIR}/summary.json" ]]; then
  echo "status: T048_STAGE1_ERROR"
  echo "rc: ${RUN_RC}"
  echo "calls: 0"
  echo "failures: 0"
fi
echo "[t048_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RUN_RC}"
exit "${RUN_RC}"
