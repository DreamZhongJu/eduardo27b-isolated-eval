#!/usr/bin/env bash
# T-083 v2 blind sheet: local Qwen4 (2 free GPUs, bf16) translates 60 items to Chinese, then releases GPUs.
# Launch, GPU detection and cleanup sections are copied verbatim from kit v5 run_stage2_v2_pro5000.sh.
set -euo pipefail

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
STAGE2_DIR="${STAGE2_DIR:-${BASE}/runs/t083_diagnostic_v2/stage2_v2_v5_20261228_000127}"
RUN_DIR="${RUN_DIR:-${STAGE2_DIR}/blind_zh}"
QWEN4_DIR="${QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
NUM_TEACHER_REPLICAS=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "${STAGE2_DIR}/full/server_only_human_blind_sheet_60.jsonl" ]]; then
  echo "HARD STOP: blind sheet not found under ${STAGE2_DIR}/full" >&2
  exit 2
fi

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="false"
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
_CLEANUP_DONE=0
_reap_zombie_leaders() {
  local pid
  for pid in "$@"; do
    [[ -n "${pid}" ]] || continue
    if ps -o stat= -p "${pid}" 2>/dev/null | grep -q '^Z'; then
      wait "${pid}" 2>/dev/null || true
    fi
  done
}
_pgroup_live_pids() {
  local pgid="$1"
  [[ -n "${pgid}" ]] || return 1
  local live=""
  live="$(ps -eo pid=,pgid=,stat= 2>/dev/null | awk -v g="${pgid}" '$2 == g && $3 !~ /^Z/ {print $1}' | paste -sd, - 2>/dev/null || true)"
  if [[ -n "${live}" ]]; then
    echo "${live}"
    return 0
  fi
  if ! ps -o stat= -p "${pgid}" 2>/dev/null | grep -q '^Z'; then
    if kill -0 -- "-${pgid}" 2>/dev/null || kill -0 "${pgid}" 2>/dev/null; then
      echo "${pgid}"
      return 0
    fi
  fi
  return 1
}
kill_pids() {
  local pid any_alive
  for pid in "$@"; do
    [[ -n "${pid}" ]] || continue
    if kill -0 -- "-${pid}" 2>/dev/null || kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -- "-${pid}" 2>/dev/null || true
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  for _ in 1 2 3 4 5; do
    _reap_zombie_leaders "$@"
    any_alive=0
    for pid in "$@"; do
      [[ -n "${pid}" ]] || continue
      if _pgroup_live_pids "${pid}" >/dev/null 2>&1; then
        any_alive=1
        break
      fi
    done
    [[ "${any_alive}" -eq 0 ]] && break
    sleep 1
  done
  for pid in "$@"; do
    [[ -n "${pid}" ]] || continue
    if kill -0 -- "-${pid}" 2>/dev/null || kill -0 "${pid}" 2>/dev/null; then
      kill -KILL -- "-${pid}" 2>/dev/null || true
      kill -KILL "${pid}" 2>/dev/null || true
    fi
  done
  for _ in 1 2 3; do
    _reap_zombie_leaders "$@"
    any_alive=0
    for pid in "$@"; do
      [[ -n "${pid}" ]] || continue
      if _pgroup_live_pids "${pid}" >/dev/null 2>&1; then
        any_alive=1
        break
      fi
    done
    [[ "${any_alive}" -eq 0 ]] && break
    sleep 1
  done
  _reap_zombie_leaders "$@"
}
cleanup() {
  local orig_rc=$?
  if [[ "${_CLEANUP_DONE}" == "1" ]]; then
    return 0
  fi
  _CLEANUP_DONE=1
  set +eu
  local release_failed=0
  local pid live residual_list=""
  if [[ "${#PIDS[@]}" -gt 0 ]]; then
    kill_pids "${PIDS[@]}"
    for pid in "${PIDS[@]}"; do
      [[ -n "${pid}" ]] || continue
      if live="$(_pgroup_live_pids "${pid}")"; then
        residual_list="${residual_list:+${residual_list}; }pgid=${pid}(pids=${live})"
      fi
    done
    if [[ -n "${residual_list}" ]]; then
      echo "ERROR: PGROUP_RELEASE_INCOMPLETE ${residual_list}" >&2
      echo "pgroup_release_status: FAIL (${residual_list})"
      release_failed=1
    else
      echo "pgroup_release_status: OK (no residual processes in managed process groups)"
    fi
  else
    echo "pgroup_release_status: OK (no servers started)"
  fi

  local used_gpus=()
  if [[ "${#PIDS[@]}" -gt 0 && -n "${NEED_GPUS:-}" && "${#G[@]}" -ge "${NEED_GPUS}" ]]; then
    used_gpus=("${G[@]:0:${NEED_GPUS}}")
  fi

  local py_bin="${PY_EXE:-python3}"
  [[ -x "${py_bin}" ]] || py_bin="python3"

  if command -v nvidia-smi >/dev/null 2>&1; then
    local used_csv="" gpu_check_out="" py_rc=0
    if [[ "${#used_gpus[@]}" -gt 0 ]]; then
      used_csv="$(IFS=','; echo "${used_gpus[*]}")"
      for _ in 1 2 3 4 5; do
        py_rc=0
        gpu_check_out="$("${py_bin}" -B - "${used_csv}" <<'PY' 2>&1
import subprocess, sys
used = [x.strip() for x in sys.argv[1].split(",") if x.strip()]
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
apps_by_idx = {}
for ln in app_out.splitlines():
    if "," in ln:
        parts = [x.strip() for x in ln.split(",", 1)]
        idx = uuid_to_idx.get(parts[0])
        if idx is not None:
            apps_by_idx.setdefault(idx, []).append(parts[1])
mem_by_idx = {}
for ln in gpu_out.splitlines():
    if "," in ln:
        idx, mem = [x.strip() for x in ln.split(",", 1)]
        mem_by_idx[idx] = int(mem)
bad = []
for idx in used:
    m = mem_by_idx.get(idx, -1)
    ap = apps_by_idx.get(idx, [])
    if m < 0 or m >= 500 or ap:
        bad.append(f"gpu{idx}:mem={m}MiB,apps={','.join(ap) if ap else 'none'}")
if bad:
    print("UNRELEASED:" + "; ".join(bad))
    sys.exit(1)
print(f"OK:used_gpus={','.join(used)}")
PY
)" || py_rc=$?
        if [[ "${py_rc}" -eq 0 ]]; then
          break
        fi
        sleep 2
      done
    else
      sleep 1
    fi
    echo -n "gpus_after_release: "
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' '|' | sed 's/|$//'
    echo ""
    if [[ "${#used_gpus[@]}" -gt 0 ]]; then
      if [[ "${py_rc}" -eq 0 && "${gpu_check_out}" == OK:* ]]; then
        echo "gpu_release_status: OK (${gpu_check_out#OK:}, all <500MiB and 0 compute apps)"
      else
        echo "ERROR: GPU_NOT_RELEASED used_gpus=${used_csv} detail=${gpu_check_out}" >&2
        echo "gpu_release_status: FAIL (${gpu_check_out})"
        release_failed=1
      fi
    else
      echo "gpu_release_status: OK (no GPUs allocated)"
    fi
  else
    echo "gpus_after_release: UNAVAILABLE (nvidia-smi not found)"
    if [[ "${#used_gpus[@]}" -gt 0 ]]; then
      echo "ERROR: GPU_NOT_RELEASED nvidia-smi unavailable to verify used GPUs" >&2
      echo "gpu_release_status: FAIL (nvidia-smi unavailable)"
      release_failed=1
    else
      echo "gpu_release_status: OK (no GPUs allocated)"
    fi
  fi

  if [[ "${release_failed}" -ne 0 && "${orig_rc}" -eq 0 ]]; then
    exit 3
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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
      echo "[t083_blind_zh] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t083_blind_zh] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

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

wait_url "http://127.0.0.1:${P_Q4}/v1/models" 900 "${PID_Q4}" qwen4

"${PY_EXE}" -B "${HERE}/blind_zh.py" translate --full-dir "${STAGE2_DIR}/full" --api-base "http://127.0.0.1:${P_Q4}/v1"

echo "[t083_blind_zh] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
