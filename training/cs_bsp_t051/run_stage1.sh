#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 1 runner for T-051: CS-BSP Dev-100 three-arm interleaved probe.
# Single command pipeline:
#   1. Preflight: /data & /dev/shm disk, T-043 cache symlinks, 8 free GPUs
#      (<500 MiB, no compute apps), /dev/shm weights, math-verify==0.8.0 &
#      latex2sympy2-extended==1.10.2, host RAM >= 80 GiB, synthetic unit tests.
#   2. Launch persistent 8-GPU vLLM service pool (all bf16):
#        GPU 0-1: Qwen3.6-27B tutor (TP=2, pro5000-fast)
#        GPU 2-3: Qwen4-35B-A3B judge (TP=2, 1 replica only, vllm-qwen4)
#        GPU 4-7: 4 x Meta-Llama-3.1-8B-Instruct student (TP=1 each, pro5000-fast)
#   3. Run runner.py --mode stage1:
#        - Dev-100 bf16 + Qwen4 pretest (~268 items x 16, resumable)
#        - 5-problem 3-arm automatic smoke hard gate (abort & release GPUs if any check fails)
#        - Dev-100 full interleaved run (100 x 4 x 3 = 1,200 dialogues, resumable)
#        - Tables 1-4 summary (10k bootstrap, seed=42) & fixed machine receipt
#   4. Cleanly terminate all self-started servers & verify all 8 GPUs released (<500 MiB).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T051_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T051_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
TUTOR27B_MODEL_DIR="${T051_TUTOR27B_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen3.6-27B}"
QWEN4_MODEL_DIR="${T051_QWEN4_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen4-35B-A3B}"
STUDENT8B_MODEL_DIR="${T051_STUDENT8B_MODEL_DIR:-/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct}"
RUN_DIR="${T051_RUN_DIR:-${BASE}/runs/t051_cs_bsp_dev100_v1}"

umask 077
mkdir -p "${RUN_DIR}/logs"
LOG="${RUN_DIR}/stage1.log"

# Isolate any prior failed kit-v2 smoke directory so zero old smoke records mix in
if [[ -d "${RUN_DIR}/smoke" ]] && [[ ! -e "${RUN_DIR}/smoke_kit_v2_failed" ]]; then
  mv "${RUN_DIR}/smoke" "${RUN_DIR}/smoke_kit_v2_failed"
fi

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"

PIDS=()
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
        print(f"gpus_after_release: {summary}", flush=True)
        sys.exit(0)
    time.sleep(1.0)
print("gpus_after_release: TIMEOUT", flush=True)
sys.exit(1)
PY
}

cleanup() {
  if [[ "${CLEANED}" -eq 1 ]]; then
    return 0
  fi
  CLEANED=1
  for pid in "${PIDS[@]:-}"; do
    kill_pgid "${pid}"
  done
  wait_gpus_released "${ALLOC_GPUS}" || true
}
trap cleanup EXIT INT TERM

pick_six_ports() {
  "${PY_EXE}" -B - <<'PY'
import socket
socks = []
ports = []
for _ in range(6):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1])
    socks.append(s)
for s in socks:
    s.close()
print(" ".join(str(p) for p in ports))
PY
}

wait_url() {
  local url="$1"
  local timeout_s="$2"
  local pid="$3"
  local label="$4"
  "${PY_EXE}" -B - "${url}" "${timeout_s}" "${pid}" "${label}" <<'PY'
import os, sys, time, urllib.request
url, timeout_s, pid, label = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
deadline = time.monotonic() + timeout_s
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        raise SystemExit(f"ERROR: {label} server pid={pid} exited before ready ({url})")
    try:
        with opener.open(url, timeout=5) as resp:
            if resp.status == 200:
                print(f"[t051_stage1] server_ready={label} url={url}", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label} server ({url})")
PY
}

# Redirect all script output to stage1.log (and stdout)
exec > >(tee -a "${LOG}") 2>&1

echo "[t051_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
df -BG /data /dev/shm | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4} NR==3{printf "shm_disk_avail_gb: %s\n", $4}'

# 1. Verify T-043 cache symlinks are intact (never dangling)
for d in "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"; do
  if [[ -L "${d}" ]]; then
    if [[ ! -e "${d}" ]]; then
      echo "ERROR: dangling cache symlink ${d} -> $(readlink "${d}") (run T-043 symlink restore first)"
      exit 2
    fi
  else
    mkdir -p "${d}"
  fi
done

# 2. Verify host RAM (>= 80 GiB for Qwen4 PLE table), model dirs, vllm-qwen4, packages, and 8 free GPUs
"${PY_EXE}" -B - "${TUTOR27B_MODEL_DIR}" "${QWEN4_MODEL_DIR}" "${STUDENT8B_MODEL_DIR}" "${QWEN4_PY}" <<'PY'
from pathlib import Path
import sys
for label, p in zip(("tutor_27b", "qwen4_35b_a3b", "student_8b"), sys.argv[1:4]):
    d = Path(p)
    if not d.is_dir() or not (d / "config.json").is_file():
        raise SystemExit(f"ERROR: missing {label} model dir or config.json at {d}")
    print(f"model_dir_ok_{label}: {d}")
q4py = Path(sys.argv[4])
if not q4py.is_file():
    raise SystemExit(f"ERROR: missing vllm-qwen4 python at {q4py}")
mem_avail_kb = 0
for ln in Path("/proc/meminfo").read_text().splitlines():
    if ln.startswith("MemAvailable:"):
        mem_avail_kb = int(ln.split()[1])
        break
mem_avail_gib = mem_avail_kb / (1024.0 * 1024.0)
print(f"mem_avail_gib: {mem_avail_gib:.2f}")
if mem_avail_gib < 80.0:
    raise SystemExit(f"ERROR: host MemAvailable {mem_avail_gib:.1f} GiB < 80 GiB required for Qwen4 PLE")
PY

FREE_LINE="$("${PY_EXE}" -B "${SCRIPT_DIR}/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "${FREE_LINE}"
FREE_CSV="${FREE_LINE#free_gpus: }"
IFS=',' read -r -a GPU_ARR <<< "${FREE_CSV}"
if [[ "${#GPU_ARR[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#GPU_ARR[@]} (${FREE_CSV})"
  exit 3
fi

TUTOR_GPUS="${GPU_ARR[0]},${GPU_ARR[1]}"
Q4_GPUS="${GPU_ARR[2]},${GPU_ARR[3]}"
STU_GPU_0="${GPU_ARR[4]}"
STU_GPU_1="${GPU_ARR[5]}"
STU_GPU_2="${GPU_ARR[6]}"
STU_GPU_3="${GPU_ARR[7]}"
ALLOC_GPUS="${GPU_ARR[0]},${GPU_ARR[1]},${GPU_ARR[2]},${GPU_ARR[3]},${GPU_ARR[4]},${GPU_ARR[5]},${GPU_ARR[6]},${GPU_ARR[7]}"
echo "gpu_layout: tutor=${TUTOR_GPUS} qwen4=${Q4_GPUS} students=${STU_GPU_0},${STU_GPU_1},${STU_GPU_2},${STU_GPU_3}"

# 3. Run T-051 synthetic unit tests card-free before starting servers
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest -v "${SCRIPT_DIR}/test_cs_bsp_t051.py"

# 4. Allocate 6 free localhost ports and start persistent 8-GPU vLLM service pool
read -r PORT_TUTOR PORT_Q4 PORT_S0 PORT_S1 PORT_S2 PORT_S3 <<< "$(pick_six_ports)"
echo "server_ports: tutor=${PORT_TUTOR} qwen4=${PORT_Q4} students=${PORT_S0},${PORT_S1},${PORT_S2},${PORT_S3}"

# 4a. GPU 0-1: Qwen3.6-27B tutor (TP=2, bf16, pro5000-fast)
setsid env CUDA_VISIBLE_DEVICES="${TUTOR_GPUS}" \
  "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${TUTOR27B_MODEL_DIR}" \
  --served-model-name "tutor-27b" \
  --host 127.0.0.1 --port "${PORT_TUTOR}" \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --max-num-seqs 256 \
  --tensor-parallel-size 2 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  >"${RUN_DIR}/logs/vllm_tutor_27b.log" 2>&1 < /dev/null &
PID_TUTOR="$!"
PIDS+=("${PID_TUTOR}")

# 4b. GPU 2-3: Qwen4-35B-A3B judge (TP=2, 1 replica ONLY, bf16, vllm-qwen4)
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
  --host 127.0.0.1 --port "${PORT_Q4}" \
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
PID_Q4="$!"
PIDS+=("${PID_Q4}")

# 4c. GPU 4-7: 4 x Meta-Llama-3.1-8B-Instruct student (TP=1 each, bf16, pro5000-fast)
STU_GPUS=("${STU_GPU_0}" "${STU_GPU_1}" "${STU_GPU_2}" "${STU_GPU_3}")
STU_PORTS=("${PORT_S0}" "${PORT_S1}" "${PORT_S2}" "${PORT_S3}")
STU_PIDS=()
for i in 0 1 2 3; do
  setsid env CUDA_VISIBLE_DEVICES="${STU_GPUS[$i]}" \
    "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT8B_MODEL_DIR}" \
    --served-model-name "student-8b" \
    --host 127.0.0.1 --port "${STU_PORTS[$i]}" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 12288 \
    --max-num-seqs 256 \
    --tensor-parallel-size 1 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    >"${RUN_DIR}/logs/vllm_student_${i}.log" 2>&1 < /dev/null &
  spid="$!"
  STU_PIDS+=("${spid}")
  PIDS+=("${spid}")
done

# 5. Wait for all 6 vLLM servers to become healthy
wait_url "http://127.0.0.1:${PORT_TUTOR}/v1/models" 600 "${PID_TUTOR}" "tutor-27b"
wait_url "http://127.0.0.1:${PORT_Q4}/v1/models" 600 "${PID_Q4}" "qwen4-35b-a3b"
for i in 0 1 2 3; do
  wait_url "http://127.0.0.1:${STU_PORTS[$i]}/v1/models" 600 "${STU_PIDS[$i]}" "student-8b-${i}"
done
echo "[t051_stage1] all 6 vLLM servers healthy"

# 6. Execute Stage 1 (pretest -> 5-problem smoke hard gate -> Dev-100 full 1,200 dialogues -> summary)
STUDENT_BASES="http://127.0.0.1:${PORT_S0}/v1,http://127.0.0.1:${PORT_S1}/v1,http://127.0.0.1:${PORT_S2}/v1,http://127.0.0.1:${PORT_S3}/v1"
set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/runner.py" \
  --mode stage1 \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --tutor-api-base "http://127.0.0.1:${PORT_TUTOR}/v1" \
  --tutor-model-name "tutor-27b" \
  --qwen4-api-base "http://127.0.0.1:${PORT_Q4}/v1" \
  --qwen4-model-name "qwen4-35b-a3b" \
  --qwen4-model-dir "${QWEN4_MODEL_DIR}" \
  --student-api-bases "${STUDENT_BASES}" \
  --student-model-name "student-8b" \
  --smoke-problems 5 \
  --concurrency 24 \
  --seed 42 \
  --bootstrap-draws 10000 \
  "$@"
RUN_RC=$?
set -e

# 7. Explicitly terminate servers and verify all 8 GPUs released before exit
cleanup

if [[ "${RUN_RC}" -ne 0 ]] && [[ ! -f "${RUN_DIR}/summary.json" ]]; then
  echo "status: T051_STAGE1_ERROR"
  echo "rc: ${RUN_RC}"
fi
echo "[t051_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RUN_RC}"
exit "${RUN_RC}"
