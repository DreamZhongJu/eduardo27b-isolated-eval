#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 2 + Stage 3A + Stage 3B runner for T-052 (DO NOT RUN UNTIL STAGE 1 PASSES REVIEW).
#   - Stage 2: 900 stratified train problems (reusing Stage 1's 50) x 2 = 1,800 dialogues + <think> norm
#   - Stage 3A: 8-GPU full-param FSDP SFT (3 epochs, bf16 + fp32 master/lm_head, /dev/shm checkpoints)
#   - Stage 3B: Dev-100 3-arm fair head-to-head (CS-BSP-4B vs Repro-A vs Route A-2, max_tokens=2048,
#               verbatim 21-line teacher_prompt.txt, Qwen4 TP=2, 3x Student 8B with n=8x2 batching)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T052_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T052_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
TUTOR27B_MODEL_DIR="${T052_TUTOR27B_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen3.6-27B}"
QWEN4_MODEL_DIR="${T052_QWEN4_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen4-35B-A3B}"
STUDENT8B_MODEL_DIR="${T052_STUDENT8B_MODEL_DIR:-/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct}"
REPRO_A_MODEL_DIR="${BASE}/runs/stage3_formal_20261121_144311/exports/step_100"
ROUTE_A2_MODEL_DIR="${BASE}/runs/t035_stage4_formal_20261130_164515/exports/step_100"
PRETEST_CKPT="${BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl"
RUN_DIR="${T052_RUN_DIR:-${BASE}/runs/t052_cs_bsp_4b_v1}"
SHM_WORK_DIR="${T052_SHM_WORK_DIR:-/dev/shm/zhujie_a_group/t052_work}"
REQUIRE_POS_DT_FLAG="${T052_REQUIRE_POS_DT_FLAG:-}"

umask 077
mkdir -p "${RUN_DIR}/logs" "${SHM_WORK_DIR}"
LOG="${RUN_DIR}/stage2_3.log"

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
ALLOC_GPUS="0,1,2,3,4,5,6,7"

kill_pgid() {
  local pid="$1"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      if ! kill -0 "${pid}" 2>/dev/null; then return 0; fi
      sleep 1
    done
    kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
  fi
}

stop_active_servers() {
  for pid in "${PIDS[@]:-}"; do kill_pgid "${pid}"; done
  PIDS=()
}

wait_gpus_released() {
  local gpus_csv="$1"
  "${PY_EXE}" -B - "${gpus_csv}" <<'PY'
import subprocess, sys, time
targets = {int(x) for x in sys.argv[1].split(",") if x.strip()}
deadline = time.monotonic() + 60.0
while time.monotonic() < deadline:
    out_m = subprocess.check_output(["nvidia-smi", "--query-gpu=index,gpu_uuid,memory.used", "--format=csv,noheader,nounits"], text=True)
    out_a = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
    u2i, mbi = {}, {}
    for ln in out_m.strip().splitlines():
        if ln.strip():
            i, u, m = [p.strip() for p in ln.split(",")]
            u2i[u] = int(i); mbi[int(i)] = int(m)
    busy = sum(1 for ln in out_a.strip().splitlines() if ln.strip() and u2i.get(ln.split(",")[0].strip()) in targets)
    if busy == 0 and all(mbi.get(g, 999999) < 500 for g in targets):
        print("gpus_after_release: " + " | ".join(f"{g},{mbi[g]}" for g in sorted(mbi)), flush=True)
        sys.exit(0)
    time.sleep(1.0)
sys.exit(1)
PY
}

cleanup() { stop_active_servers; wait_gpus_released "${ALLOC_GPUS}" || true; }
trap cleanup EXIT INT TERM

pick_ports() {
  "${PY_EXE}" -B - "$1" <<'PY'
import socket, sys
socks, ports = [], []
for _ in range(int(sys.argv[1])):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1]); socks.append(s)
for s in socks: s.close()
print(" ".join(str(p) for p in ports))
PY
}

wait_url() {
  "${PY_EXE}" -B - "$1" "$2" "$3" "$4" <<'PY'
import os, sys, time, urllib.request
url, timeout_s, pid, label = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
deadline = time.monotonic() + timeout_s
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
while time.monotonic() < deadline:
    os.kill(pid, 0)
    try:
        with opener.open(url, timeout=5) as resp:
            if resp.status == 200:
                print(f"[t052_s23] server_ready={label}", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label}")
PY
}

exec > >(tee -a "${LOG}") 2>&1

echo "[t052_s23] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) kit=kit-v9"
echo "require_pos_dt_flag: ${REQUIRE_POS_DT_FLAG:-<none>}"

# Fail-fast preflight BEFORE spinning up any vLLM server
for req_f in \
  "${PRETEST_CKPT}" \
  "${RUN_DIR}/stage1_weights_verified.json" \
  "${RUN_DIR}/transcripts/train_synth_b1.jsonl"; do
  if [[ ! -s "${req_f}" ]]; then
    echo "ERROR: required input missing or empty: ${req_f}" >&2
    exit 2
  fi
done

for req_d in \
  "${TUTOR27B_MODEL_DIR}" \
  "${QWEN4_MODEL_DIR}" \
  "${STUDENT8B_MODEL_DIR}" \
  "${REPRO_A_MODEL_DIR}" \
  "${ROUTE_A2_MODEL_DIR}"; do
  if [[ ! -d "${req_d}" ]]; then
    echo "ERROR: required model dir missing: ${req_d}" >&2
    exit 2
  fi
done

BASE_4B_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${RUN_DIR}/stage1_weights_verified.json'))['base_4b']['path'])")"
if [[ ! -d "${BASE_4B_DIR}" ]]; then
  echo "ERROR: verified base_4b model dir missing: ${BASE_4B_DIR}" >&2
  exit 2
fi

"${PY_EXE}" -B - <<'PY'
import importlib.metadata, shutil
mv = importlib.metadata.version("math-verify")
ls = importlib.metadata.version("latex2sympy2-extended")
assert mv == "0.8.0", f"math-verify must be 0.8.0, got {mv}"
assert ls == "1.10.2", f"latex2sympy2-extended must be 1.10.2, got {ls}"
data_gb = shutil.disk_usage("/data").free / (1024 ** 3)
shm_gb = shutil.disk_usage("/dev/shm").free / (1024 ** 3)
print(f"math_verify_version: {mv}")
print(f"latex2sympy2_extended_version: {ls}")
print(f"data_disk_avail_gb: {data_gb:.1f}")
print(f"shm_disk_avail_gb: {shm_gb:.1f}")
assert shm_gb >= 60.0, f"/dev/shm free too low for SFT checkpoints: {shm_gb:.1f} GiB"
PY

wait_gpus_released "${ALLOC_GPUS}"
echo "[t052_s23] preflight_ok base_4b=${BASE_4B_DIR} pretest_ckpt=${PRETEST_CKPT}"

# === STAGE 2: 900-problem synthesis ===
read -r PORT_TUTOR PORT_Q4 PORT_S0 PORT_S1 PORT_S2 PORT_S3 <<< "$(pick_ports 6)"
setsid env CUDA_VISIBLE_DEVICES="0,1" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${TUTOR27B_MODEL_DIR}" --served-model-name "tutor-27b" --host 127.0.0.1 --port "${PORT_TUTOR}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  >"${RUN_DIR}/logs/s2_vllm_tutor_27b.log" 2>&1 < /dev/null &
PID_TUTOR="$!"; PIDS+=("${PID_TUTOR}")

EXTRA_Q4_FLAGS=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4_FLAGS+=("--language-model-only")
fi
setsid env CUDA_VISIBLE_DEVICES="2,3" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_MODEL_DIR}" --served-model-name "qwen4-35b-a3b" --host 127.0.0.1 --port "${PORT_Q4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4_FLAGS[@]}" \
  >"${RUN_DIR}/logs/s2_vllm_qwen4.log" 2>&1 < /dev/null &
PID_Q4="$!"; PIDS+=("${PID_Q4}")

STU_PORTS=("${PORT_S0}" "${PORT_S1}" "${PORT_S2}" "${PORT_S3}")
STU_GPUS=(4 5 6 7)
STU_PIDS=()
for i in 0 1 2 3; do
  setsid env CUDA_VISIBLE_DEVICES="${STU_GPUS[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT8B_MODEL_DIR}" --served-model-name "student-8b" --host 127.0.0.1 --port "${STU_PORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    >"${RUN_DIR}/logs/s2_vllm_student_${i}.log" 2>&1 < /dev/null &
  spid="$!"; STU_PIDS+=("${spid}"); PIDS+=("${spid}")
  sleep 2
done

wait_url "http://127.0.0.1:${PORT_TUTOR}/v1/models" 600 "${PID_TUTOR}" "tutor-27b"
wait_url "http://127.0.0.1:${PORT_Q4}/v1/models" 600 "${PID_Q4}" "qwen4-35b-a3b"
for i in 0 1 2 3; do wait_url "http://127.0.0.1:${STU_PORTS[$i]}/v1/models" 600 "${STU_PIDS[$i]}" "student-8b-${i}"; done

STUDENT_BASES="http://127.0.0.1:${PORT_S0}/v1,http://127.0.0.1:${PORT_S1}/v1,http://127.0.0.1:${PORT_S2}/v1,http://127.0.0.1:${PORT_S3}/v1"
"${PY_EXE}" -B "${SCRIPT_DIR}/synth_runner.py" \
  --stage stage2 \
  --run-dir "${RUN_DIR}" \
  --shm-work-dir "${SHM_WORK_DIR}" \
  --base-4b-model-dir "${BASE_4B_DIR}" \
  --tutor-api-base "http://127.0.0.1:${PORT_TUTOR}/v1" \
  --qwen4-api-base "http://127.0.0.1:${PORT_Q4}/v1" \
  --student-api-bases "${STUDENT_BASES}" \
  --n-problems 900 --hard-ratio 0.65 --dialogues-per-problem 2 \
  ${REQUIRE_POS_DT_FLAG} \
  --concurrency 24 --seed 42

stop_active_servers
wait_gpus_released "${ALLOC_GPUS}"

# === STAGE 3A: 8-GPU full-param FSDP SFT (3 epochs, /dev/shm) ===
read -r PORT_DIST <<< "$(pick_ports 1)"
TORCH_NCCL_ASYNC_ERROR_HANDLING=1 CUDA_VISIBLE_DEVICES="${ALLOC_GPUS}" "${PY_EXE}" -B -m torch.distributed.run \
  --nproc_per_node=8 --master_addr=127.0.0.1 --master_port="${PORT_DIST}" \
  "${SCRIPT_DIR}/sft_train_4b.py" \
  --model-dir "${BASE_4B_DIR}" \
  --train-jsonl "${SHM_WORK_DIR}/sft_data_stage2/train_sft.jsonl" \
  --val-jsonl "${SHM_WORK_DIR}/sft_data_stage2/val_sft.jsonl" \
  --output-dir "${SHM_WORK_DIR}/checkpoints" \
  --metrics-json "${RUN_DIR}/stage3_sft_metrics.json" \
  --max-seq-length 8192 --global-batch-size 32 --micro-batch-size 1 \
  --lr 1.5e-5 --warmup-ratio 0.10 --weight-decay 0.01 --max-grad-norm 1.0 \
  --epochs 3 --seed 42

wait_gpus_released "${ALLOC_GPUS}"
BEST_CS_BSP_4B="$("${PY_EXE}" -B -c "import json; print(json.load(open('${RUN_DIR}/stage3_sft_metrics.json'))['best_checkpoint'])")"
echo "selected_cs_bsp_4b_ckpt: ${BEST_CS_BSP_4B}"

# === STAGE 3B: Dev-100 3-arm fair head-to-head ===
read -r P_CS P_RA P_A2 P_Q4 P_S0 P_S1 P_S2 <<< "$(pick_ports 7)"
setsid env CUDA_VISIBLE_DEVICES="0" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${BEST_CS_BSP_4B}" --served-model-name "cs-bsp-4b" --host 127.0.0.1 --port "${P_CS}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --tensor-parallel-size 1 \
  --enable-chunked-prefill --enable-prefix-caching >"${RUN_DIR}/logs/s3_vllm_cs_bsp_4b.log" 2>&1 < /dev/null &
PID_CS="$!"; PIDS+=("${PID_CS}")

setsid env CUDA_VISIBLE_DEVICES="1" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${REPRO_A_MODEL_DIR}" --served-model-name "repro-a-4b" --host 127.0.0.1 --port "${P_RA}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --tensor-parallel-size 1 \
  --enable-chunked-prefill --enable-prefix-caching >"${RUN_DIR}/logs/s3_vllm_repro_a.log" 2>&1 < /dev/null &
PID_RA="$!"; PIDS+=("${PID_RA}")

setsid env CUDA_VISIBLE_DEVICES="2" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${ROUTE_A2_MODEL_DIR}" --served-model-name "route-a2-4b" --host 127.0.0.1 --port "${P_A2}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --tensor-parallel-size 1 \
  --enable-chunked-prefill --enable-prefix-caching >"${RUN_DIR}/logs/s3_vllm_route_a2.log" 2>&1 < /dev/null &
PID_A2="$!"; PIDS+=("${PID_A2}")

setsid env CUDA_VISIBLE_DEVICES="3,4" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_MODEL_DIR}" --served-model-name "qwen4-35b-a3b" --host 127.0.0.1 --port "${P_Q4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4_FLAGS[@]}" \
  >"${RUN_DIR}/logs/s3_vllm_qwen4.log" 2>&1 < /dev/null &
PID_Q4="$!"; PIDS+=("${PID_Q4}")

S3_PORTS=("${P_S0}" "${P_S1}" "${P_S2}")
S3_GPUS=(5 6 7)
S3_PIDS=()
for i in 0 1 2; do
  setsid env CUDA_VISIBLE_DEVICES="${S3_GPUS[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT8B_MODEL_DIR}" --served-model-name "student-8b" --host 127.0.0.1 --port "${S3_PORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    >"${RUN_DIR}/logs/s3_vllm_student_${i}.log" 2>&1 < /dev/null &
  spid="$!"; S3_PIDS+=("${spid}"); PIDS+=("${spid}")
  sleep 2
done

wait_url "http://127.0.0.1:${P_CS}/v1/models" 300 "${PID_CS}" "cs-bsp-4b"
wait_url "http://127.0.0.1:${P_RA}/v1/models" 300 "${PID_RA}" "repro-a-4b"
wait_url "http://127.0.0.1:${P_A2}/v1/models" 300 "${PID_A2}" "route-a2-4b"
wait_url "http://127.0.0.1:${P_Q4}/v1/models" 600 "${PID_Q4}" "qwen4-35b-a3b"
for i in 0 1 2; do wait_url "http://127.0.0.1:${S3_PORTS[$i]}/v1/models" 600 "${S3_PIDS[$i]}" "student-8b-${i}"; done

"${PY_EXE}" -B "${SCRIPT_DIR}/eval_dev100_4b.py" \
  --base "${BASE}" --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" \
  --cs-bsp-model "${BEST_CS_BSP_4B}" --repro-a-model "${REPRO_A_MODEL_DIR}" --route-a2-model "${ROUTE_A2_MODEL_DIR}" \
  --cs-bsp-api-base "http://127.0.0.1:${P_CS}/v1" \
  --repro-a-api-base "http://127.0.0.1:${P_RA}/v1" \
  --route-a2-api-base "http://127.0.0.1:${P_A2}/v1" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1,http://127.0.0.1:${P_S2}/v1" \
  --dialogues-per-problem 4 --concurrency 24 --seed 42 --bootstrap-draws 10000

cleanup
echo "[t052_s23] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
