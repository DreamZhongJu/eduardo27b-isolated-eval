#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 3 v3 Keep-History-Thinking Runner for T-052 (Inbox #9, kit-v14):
#   - Step 0 (PURE CPU, 0 GPU, BEFORE starting ANY GPU server — exits non-zero on any failure):
#       * Full module import & unit test suite (CUDA_VISIBLE_DEVICES="")
#       * Real Qwen3.5-4B chat_template probe for preserve_thinking on base_4b, v2_backup, repro_a
#       * Exact train-vs-eval prompt token parity verification
#       * Zero-LLM cache rebuild of v2 (verifying exact counts vs 结果/T-052_阶段3_v2.md) +
#         build of v3 (preserve_thinking=True, identical split/order/target masks, 0 truncations)
#   - Step 1 (8-GPU full-param FSDP SFT v3, /dev/shm/zhujie_a_group/t052_work/checkpoints_v3_keep)
#   - Step 2 (8-GPU Dev-100 4-arm interleaved eval: v3_keep, repro_a_keep, v2_keep, v2_strip = 1,600 dlgs;
#             v2_keep & v2_strip share GPU 2 vLLM server; all 3 tutor servers --max-model-len 32768;
#             author content-based token_budget=16384; fixed per-turn max_tokens=2048; releases 8 GPUs to 0 MiB)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T052_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${T052_QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"
QWEN4_MODEL_DIR="${T052_QWEN4_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen4-35B-A3B}"
STUDENT8B_MODEL_DIR="${T052_STUDENT8B_MODEL_DIR:-/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct}"
REPRO_A_MODEL_DIR="${BASE}/runs/stage3_formal_20261121_144311/exports/step_100"
PRETEST_CKPT="${BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl"
RUN_DIR="${T052_RUN_DIR:-${BASE}/runs/t052_cs_bsp_4b_v1}"
V2_MODEL_DIR="${T052_V2_MODEL_DIR:-${RUN_DIR}/sft_v2_epoch2_backup}"
OPTC_CACHE_JSONL="${RUN_DIR}/stage3_v2_optc/optc_expanded_dialogues.jsonl"
OUT_SUBDIR="stage3_v3_keep"
V3_DIR="${RUN_DIR}/${OUT_SUBDIR}"
SHM_WORK_DIR="${T052_SHM_WORK_DIR:-/dev/shm/zhujie_a_group/t052_work}"

STEP0_ONLY=0
if [[ "${1:-}" == "--step0-only" ]]; then
  STEP0_ONLY=1
fi

umask 077
mkdir -p "${RUN_DIR}/logs" "${V3_DIR}" "${SHM_WORK_DIR}"
LOG="${RUN_DIR}/stage3_v3_keep.log"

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
                print(f"[t052_v3] server_ready={label}", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label}")
PY
}

exec > >(tee -a "${LOG}") 2>&1

echo "[t052_v3] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) kit=kit-v15 stage=3_v3_keep_think step0_only=${STEP0_ONLY}"

# === STEP 0 (PURE CPU, 0 GPU, FAIL-FAST BEFORE STARTING ANY GPU SERVER) ===
for req_f in \
  "${PRETEST_CKPT}" \
  "${RUN_DIR}/stage1_weights_verified.json" \
  "${OPTC_CACHE_JSONL}"; do
  if [[ ! -s "${req_f}" ]]; then
    echo "ERROR: required input missing or empty: ${req_f}" >&2
    exit 2
  fi
done

for req_d in \
  "${QWEN4_MODEL_DIR}" \
  "${STUDENT8B_MODEL_DIR}" \
  "${REPRO_A_MODEL_DIR}" \
  "${V2_MODEL_DIR}"; do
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

CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<'PY'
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
assert shm_gb >= 60.0, f"/dev/shm free too low for SFT v3 checkpoints: {shm_gb:.1f} GiB"
PY

echo "[t052_v3] step0_unittest_start (CUDA_VISIBLE_DEVICES=empty)"
(
  cd "${CODE_ROOT}"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest -v training.cs_bsp_t052.test_cs_bsp_t052
)
echo "[t052_v3] step0_unittest_ok"

echo "[t052_v3] step0_template_probe_and_data_rebuild_start (CUDA_VISIBLE_DEVICES=empty)"
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B "${SCRIPT_DIR}/build_sft_v3_data.py" \
  --run-dir "${RUN_DIR}" \
  --shm-work-dir "${SHM_WORK_DIR}" \
  --out-subdir "${OUT_SUBDIR}" \
  --base-4b-model-dir "${BASE_4B_DIR}" \
  --v2-model-dir "${V2_MODEL_DIR}" \
  --repro-a-model-dir "${REPRO_A_MODEL_DIR}" \
  --seed 42

V3_MAX_SEQ_LEN="$("${PY_EXE}" -B -c "import json; print(json.load(open('${V3_DIR}/step0_and_data_summary.json'))['v3_build']['effective_max_seq_length'])")"
PATCHED_CHAT_TEMPLATE="$("${PY_EXE}" -B -c "import json; print(json.load(open('${V3_DIR}/step0_and_data_summary.json'))['chat_template_patch']['patched_chat_template_path'])")"
if [[ ! -s "${PATCHED_CHAT_TEMPLATE}" ]]; then
  echo "ERROR: patched chat template missing: ${PATCHED_CHAT_TEMPLATE}" >&2
  exit 2
fi
echo "[t052_v3] step0_all_ok base_4b=${BASE_4B_DIR} v2_backup=${V2_MODEL_DIR} effective_max_seq_length=${V3_MAX_SEQ_LEN} chat_template=${PATCHED_CHAT_TEMPLATE}"

if [[ "${STEP0_ONLY}" == "1" ]]; then
  echo "[t052_v3] step0_only_done end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi

wait_gpus_released "${ALLOC_GPUS}"

# === STEP 1: 8-GPU full-param FSDP SFT v3 (Qwen3.5-4B, preserve_thinking=True, 3 epochs, /dev/shm) ===
read -r PORT_DIST <<< "$(pick_ports 1)"
CKPT_DIR="${SHM_WORK_DIR}/checkpoints_v3_keep"
rm -rf "${CKPT_DIR}"
mkdir -p "${CKPT_DIR}"

TORCH_NCCL_ASYNC_ERROR_HANDLING=1 CUDA_VISIBLE_DEVICES="${ALLOC_GPUS}" "${PY_EXE}" -B -m torch.distributed.run \
  --nproc_per_node=8 --master_addr=127.0.0.1 --master_port="${PORT_DIST}" \
  "${SCRIPT_DIR}/sft_train_4b.py" \
  --model-dir "${BASE_4B_DIR}" \
  --train-jsonl "${SHM_WORK_DIR}/sft_data_v3_keep/train_sft.jsonl" \
  --val-jsonl "${SHM_WORK_DIR}/sft_data_v3_keep/val_sft.jsonl" \
  --output-dir "${CKPT_DIR}" \
  --metrics-json "${V3_DIR}/stage3_v3_sft_metrics.json" \
  --max-seq-length "${V3_MAX_SEQ_LEN}" --global-batch-size 32 --micro-batch-size 1 \
  --lr 1.5e-5 --warmup-ratio 0.10 --weight-decay 0.01 --max-grad-norm 1.0 \
  --epochs 3 --seed 42

wait_gpus_released "${ALLOC_GPUS}"
BEST_CS_BSP_4B_V3="$("${PY_EXE}" -B -c "import json; print(json.load(open('${V3_DIR}/stage3_v3_sft_metrics.json'))['best_checkpoint'])")"
echo "selected_cs_bsp_4b_v3_ckpt: ${BEST_CS_BSP_4B_V3}"

# Retain ONLY best val_loss export in /dev/shm; prune non-best epoch dirs
for d in "${CKPT_DIR}"/epoch_*; do
  if [[ -d "${d}" ]] && [[ "$(realpath "${d}")" != "$(realpath "${BEST_CS_BSP_4B_V3}")" ]]; then
    echo "[t052_v3] pruning non-best checkpoint: ${d}"
    rm -rf "${d}"
  fi
done

# === STEP 2: 8-GPU Dev-100 4-arm interleaved eval (1,600 dlgs; 3 tutor servers at --max-model-len 32768) ===
EXTRA_Q4_FLAGS=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4_FLAGS+=("--language-model-only")
fi

read -r P_V3 P_RA P_V2 P_Q4 P_S0 P_S1 P_S2 <<< "$(pick_ports 7)"

# GPU 0: v3_keep (Option-A single-line preserve_thinking Jinja --chat-template)
setsid env CUDA_VISIBLE_DEVICES="0" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${BEST_CS_BSP_4B_V3}" --served-model-name "cs-bsp-4b-v3" --host 127.0.0.1 --port "${P_V3}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --tensor-parallel-size 1 \
  --chat-template "${PATCHED_CHAT_TEMPLATE}" \
  --enable-chunked-prefill --enable-prefix-caching >"${RUN_DIR}/logs/v3_step2_vllm_v3.log" 2>&1 < /dev/null &
PID_V3="$!"; PIDS+=("${PID_V3}")
sleep 2

# GPU 1: repro_a_keep
setsid env CUDA_VISIBLE_DEVICES="1" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${REPRO_A_MODEL_DIR}" --served-model-name "repro-a-4b" --host 127.0.0.1 --port "${P_RA}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --tensor-parallel-size 1 \
  --chat-template "${PATCHED_CHAT_TEMPLATE}" \
  --enable-chunked-prefill --enable-prefix-caching >"${RUN_DIR}/logs/v3_step2_vllm_repro_a.log" 2>&1 < /dev/null &
PID_RA="$!"; PIDS+=("${PID_RA}")
sleep 2

# GPU 2: v2 shared server (serves both v2_keep and v2_strip)
setsid env CUDA_VISIBLE_DEVICES="2" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${V2_MODEL_DIR}" --served-model-name "cs-bsp-4b-v2" --host 127.0.0.1 --port "${P_V2}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --tensor-parallel-size 1 \
  --chat-template "${PATCHED_CHAT_TEMPLATE}" \
  --enable-chunked-prefill --enable-prefix-caching >"${RUN_DIR}/logs/v3_step2_vllm_v2.log" 2>&1 < /dev/null &
PID_V2="$!"; PIDS+=("${PID_V2}")
sleep 2

# GPU 3,4: Qwen4-35B-A3B (TP=2)
setsid env CUDA_VISIBLE_DEVICES="3,4" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_MODEL_DIR}" --served-model-name "qwen4-35b-a3b" --host 127.0.0.1 --port "${P_Q4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4_FLAGS[@]}" \
  >"${RUN_DIR}/logs/v3_step2_vllm_qwen4.log" 2>&1 < /dev/null &
PID_Q4="$!"; PIDS+=("${PID_Q4}")

# GPU 5,6,7: 3x Llama-3.1-8B-Instruct (DP=3)
S_PORTS=("${P_S0}" "${P_S1}" "${P_S2}")
S_GPUS=(5 6 7)
S_PIDS=()
for i in 0 1 2; do
  setsid env CUDA_VISIBLE_DEVICES="${S_GPUS[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT8B_MODEL_DIR}" --served-model-name "student-8b" --host 127.0.0.1 --port "${S_PORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    >"${RUN_DIR}/logs/v3_step2_vllm_student_${i}.log" 2>&1 < /dev/null &
  spid="$!"; S_PIDS+=("${spid}"); PIDS+=("${spid}")
  sleep 2
done

wait_url "http://127.0.0.1:${P_V3}/v1/models" 300 "${PID_V3}" "cs-bsp-4b-v3"
wait_url "http://127.0.0.1:${P_RA}/v1/models" 300 "${PID_RA}" "repro-a-4b"
wait_url "http://127.0.0.1:${P_V2}/v1/models" 300 "${PID_V2}" "cs-bsp-4b-v2"
wait_url "http://127.0.0.1:${P_Q4}/v1/models" 600 "${PID_Q4}" "qwen4-35b-a3b"
for i in 0 1 2; do
  wait_url "http://127.0.0.1:${S_PORTS[$i]}/v1/models" 600 "${S_PIDS[$i]}" "student-8b-${i}"
done

"${PY_EXE}" -B "${SCRIPT_DIR}/eval_dev100_v3.py" \
  --base "${BASE}" --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" \
  --out-subdir "${OUT_SUBDIR}" \
  --v3-model "${BEST_CS_BSP_4B_V3}" \
  --repro-a-model "${REPRO_A_MODEL_DIR}" \
  --v2-model "${V2_MODEL_DIR}" \
  --v3-api-base "http://127.0.0.1:${P_V3}/v1" \
  --repro-a-api-base "http://127.0.0.1:${P_RA}/v1" \
  --v2-api-base "http://127.0.0.1:${P_V2}/v1" \
  --chat-template-file "${PATCHED_CHAT_TEMPLATE}" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1,http://127.0.0.1:${P_S2}/v1" \
  --dialogues-per-problem 4 --concurrency 24 --seed 42 --bootstrap-draws 10000

cleanup
echo "[t052_v3] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
