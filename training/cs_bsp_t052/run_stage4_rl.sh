#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 4 Runner for T-052 (Inbox #6, kit-v12):
#   Phase A: Backup SFT v2 epoch_2 -> /data, Step 0 CPU check (v2 Turn-1 blanked vs FTF),
#            clean 1,889-row train parquet, 30-step online RL (T-039 --speedup v2 + dual Qwen4 TP=2,
#            256+1792=2048 per-turn cap, KL=0.02 to epoch_2, zero EOC extra penalty,
#            Gate 1 at Step 5 & Gate 2 stop-loss at Step 10), fixed Step-30 HF bf16 export.
#   Phase B (ONLY if Phase A completes Step 30 with rc=0):
#            Dev-100 same-run fair head-to-head (CS-BSP-4B-RL30 + Repro-A live 800 dlgs;
#            Route A-2 reused from Stage 3 v1 400 dlgs) -> stage4_eval/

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
ROUTE_A2_MODEL_DIR="${BASE}/runs/t035_stage4_formal_20261130_164515/exports/step_100"
PRETEST_CKPT="${BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl"
RUN_DIR="${T052_RUN_DIR:-${BASE}/runs/t052_cs_bsp_4b_v1}"
REUSE_A2_JSONL="${RUN_DIR}/stage3_eval/transcripts/dev100_4b_eval.jsonl"
SHM_WORK_DIR="${T052_SHM_WORK_DIR:-/dev/shm/zhujie_a_group/t052_work}"
SFT_V2_SHM_DIR="${SHM_WORK_DIR}/checkpoints_v2_optc/epoch_2"
SFT_V2_BACKUP_DIR="${RUN_DIR}/sft_v2_epoch2_backup"
RL_CKPT_DIR="${SHM_WORK_DIR}/rl_stage4_ckpts"
EXPORT_DIR="${RUN_DIR}/stage4_rl30_export"
EVAL_SUBDIR="stage4_eval"

umask 077
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/stage4_rl" "${RUN_DIR}/${EVAL_SUBDIR}" "${SHM_WORK_DIR}"
LOG="${RUN_DIR}/stage4_rl.log"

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
deadline = time.monotonic() + 90.0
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
                print(f"[t052_s4] server_ready={label}", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label}")
PY
}

exec > >(tee -a "${LOG}") 2>&1

echo "[t052_s4] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) kit=kit-v12 stage=4"

for req_f in \
  "${PRETEST_CKPT}" \
  "${REUSE_A2_JSONL}" \
  "${RUN_DIR}/stage3_v2_optc/transcripts/dev100_4b_eval.jsonl" \
  "${BASE}/data/routeA2_t035/train.parquet" \
  "${BASE}/data/routeA2_t035/val.parquet"; do
  if [[ ! -s "${req_f}" ]]; then
    echo "ERROR: required input missing or empty: ${req_f}" >&2
    exit 2
  fi
done

for req_d in \
  "${QWEN4_MODEL_DIR}" \
  "${STUDENT8B_MODEL_DIR}" \
  "${REPRO_A_MODEL_DIR}" \
  "${ROUTE_A2_MODEL_DIR}"; do
  if [[ ! -d "${req_d}" ]]; then
    echo "ERROR: required model dir missing: ${req_d}" >&2
    exit 2
  fi
done

if [[ ! -d "${SFT_V2_SHM_DIR}" && ! -d "${SFT_V2_BACKUP_DIR}" ]]; then
  echo "ERROR: SFT v2 epoch_2 missing from both ${SFT_V2_SHM_DIR} and ${SFT_V2_BACKUP_DIR}" >&2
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
assert data_gb >= 40.0, f"/data free too low: {data_gb:.1f} GiB"
assert shm_gb >= 80.0, f"/dev/shm free too low: {shm_gb:.1f} GiB"
PY

wait_gpus_released "${ALLOC_GPUS}"
echo "[t052_s4] preflight_ok"

# === PHASE A: Backup epoch_2 + Step 0 CPU check + 30-step Online RL (Gate 1 & Gate 2) + Step-30 HF Export ===
set +e
"${PY_EXE}" -B "${SCRIPT_DIR}/stage4_rl_runner.py" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --sft-v2-shm-dir "${SFT_V2_SHM_DIR}" \
  --sft-v2-backup-dir "${SFT_V2_BACKUP_DIR}" \
  --rl-ckpt-dir "${RL_CKPT_DIR}" \
  --export-dir "${EXPORT_DIR}" \
  --qwen4-env-dir "${QWEN4_ENV_DIR}" \
  --qwen4-model-dir "${QWEN4_MODEL_DIR}" \
  --student8b-model-dir "${STUDENT8B_MODEL_DIR}" \
  --total-steps 30 --save-freq 5
PHASE_A_RC=$?
set -e

wait_gpus_released "${ALLOC_GPUS}"
if [[ "${PHASE_A_RC}" -ne 0 ]]; then
  echo "[t052_s4] phase_a_stopped rc=${PHASE_A_RC} end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit "${PHASE_A_RC}"
fi

# === PHASE B: One-Shot Dev-100 Same-Run Fair Eval (CS-BSP-4B-RL30 + Repro-A live 800 dlgs; Route A-2 reused) ===
if [[ ! -f "${EXPORT_DIR}/config.json" ]]; then
  echo "ERROR: Stage 4 Step-30 export missing config.json: ${EXPORT_DIR}" >&2
  exit 2
fi

EXTRA_Q4_FLAGS=()
if LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
   "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4_FLAGS+=("--language-model-only")
fi

read -r P_CS P_RA P_Q4_E P_S0 P_S1 P_S2 P_S3 <<< "$(pick_ports 7)"

setsid env CUDA_VISIBLE_DEVICES="0" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${EXPORT_DIR}" --served-model-name "cs-bsp-4b" --host 127.0.0.1 --port "${P_CS}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --tensor-parallel-size 1 \
  --enable-chunked-prefill --enable-prefix-caching >"${RUN_DIR}/logs/s4_eval_vllm_cs_bsp_4b.log" 2>&1 < /dev/null &
PID_CS="$!"; PIDS+=("${PID_CS}")
sleep 2

setsid env CUDA_VISIBLE_DEVICES="1" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${REPRO_A_MODEL_DIR}" --served-model-name "repro-a-4b" --host 127.0.0.1 --port "${P_RA}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --tensor-parallel-size 1 \
  --enable-chunked-prefill --enable-prefix-caching >"${RUN_DIR}/logs/s4_eval_vllm_repro_a.log" 2>&1 < /dev/null &
PID_RA="$!"; PIDS+=("${PID_RA}")
sleep 2

setsid env CUDA_VISIBLE_DEVICES="2,3" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_MODEL_DIR}" --served-model-name "qwen4-35b-a3b" --host 127.0.0.1 --port "${P_Q4_E}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4_FLAGS[@]}" \
  >"${RUN_DIR}/logs/s4_eval_vllm_qwen4.log" 2>&1 < /dev/null &
PID_Q4_E="$!"; PIDS+=("${PID_Q4_E}")

S4_PORTS=("${P_S0}" "${P_S1}" "${P_S2}" "${P_S3}")
S4_GPUS=(4 5 6 7)
S4_PIDS=()
for i in 0 1 2 3; do
  setsid env CUDA_VISIBLE_DEVICES="${S4_GPUS[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT8B_MODEL_DIR}" --served-model-name "student-8b" --host 127.0.0.1 --port "${S4_PORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    >"${RUN_DIR}/logs/s4_eval_vllm_student_${i}.log" 2>&1 < /dev/null &
  spid="$!"; S4_PIDS+=("${spid}"); PIDS+=("${spid}")
  sleep 2
done

wait_url "http://127.0.0.1:${P_CS}/v1/models" 300 "${PID_CS}" "cs-bsp-4b-rl30"
wait_url "http://127.0.0.1:${P_RA}/v1/models" 300 "${PID_RA}" "repro-a-4b"
wait_url "http://127.0.0.1:${P_Q4_E}/v1/models" 600 "${PID_Q4_E}" "qwen4-35b-a3b"
for i in 0 1 2 3; do
  wait_url "http://127.0.0.1:${S4_PORTS[$i]}/v1/models" 600 "${S4_PIDS[$i]}" "student-8b-${i}"
done

"${PY_EXE}" -B "${SCRIPT_DIR}/eval_dev100_4b.py" \
  --base "${BASE}" --run-dir "${RUN_DIR}" --pretest-ckpt "${PRETEST_CKPT}" \
  --out-subdir "${EVAL_SUBDIR}" \
  --eval-arms "cs_bsp_4b,repro_a" \
  --reuse-arm-jsonl "${REUSE_A2_JSONL}" \
  --cs-bsp-model "${EXPORT_DIR}" --repro-a-model "${REPRO_A_MODEL_DIR}" --route-a2-model "${ROUTE_A2_MODEL_DIR}" \
  --cs-bsp-api-base "http://127.0.0.1:${P_CS}/v1" \
  --repro-a-api-base "http://127.0.0.1:${P_RA}/v1" \
  --qwen4-api-base "http://127.0.0.1:${P_Q4_E}/v1" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1,http://127.0.0.1:${P_S2}/v1,http://127.0.0.1:${P_S3}/v1" \
  --dialogues-per-problem 4 --concurrency 24 --seed 42 --bootstrap-draws 10000

cleanup
echo "[t052_s4] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
