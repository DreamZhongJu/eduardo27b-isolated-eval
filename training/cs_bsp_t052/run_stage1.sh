#!/usr/bin/env bash
set -euo pipefail

# Pro 5000 Stage 1 runner for T-052:
#   1. Preflight: /data & /dev/shm disk, T-043 cache symlinks, 8 free GPUs (<500 MiB,
#      no compute apps), math-verify==0.8.0 & latex2sympy2-extended==1.10.2,
#      host RAM >= 80 GiB, synthetic unit tests.
#   2. Verify 3 4B weights: Qwen3.5-4B base (download to /dev/shm if absent),
#      Repro-A step_100 (35435951...), Route A-2 step_100 (5d7f39b4...).
#   3. Launch 8-GPU vLLM pool (all bf16, Agnes=0):
#        GPU 0-1: Qwen3.6-27B tutor (TP=2, pro5000-fast)
#        GPU 2-3: Qwen4-35B-A3B judge/normalizer (TP=2, vllm-qwen4)
#        GPU 4-7: 4 x Meta-Llama-3.1-8B-Instruct student (TP=1 each, pro5000-fast)
#   4. Run 20-dialogue T-051 dev_hard46 B1 in-machine audit + 50-problem (15 easy / 35 hard)
#      x 2 = 100-dialogue stratified synthesis + T-039 n-merged posttest/gates + <think> norm.
#   5. Stop vLLM pool & verify 8 GPUs released (<500 MiB).
#   6. Run 2-step 8-GPU full-param FSDP SFT smoke (bf16 + fp32 master/lm_head) on /dev/shm.
#   7. Launch 1-GPU vLLM on 2-step smoke checkpoint to verify bf16 loading & generation,
#      then stop vLLM, delete smoke checkpoint, release all 8 GPUs to 0 MiB, print receipt, STOP.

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
T051_TRANSCRIPTS_DIR="${T052_T051_TRANSCRIPTS_DIR:-${BASE}/runs/t051_cs_bsp_dev100_v1/full/transcripts}"
RUN_DIR="${T052_RUN_DIR:-${BASE}/runs/t052_cs_bsp_4b_v1}"
SHM_WORK_DIR="${T052_SHM_WORK_DIR:-/dev/shm/zhujie_a_group/t052_work}"

umask 077
mkdir -p "${RUN_DIR}/logs" "${SHM_WORK_DIR}"
LOG="${RUN_DIR}/stage1.log"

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

stop_active_servers() {
  for pid in "${PIDS[@]:-}"; do
    kill_pgid "${pid}"
  done
  PIDS=()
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
    uuid_to_idx, mem_by_idx = {}, {}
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
  stop_active_servers
  wait_gpus_released "${ALLOC_GPUS}" || true
}
trap cleanup EXIT INT TERM

pick_ports() {
  local cnt="$1"
  "${PY_EXE}" -B - "${cnt}" <<'PY'
import socket, sys
cnt = int(sys.argv[1])
socks, ports = [], []
for _ in range(cnt):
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
                print(f"[t052_stage1] server_ready={label} url={url}", flush=True)
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2.0)
raise SystemExit(f"ERROR: timeout waiting for {label} server ({url})")
PY
}

exec > >(tee -a "${LOG}") 2>&1

echo "[t052_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
df -BG /data /dev/shm | awk 'NR==2{printf "data_disk_avail_gb: %s\n", $4} NR==3{printf "shm_disk_avail_gb: %s\n", $4}'

# 1. Verify T-043 cache symlinks
for d in "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"; do
  if [[ -L "${d}" ]]; then
    if [[ ! -e "${d}" ]]; then
      echo "ERROR: dangling cache symlink ${d} -> $(readlink "${d}")"
      exit 2
    fi
  else
    mkdir -p "${d}"
  fi
done

# 2. Verify host RAM, grading library versions (Rule #10), and model dirs
"${PY_EXE}" -B - "${TUTOR27B_MODEL_DIR}" "${QWEN4_MODEL_DIR}" "${STUDENT8B_MODEL_DIR}" "${QWEN4_PY}" <<'PY'
import importlib.metadata as md
from pathlib import Path
import sys

mv = md.version("math-verify")
l2s = md.version("latex2sympy2-extended")
print(f"math_verify_version: {mv}")
print(f"latex2sympy2_extended_version: {l2s}")
if mv != "0.8.0" or l2s != "1.10.2":
    raise SystemExit(f"ERROR: grading package version mismatch: math-verify={mv}, latex2sympy2-extended={l2s}")

for label, p in zip(("tutor_27b", "qwen4_35b_a3b", "student_8b"), sys.argv[1:4]):
    d = Path(p)
    if not d.is_dir() or not (d / "config.json").is_file():
        raise SystemExit(f"ERROR: missing {label} model dir at {d}")
    print(f"model_dir_ok_{label}: {d}")

if not Path(sys.argv[4]).is_file():
    raise SystemExit(f"ERROR: missing vllm-qwen4 python at {sys.argv[4]}")

mem_avail_kb = 0
for ln in Path("/proc/meminfo").read_text().splitlines():
    if ln.startswith("MemAvailable:"):
        mem_avail_kb = int(ln.split()[1])
        break
mem_avail_gib = mem_avail_kb / (1024.0 * 1024.0)
print(f"mem_avail_gib: {mem_avail_gib:.2f}")
if mem_avail_gib < 80.0:
    raise SystemExit(f"ERROR: host MemAvailable {mem_avail_gib:.1f} GiB < 80 GiB")
PY

# 3. Verify 8 free GPUs
FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "${FREE_LINE}"
FREE_CSV="${FREE_LINE#free_gpus: }"
IFS=',' read -r -a GPU_ARR <<< "${FREE_CSV}"
if [[ "${#GPU_ARR[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#GPU_ARR[@]} (${FREE_CSV})"
  exit 3
fi
TUTOR_GPUS="${GPU_ARR[0]},${GPU_ARR[1]}"
Q4_GPUS="${GPU_ARR[2]},${GPU_ARR[3]}"
STU_GPUS=("${GPU_ARR[4]}" "${GPU_ARR[5]}" "${GPU_ARR[6]}" "${GPU_ARR[7]}")
ALLOC_GPUS="${GPU_ARR[0]},${GPU_ARR[1]},${GPU_ARR[2]},${GPU_ARR[3]},${GPU_ARR[4]},${GPU_ARR[5]},${GPU_ARR[6]},${GPU_ARR[7]}"

# 4. Run T-052 synthetic unit tests card-free
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest -v "${SCRIPT_DIR}/test_cs_bsp_t052.py"

# 5. Verify 3 4B model weights (Qwen3.5-4B base, Repro-A step_100, Route A-2 step_100)
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B "${SCRIPT_DIR}/check_weights_and_vllm_smoke.py" \
  --mode verify-weights \
  --base "${BASE}" \
  --out-json "${RUN_DIR}/stage1_weights_verified.json"
BASE_4B_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${RUN_DIR}/stage1_weights_verified.json'))['base_4b']['path'])")"
echo "resolved_base_4b_dir: ${BASE_4B_DIR}"

# 6. Launch 8-GPU vLLM pool (bf16) for 20-dialogue audit + 50-problem synthesis
read -r PORT_TUTOR PORT_Q4 PORT_S0 PORT_S1 PORT_S2 PORT_S3 <<< "$(pick_ports 6)"
echo "server_ports: tutor=${PORT_TUTOR} qwen4=${PORT_Q4} students=${PORT_S0},${PORT_S1},${PORT_S2},${PORT_S3}"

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

wait_url "http://127.0.0.1:${PORT_TUTOR}/v1/models" 600 "${PID_TUTOR}" "tutor-27b"
wait_url "http://127.0.0.1:${PORT_Q4}/v1/models" 600 "${PID_Q4}" "qwen4-35b-a3b"
for i in 0 1 2 3; do
  wait_url "http://127.0.0.1:${STU_PORTS[$i]}/v1/models" 600 "${STU_PIDS[$i]}" "student-8b-${i}"
done

# 7. Run 20-dialogue hard46 audit + 50-problem (15 easy / 35 hard) x 2 synthesis + <think> norm
STUDENT_BASES="http://127.0.0.1:${PORT_S0}/v1,http://127.0.0.1:${PORT_S1}/v1,http://127.0.0.1:${PORT_S2}/v1,http://127.0.0.1:${PORT_S3}/v1"
"${PY_EXE}" -B "${SCRIPT_DIR}/synth_runner.py" \
  --stage stage1 \
  --run-dir "${RUN_DIR}" \
  --shm-work-dir "${SHM_WORK_DIR}" \
  --base-4b-model-dir "${BASE_4B_DIR}" \
  --t051-transcripts-dir "${T051_TRANSCRIPTS_DIR}" \
  --run-hard46-audit \
  --tutor-api-base "http://127.0.0.1:${PORT_TUTOR}/v1" \
  --tutor-model-name "tutor-27b" \
  --qwen4-api-base "http://127.0.0.1:${PORT_Q4}/v1" \
  --qwen4-model-name "qwen4-35b-a3b" \
  --student-api-bases "${STUDENT_BASES}" \
  --student-model-name "student-8b" \
  --dialogues-per-problem 2 \
  --concurrency 24 \
  --seed 42

# 8. Stop vLLM pool & verify all 8 GPUs released before 2-step SFT smoke
stop_active_servers
wait_gpus_released "${ALLOC_GPUS}"

# 9. Run 2-step 8-GPU full-param FSDP SFT smoke on /dev/shm
SMOKE_CKPT_ROOT="${SHM_WORK_DIR}/smoke_sft_ckpt"
rm -rf "${SMOKE_CKPT_ROOT}"
read -r PORT_DIST <<< "$(pick_ports 1)"
TORCH_NCCL_ASYNC_ERROR_HANDLING=1 CUDA_VISIBLE_DEVICES="${ALLOC_GPUS}" "${PY_EXE}" -B -m torch.distributed.run \
  --nproc_per_node=8 \
  --master_addr=127.0.0.1 \
  --master_port="${PORT_DIST}" \
  "${SCRIPT_DIR}/sft_train_4b.py" \
  --model-dir "${BASE_4B_DIR}" \
  --train-jsonl "${SHM_WORK_DIR}/sft_data_stage1/train_sft.jsonl" \
  --val-jsonl "${SHM_WORK_DIR}/sft_data_stage1/val_sft.jsonl" \
  --output-dir "${SMOKE_CKPT_ROOT}" \
  --metrics-json "${RUN_DIR}/stage1_sft_smoke.json" \
  --max-seq-length 8192 \
  --global-batch-size 32 \
  --micro-batch-size 1 \
  --lr 1.5e-5 \
  --warmup-ratio 0.10 \
  --weight-decay 0.01 \
  --max-grad-norm 1.0 \
  --epochs 5 \
  --max-steps 2 \
  --seed 42

wait_gpus_released "${ALLOC_GPUS}"

# 10. Verify 2-step exported bf16 smoke checkpoint loads in vLLM and generates <think> + reply
SMOKE_EXPORT_DIR="$("${PY_EXE}" -B -c "import json; print(json.load(open('${RUN_DIR}/stage1_sft_smoke.json'))['best_checkpoint'])")"
echo "smoke_export_dir: ${SMOKE_EXPORT_DIR}"
read -r PORT_SMOKE <<< "$(pick_ports 1)"
setsid env CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" \
  "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${SMOKE_EXPORT_DIR}" \
  --served-model-name "cs-bsp-4b-smoke" \
  --host 127.0.0.1 --port "${PORT_SMOKE}" \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --tensor-parallel-size 1 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  >"${RUN_DIR}/logs/vllm_smoke_4b.log" 2>&1 < /dev/null &
PID_SMOKE="$!"
PIDS+=("${PID_SMOKE}")

wait_url "http://127.0.0.1:${PORT_SMOKE}/v1/models" 300 "${PID_SMOKE}" "cs-bsp-4b-smoke"
"${PY_EXE}" -B "${SCRIPT_DIR}/check_weights_and_vllm_smoke.py" \
  --mode vllm-smoke \
  --api-base "http://127.0.0.1:${PORT_SMOKE}/v1" \
  --model-name "cs-bsp-4b-smoke" \
  --out-json "${RUN_DIR}/stage1_vllm_smoke.json"

# 11. Stop smoke server, delete temporary 2-step smoke weights, release 8 GPUs, print receipt
stop_active_servers
rm -rf "${SMOKE_CKPT_ROOT}"
wait_gpus_released "${ALLOC_GPUS}"

"${PY_EXE}" -B - "${RUN_DIR}" <<'PY'
import json
from pathlib import Path
import sys

rd = Path(sys.argv[1])
syn = json.loads((rd / "stage1_synth_summary.json").read_text())
sft = json.loads((rd / "stage1_sft_smoke.json").read_text())
vlm = json.loads((rd / "stage1_vllm_smoke.json").read_text())
aud = syn.get("audit_hard46") or {}
yld = syn.get("yields") or {}

print("status: T052_STAGE1_DONE")
print("rc: 0")
print(f"calls: {syn.get('calls', 0)}")
print(f"failures: {syn.get('failures', 0)}")
print(f"audit_t051_no_leak_ok_count: {aud.get('t051_no_leak_ok_count', -1)}/{aud.get('n_audited', 0)}")
print(f"audit_leak_count: {aud.get('metric_a_visible_answer_before_student_count', -1)}/{aud.get('n_audited', 0)}")
print(f"audit_full_eq_count: {aud.get('metric_b_direct_full_equation_count', -1)}/{aud.get('n_audited', 0)}")
print(f"no_leak_ok_rate: {yld.get('all', {}).get('no_leak_ok_rate', 0.0):.4f}")
print(f"avg_tutor_turns_qualified_no_dt: {yld.get('all', {}).get('avg_tutor_turns_qualified_no_dt', 0.0):.2f}")
print(f"yield_all_no_dt: {yld.get('all', {}).get('qual_no_dt_problem_cov_rate', 0.0):.4f}")
print(f"yield_hard_no_dt: {yld.get('hard_mid', {}).get('qual_no_dt_problem_cov_rate', 0.0):.4f}")
print(f"yield_all_pos_dt: {yld.get('all', {}).get('qual_pos_dt_problem_cov_rate', 0.0):.4f}")
print(f"yield_hard_pos_dt: {yld.get('hard_mid', {}).get('qual_pos_dt_problem_cov_rate', 0.0):.4f}")
print(f"sft_smoke_peak_vram_gib: {sft.get('peak_vram_gib', 0.0)}")
print(f"sft_smoke_elapsed_s: {sft.get('elapsed_s', 0.0)}")
print(f"vllm_smoke_has_think: {vlm.get('n_has_think', 0)}/{vlm.get('n_prompts', 0)}")
print(f"vllm_smoke_ok: {vlm.get('vllm_smoke_ok', False)}")
PY
echo "[t052_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
