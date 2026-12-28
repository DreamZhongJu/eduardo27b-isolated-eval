#!/usr/bin/env bash
# T-090 Stage 1 runner (DO NOT RUN without dual-review sign-off & explicit GPU allocation).
# Layout: 6 free GPUs (bf16, Agnes=0, Judge=None, no hashing):
#   1) CPU preflight & data prep (mandatory Inbox #4 own-orig drop + backfill + split half)
#   2) Smoke train smallest tier: ep1_A (GPU 0), ep1_B (GPU 1) -> verify loss decrease & non-empty replies (no gain peeking!)
#   3) Full train remaining tiers in parallel: ep4_A/B, ep16_A/B (GPUs 0..3)
#   4) vLLM multi-LoRA closed-book exam across 6 free GPUs (TP=1 replicas, --enable-lora --max-lora-rank 16 --max-loras 6)
#   5) CPU rule grading & stratified split-half stats -> release all GPUs on EXIT
set -euo pipefail

if [[ "${1:-}" != "--confirm-stage1-approved" ]]; then
  echo "ERROR: Stage 1 is locked. Pass --confirm-stage1-approved only after dual review approval and GPU handoff."
  exit 3
fi
shift

BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
SHM="${PRO5000_SHM:-/dev/shm/zhujie_a_group}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T090_RUN_DIR:-${BASE}/runs/t090_closed_book_v1}"
CACHE_DIR="${SHM}/t090_work/cache"
STUDENT_DIR="${T090_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
EDUARDO_REPO="${T090_EDUARDO_REPO:-${BASE}/source/EduardoRL}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="${CACHE_DIR}/xdg"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/inductor"
export VLLM_CACHE_ROOT="${CACHE_DIR}/vllm"
export PYTHONPATH="${CODE_ROOT}:${EDUARDO_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/adapters" "${CACHE_DIR}"

PGIDS=()
cleanup() {
  local rc=$?
  set +e
  for pid in "${PGIDS[@]:-}"; do
    [[ -n "${pid}" ]] && kill -TERM -- "-${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid in "${PGIDS[@]:-}"; do
    [[ -n "${pid}" ]] && kill -KILL -- "-${pid}" 2>/dev/null || true
  done
  echo "[t090_stage1] cleanup_rc=${rc} end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# 0. Strict dependency version check (Worker Rule #10)
"${PY_EXE}" -B - <<'PY'
import importlib.metadata as md
for pkg, exp in (("math-verify", "0.8.0"), ("latex2sympy2-extended", "1.10.2")):
    got = md.version(pkg)
    if got != exp:
        raise SystemExit(f"VERSION MISMATCH: {pkg}={got} != {exp}")
    print(f"pkg_{pkg.replace('-', '_')}: {got}")
PY

# 1. CPU preflight & data prep (zero GPU)
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m t090_closed_book.stage1_runner \
  --mode prep-only \
  --run-dir "${RUN_DIR}" \
  --student-dir "${STUDENT_DIR}" \
  --eduardo-repo "${EDUARDO_REPO}" \
  --tiers 1,4,16 --sample-n 200 --seed 42 \
  "$@"

# 2. Detect 6 free GPUs (< 500 MiB & no compute processes; handles GPU 6 sensor quirk)
FREE_GPUS=()
mapfile -t BUSY_PIDS < <(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader,nounits 2>/dev/null | sed 's/ //g' || true)
while IFS=',' read -r idx bus mem; do
  idx="${idx// /}"; bus="${bus// /}"; mem="${mem// /}"
  [[ -z "${idx}" ]] && continue
  busy=0
  for b in "${BUSY_PIDS[@]:-}"; do
    [[ "${b}" == "${bus}" ]] && busy=1
  done
  if [[ "${busy}" -eq 0 && "${mem}" -lt 500 ]]; then
    FREE_GPUS+=("${idx}")
  fi
done < <(nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv,noheader,nounits)
if [[ "${#FREE_GPUS[@]}" -lt 6 ]]; then
  echo "ERROR: need 6 free GPUs, found ${#FREE_GPUS[@]} (${FREE_GPUS[*]:-none})"
  exit 3
fi
G=("${FREE_GPUS[@]:0:6}")
echo "[t090_stage1] using_gpus=${G[*]}"

# 3. Smoke train smallest tier (ep1_A, ep1_B) in parallel on 2 GPUs
train_one() {
  local gpu="$1" ep="$2" half="$3"
  local name="student-ep${ep}-${half}"
  setsid env CUDA_VISIBLE_DEVICES="${gpu}" "${PY_EXE}" -B -m t090_closed_book.train_student_lora \
    --mode live \
    --examples-jsonl "${RUN_DIR}/prepared/train_examples_half_${half}.jsonl" \
    --base-model-dir "${STUDENT_DIR}" \
    --out-dir "${RUN_DIR}/adapters/${name}" \
    --half "${half}" --epochs "${ep}" --lr 1e-4 --lora-r 16 --lora-alpha 32 \
    --batch-size 8 --seed 42 --save-dtype bfloat16 --resume \
    > "${RUN_DIR}/logs/train_${name}.log" 2>&1 < /dev/null &
  echo "$!"
}

P_E1A="$(train_one "${G[0]}" 1 A)"; PGIDS+=("${P_E1A}")
P_E1B="$(train_one "${G[1]}" 1 B)"; PGIDS+=("${P_E1B}")
wait "${P_E1A}" "${P_E1B}"
echo "[t090_stage1] smoke_train_ep1_done"

# Check loss decreased for both ep1 adapters (no gain peeking!)
"${PY_EXE}" -B - "${RUN_DIR}" <<'PY'
import json, sys
from pathlib import Path
rd = Path(sys.argv[1])
for name in ("student-ep1-A", "student-ep1-B"):
    m = json.loads((rd / "adapters" / name / "adapter_manifest.json").read_text(encoding="utf-8"))
    if not m.get("loss_decreased"):
        raise SystemExit(f"SMOKE FAIL: loss did not decrease for {name}: {m['pre_train_loss']} -> {m['post_train_loss']}")
    print(f"smoke_{name}: pre={m['pre_train_loss']} post={m['post_train_loss']} elapsed_s={m['elapsed_seconds']}")
PY

# 4. Full train remaining 4 adapters in parallel (GPUs 0..3)
P_E4A="$(train_one "${G[0]}" 4 A)"; PGIDS+=("${P_E4A}")
P_E4B="$(train_one "${G[1]}" 4 B)"; PGIDS+=("${P_E4B}")
P_E16A="$(train_one "${G[2]}" 16 A)"; PGIDS+=("${P_E16A}")
P_E16B="$(train_one "${G[3]}" 16 B)"; PGIDS+=("${P_E16B}")
wait "${P_E4A}" "${P_E4B}" "${P_E16A}" "${P_E16B}"
echo "[t090_stage1] full_train_done"

# 5. Launch 6x vLLM TP=1 replicas with all 6 LoRA modules mounted
read -r -a PORTS < <("${PY_EXE}" -B -c 'import socket; ss=[socket.socket() for _ in range(6)]; [s.bind(("127.0.0.1",0)) for s in ss]; print(" ".join(str(s.getsockname()[1]) for s in ss)); [s.close() for s in ss]')
LORA_ARGS=(
  "student-ep1-A=${RUN_DIR}/adapters/student-ep1-A"
  "student-ep1-B=${RUN_DIR}/adapters/student-ep1-B"
  "student-ep4-A=${RUN_DIR}/adapters/student-ep4-A"
  "student-ep4-B=${RUN_DIR}/adapters/student-ep4-B"
  "student-ep16-A=${RUN_DIR}/adapters/student-ep16-A"
  "student-ep16-B=${RUN_DIR}/adapters/student-ep16-B"
)
VPIDS=()
BASES=()
for i in 0 1 2 3 4 5; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-base \
    --host 127.0.0.1 --port "${PORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    --enable-lora --max-lora-rank 16 --max-loras 6 \
    --lora-modules "${LORA_ARGS[@]}" \
    > "${RUN_DIR}/logs/vllm_s${i}.log" 2>&1 < /dev/null &
  VPIDS+=("$!"); PGIDS+=("$!")
  BASES+=("http://127.0.0.1:${PORTS[$i]}/v1")
done

for i in 0 1 2 3 4 5; do
  url="${BASES[$i]}/models"
  ok=0
  for _ in $(seq 1 180); do
    if ! kill -0 "${VPIDS[$i]}" 2>/dev/null; then
      echo "ERROR: vLLM replica ${i} exited early"; tail -n 30 "${RUN_DIR}/logs/vllm_s${i}.log"; exit 4
    fi
    if curl -fsS -m 5 "${url}" >/dev/null 2>&1; then ok=1; break; fi
    sleep 5
  done
  [[ "${ok}" -eq 1 ]] || { echo "ERROR: vLLM replica ${i} timeout"; exit 4; }
done

API_BASES="$(IFS=,; echo "${BASES[*]}")"
"${PY_EXE}" -B -m t090_closed_book.stage1_runner \
  --mode eval-only \
  --confirm-stage1-approved \
  --run-dir "${RUN_DIR}" \
  --student-dir "${STUDENT_DIR}" \
  --eduardo-repo "${EDUARDO_REPO}" \
  --api-bases "${API_BASES}" \
  --tiers 1,4,16 --sample-n 200 --seed 42 \
  --k-attempts 16 --chunk-n 8 --temperature 0.6 --max-tokens 800 \
  --resume \
  "$@"
