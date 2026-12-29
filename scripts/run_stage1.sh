#!/usr/bin/env bash
# T-090 Stage 1 runner (DO NOT RUN without dual-review sign-off & explicit GPU allocation).
# Round 1 rework fixes (Audit T-090_阶段0.md Section 1 Items 1, 6, 10):
#   - Item 1: NEVER spawn training via $(...); start directly in main shell, wait EACH PID
#     individually and check EVERY exit code!
#   - Item 6: smoke-verify uses formal max_tokens=800, 100% non-empty replies, exact half IDs,
#     and vLLM /v1/completions NLL check vs student-base.
#   - Item 10: require isolated latex2sympy2==1.5.4 site dir outside pro5000-fast/vllm-qwen4,
#     hard-check version, importability, and import source for ALL 3 pinned grading packages.
set -euo pipefail

if [[ "${1:-}" != "--confirm-stage1-approved" ]]; then
  echo "ERROR: Stage 1 is locked. Pass --confirm-stage1-approved only after dual review approval and GPU handoff." >&2
  exit 3
fi
shift
if [[ "$#" -gt 0 ]]; then
  echo "ERROR: Unexpected extra CLI args: $* (configure via T090_* env vars to prevent stage mismatch)" >&2
  exit 2
fi

BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
SHM="${PRO5000_SHM:-/dev/shm/zhujie_a_group}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
QWEN4_ENV_DIR="${PRO5000_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T090_RUN_DIR:-${BASE}/runs/t090_closed_book_v1}"
CACHE_DIR="${SHM}/t090_work/cache"
STUDENT_DIR="${T090_STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
T053_TOK_DIR="${T090_T053_TOKENIZER_DIR:-${BASE}/weights/Qwen3.6-27B}"
T053_QUAL_IDS="${T090_T053_QUALIFIED_IDS_JSON:-}"
EXPECTED_CAND="${T090_EXPECTED_CANDIDATE_PROBLEMS:-504}"
EDUARDO_REPO="${T090_EDUARDO_REPO:-${BASE}/source/EduardoRL}"
L2S154_DIR="${T090_L2S154_DIR:-${RUN_DIR}/deps_l2s154/site}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Single source of truth (locked per Audit Section 2)
TIERS="${T090_TIERS:-1,4,16}"
SAMPLE_N="${T090_SAMPLE_N:-200}"
SEED="${T090_SEED:-42}"
LR="${T090_LR:-1e-4}"
LORA_R="${T090_LORA_R:-16}"
LORA_ALPHA="${T090_LORA_ALPHA:-32}"
LORA_DROPOUT="${T090_LORA_DROPOUT:-0.0}"
BATCH_SIZE="${T090_BATCH_SIZE:-8}"
MAX_SEQ_LEN="${T090_MAX_SEQ_LEN:-4096}"
SAVE_DTYPE="${T090_SAVE_DTYPE:-bfloat16}"
K_ATTEMPTS="${T090_K_ATTEMPTS:-16}"
CHUNK_N="${T090_CHUNK_N:-8}"
CONCURRENCY_PER_GPU="${T090_CONCURRENCY_PER_GPU:-4}"
TEMP="${T090_TEMPERATURE:-0.6}"
MAX_TOKENS="${T090_MAX_TOKENS:-800}"
VERDICT_MODE="${T090_VERDICT_MODE:-any_tier_ci_low_gt_0}"
VERDICT_ALPHA="${T090_VERDICT_ALPHA:-0.05}"
VERDICT_MIN_GAIN="${T090_VERDICT_MIN_GAIN:-0.0}"
VERDICT_MIN_PASSING="${T090_VERDICT_MIN_PASSING_TIERS:-1}"
VERDICT_SPECIFIC_TIER="${T090_VERDICT_SPECIFIC_TIER:-0}"

IFS=',' read -r -a TIER_ARR <<< "${TIERS}"
MIN_TIER="${TIER_ARR[0]}"
for t in "${TIER_ARR[@]}"; do
  if [[ "${t}" -lt "${MIN_TIER}" ]]; then MIN_TIER="${t}"; fi
done
MAX_LORAS="$(( ${#TIER_ARR[@]} * 2 ))"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="${CACHE_DIR}/xdg"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/inductor"
export VLLM_CACHE_ROOT="${CACHE_DIR}/vllm"

# Item 10: validate isolated latex2sympy2==1.5.4 site BEFORE modifying PYTHONPATH
if [[ -z "${L2S154_DIR}" || ! -d "${L2S154_DIR}" ]]; then
  echo "ERROR: isolated latex2sympy2==1.5.4 site dir missing: ${L2S154_DIR}" >&2
  exit 2
fi
L2S154_REAL="$(realpath -e -- "${L2S154_DIR}")"
[[ "${L2S154_REAL}" != *:* ]] || { echo "ERROR: site path contains ':'" >&2; exit 2; }
for env_root in "${ENV_DIR}" "${QWEN4_ENV_DIR}"; do
  if [[ -e "${env_root}" ]]; then
    er="$(realpath -e -- "${env_root}")"
    if [[ "${L2S154_REAL}" == "${er}" || "${L2S154_REAL}" == "${er}/"* ]]; then
      echo "ERROR: isolated site ${L2S154_REAL} must be outside ${er}" >&2
      exit 2
    fi
  fi
done
export PYTHONPATH="${L2S154_REAL}:${CODE_ROOT}:${EDUARDO_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/adapters" "${CACHE_DIR}"

PGIDS=()
stop_pgids() {
  local pid
  for pid in "$@"; do
    [[ -n "${pid}" ]] && kill -0 -- "-${pid}" 2>/dev/null && kill -TERM -- "-${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid in "$@"; do
    [[ -n "${pid}" ]] && kill -0 -- "-${pid}" 2>/dev/null && kill -KILL -- "-${pid}" 2>/dev/null || true
  done
}
cleanup() {
  local rc=$?
  set +e
  stop_pgids "${PGIDS[@]:-}"
  echo "[t090_stage1] cleanup_rc=${rc} end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# Wait on EVERY PID individually and fail if ANY exited non-zero (Item 1!)
wait_all_checked() {
  local failed=0
  local pair label pid rc
  for pair in "$@"; do
    label="${pair%%:*}"
    pid="${pair##*:}"
    rc=0
    wait "${pid}" || rc=$?
    echo "[t090_stage1] child_done label=${label} pid=${pid} rc=${rc}"
    if [[ "${rc}" -ne 0 ]]; then
      failed=1
    fi
  done
  if [[ "${failed}" -ne 0 ]]; then
    echo "ERROR: one or more child processes failed" >&2
    return 1
  fi
  return 0
}

# 0. Strict 3-package grading check: version, importability, and source path (Item 10!)
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - "${L2S154_REAL}" "${ENV_DIR}" "${QWEN4_ENV_DIR}" <<'PY'
import sys
from t090_closed_book.deps_check import check_pinned_grading_deps
res = check_pinned_grading_deps(
    expected_l2s_dir=sys.argv[1],
    forbidden_env_roots=(sys.argv[2], sys.argv[3]),
)
for k, v in sorted(res["packages"].items()):
    print(f"pkg_{k.replace('-', '_')}: {v['actual_version']} from={v['import_file']}")
print("deps_3pkg_ok: True")
PY

# 1. CPU preflight & data prep (zero GPU)
PREP_EXTRA=()
if [[ -n "${T053_QUAL_IDS}" ]]; then
  PREP_EXTRA+=(--t053-qualified-ids-json "${T053_QUAL_IDS}")
fi
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m t090_closed_book.stage1_runner \
  --mode prep-only \
  --run-dir "${RUN_DIR}" \
  --student-dir "${STUDENT_DIR}" \
  --t053-tokenizer-dir "${T053_TOK_DIR}" \
  --expected-candidate-problems "${EXPECTED_CAND}" \
  --latex2sympy2-dir "${L2S154_REAL}" \
  --eduardo-repo "${EDUARDO_REPO}" \
  --tiers "${TIERS}" --sample-n "${SAMPLE_N}" --seed "${SEED}" \
  --lr "${LR}" --lora-r "${LORA_R}" --lora-alpha "${LORA_ALPHA}" --lora-dropout "${LORA_DROPOUT}" \
  --batch-size "${BATCH_SIZE}" --max-seq-len "${MAX_SEQ_LEN}" --save-dtype "${SAVE_DTYPE}" \
  --k-attempts "${K_ATTEMPTS}" --chunk-n "${CHUNK_N}" --temperature "${TEMP}" --max-tokens "${MAX_TOKENS}" \
  "${PREP_EXTRA[@]}"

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
  echo "ERROR: need 6 free GPUs, found ${#FREE_GPUS[@]} (${FREE_GPUS[*]:-none})" >&2
  exit 3
fi
G=("${FREE_GPUS[@]:0:6}")
echo "[t090_stage1] using_gpus=${G[*]} tiers=${TIERS} min_tier=${MIN_TIER} max_loras=${MAX_LORAS}"

# Directly spawns in MAIN SHELL and writes PID to LAST_PID (NEVER use $(start_train ...)!)
LAST_PID=""
start_train() {
  local gpu="$1" ep="$2" half="$3"
  local name="student-ep${ep}-${half}"
  setsid env CUDA_VISIBLE_DEVICES="${gpu}" "${PY_EXE}" -B -m t090_closed_book.train_student_lora \
    --mode live \
    --examples-jsonl "${RUN_DIR}/prepared/train_examples_half_${half}.jsonl" \
    --base-model-dir "${STUDENT_DIR}" \
    --out-dir "${RUN_DIR}/adapters/${name}" \
    --half "${half}" --epochs "${ep}" \
    --lr "${LR}" --lora-r "${LORA_R}" --lora-alpha "${LORA_ALPHA}" --lora-dropout "${LORA_DROPOUT}" \
    --batch-size "${BATCH_SIZE}" --max-seq-len "${MAX_SEQ_LEN}" \
    --seed "${SEED}" --save-dtype "${SAVE_DTYPE}" --resume \
    > "${RUN_DIR}/logs/train_${name}.log" 2>&1 < /dev/null &
  LAST_PID=$!
  PGIDS+=("${LAST_PID}")
}

wait_vllm_ready() {
  local url="$1" pid="$2" logf="$3" label="$4"
  local ok=0
  for _ in $(seq 1 180); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "ERROR: vLLM ${label} exited early" >&2; tail -n 30 "${logf}" >&2 || true; exit 4
    fi
    if curl -fsS -m 5 "${url}" >/dev/null 2>&1; then ok=1; break; fi
    sleep 5
  done
  [[ "${ok}" -eq 1 ]] || { echo "ERROR: vLLM ${label} timeout" >&2; exit 4; }
}

# 3. Smoke train smallest tier (min_tier A/B) DIRECTLY in main shell + wait EACH PID individually
SMOKE_TRAIN_PAIRS=()
start_train "${G[0]}" "${MIN_TIER}" A; SMOKE_TRAIN_PAIRS+=("train-ep${MIN_TIER}-A:${LAST_PID}")
start_train "${G[1]}" "${MIN_TIER}" B; SMOKE_TRAIN_PAIRS+=("train-ep${MIN_TIER}-B:${LAST_PID}")
wait_all_checked "${SMOKE_TRAIN_PAIRS[@]}"
echo "[t090_stage1] smoke_train_done min_tier=${MIN_TIER}"

read -r -a SPORTS < <("${PY_EXE}" -B -c 'import socket; ss=[socket.socket() for _ in range(2)]; [s.bind(("127.0.0.1",0)) for s in ss]; print(" ".join(str(s.getsockname()[1]) for s in ss)); [s.close() for s in ss]')
SMOKE_LORAS=(
  "student-ep${MIN_TIER}-A=${RUN_DIR}/adapters/student-ep${MIN_TIER}-A"
  "student-ep${MIN_TIER}-B=${RUN_DIR}/adapters/student-ep${MIN_TIER}-B"
)
SMOKE_PGIDS=()
SMOKE_BASES=()
for i in 0 1; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-base \
    --host 127.0.0.1 --port "${SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 64 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    --enable-lora --max-lora-rank "${LORA_R}" --max-loras 2 \
    --lora-modules "${SMOKE_LORAS[@]}" \
    > "${RUN_DIR}/logs/vllm_smoke${i}.log" 2>&1 < /dev/null &
  spid=$!; SMOKE_PGIDS+=("${spid}"); PGIDS+=("${spid}")
  SMOKE_BASES+=("http://127.0.0.1:${SPORTS[$i]}/v1")
done
for i in 0 1; do
  wait_vllm_ready "${SMOKE_BASES[$i]}/models" "${SMOKE_PGIDS[$i]}" "${RUN_DIR}/logs/vllm_smoke${i}.log" "smoke${i}"
done

SMOKE_API_BASES="$(IFS=,; echo "${SMOKE_BASES[*]}")"
"${PY_EXE}" -B -m t090_closed_book.stage1_runner \
  --mode smoke-verify \
  --confirm-stage1-approved \
  --run-dir "${RUN_DIR}" \
  --student-dir "${STUDENT_DIR}" \
  --latex2sympy2-dir "${L2S154_REAL}" \
  --api-bases "${SMOKE_API_BASES}" \
  --tiers "${TIERS}" --lora-r "${LORA_R}" --lora-alpha "${LORA_ALPHA}" --lora-dropout "${LORA_DROPOUT}" \
  --lr "${LR}" --batch-size "${BATCH_SIZE}" --max-seq-len "${MAX_SEQ_LEN}" --save-dtype "${SAVE_DTYPE}" \
  --seed "${SEED}" --max-tokens "${MAX_TOKENS}"

stop_pgids "${SMOKE_PGIDS[@]}"
echo "[t090_stage1] smoke_verify_passed_and_released"

# 4. Full train remaining adapters DIRECTLY in main shell + wait EACH PID individually
REMAIN_PAIRS=()
gi=0
for ep in "${TIER_ARR[@]}"; do
  if [[ "${ep}" -eq "${MIN_TIER}" ]]; then continue; fi
  for h in A B; do
    start_train "${G[$gi]}" "${ep}" "${h}"
    REMAIN_PAIRS+=("train-ep${ep}-${h}:${LAST_PID}")
    gi=$(( (gi + 1) % ${#G[@]} ))
    if [[ "${#REMAIN_PAIRS[@]}" -ge "${#G[@]}" ]]; then
      wait_all_checked "${REMAIN_PAIRS[@]}"
      REMAIN_PAIRS=()
    fi
  done
done
if [[ "${#REMAIN_PAIRS[@]}" -gt 0 ]]; then
  wait_all_checked "${REMAIN_PAIRS[@]}"
fi
echo "[t090_stage1] full_train_done"

# 5. Launch 6x vLLM TP=1 replicas with all LoRA modules mounted
read -r -a PORTS < <("${PY_EXE}" -B -c 'import socket; ss=[socket.socket() for _ in range(6)]; [s.bind(("127.0.0.1",0)) for s in ss]; print(" ".join(str(s.getsockname()[1]) for s in ss)); [s.close() for s in ss]')
LORA_ARGS=()
for ep in "${TIER_ARR[@]}"; do
  for h in A B; do
    LORA_ARGS+=("student-ep${ep}-${h}=${RUN_DIR}/adapters/student-ep${ep}-${h}")
  done
done
VPIDS=()
BASES=()
for i in 0 1 2 3 4 5; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-base \
    --host 127.0.0.1 --port "${PORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    --enable-lora --max-lora-rank "${LORA_R}" --max-loras "${MAX_LORAS}" \
    --lora-modules "${LORA_ARGS[@]}" \
    > "${RUN_DIR}/logs/vllm_s${i}.log" 2>&1 < /dev/null &
  vpid=$!; VPIDS+=("${vpid}"); PGIDS+=("${vpid}")
  BASES+=("http://127.0.0.1:${PORTS[$i]}/v1")
done

for i in 0 1 2 3 4 5; do
  wait_vllm_ready "${BASES[$i]}/models" "${VPIDS[$i]}" "${RUN_DIR}/logs/vllm_s${i}.log" "s${i}"
done

API_BASES="$(IFS=,; echo "${BASES[*]}")"
"${PY_EXE}" -B -m t090_closed_book.stage1_runner \
  --mode eval-only \
  --confirm-stage1-approved \
  --run-dir "${RUN_DIR}" \
  --student-dir "${STUDENT_DIR}" \
  --latex2sympy2-dir "${L2S154_REAL}" \
  --eduardo-repo "${EDUARDO_REPO}" \
  --api-bases "${API_BASES}" \
  --tiers "${TIERS}" --sample-n "${SAMPLE_N}" --seed "${SEED}" \
  --lr "${LR}" --lora-r "${LORA_R}" --lora-alpha "${LORA_ALPHA}" --lora-dropout "${LORA_DROPOUT}" \
  --batch-size "${BATCH_SIZE}" --max-seq-len "${MAX_SEQ_LEN}" --save-dtype "${SAVE_DTYPE}" \
  --k-attempts "${K_ATTEMPTS}" --chunk-n "${CHUNK_N}" --concurrency-per-gpu "${CONCURRENCY_PER_GPU}" \
  --temperature "${TEMP}" --max-tokens "${MAX_TOKENS}" \
  --verdict-mode "${VERDICT_MODE}" --verdict-alpha "${VERDICT_ALPHA}" \
  --verdict-min-gain "${VERDICT_MIN_GAIN}" --verdict-min-passing-tiers "${VERDICT_MIN_PASSING}" \
  --verdict-specific-tier "${VERDICT_SPECIFIC_TIER}" \
  --resume
