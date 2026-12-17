#!/usr/bin/env bash
set -euo pipefail

# T-070 Stage 2 full Test-500 runner on Pro 5000 (8 GPUs, bf16, Agnes 0, local Qwen4 judge).
# 7 arms same-batch standard post-test ONLY (13,972 segs; source-masking disabled per Stage 1 Echo screen).
# Gated behind explicit --confirm-stage2-approved (user release).
#   - Group 1 (base_sft_group): A1, A2, A3, A6 (Qwen3.6-27B TP2) + A7 (CS-BSP-27B-SFT TP2) -> 9,980 segs
#   - Group 2 (eduardo_group): A4, A5 (2 x Eduardo-27B TP2, Qwen4 + 2xStudent resident) -> 3,992 segs
#   - CPU summarize: Bonferroni 98.75% primary grid + Phase II five rates, all 8 GPUs released to 0 MiB.

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/t070_csbsp_supplement_v1/stage2}"
CONCURRENCY="${CONCURRENCY:-24}"
CODE_ROOT="$(pwd)"

CONFIRM_OK=0
for arg in "$@"; do
  if [[ "${arg}" == "--confirm-stage2-approved" ]]; then
    CONFIRM_OK=1
  fi
done
if [[ "${CONFIRM_OK}" != "1" ]]; then
  echo "HARD STOP: run_stage2.sh requires explicit --confirm-stage2-approved after user release." >&2
  exit 2
fi

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"

ENV_DIR="${BASE}/envs/pro5000-fast"
if [[ ! -d "${ENV_DIR}" ]]; then
  ENV_DIR="/data/users/zhujie/miniconda3/envs/pro5000-fast"
fi
PY_EXE="${ENV_DIR}/bin/python"
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"

QWEN4_ENV_DIR="${BASE}/envs/vllm-qwen4"
if [[ ! -d "${QWEN4_ENV_DIR}" ]]; then
  QWEN4_ENV_DIR="/data/users/zhujie/miniconda3/envs/vllm-qwen4"
fi
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"

QWEN_DIR="${BASE}/weights/Qwen3.6-27B"
A7_DIR="/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged"
EDU_DIR="${BASE}/weights/Eduardo-27b-3bbf17e"
QWEN4_DIR="${BASE}/weights/Qwen4-35B-A3B"
STUDENT_DIR="${BASE}/weights/Meta-Llama-3.1-8B-Instruct"
T056_LOCK_JSON="${BASE}/runs/t056_test500_cs_bsp_27b_v1/locks/weights_lock.json"

mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"

PIDS=()
TUTOR_PIDS=()
kill_pids() {
  local arr=("$@")
  for pid in "${arr[@]:-}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  sleep 5
  for pid in "${arr[@]:-}"; do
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
      echo "[t070_stage2] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t070_stage2] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# 1. Verify grading package versions
"${PY_EXE}" -B - <<'PY'
import importlib.metadata as md, json
pkgs = {p: md.version(p) for p in ("math-verify", "latex2sympy2-extended", "vllm", "torch")}
print("grading_packages:", json.dumps(pkgs, sort_keys=True))
assert pkgs["math-verify"] == "0.8.0"
assert pkgs["latex2sympy2-extended"] == "1.10.2"
PY

# 2. Run CPU unit tests + Qwen4 hardcoded lock & A7 preflight BEFORE touching GPUs
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t070_csbsp_supplement.test_t070_stage0
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<PY
from pathlib import Path
import json
from training.t056_test500.dataset_500 import apply_pretest_weights_500, build_test500_union
from training.t070_csbsp_supplement.live_rollout import verify_qwen4_weight_lock
from training.t070_csbsp_supplement.stage2_runner import ensure_a7_merged_ready
lock_p = Path("${T056_LOCK_JSON}")
q4 = verify_qwen4_weight_lock(
    qwen4_dir=Path("${QWEN4_DIR}"),
    t056_weights_lock_json=lock_p if lock_p.is_file() else None,
)
a7 = ensure_a7_merged_ready(base_dir=Path("${BASE}"), allow_cpu_remerge=True)
print("preflight_qwen4:", json.dumps(q4, sort_keys=True))
print("preflight_a7_ok:", bool(a7.get("ok", True)))
print("runtime_imports_check: OK")
PY

# 3. Check 8 free GPUs
FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#G[@]}"
  exit 3
fi

# 4. Launch resident Qwen4 TP2 (GPUs 4-5) + 2 x Student 8B (GPUs 6, 7)
read -r P_4 P_S0 P_S1 P_Q0 P_A7 P_E0 P_E1 <<< "$(pick_ports 7)"

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi
setsid env CUDA_VISIBLE_DEVICES="${G[4]},${G[5]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${RUN_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
PID_4=$!; PIDS+=("${PID_4}")

SPORTS=("${P_S0}" "${P_S1}")
SPIDS=()
for i in 0 1; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$((6 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/vllm_student${i}.log" 2>&1 < /dev/null &
  SPIDS+=("$!"); PIDS+=("$!")
done

# 5. Group 1 (base_sft_group): A1, A2, A3, A6 (Qwen3.6-27B TP2) + A7 (CS-BSP-27B-SFT TP2) -> 9,980 segs
setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN_DIR}" --served-model-name tutor-qwen27b --host 127.0.0.1 --port "${P_Q0}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_qwen27b.log" 2>&1 < /dev/null &
PID_Q0=$!; PIDS+=("${PID_Q0}"); TUTOR_PIDS+=("${PID_Q0}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${A7_DIR}" --served-model-name tutor-a7-sft --host 127.0.0.1 --port "${P_A7}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_a7_sft.log" 2>&1 < /dev/null &
PID_A7=$!; PIDS+=("${PID_A7}"); TUTOR_PIDS+=("${PID_A7}")

wait_url "http://127.0.0.1:${P_4}/v1/models" 900 "${PID_4}" qwen4
for i in 0 1; do
  wait_url "http://127.0.0.1:${SPORTS[$i]}/v1/models" 900 "${SPIDS[$i]}" "student${i}"
done
wait_url "http://127.0.0.1:${P_Q0}/v1/models" 900 "${PID_Q0}" qwen27b
wait_url "http://127.0.0.1:${P_A7}/v1/models" 900 "${PID_A7}" a7_sft

cat > "${RUN_DIR}/group1_endpoints.json" <<JSON
{
  "A1": {"api_bases": ["http://127.0.0.1:${P_Q0}/v1"], "served_model_name": "tutor-qwen27b", "tokenizer_path": "${QWEN_DIR}"},
  "A2": {"api_bases": ["http://127.0.0.1:${P_Q0}/v1"], "served_model_name": "tutor-qwen27b", "tokenizer_path": "${QWEN_DIR}"},
  "A3": {"api_bases": ["http://127.0.0.1:${P_Q0}/v1"], "served_model_name": "tutor-qwen27b", "tokenizer_path": "${QWEN_DIR}"},
  "A6": {"api_bases": ["http://127.0.0.1:${P_Q0}/v1"], "served_model_name": "tutor-qwen27b", "tokenizer_path": "${QWEN_DIR}"},
  "A7": {"api_bases": ["http://127.0.0.1:${P_A7}/v1"], "served_model_name": "tutor-a7-sft", "tokenizer_path": "${A7_DIR}"}
}
JSON

"${PY_EXE}" -B -m training.t070_csbsp_supplement.stage2_runner \
  --dataset test500 \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --group base_sft_group \
  --arm-endpoints-json "${RUN_DIR}/group1_endpoints.json" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --student-model-name "student-8b" \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --qwen4-model-name "qwen4-35b-a3b" \
  --dialogues-per-problem 4 \
  --concurrency "${CONCURRENCY}" \
  --confirm-stage2-approved

# 6. Group 2 (eduardo_group): swap ONLY GPUs 0-3 to 2 x Eduardo-27B TP2; Qwen4 + Students stay resident -> 3,992 segs
kill_pids "${TUTOR_PIDS[@]}"
sleep 5
TUTOR_PIDS=()

setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${EDU_DIR}" --served-model-name tutor-eduardo27b --host 127.0.0.1 --port "${P_E0}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_eduardo0.log" 2>&1 < /dev/null &
PID_E0=$!; PIDS+=("${PID_E0}"); TUTOR_PIDS+=("${PID_E0}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${EDU_DIR}" --served-model-name tutor-eduardo27b --host 127.0.0.1 --port "${P_E1}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_eduardo1.log" 2>&1 < /dev/null &
PID_E1=$!; PIDS+=("${PID_E1}"); TUTOR_PIDS+=("${PID_E1}")

wait_url "http://127.0.0.1:${P_E0}/v1/models" 900 "${PID_E0}" eduardo0
wait_url "http://127.0.0.1:${P_E1}/v1/models" 900 "${PID_E1}" eduardo1

cat > "${RUN_DIR}/group2_endpoints.json" <<JSON
{
  "A4": {"api_bases": ["http://127.0.0.1:${P_E0}/v1", "http://127.0.0.1:${P_E1}/v1"], "served_model_name": "tutor-eduardo27b", "tokenizer_path": "${EDU_DIR}"},
  "A5": {"api_bases": ["http://127.0.0.1:${P_E0}/v1", "http://127.0.0.1:${P_E1}/v1"], "served_model_name": "tutor-eduardo27b", "tokenizer_path": "${EDU_DIR}"}
}
JSON

"${PY_EXE}" -B -m training.t070_csbsp_supplement.stage2_runner \
  --dataset test500 \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --group eduardo_group \
  --arm-endpoints-json "${RUN_DIR}/group2_endpoints.json" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --student-model-name "student-8b" \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --qwen4-model-name "qwen4-35b-a3b" \
  --dialogues-per-problem 4 \
  --concurrency "${CONCURRENCY}" \
  --confirm-stage2-approved

# 7. Release all 8 GPUs BEFORE pure-CPU summary
kill_pids "${PIDS[@]}"
PIDS=()
sleep 3

# 8. Pure-CPU Stage 2 Summary (Bonferroni 98.75% primary grid + Phase II five rates)
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t070_csbsp_supplement.stage2_runner \
  --dataset test500 \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --group summarize \
  --confirm-stage2-approved

echo "status: T070_STAGE2_ALL_DONE"
echo "[t070_stage2] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
