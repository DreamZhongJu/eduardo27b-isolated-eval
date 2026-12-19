#!/usr/bin/env bash
set -euo pipefail

# T-075 Stage 2 Dev-100 Full Evaluation on Pro 5000 (8 GPUs, bf16, Agnes 0, local Qwen4 judge).
# Order: first mistral_7b_v03, then qwen25_7b (both run to completion, both reported).
# Per student:
#   1. Pretest (278 keys x 16): 4x Student (GPU 0-3) + 2x Qwen4 Judge (GPU 4-7) -> reports pretest distribution FIRST.
#   2. Batch 1 (SAME-BATCH PRIMARY): A7 (GPU 0-1) + A4 (GPU 2-3) + Qwen4 (GPU 4-5) + 2x Student (GPU 6-7),
#      interleaved by problem across 4 segments/problem (800 dialogues).
#   3. Batch 2 (CROSS-BATCH SECONDARY): 2x A1 (GPU 0-1, GPU 2-3) + Qwen4 (GPU 4-5) + 2x Student (GPU 6-7),
#      4 segments/problem (400 dialogues).
#   4. Summarize: 10,000-bootstrap paired tests (seed=42) + locked Card v2 reading table.
# Resumable at both pretest and dialogue slot level without double-counting. Always releases all 8 GPUs on exit.

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_ROOT="${BASE}/runs/t075_student_family_v1/stage2_dev100"
CONCURRENCY="${CONCURRENCY:-24}"
CODE_ROOT="$(pwd)"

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
[[ -d "${ENV_DIR}" ]] || ENV_DIR="/data/users/zhujie/miniconda3/envs/pro5000-fast"
PY_EXE="${ENV_DIR}/bin/python"
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"

QWEN4_ENV_DIR="${BASE}/envs/vllm-qwen4"
[[ -d "${QWEN4_ENV_DIR}" ]] || QWEN4_ENV_DIR="/data/users/zhujie/miniconda3/envs/vllm-qwen4"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"

A1_DIR="${BASE}/weights/Qwen3.6-27B"
A4_DIR="${BASE}/weights/Eduardo-27b-3bbf17e"
A7_DIR="/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged"
QWEN4_DIR="${BASE}/weights/Qwen4-35B-A3B"

mkdir -p "${RUN_ROOT}/logs"
chmod 700 "${RUN_ROOT}"

PIDS=()
stop_pids() {
  for pid in "$@"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  sleep 5
  for pid in "$@"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    fi
  done
  sleep 3
}

cleanup() {
  stop_pids "${PIDS[@]:-}"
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
  local url="$1" timeout="$2" pid="$3" name="$4" logf="$5"
  local t0; t0=$(date +%s)
  while true; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "ERROR: vLLM server ${name} (pid=${pid}) exited prematurely!" >&2
      tail -n 30 "${logf}" >&2 || true
      return 1
    fi
    if "${PY_EXE}" -B -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5).read()" "${url}" >/dev/null 2>&1; then
      echo "[t075_stage2] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t075_stage2] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) concurrency=${CONCURRENCY}"

# 1. Verify grading packages & unit tests (0 GPU)
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<'PY'
import importlib.metadata as md, json
pkgs = {p: md.version(p) for p in ("math-verify", "latex2sympy2-extended", "vllm", "torch", "jinja2")}
print("grading_packages:", json.dumps(pkgs, sort_keys=True))
assert pkgs["math-verify"] == "0.8.0"
assert pkgs["latex2sympy2-extended"] == "1.10.2"
PY
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t075_student_family.test_t075_stage0

# 2. Verify (or download if /dev/shm rebooted) both student weights against locked HF SHA-256
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t075_student_family.download_and_verify_students \
  --students mistral_7b_v03,qwen25_7b \
  --out-json "${RUN_ROOT}/weights_verification_receipt.json"

# 2b. Verify A7 merged shards (CPU re-merge from /data adapter if lost), Qwen4 lock, and A4/A1 config BEFORE touching GPUs (Inbox #7)
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t075_student_family.weight_locks \
  --base "${BASE}" \
  --out-json "${RUN_ROOT}/core_weights_lock_receipt.json"

# 3. Check 8 free GPUs
FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_ROOT}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#G[@]}"
  exit 3
fi

EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi

run_student_stage2() {
  local SLUG="$1"
  local WDIR="$2"
  local SERVED_NAME="$3"
  local TOK_MODE="$4"
  local STU_OUT="${BASE}/runs/t075_student_family_v1/${SLUG}/stage2_dev100"
  mkdir -p "${STU_OUT}/logs"
  chmod 700 "${STU_OUT}"

  echo "[t075_stage2] === Starting student: ${SLUG} ==="

  # --- Phase 1: Pretest (4x Student GPU 0-3 + 2x Qwen4 GPU 4-7); skip server launch if 278-key summary exists ---
  if [[ -f "${STU_OUT}/pretest_distribution_summary.json" ]] && [[ -f "${STU_OUT}/pretest_ckpt.jsonl" ]] && [[ "$(wc -l < "${STU_OUT}/pretest_ckpt.jsonl")" -eq 278 ]]; then
    echo "[t075_stage2] ${SLUG}: pretest already complete (278/278), skipping pretest server launch (rollout still validates all 278 keys)"
  else
  read -r P_S0 P_S1 P_S2 P_S3 P_Q0 P_Q1 <<< "$(pick_ports 6)"
  local PRE_PIDS=()
  local PRE_SP=("${P_S0}" "${P_S1}" "${P_S2}" "${P_S3}")
  for i in 0 1 2 3; do
    setsid env CUDA_VISIBLE_DEVICES="${G[$i]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
      --model "${WDIR}" --served-model-name "${SERVED_NAME}" --host 127.0.0.1 --port "${PRE_SP[$i]}" \
      --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 256 \
      --tensor-parallel-size 1 --tokenizer-mode "${TOK_MODE}" --enable-chunked-prefill --enable-prefix-caching \
      > "${STU_OUT}/logs/vllm_pre_student${i}.log" 2>&1 < /dev/null &
    local sp=$!; PRE_PIDS+=("${sp}"); PIDS+=("${sp}")
  done
  setsid env CUDA_VISIBLE_DEVICES="${G[4]},${G[5]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q0}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
    --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
    > "${STU_OUT}/logs/vllm_pre_qwen4_0.log" 2>&1 < /dev/null &
  local PID_Q0=$!; PRE_PIDS+=("${PID_Q0}"); PIDS+=("${PID_Q0}")
  setsid env CUDA_VISIBLE_DEVICES="${G[6]},${G[7]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q1}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
    --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
    > "${STU_OUT}/logs/vllm_pre_qwen4_1.log" 2>&1 < /dev/null &
  local PID_Q1=$!; PRE_PIDS+=("${PID_Q1}"); PIDS+=("${PID_Q1}")

  for i in 0 1 2 3; do
    wait_url "http://127.0.0.1:${PRE_SP[$i]}/v1/models" 900 "${PRE_PIDS[$i]}" "pre_student${i}" "${STU_OUT}/logs/vllm_pre_student${i}.log"
  done
  wait_url "http://127.0.0.1:${P_Q0}/v1/models" 900 "${PID_Q0}" "pre_qwen4_0" "${STU_OUT}/logs/vllm_pre_qwen4_0.log"
  wait_url "http://127.0.0.1:${P_Q1}/v1/models" 900 "${PID_Q1}" "pre_qwen4_1" "${STU_OUT}/logs/vllm_pre_qwen4_1.log"

  "${PY_EXE}" -B -m training.t075_student_family.stage2_runner \
    --phase pretest \
    --base "${BASE}" \
    --out-dir "${STU_OUT}" \
    --student-slug "${SLUG}" \
    --student-weight-dir "${WDIR}" \
    --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1,http://127.0.0.1:${P_S2}/v1,http://127.0.0.1:${P_S3}/v1" \
    --student-model-name "${SERVED_NAME}" \
    --qwen4-api-bases "http://127.0.0.1:${P_Q0}/v1,http://127.0.0.1:${P_Q1}/v1" \
    --concurrency "${CONCURRENCY}"

  stop_pids "${PRE_PIDS[@]}"
  PIDS=()
  fi

  # --- Phase 2 Batch 1 (SAME-BATCH PRIMARY): A7 (GPU 0-1) + A4 (GPU 2-3) + Qwen4 (GPU 4-5) + 2x Student (GPU 6-7) ---
  read -r P_A7 P_A4 P_A1_0 P_A1_1 P_Q4 P_RS0 P_RS1 <<< "$(pick_ports 7)"
  setsid env CUDA_VISIBLE_DEVICES="${G[4]},${G[5]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q4}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
    --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
    > "${STU_OUT}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
  local PID_Q4=$!; PIDS+=("${PID_Q4}")

  local RS_PIDS=()
  local RS_PORTS=("${P_RS0}" "${P_RS1}")
  for i in 0 1; do
    setsid env CUDA_VISIBLE_DEVICES="${G[$((6 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
      --model "${WDIR}" --served-model-name "${SERVED_NAME}" --host 127.0.0.1 --port "${RS_PORTS[$i]}" \
      --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 256 \
      --tensor-parallel-size 1 --tokenizer-mode "${TOK_MODE}" --enable-chunked-prefill --enable-prefix-caching \
      > "${STU_OUT}/logs/vllm_student${i}.log" 2>&1 < /dev/null &
    local sp=$!; RS_PIDS+=("${sp}"); PIDS+=("${sp}")
  done

  setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${A7_DIR}" --served-model-name tutor-a7-sft --host 127.0.0.1 --port "${P_A7}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${STU_OUT}/logs/vllm_a7.log" 2>&1 < /dev/null &
  local PID_A7=$!; PIDS+=("${PID_A7}")

  setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${A4_DIR}" --served-model-name tutor-a4-eduardo --host 127.0.0.1 --port "${P_A4}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${STU_OUT}/logs/vllm_a4.log" 2>&1 < /dev/null &
  local PID_A4=$!; PIDS+=("${PID_A4}")

  wait_url "http://127.0.0.1:${P_Q4}/v1/models" 900 "${PID_Q4}" "qwen4" "${STU_OUT}/logs/vllm_qwen4.log"
  wait_url "http://127.0.0.1:${P_RS0}/v1/models" 900 "${RS_PIDS[0]}" "student0" "${STU_OUT}/logs/vllm_student0.log"
  wait_url "http://127.0.0.1:${P_RS1}/v1/models" 900 "${RS_PIDS[1]}" "student1" "${STU_OUT}/logs/vllm_student1.log"
  wait_url "http://127.0.0.1:${P_A7}/v1/models" 900 "${PID_A7}" "tutor_a7" "${STU_OUT}/logs/vllm_a7.log"
  wait_url "http://127.0.0.1:${P_A4}/v1/models" 900 "${PID_A4}" "tutor_a4" "${STU_OUT}/logs/vllm_a4.log"

  local B1_JSON
  B1_JSON="{\"A7\":{\"api_base\":\"http://127.0.0.1:${P_A7}/v1\",\"model_name\":\"tutor-a7-sft\",\"weight_path\":\"${A7_DIR}\"},\"A4\":{\"api_base\":\"http://127.0.0.1:${P_A4}/v1\",\"model_name\":\"tutor-a4-eduardo\",\"weight_path\":\"${A4_DIR}\"}}"
  "${PY_EXE}" -B -m training.t075_student_family.stage2_runner \
    --phase rollout \
    --base "${BASE}" \
    --out-dir "${STU_OUT}" \
    --student-slug "${SLUG}" \
    --student-weight-dir "${WDIR}" \
    --student-api-bases "http://127.0.0.1:${P_RS0}/v1,http://127.0.0.1:${P_RS1}/v1" \
    --student-model-name "${SERVED_NAME}" \
    --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
    --teacher-endpoints-json "${B1_JSON}" \
    --batch-tag batch1_a7_a4 \
    --concurrency "${CONCURRENCY}"

  # --- Phase 2 Batch 2 (CROSS-BATCH SECONDARY): 2x A1 (GPU 0-1, 2-3) + existing Qwen4 + 2x Student ---
  stop_pids "${PID_A7}" "${PID_A4}"

  setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${A1_DIR}" --served-model-name tutor-a1-base --host 127.0.0.1 --port "${P_A1_0}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${STU_OUT}/logs/vllm_a1_0.log" 2>&1 < /dev/null &
  local PID_A1_0=$!; PIDS+=("${PID_A1_0}")

  setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${A1_DIR}" --served-model-name tutor-a1-base --host 127.0.0.1 --port "${P_A1_1}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${STU_OUT}/logs/vllm_a1_1.log" 2>&1 < /dev/null &
  local PID_A1_1=$!; PIDS+=("${PID_A1_1}")

  wait_url "http://127.0.0.1:${P_A1_0}/v1/models" 900 "${PID_A1_0}" "tutor_a1_0" "${STU_OUT}/logs/vllm_a1_0.log"
  wait_url "http://127.0.0.1:${P_A1_1}/v1/models" 900 "${PID_A1_1}" "tutor_a1_1" "${STU_OUT}/logs/vllm_a1_1.log"

  local B2_JSON
  B2_JSON="{\"A1\":{\"api_bases\":[\"http://127.0.0.1:${P_A1_0}/v1\",\"http://127.0.0.1:${P_A1_1}/v1\"],\"model_name\":\"tutor-a1-base\",\"weight_path\":\"${A1_DIR}\"}}"
  "${PY_EXE}" -B -m training.t075_student_family.stage2_runner \
    --phase rollout \
    --base "${BASE}" \
    --out-dir "${STU_OUT}" \
    --student-slug "${SLUG}" \
    --student-weight-dir "${WDIR}" \
    --student-api-bases "http://127.0.0.1:${P_RS0}/v1,http://127.0.0.1:${P_RS1}/v1" \
    --student-model-name "${SERVED_NAME}" \
    --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
    --teacher-endpoints-json "${B2_JSON}" \
    --batch-tag batch2_a1 \
    --concurrency "${CONCURRENCY}"

  stop_pids "${PID_A1_0}" "${PID_A1_1}" "${PID_Q4}" "${RS_PIDS[0]}" "${RS_PIDS[1]}"
  PIDS=()

  # --- Phase 3: Pure-CPU Card v2 Summary & Locked Reading Table ---
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t075_student_family.stage2_runner \
    --phase summarize \
    --base "${BASE}" \
    --out-dir "${STU_OUT}" \
    --student-slug "${SLUG}"
}

run_student_stage2 "mistral_7b_v03" "/dev/shm/zhujie_a_group/t075_students/Mistral-7B-Instruct-v0.3" "mistralai/Mistral-7B-Instruct-v0.3" "hf"
run_student_stage2 "qwen25_7b" "/dev/shm/zhujie_a_group/t075_students/Qwen2.5-7B-Instruct" "Qwen/Qwen2.5-7B-Instruct" "auto"

echo "status: T075_STAGE2_DEV100_DONE"
echo "rc: 0"
echo "[t075_stage2] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
