#!/usr/bin/env bash
set -euo pipefail

# T-080 Stage 2 full red-zone Test-500 evaluation (11,976 classrooms, 761,088 posttest attempts).
# Same code path as Stage 1 (runner.py --mode test_full --allow-red-zone-test).
# DO NOT RUN until Stage 1 passes, Stage 2 entry passes dual audit, and user hands off GPUs.

if [[ "${T080_CONFIRM_STAGE2_RED_ZONE:-}" != "YES" ]]; then
  echo "ERROR: Refusing to start Stage 2 red-zone test without T080_CONFIRM_STAGE2_RED_ZONE=YES" >&2
  exit 2
fi

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
SHM_WORK_ROOT="/dev/shm/zhujie_a_group/t080_work"
RUN_ROOT="${SHM_WORK_ROOT}/stage2_test"
ARCHIVE_ROOT="${BASE}/runs/t080_student_family_test_v1/stage2_test"
CODE_ROOT="$(pwd)"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${SHM_WORK_ROOT}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${SHM_WORK_ROOT}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${SHM_WORK_ROOT}/cache/inductor"
export VLLM_CACHE_ROOT="${SHM_WORK_ROOT}/cache/vllm"
export XDG_CACHE_HOME="${SHM_WORK_ROOT}/cache/xdg"
mkdir -p "${SHM_WORK_ROOT}" "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"
chmod 700 "${SHM_WORK_ROOT}"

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
socks, ports = [], []
for _ in range(int(sys.argv[1])):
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
      echo "[t080_stage2] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

# 1. Real-environment unit tests + hard-stop pre-GPU preflight gates + real-tokenizer parity
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest -v training.t080_student_family_test.test_t080_stage0
"${PY_EXE}" -B -m training.t080_student_family_test.preflight \
  --base "${BASE}" \
  --out-json "${RUN_ROOT}/preflight_receipt.json" \
  --min-shm-free-gib 20.0 \
  --min-data-fs-free-gib 15.0 \
  --min-data-quota-free-gib 2.0 \
  --expected-gpus 8 \
  --max-gpu-mem-mib 500
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.parity_check \
  --base "${BASE}" \
  --require-real-tokenizers

# 2. CPU-only pre-GPU Test-500 dataset load & exact count verification (Inbox #9 item 3: 499 / 493 / 1,982 / 126,848)
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.stage2_summary verify_test_dataset \
  --base "${BASE}" \
  --allow-red-zone-test

G=(0 1 2 3 4 5 6 7)

run_student_full() {
  local SLUG="$1"
  local WDIR="$2"
  local SERVED_NAME="$3"
  local TOK_MODE="$4"
  local STU_OUT="${RUN_ROOT}/${SLUG}"
  local STU_ARC="${ARCHIVE_ROOT}/${SLUG}"
  mkdir -p "${STU_OUT}/logs" "${STU_OUT}/pretest" "${STU_OUT}/batch_a7_a4" "${STU_OUT}/batch_a1"
  chmod 700 "${STU_OUT}"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.archive_sync restore \
    --shm "${STU_OUT}" --archive "${STU_ARC}"

  read -r P_A7 P_A4 P_A1A P_A1B P_Q4 P_S0 P_S1 <<< "$(pick_ports 7)"

  EXTRA_Q4=()
  if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
    EXTRA_Q4+=("--language-model-only")
  fi
  setsid env CUDA_VISIBLE_DEVICES="${G[4]},${G[5]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
    --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_Q4}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
    --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
    --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
    > "${STU_OUT}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
  local PID_Q4=$!; PIDS+=("${PID_Q4}")

  local S_PIDS=()
  local S_PORTS=("${P_S0}" "${P_S1}")
  for i in 0 1; do
    setsid env CUDA_VISIBLE_DEVICES="${G[$((6 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
      --model "${WDIR}" --served-model-name "${SERVED_NAME}" --host 127.0.0.1 --port "${S_PORTS[$i]}" \
      --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 128 \
      --tensor-parallel-size 1 --tokenizer-mode "${TOK_MODE}" --enable-chunked-prefill --enable-prefix-caching \
      > "${STU_OUT}/logs/vllm_student${i}.log" 2>&1 < /dev/null &
    local spid=$!; S_PIDS+=("${spid}"); PIDS+=("${spid}")
  done

  setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${A7_DIR}" --served-model-name tutor-a7-sft --host 127.0.0.1 --port "${P_A7}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 128 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${STU_OUT}/logs/vllm_a7.log" 2>&1 < /dev/null &
  local PID_A7=$!; PIDS+=("${PID_A7}")

  setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${A4_DIR}" --served-model-name tutor-a4-eduardo --host 127.0.0.1 --port "${P_A4}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 128 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${STU_OUT}/logs/vllm_a4.log" 2>&1 < /dev/null &
  local PID_A4=$!; PIDS+=("${PID_A4}")

  wait_url "http://127.0.0.1:${P_Q4}/v1/models" 900 "${PID_Q4}" "qwen4" "${STU_OUT}/logs/vllm_qwen4.log"
  wait_url "http://127.0.0.1:${P_S0}/v1/models" 900 "${S_PIDS[0]}" "student0" "${STU_OUT}/logs/vllm_student0.log"
  wait_url "http://127.0.0.1:${P_S1}/v1/models" 900 "${S_PIDS[1]}" "student1" "${STU_OUT}/logs/vllm_student1.log"
  wait_url "http://127.0.0.1:${P_A7}/v1/models" 900 "${PID_A7}" "tutor_a7" "${STU_OUT}/logs/vllm_a7.log"
  wait_url "http://127.0.0.1:${P_A4}/v1/models" 900 "${PID_A4}" "tutor_a4" "${STU_OUT}/logs/vllm_a4.log"

  # Wave 1/4: Independent Pretest (1,982 keys)
  "${PY_EXE}" -B -m training.t080_student_family_test.runner pretest \
    --mode test_full --allow-red-zone-test --base "${BASE}" --student-slug "${SLUG}" --student-weight-dir "${WDIR}" \
    --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
    --student-model-name "${SERVED_NAME}" \
    --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
    --concurrency 24 \
    --out-dir "${STU_OUT}/pretest"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.archive_sync archive \
    --src "${STU_OUT}" --dst "${STU_ARC}"

  # Wave 2/5: A7 + A4 same batch interleaved (3,992 classrooms)
  local B1_JSON
  B1_JSON="{\"A7\":{\"api_base\":\"http://127.0.0.1:${P_A7}/v1\",\"model_name\":\"tutor-a7-sft\",\"weight_path\":\"${A7_DIR}\"},\"A4\":{\"api_base\":\"http://127.0.0.1:${P_A4}/v1\",\"model_name\":\"tutor-a4-eduardo\",\"weight_path\":\"${A4_DIR}\"}}"
  "${PY_EXE}" -B -m training.t080_student_family_test.runner run_batch \
    --mode test_full --allow-red-zone-test --base "${BASE}" --student-slug "${SLUG}" --student-weight-dir "${WDIR}" \
    --teachers A7,A4 --batch-tag "t080_${SLUG}_batch_a7_a4" \
    --teacher-endpoints-json "${B1_JSON}" \
    --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
    --student-model-name "${SERVED_NAME}" \
    --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
    --concurrency 24 \
    --pretest-ckpt "${STU_OUT}/pretest/pretest_ckpt.jsonl" \
    --out-dir "${STU_OUT}/batch_a7_a4"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.archive_sync archive \
    --src "${STU_OUT}" --dst "${STU_ARC}"

  # Wave 3/6: 2x A1 separate batch (1,996 classrooms)
  stop_pids "${PID_A7}" "${PID_A4}"
  setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${A1_DIR}" --served-model-name tutor-a1-base --host 127.0.0.1 --port "${P_A1A}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 128 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${STU_OUT}/logs/vllm_a1a.log" 2>&1 < /dev/null &
  local PID_A1A=$!; PIDS+=("${PID_A1A}")

  setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${A1_DIR}" --served-model-name tutor-a1-base --host 127.0.0.1 --port "${P_A1B}" --dtype bfloat16 \
    --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 128 \
    --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
    > "${STU_OUT}/logs/vllm_a1b.log" 2>&1 < /dev/null &
  local PID_A1B=$!; PIDS+=("${PID_A1B}")

  wait_url "http://127.0.0.1:${P_A1A}/v1/models" 900 "${PID_A1A}" "tutor_a1a" "${STU_OUT}/logs/vllm_a1a.log"
  wait_url "http://127.0.0.1:${P_A1B}/v1/models" 900 "${PID_A1B}" "tutor_a1b" "${STU_OUT}/logs/vllm_a1b.log"

  local B2_JSON
  B2_JSON="{\"A1\":{\"api_bases\":[\"http://127.0.0.1:${P_A1A}/v1\",\"http://127.0.0.1:${P_A1B}/v1\"],\"model_name\":\"tutor-a1-base\",\"weight_path\":\"${A1_DIR}\"}}"
  "${PY_EXE}" -B -m training.t080_student_family_test.runner run_batch \
    --mode test_full --allow-red-zone-test --base "${BASE}" --student-slug "${SLUG}" --student-weight-dir "${WDIR}" \
    --teachers A1 --batch-tag "t080_${SLUG}_batch_a1" \
    --teacher-endpoints-json "${B2_JSON}" \
    --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
    --student-model-name "${SERVED_NAME}" \
    --qwen4-api-base "http://127.0.0.1:${P_Q4}/v1" \
    --concurrency 24 \
    --pretest-ckpt "${STU_OUT}/pretest/pretest_ckpt.jsonl" \
    --out-dir "${STU_OUT}/batch_a1"

  stop_pids "${PID_A1A}" "${PID_A1B}" "${PID_Q4}" "${S_PIDS[0]}" "${S_PIDS[1]}"
  PIDS=()

  # Inbox #9 item 1: single-student test_full prints & writes ONLY technical receipt (ZERO scores/diffs!)
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.runner offline_recompute \
    --mode test_full --student-slug "${SLUG}" \
    --expected-manifest-json "${STU_OUT}/pretest/expected_manifest.json" \
    --pretest-jsonl "${STU_OUT}/pretest/pretest_ckpt.jsonl" \
    --dialogue-jsonls "${STU_OUT}/batch_a7_a4/dialogues.jsonl" "${STU_OUT}/batch_a1/dialogues.jsonl" \
    --out-json "${STU_OUT}/tech_verify_receipt.json"
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.archive_sync archive \
    --src "${STU_OUT}" --dst "${STU_ARC}"
}

run_student_full "mistral_7b_v03" "/dev/shm/zhujie_a_group/t075_students/Mistral-7B-Instruct-v0.3" "mistralai/Mistral-7B-Instruct-v0.3" "hf"
run_student_full "qwen25_7b" "/dev/shm/zhujie_a_group/t075_students/Qwen2.5-7B-Instruct" "Qwen/Qwen2.5-7B-Instruct" "auto"

# Inbox #9 item 1 & 2: Compute full Section 3.3 summary ONCE only after BOTH students finish
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.stage2_summary combine_all \
  --run-root "${RUN_ROOT}" \
  --mode test_full \
  --out-json "${RUN_ROOT}/stage2_final_summary.json"
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t080_student_family_test.archive_sync archive \
  --src "${RUN_ROOT}" --dst "${ARCHIVE_ROOT}"

echo "status: T080_STAGE2_TEST_DONE"
echo "rc: 0"
