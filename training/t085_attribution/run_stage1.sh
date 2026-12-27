#!/usr/bin/env bash
set -euo pipefail

# T-085 Stage 1 Posttest Runner on Pro 5000 (8 GPUs, bf16, Agnes 0, local Qwen4 judge).
# Layout (post-test ONLY, zero tutors):
#   - 1 x Qwen4-35B-A3B TP=2 (GPUs 0-1, vllm-qwen4, bf16, max-model-len 32768)
#   - 6 x Meta-Llama-3.1-8B-Instruct TP=1 (GPUs 2-7, pro5000-fast, bf16, max-model-len 12288)
# Flow:
#   1. Preflight, CPU only: packages, eduardo._OMITTED_TEACHER_TURN, no-hash weight check, unit tests,
#      then the 1,200-dialogue gate (pregpu_gate.py). Any failure stops here with 0 GPUs used.
#   2. Check 8 free GPUs, launch vLLM servers (setsid); lib_release.sh frees all 8 GPUs on any exit
#   3. Run 3-problem smoke (3 arms x 1 dlg x T & B = 18 slots) -> auto-verify -> Full 106,752 (T first, then B)

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/t085_attribution_v1/stage1}"
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true

ENV_DIR="${ENV_DIR:-${BASE}/envs/pro5000-fast}"
if [[ ! -x "${ENV_DIR}/bin/python" ]] && [[ -x "/data/users/zhujie/miniconda3/envs/pro5000-fast/bin/python" ]]; then
  ENV_DIR="/data/users/zhujie/miniconda3/envs/pro5000-fast"
fi
QWEN4_ENV_DIR="${QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
if [[ ! -x "${QWEN4_ENV_DIR}/bin/python" ]] && [[ -x "/data/users/zhujie/miniconda3/envs/vllm-qwen4/bin/python" ]]; then
  QWEN4_ENV_DIR="/data/users/zhujie/miniconda3/envs/vllm-qwen4"
fi
PY_EXE="${PY_EXE:-${ENV_DIR}/bin/python}"
QWEN4_PY="${QWEN4_PY:-${QWEN4_ENV_DIR}/bin/python}"

STUDENT_DIR="${STUDENT_DIR:-${BASE}/weights/Meta-Llama-3.1-8B-Instruct}"
QWEN4_DIR="${QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
CONCURRENCY="${CONCURRENCY:-32}"
MODE="${MODE:-live}"  # live | smoke-only

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="${ENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export HF_HOME="${BASE}/cache/hf"
export TRANSFORMERS_CACHE="${BASE}/cache/hf"
export XDG_CACHE_HOME="${BASE}/cache/xdg"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export TMPDIR="${BASE}/cache/tmp"
mkdir -p "${RUN_DIR}/logs"
for d in "${TMPDIR}" "${HF_HOME}" "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"; do
  if [[ -L "${d}" && ! -e "${d}" ]]; then echo "ERROR: dangling cache symlink ${d}"; exit 2; fi
  mkdir -p "${d}"
  probe="$(mktemp "${d}/.t085_write_test.XXXXXX")" || { echo "ERROR: cache dir not writable: ${d}"; exit 2; }
  rm -f "${probe}"
done
chmod 700 "${RUN_DIR}"

# shellcheck source=lib_release.sh
source "${CODE_ROOT}/training/t085_attribution/lib_release.sh"
T085_RELEASE_RECEIPT="${RUN_DIR}/release_receipt.txt"

check_8_gpus() {
  "${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}"
}

cleanup() {
  local rc=$?
  trap '' INT TERM HUP PIPE
  set +e
  t085_say "release_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${rc}"
  if ! t085_release_all check_8_gpus; then
    t085_say "ERROR: release incomplete, check the GPUs by hand"
    (( rc == 0 )) && rc=90
  fi
  if (( rc != 0 && ${#T085_PGIDS[@]} > 0 )); then
    "${PY_EXE}" -B "${CODE_ROOT}/training/t085_attribution/log_first_error.py" "${RUN_DIR}/logs"
  fi
  t085_say "stage1_exit_code: ${rc}"
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
trap 'exit 141' PIPE  # "| tee" died: without this bash is killed on its next echo and never releases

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
      echo "ERROR: vLLM server ${name} (pid=${pid}) exited prematurely! First error is printed below." >&2
      return 1
    fi
    if "${PY_EXE}" -B -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5).read()" "${url}" >/dev/null 2>&1; then
      echo "[t085_stage1] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t085_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) mode=${MODE}"

# 1. Preflight: package versions, eduardo author module, no-hash weights check, unit tests
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<PY
import importlib.metadata as md, json
from pathlib import Path
from training.t085_attribution.config import (
    RECORDED_QWEN4_SHARD_COUNT,
    RECORDED_QWEN4_TOTAL_SHARD_BYTES,
    RECORDED_STUDENT_8B_SHARD_COUNT,
    verify_weight_dir_no_hash,
)
from training.t085_attribution.posttest import verify_author_correctness_module
pkgs = {p: md.version(p) for p in ("math-verify", "latex2sympy2-extended", "vllm", "torch")}
print("grading_packages:", json.dumps(pkgs, sort_keys=True))
assert pkgs["math-verify"] == "0.8.0", pkgs
assert pkgs["latex2sympy2-extended"] == "1.10.2", pkgs
print("author_module:", json.dumps(verify_author_correctness_module(), sort_keys=True))
print("student_weight_check:", json.dumps(verify_weight_dir_no_hash(Path("${STUDENT_DIR}"), label="student_8b", expected_shard_count=RECORDED_STUDENT_8B_SHARD_COUNT), sort_keys=True))
print("qwen4_weight_check:", json.dumps(verify_weight_dir_no_hash(Path("${QWEN4_DIR}"), label="qwen4_judge", expected_shard_count=RECORDED_QWEN4_SHARD_COUNT, expected_total_shard_bytes=RECORDED_QWEN4_TOTAL_SHARD_BYTES), sort_keys=True))
PY

CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest \
  training.t085_attribution.test_t085_stage0 \
  training.t085_attribution.test_t085_v6

# 1b. 1,200-dialogue gate: locks the registry of cleaned turns before any score exists
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t085_attribution.stage1_runner \
  --mode pregpu-gate --base "${BASE}" --run-dir "${RUN_DIR}"

# 2. Check 8 free GPUs (< 500 MiB & no compute processes; handles GPU 6 sensor quirk)
FREE_LINE="$(check_8_gpus)"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#G[@]}"
  exit 3
fi

# 3. Launch 1 x Qwen4 TP2 (GPUs 0-1) + 6 x Student 8B (GPUs 2-7)
read -r P_4 P_S0 P_S1 P_S2 P_S3 P_S4 P_S5 <<< "$(pick_ports 7)"

# --language-model-only is always passed. Without it the judge dies while profiling the image encoder
# (T-074 kit v7, cudaErrorUnsupportedPtxVersion), and probing "--help | grep -q" under pipefail can
# miss a flag that is there.
setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${P_4}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune --language-model-only \
  > "${RUN_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
PID_4=$!; T085_PGIDS+=("${PID_4}")

SPORTS=("${P_S0}" "${P_S1}" "${P_S2}" "${P_S3}" "${P_S4}" "${P_S5}")
SPIDS=()
for i in 0 1 2 3 4 5; do
  setsid env CUDA_VISIBLE_DEVICES="${G[$((2 + i))]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${STUDENT_DIR}" --served-model-name student-8b --host 127.0.0.1 --port "${SPORTS[$i]}" \
    --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 12288 --max-num-seqs 256 \
    --tensor-parallel-size 1 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/logs/vllm_student${i}.log" 2>&1 < /dev/null &
  SPIDS+=("$!"); T085_PGIDS+=("$!")
done

wait_url "http://127.0.0.1:${P_4}/v1/models" 900 "${PID_4}" qwen4
for i in 0 1 2 3 4 5; do
  wait_url "http://127.0.0.1:${SPORTS[$i]}/v1/models" 900 "${SPIDS[$i]}" "student${i}"
done

STU_BASES="http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1,http://127.0.0.1:${P_S2}/v1,http://127.0.0.1:${P_S3}/v1,http://127.0.0.1:${P_S4}/v1,http://127.0.0.1:${P_S5}/v1"

# In its own session and waited for, so Ctrl-C or TERM is handled at once instead of after it ends.
setsid "${PY_EXE}" -B -m training.t085_attribution.stage1_runner \
  --mode "${MODE}" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --student-api-bases "${STU_BASES}" \
  --student-model-name "student-8b" \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --qwen4-model-name "qwen4-35b-a3b" \
  --concurrency "${CONCURRENCY}" \
  --retry-failed-only < /dev/null &
RUNNER_PID=$!; T085_PGIDS+=("${RUNNER_PID}")
wait "${RUNNER_PID}"

echo "[t085_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
