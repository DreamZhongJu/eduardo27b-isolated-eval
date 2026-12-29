#!/usr/bin/env bash
set -euo pipefail

# Item 131 Step 1 Runner on Pro 5000 (Trial Tier, Dev-100 ONLY, 8 free GPUs, bf16, Agnes=0).
# Layout (post-test / calibration ONLY, zero tutors, zero training, zero test sets):
#   - 1 x Qwen4-35B-A3B TP=2 (GPUs 0-1, vllm-qwen4, bf16, max-model-len 32768, --language-model-only)
#   - 6 x Meta-Llama-3.1-8B-Instruct TP=1 (GPUs 2-7, pro5000-fast, bf16, max-model-len 12288)
# Flow:
#   1. Preflight (CPU only): package versions (math-verify 0.8.0, latex2sympy2-extended 1.10.2,
#      latex2sympy2 1.5.4 if installed), author module check, no-hash weight check, unit tests,
#      and full pre-GPU gate (zero leaks, prompt+2048<=12288, locked_registry.json).
#   2. Verify 8 FREE GPUs (<500 MiB, no compute procs; never stops T-090 or any other job).
#   3. Launch vLLM servers via setsid; reuse t085 lib_release.sh for signal-safe release on ANY exit.
#   4. 3-problem smoke (projects <= 3h wall-clock, auto-cuts example_only if needed, else stops)
#      -> Full priority order: no_notes -> SFT -> Eduardo -> C3_think -> [example_only].

BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/item131_scorecard_zero_v1/step1}"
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
MODE="${MODE:-live}"  # live | smoke-only | pregpu-gate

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
  probe="$(mktemp "${d}/.item131_write_test.XXXXXX")" || { echo "ERROR: cache dir not writable: ${d}"; exit 2; }
  rm -f "${probe}"
done
chmod 700 "${RUN_DIR}"

# Reuse verified process-group release helpers from T-085
# shellcheck source=../t085_attribution/lib_release.sh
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
  t085_say "step1_exit_code: ${rc}"
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
trap 'exit 141' PIPE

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
      echo "ERROR: vLLM server ${name} (pid=${pid}) exited prematurely." >&2
      return 1
    fi
    if "${PY_EXE}" -B -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5).read()" "${url}" >/dev/null 2>&1; then
      echo "[item131_step1] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[item131_step1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) mode=${MODE}"

# 1. CPU-only preflight: packages, author module, no-hash weights, unit tests, pregpu-gate
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<PY
import importlib.metadata as md, json
from pathlib import Path
from training.item131_scorecard_zero.config import (
    RECORDED_QWEN4_SHARD_COUNT,
    RECORDED_QWEN4_TOTAL_SHARD_BYTES,
    RECORDED_STUDENT_8B_SHARD_COUNT,
    verify_weight_dir_no_hash,
)
from training.t085_attribution.posttest import verify_author_correctness_module
pkgs = {}
for p in ("math-verify", "latex2sympy2-extended", "latex2sympy2", "vllm", "torch", "transformers", "openai"):
    try:
        pkgs[p] = md.version(p)
    except md.PackageNotFoundError:
        pkgs[p] = "NOT_INSTALLED"
print("grading_packages:", json.dumps(pkgs, sort_keys=True))
assert pkgs["math-verify"] == "0.8.0", pkgs
assert pkgs["latex2sympy2-extended"] == "1.10.2", pkgs
if pkgs["latex2sympy2"] != "NOT_INSTALLED":
    assert pkgs["latex2sympy2"] == "1.5.4", pkgs
print("author_module:", json.dumps(verify_author_correctness_module(), sort_keys=True))
print("student_weight_check:", json.dumps(verify_weight_dir_no_hash(Path("${STUDENT_DIR}"), label="student_8b", expected_shard_count=RECORDED_STUDENT_8B_SHARD_COUNT), sort_keys=True))
print("qwen4_weight_check:", json.dumps(verify_weight_dir_no_hash(Path("${QWEN4_DIR}"), label="qwen4_judge", expected_shard_count=RECORDED_QWEN4_SHARD_COUNT, expected_total_shard_bytes=RECORDED_QWEN4_TOTAL_SHARD_BYTES), sort_keys=True))
PY

CUDA_VISIBLE_DEVICES="" "${QWEN4_PY}" -B - <<PY
import importlib.metadata as md, json
qpkgs = {}
for p in ("vllm", "torch", "transformers", "openai"):
    try:
        qpkgs[p] = md.version(p)
    except md.PackageNotFoundError:
        qpkgs[p] = "NOT_INSTALLED"
print("qwen4_env_packages:", json.dumps(qpkgs, sort_keys=True))
PY

CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.item131_scorecard_zero.test_item131

CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.item131_scorecard_zero.step1_runner \
  --mode pregpu-gate \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --student-dir "${STUDENT_DIR}"

if [[ "${MODE}" == "pregpu-gate" ]]; then
  echo "[item131_step1] pregpu-gate only completed."
  exit 0
fi

# 2. Verify 8 FREE GPUs (never interrupts T-090 or any running process)
FREE_LINE="$(check_8_gpus)"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#G[@]} (refusing to preempt running jobs)"
  exit 3
fi

# 3. Launch 1 x Qwen4 TP2 (GPUs 0-1) + 6 x Student 8B TP1 (GPUs 2-7)
read -r P_4 P_S0 P_S1 P_S2 P_S3 P_S4 P_S5 <<< "$(pick_ports 7)"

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

setsid "${PY_EXE}" -B -m training.item131_scorecard_zero.step1_runner \
  --mode "${MODE}" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --student-dir "${STUDENT_DIR}" \
  --student-api-bases "${STU_BASES}" \
  --student-model-name "student-8b" \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --qwen4-model-name "qwen4-35b-a3b" \
  --concurrency "${CONCURRENCY}" \
  --retry-failed-only < /dev/null &
RUNNER_PID=$!; T085_PGIDS+=("${RUNNER_PID}")
wait "${RUNNER_PID}"

echo "[item131_step1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
