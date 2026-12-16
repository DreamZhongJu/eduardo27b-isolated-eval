#!/usr/bin/env bash
set -euo pipefail

# T-070 Stage 1 runner on Pro 5000 (8 GPUs, bf16, Agnes 0, local Qwen4 judge).
# Default MODE=smoke (Dev 3 problems x 6 arms x 1 seg + 3 post-test modes + T-053 stage3 3x2x1 srcmask).
# Full run requires explicit: MODE=full EXTRA_ARGS="--confirm-smoke-passed"

MODE="${MODE:-smoke}"
BASE="${BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
RUN_DIR="${RUN_DIR:-${BASE}/runs/t070_csbsp_supplement_v1/stage1}"
CONCURRENCY="${CONCURRENCY:-16}"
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

# Prefer pro5000-fast and vllm-qwen4 environments (matching T-053 / T-056)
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

# Official /data weight paths (Worker Rule #25; never hard-assert /dev/shm realpath)
QWEN_DIR="${BASE}/weights/Qwen3.6-27B"
QWEN4_DIR="${BASE}/weights/Qwen4-35B-A3B"
STUDENT_DIR="${BASE}/weights/Meta-Llama-3.1-8B-Instruct"

mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  sleep 5
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    fi
  done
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
      echo "[t070_stage1] ready: ${name} (${url})"
      return 0
    fi
    if (( $(date +%s) - t0 > timeout )); then
      echo "ERROR: timeout waiting for ${name} (${url})" >&2
      return 1
    fi
    sleep 3
  done
}

echo "[t070_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) mode=${MODE}"

# 1. Verify grading package versions (Worker Rule #10)
"${PY_EXE}" -B - <<'PY'
import importlib.metadata as md, json
pkgs = {p: md.version(p) for p in ("math-verify", "latex2sympy2-extended", "vllm", "torch")}
print("grading_packages:", json.dumps(pkgs, sort_keys=True))
assert pkgs["math-verify"] == "0.8.0", f"math-verify mismatch: {pkgs['math-verify']}"
assert pkgs["latex2sympy2-extended"] == "1.10.2", f"latex2sympy2-extended mismatch: {pkgs['latex2sympy2-extended']}"
PY

# 2. Run Stage 0/kit CPU unit tests & live runtime import check on Pro 5000 BEFORE touching GPUs
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t070_csbsp_supplement.test_t070_stage0
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - <<'PY'
import eduardo
from openai import AsyncOpenAI
from transformers import AutoTokenizer
from training.cs_bsp_t051.analysis_t051 import compute_t051_teacher_and_student_tokens
from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
from training.cs_bsp_t052.batch_n_clients import evaluate_student_variants_batched
from training.cs_bsp_t052.eval_dev100_4b import (
    _seed_t051_author_lookup_cache,
    attach_t051_pretest_strict,
    score_dialogue_t051_parity,
)
from training.cs_bsp_t053.author_rollout import rollout_author_rerender_loop
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.t049_test_sw.pretest import load_pretest_ckpt
from training.t070_csbsp_supplement.live_rollout import (
    evaluate_dialogue_posttest_mode,
    rollout_t070_dialogue,
    verify_t053_stage3_posttest_parity,
    verify_weights_and_a7_lock,
)
print("runtime_imports_check: OK")
PY

# 3. Check 8 free GPUs (< 500 MiB, no processes)
FREE_LINE="$("${PY_EXE}" -B "${CODE_ROOT}/training/cs_bsp_t051/runner.py" --mode check-gpus-only --base "${BASE}" --run-dir "${RUN_DIR}")"
echo "${FREE_LINE}"
IFS=',' read -r -a G <<< "${FREE_LINE#free_gpus: }"
if [[ "${#G[@]}" -lt 8 ]]; then
  echo "ERROR: expected 8 free GPUs, got ${#G[@]}"
  exit 3
fi

# 4. Launch 2 x Qwen3.6-27B TP2 (GPUs 0-1, 2-3) + 1 x Qwen4 TP2 (GPUs 4-5) + 2 x Student 8B (GPUs 6, 7)
read -r P_T0 P_T1 P_4 P_S0 P_S1 <<< "$(pick_ports 5)"

setsid env CUDA_VISIBLE_DEVICES="${G[0]},${G[1]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN_DIR}" --served-model-name tutor-qwen27b --host 127.0.0.1 --port "${P_T0}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_tutor0.log" 2>&1 < /dev/null &
PID_T0=$!; PIDS+=("${PID_T0}")

setsid env CUDA_VISIBLE_DEVICES="${G[2]},${G[3]}" "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN_DIR}" --served-model-name tutor-qwen27b --host 127.0.0.1 --port "${P_T1}" --dtype bfloat16 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --enable-chunked-prefill --enable-prefix-caching \
  > "${RUN_DIR}/logs/vllm_tutor1.log" 2>&1 < /dev/null &
PID_T1=$!; PIDS+=("${PID_T1}")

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

wait_url "http://127.0.0.1:${P_T0}/v1/models" 900 "${PID_T0}" tutor0
wait_url "http://127.0.0.1:${P_T1}/v1/models" 900 "${PID_T1}" tutor1
wait_url "http://127.0.0.1:${P_4}/v1/models" 900 "${PID_4}" qwen4
for i in 0 1; do
  wait_url "http://127.0.0.1:${SPORTS[$i]}/v1/models" 900 "${SPIDS[$i]}" "student${i}"
done

# 5. Execute Stage 1 runner (smoke or full)
"${PY_EXE}" -B -m training.t070_csbsp_supplement.stage1_runner \
  --mode "${MODE}" \
  --base "${BASE}" \
  --run-dir "${RUN_DIR}" \
  --qwen27b-model-path "${QWEN_DIR}" \
  --tutor-api-bases "http://127.0.0.1:${P_T0}/v1,http://127.0.0.1:${P_T1}/v1" \
  --tutor-model-name "tutor-qwen27b" \
  --student-api-bases "http://127.0.0.1:${P_S0}/v1,http://127.0.0.1:${P_S1}/v1" \
  --student-model-name "student-8b" \
  --qwen4-api-base "http://127.0.0.1:${P_4}/v1" \
  --qwen4-model-name "qwen4-35b-a3b" \
  --concurrency "${CONCURRENCY}" \
  "$@"

echo "[t070_stage1] end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
