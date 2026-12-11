#!/usr/bin/env bash
# T-060 Stage 1 runner (Pro 5000, GPU 0-1, one Qwen4-35B-A3B TP=2, est. 1-2 h, STOP afterwards):
#   0. Preflight: GPU 0-1 idle, both prompt sha256 locked, vendored GraphGPO sha256, grader versions
#      (math-verify 0.8.0 / latex2sympy2_extended 1.10.2), all T-060 synthetic unit tests.
#   0b. CPU precheck before any GPU is taken (kit-v2): input counts / overlaps / gold / opener, rule
#      grading of every student turn (cached 0600), SOLVED gate >= 85%; stop here if it fails.
#   1. Start Qwen4 on GPU 0-1 with the T-056 flags (bf16, TP=2, 0.90, max_model_len 32768).
#   2. Spines for 900 train + 100 Dev-100 problems, per-turn labels for train_synth_b1 (1,800 segs)
#      and Dev-100 CS-BSP-27B-SFT (400 segs), nodes / A^G / verdict; spines, labels, summary 0600.
#   3. Stop Qwen4, verify GPU 0-1 back to ~0 MiB, print machine receipt, STOP for dual review.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T060_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
QWEN4_DIR="${T060_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
GPUS="0,1"

RUN_DIR="${BASE}/runs/t060_student_graph_v1"
TRAIN_SYNTH="${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl"
DEV100="${BASE}/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl"
DEV500_IDS="${BASE}/runs/t054_w2_inventory_v1/dev500_ids.jsonl"
TRAIN_PARQUET="${BASE}/data/routeA_t026/train.parquet"
VAL_PARQUET="${BASE}/data/routeA_t026/val.parquet"
CONCURRENCY="${T060_CONCURRENCY:-64}"

umask 077
mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"
LOG="${RUN_DIR}/stage1.log"
exec > >(tee -a "${LOG}") 2>&1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/hf_cache" TRITON_CACHE_DIR="${BASE}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/torchinductor_cache" VLLM_CACHE_ROOT="${BASE}/vllm_cache"
export XDG_CACHE_HOME="${BASE}/xdg_cache"
mkdir -p "${TMPDIR}"

Q4_PID=""
FINAL_STATUS="T060_STAGE1_ABORTED"
FINAL_RC=1

gpu_mem() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F', *' -v want="${GPUS}" 'BEGIN{n=split(want,w,",")} {for(i=1;i<=n;i++) if($1==w[i]) printf "%s,%s ", $1, $2}'
}

gpus_idle() {
  local m
  for m in $(gpu_mem); do [[ "${m#*,}" -le 50 ]] || return 1; done
}

on_exit() {
  local rc=$?
  if [[ -n "${Q4_PID}" ]] && kill -0 "${Q4_PID}" 2>/dev/null; then
    kill -TERM -- "-${Q4_PID}" 2>/dev/null || kill -TERM "${Q4_PID}" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "${Q4_PID}" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-${Q4_PID}" 2>/dev/null || true
  fi
  local released="timeout"
  for _ in $(seq 1 90); do if gpus_idle; then released="ok"; break; fi; sleep 2; done
  echo "==== T060 STAGE1 FINAL ===="
  echo "status: ${FINAL_STATUS}"
  echo "rc: ${FINAL_RC:-$rc}"
  echo "gpu_release: ${released} / gpus_after: $(gpu_mem)"
  echo "finished: $(date -Is)"
  exit "${FINAL_RC:-$rc}"
}
trap on_exit EXIT

echo "restate: T-060 card v1 + review round 1 (kit-v2: CPU SOLVED gate before Qwen4, label gate = labels vs math-verify), Stage 1: GPU 0-1 one Qwen4-35B-A3B TP=2, bf16, Agnes 0, math-verify==0.8.0, no training, speedup off"
echo "code_root: ${CODE_ROOT}"
echo "started: $(date -Is)"
echo "gpus_before: $(gpu_mem)"
if ! gpus_idle; then
  FINAL_STATUS="T060_STAGE1_GPU_BUSY"; FINAL_RC=2; exit 2
fi
[[ -f "${QWEN4_DIR}/config.json" ]] || { echo "qwen4_dir_missing: ${QWEN4_DIR}"; FINAL_STATUS="T060_STAGE1_QWEN4_MISSING"; FINAL_RC=2; exit 2; }

cd "${CODE_ROOT}"
"${PY_EXE}" -B -c "
from training.t060_student_graph import student_graph as sg
from training.t059_graph_probe.vendor_loader import VENDOR_SHA256, vendor_sha256
p = sg.assert_prompts_intact()
print('prompt_sha256_locked_ok: True', *[f'{n}={sg.sha256_bytes(t.encode())}' for n, t in p.items()])
assert vendor_sha256() == VENDOR_SHA256
print('vendor_sha256_ok: True')
" || { FINAL_STATUS="T060_STAGE1_HASH_MISMATCH"; FINAL_RC=2; exit 2; }

set +e
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t060_student_graph.test_t060_student_graph 2>&1 | tail -n 4
UT_RC=${PIPESTATUS[0]}
set -e
if [[ "${UT_RC}" -ne 0 ]]; then
  FINAL_STATUS="T060_STAGE1_UNITTEST_FAIL"; FINAL_RC="${UT_RC}"; exit "${UT_RC}"
fi

STAGE1_ARGS=(--train-synth "${TRAIN_SYNTH}" --dev100 "${DEV100}" --dev500-ids "${DEV500_IDS}"
  --train-parquet "${TRAIN_PARQUET}" --val-parquet "${VAL_PARQUET}" --run-dir "${RUN_DIR}")
set +e
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t060_student_graph.stage1 "${STAGE1_ARGS[@]}" --precheck-only
PRE_RC=$?
set -e
if [[ "${PRE_RC}" -ne 0 ]]; then
  FINAL_STATUS="T060_STAGE1_STOP_CPU_PRECHECK_rc${PRE_RC}"; FINAL_RC="${PRE_RC}"; exit "${PRE_RC}"
fi
echo "cpu_precheck: ok, starting Qwen4"

PORT="$("${PY_EXE}" -B -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")"
EXTRA_Q4=()
if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
  EXTRA_Q4+=("--language-model-only")
fi
setsid env CUDA_VISIBLE_DEVICES="${GPUS}" VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
  --model "${QWEN4_DIR}" --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port "${PORT}" \
  --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 256 \
  --tensor-parallel-size 2 --trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 \
  --moe-backend triton --disable-flashinfer-autotune "${EXTRA_Q4[@]}" \
  > "${RUN_DIR}/logs/vllm_qwen4.log" 2>&1 < /dev/null &
Q4_PID=$!

ready=0
for _ in $(seq 1 450); do
  kill -0 "${Q4_PID}" 2>/dev/null || break
  if "${PY_EXE}" -B -c "import urllib.request as u; u.urlopen('http://127.0.0.1:${PORT}/v1/models', timeout=5)" >/dev/null 2>&1; then
    ready=1; break
  fi
  sleep 2
done
if [[ "${ready}" -ne 1 ]]; then
  tail -n 20 "${RUN_DIR}/logs/vllm_qwen4.log" | grep -iE "error|memory|cuda" | tail -n 5 || true
  FINAL_STATUS="T060_STAGE1_QWEN4_NOT_READY"; FINAL_RC=2; exit 2
fi
echo "qwen4_ready: port=${PORT} gpus=${GPUS}"

set +e
"${PY_EXE}" -B -m training.t060_student_graph.stage1 "${STAGE1_ARGS[@]}" \
  --qwen4-base-url "http://127.0.0.1:${PORT}/v1" --concurrency "${CONCURRENCY}"
RC=$?
set -e
FINAL_RC="${RC}"
if [[ "${RC}" -eq 0 ]]; then FINAL_STATUS="T060_STAGE1_DONE"; else FINAL_STATUS="T060_STAGE1_STOPPED_rc${RC}"; fi
echo "stage1_stop: Stage 1 finished, STOP for dual review"
exit "${RC}"
