#!/usr/bin/env bash
# T-061 Stage 1 item 1 (Pro 5000, GPU 0-1, one Qwen4-35B-A3B TP=2, est. 25-30 min, STOP after):
#   0. GPU 0-1 idle; prompts + vendored GraphGPO hashes; unit tests; 0-card pool precheck.
#   1. Spines for the 1,389-problem pool (T-060 prompt, <=4 tries, author grade).
#   2. Stop Qwen4, verify GPU 0-1 back to ~0 MiB, machine receipt, STOP for review.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T061_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
QWEN4_DIR="${T061_QWEN4_DIR:-${BASE}/weights/Qwen4-35B-A3B}"
GPUS="0,1"
RUN_DIR="${BASE}/runs/t061_graph_rl_v1"
CONCURRENCY="${T061_CONCURRENCY:-64}"

umask 077
mkdir -p "${RUN_DIR}/logs"
chmod 700 "${RUN_DIR}"
LOG="${RUN_DIR}/logs/stage1_$(date +%Y%m%d_%H%M%S).log"
echo "$$" > "${RUN_DIR}/logs/stage1.pid"
exec > >(tee -a "${LOG}") 2>&1
echo "log: ${LOG}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/hf_cache" TRITON_CACHE_DIR="${BASE}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/torchinductor_cache" VLLM_CACHE_ROOT="${BASE}/vllm_cache"
export XDG_CACHE_HOME="${BASE}/xdg_cache"
mkdir -p "${TMPDIR}"

Q4_PID=""
FINAL_STATUS="T061_STAGE1_ABORTED"
FINAL_RC=1

gpu_mem() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F', *' -v want="${GPUS}" 'BEGIN{n=split(want,w,",")} {for(i=1;i<=n;i++) if($1==w[i]) printf "%s,%s ", $1, $2}'
}
gpus_idle() { local m; for m in $(gpu_mem); do [[ "${m#*,}" -le 50 ]] || return 1; done; }

on_exit() {
  local rc=$?
  if [[ -n "${Q4_PID}" ]] && kill -0 "${Q4_PID}" 2>/dev/null; then
    kill -TERM -- "-${Q4_PID}" 2>/dev/null || kill -TERM "${Q4_PID}" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "${Q4_PID}" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-${Q4_PID}" 2>/dev/null || true
  fi
  local released="timeout"
  for _ in $(seq 1 90); do if gpus_idle; then released="ok"; break; fi; sleep 2; done
  echo "==== T061 STAGE1 FINAL ===="
  echo "status: ${FINAL_STATUS}"
  echo "rc: ${FINAL_RC:-$rc}"
  echo "gpu_release: ${released} / gpus_after: $(gpu_mem)"
  echo "finished: $(date -Is)"
  exit "${FINAL_RC:-$rc}"
}
trap on_exit EXIT

echo "restate: T-061 card v3 + inbox #5: pool 1,389, GPU 0-1 one Qwen4-35B-A3B TP=2, bf16, Agnes 0, math-verify==0.8.0, no training, speedup v2 (not used here)"
echo "code_root: ${CODE_ROOT}"
echo "started: $(date -Is)"
echo "gpus_before: $(gpu_mem)"
if ! gpus_idle; then FINAL_STATUS="T061_STAGE1_GPU_BUSY"; FINAL_RC=2; exit 2; fi
[[ -f "${QWEN4_DIR}/config.json" ]] || { echo "qwen4_dir_missing: ${QWEN4_DIR}"; FINAL_STATUS="T061_STAGE1_QWEN4_MISSING"; FINAL_RC=2; exit 2; }

cd "${CODE_ROOT}"
"${PY_EXE}" -B -c "
from training.t060_student_graph import student_graph as sg
from training.t059_graph_probe.vendor_loader import VENDOR_SHA256, vendor_sha256
p = sg.assert_prompts_intact()
print('prompt_sha256_locked_ok: True', *[f'{n}={sg.sha256_bytes(t.encode())}' for n, t in p.items()])
assert vendor_sha256() == VENDOR_SHA256
print('vendor_sha256_ok: True')
" || { FINAL_STATUS="T061_STAGE1_HASH_MISMATCH"; FINAL_RC=2; exit 2; }

set +e
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m unittest training.t061_graph_rl.test_t061_graph_rl 2>&1 | tail -n 4
UT_RC=${PIPESTATUS[0]}
set -e
if [[ "${UT_RC}" -ne 0 ]]; then FINAL_STATUS="T061_STAGE1_UNITTEST_FAIL"; FINAL_RC="${UT_RC}"; exit "${UT_RC}"; fi

set +e
CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B -m training.t061_graph_rl.stage1_spines \
  --run-dir "${RUN_DIR}" --precheck-only
PRE_RC=$?
set -e
if [[ "${PRE_RC}" -ne 0 ]]; then FINAL_STATUS="T061_STAGE1_POOL_PRECHECK_rc${PRE_RC}"; FINAL_RC="${PRE_RC}"; exit "${PRE_RC}"; fi
echo "pool_precheck: ok, starting Qwen4"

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
  > "${RUN_DIR}/logs/vllm_qwen4_stage1.log" 2>&1 < /dev/null &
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
  tail -n 20 "${RUN_DIR}/logs/vllm_qwen4_stage1.log" | grep -iE "error|memory|cuda" | tail -n 5 || true
  FINAL_STATUS="T061_STAGE1_QWEN4_NOT_READY"; FINAL_RC=2; exit 2
fi
echo "qwen4_ready: port=${PORT} gpus=${GPUS}"

set +e
"${PY_EXE}" -B -m training.t061_graph_rl.stage1_spines \
  --run-dir "${RUN_DIR}" --qwen4-base-url "http://127.0.0.1:${PORT}/v1" --concurrency "${CONCURRENCY}"
RC=$?
set -e
FINAL_RC="${RC}"
if [[ "${RC}" -eq 0 ]]; then FINAL_STATUS="T061_STAGE1_SPINES_DONE"; else FINAL_STATUS="T061_STAGE1_STOPPED_rc${RC}"; fi
echo "stage1_stop: item 1 finished, continue with item 2"
exit "${RC}"
