#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T046_RUN_DIR:-${BASE}/runs/t046_qwen4_datagen}"
JUDGE27B_MODEL_DIR="${T046_JUDGE27B_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen3.6-27B}"
SPOTCHECK_GPUS="${T046_SPOTCHECK_GPUS:-4,5}"

umask 077
mkdir -p "${RUN_DIR}/logs"
LOG="${RUN_DIR}/spotcheck_regrade.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="${BASE}/tmp"
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"

JUDGE27B_PID=""
SUMMARY_WRITTEN=0
STATUS_FILE="${RUN_DIR}/.spotcheck_regrade_status"
rm -f "${STATUS_FILE}"
STATUS="T046_REGRADE_FAILED"
FINAL_RC=1

kill_pid() {
  local pid="$1"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill -TERM "${pid}" 2>/dev/null || true
    sleep 2
    if kill -0 "${pid}" 2>/dev/null; then
      kill -KILL "${pid}" 2>/dev/null || true
    fi
  fi
}

wait_gpus_free() {
  local gpus_csv="$1"
  "${PY_EXE}" -B - "${gpus_csv}" <<'PY'
import subprocess, sys, time
targets = {int(x) for x in sys.argv[1].split(",") if x.strip()}
deadline = time.time() + 120
while time.time() < deadline:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = False
    for line in out.strip().splitlines():
        idx, mem = [int(p.strip()) for p in line.split(",")]
        if idx in targets and mem >= 500:
            busy = True
    if not busy:
        sys.exit(0)
    time.sleep(2)
sys.exit(2)
PY
}

write_summary() {
"${PY_EXE}" -B - "${RUN_DIR}" "${STATUS}" "${FINAL_RC}" "${SPOTCHECK_GPUS}" <<'PY' 2>&1 | tee -a "${LOG}"
import json, subprocess, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
status = sys.argv[2]
rc = int(sys.argv[3])
gpus_csv = sys.argv[4]

reg = {}
p = run_dir / "spotcheck_regrade_hybrid" / "spotcheck_regrade_summary.json"
if p.is_file():
    reg = json.loads(p.read_text(encoding="utf-8"))

print("---")
print(f"status: {status}")
print(f"rc: {rc}")
print(f"spotcheck_gpus: {gpus_csv}")
if reg:
    print(f"hybrid_grader_sha256: {reg.get('hybrid_grader_sha256')}")
    print(f"prior_total: {reg.get('prior_total')}")
    print(f"prior_rule_match: {reg.get('prior_rule_match')}")
    print(f"baseline_rule_rate: {reg.get('baseline_rule_rate')}")
    print(f"regraded_count: {reg.get('regraded_count')}")
    print(f"regraded_agreed: {reg.get('regraded_agreed')}")
    print(f"combined_hybrid_match: {reg.get('combined_hybrid_match')}")
    print(f"combined_hybrid_rate: {reg.get('combined_hybrid_rate')}")
    print(f"remaining_mismatches_count: {len(reg.get('remaining_mismatches') or [])}")
    print(f"passed: {reg.get('passed')}")

gpus_mem = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True
).strip().replace("\n", " | ")
print(f"gpus_after_release: {gpus_mem}")
PY
}

on_exit() {
  local rc=$?
  set +e
  if [[ -f "${STATUS_FILE}" ]]; then
    read -r STATUS FINAL_RC < "${STATUS_FILE}"
  elif [[ "${rc}" -ne 0 ]]; then
    FINAL_RC="${rc}"
  fi
  kill_pid "${JUDGE27B_PID}"
  JUDGE27B_PID=""
  if [[ "${STATUS}" != "T046_SPOTCHECK_GPU_BUSY" ]]; then
    wait_gpus_free "${SPOTCHECK_GPUS}" || true
  fi
  if [[ "${SUMMARY_WRITTEN}" -eq 0 ]]; then
    SUMMARY_WRITTEN=1
    write_summary || true
  fi
}
trap on_exit EXIT INT TERM

pick_port() {
  "${PY_EXE}" -B - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
}

wait_url() {
  local url="$1"
  local timeout_s="$2"
  local pid="$3"
  "${PY_EXE}" -B - "${url}" "${timeout_s}" "${pid}" <<'PY'
import os, sys, time, urllib.request
url, timeout_s, pid = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deadline = time.time() + timeout_s
while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        print(f"PROCESS_DIED pid={pid} url={url}", file=sys.stderr)
        sys.exit(2)
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            if r.status == 200:
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
print(f"TIMEOUT waiting for {url}", file=sys.stderr)
sys.exit(3)
PY
}

: > "${LOG}"
exec > >(tee -a "${LOG}") 2>&1
echo "[t046_spotcheck_regrade] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) gpus=${SPOTCHECK_GPUS}"

if [[ -f "${CODE_ROOT}/SHA256SUMS" ]]; then
  (cd "${CODE_ROOT}" && sha256sum -c SHA256SUMS >/dev/null && echo "T046_KIT_SHA256SUMS_OK")
fi

# Verify T-024 hybrid_grader.py (7d2a5f46...), eduardo.utils, and math-verify==0.8.0 before taking GPUs
"${PY_EXE}" -B - "${BASE}" "${CODE_ROOT}" <<'PY'
import importlib.metadata as md
from pathlib import Path
import sys

base = Path(sys.argv[1])
mv = md.version("math-verify")
assert mv == "0.8.0", f"Expected math-verify==0.8.0, got {mv}"
from eduardo.utils import grade_math_answer
assert grade_math_answer(r"\boxed{\frac{2}{4}}", r"\frac{1}{2}")["acc"] == 1.0
from tools.qwen4_datagen.spotcheck_regrade_hybrid import (
    EXPECTED_HYBRID_GRADER_SHA256,
    load_t024_hybrid_grader_module,
    resolve_hybrid_grader_path,
)
p = resolve_hybrid_grader_path(base_dir=base)
load_t024_hybrid_grader_module(p)
print(f"t024_hybrid_grader_verified: {p} ({EXPECTED_HYBRID_GRADER_SHA256[:8]}...)")
PY

"${PY_EXE}" -B -m unittest discover -s "${CODE_ROOT}/tests_stream" -p "test_qwen4_datagen.py"

# 1. Verify target 2 GPUs are idle before launching 27B
if ! "${PY_EXE}" -B "${SCRIPT_DIR}/qwen4_model_setup.py" check --gpus "${SPOTCHECK_GPUS}" --min-ram-gib 40 --model-dir "${JUDGE27B_MODEL_DIR}"; then
  echo "T046_SPOTCHECK_GPU_BUSY 2" > "${STATUS_FILE}"
  exit 2
fi

# 2. Launch ONLY 27B (TP=2 on GPU 4,5) - NO Qwen4, NO Student
J27_P="$(pick_port)"
CUDA_VISIBLE_DEVICES="${SPOTCHECK_GPUS}" \
  "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
  --model "${JUDGE27B_MODEL_DIR}" \
  --served-model-name "judge-local" \
  --host 127.0.0.1 --port "${J27_P}" \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --max-num-seqs 64 \
  --tensor-parallel-size 2 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  >"${RUN_DIR}/logs/vllm_27b_regrade.log" 2>&1 &
JUDGE27B_PID="$!"
wait_url "http://127.0.0.1:${J27_P}/v1/models" 600 "${JUDGE27B_PID}"
echo "JUDGE27B_READY port=${J27_P}"

rm -rf "${RUN_DIR}/spotcheck_regrade_hybrid"
if ! "${PY_EXE}" -B "${SCRIPT_DIR}/spotcheck_regrade_hybrid.py" \
  --base "${BASE}" \
  --prior-summary "${RUN_DIR}/spotcheck_27b/spotcheck_27b_summary.json" \
  --exports "${RUN_DIR}/trial/easier/export_easier.jsonl" "${RUN_DIR}/trial/mixed/export_mixed.jsonl" "${RUN_DIR}/trial/harder/export_harder.jsonl" \
  --judge-base "http://127.0.0.1:${J27_P}/v1" \
  --judge-model "judge-local" \
  --out-dir "${RUN_DIR}/spotcheck_regrade_hybrid" \
  --max-solve-tokens 30000 \
  --max-solve-attempts 2 \
  --min-agree-count 27; then
  echo "T046_STAGE1_STOP_REGRADE 2" > "${STATUS_FILE}"
  exit 2
fi

echo "T046_STAGE1_REGRADE_DONE 0" > "${STATUS_FILE}"
STATUS="T046_STAGE1_REGRADE_DONE"
FINAL_RC=0
exit 0
