#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
QWEN4_ENV_DIR="${T046_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
QWEN4_PY="${QWEN4_ENV_DIR}/bin/python"
RUN_DIR="${T046_RUN_DIR:-${BASE}/runs/t046_qwen4_datagen}"
QWEN4_MODEL_DIR="${T046_QWEN4_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen4-35B-A3B}"
STUDENT_MODEL_DIR="${T046_STUDENT_MODEL_DIR:-/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct}"
JUDGE27B_MODEL_DIR="${T046_JUDGE27B_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen3.6-27B}"

umask 077
mkdir -p "${RUN_DIR}/logs"
LOG="${RUN_DIR}/stage1.log"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="${BASE}/tmp"
export HF_HOME="${BASE}/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
export TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor"
export VLLM_CACHE_ROOT="${BASE}/cache/vllm"
export XDG_CACHE_HOME="${BASE}/cache/xdg"
export PIP_CACHE_DIR="${BASE}/cache/pip"
export AGNES_API_KEY="local-qwen4"
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}"
export PYTHONPATH="${CODE_ROOT}:${BASE}/source/EduardoRL"

QWEN4_PIDS=()
QWEN4_PROXY_PID=""
STUDENT_PIDS=()
STUDENT_PROXY_PID=""
JUDGE27B_PID=""
SHA256_PID=""

kill_pids() {
  local pid
  for pid in "$@"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  sleep 2
  for pid in "$@"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -KILL "${pid}" 2>/dev/null || true
    fi
  done
}

stop_students() {
  kill_pids "${STUDENT_PROXY_PID}" "${STUDENT_PIDS[@]}" || true
  STUDENT_PROXY_PID=""
  STUDENT_PIDS=()
}

stop_all() {
  stop_students
  kill_pids "${SHA256_PID}" "${JUDGE27B_PID}" "${QWEN4_PROXY_PID}" "${QWEN4_PIDS[@]}" || true
  SHA256_PID=""
  JUDGE27B_PID=""
  QWEN4_PROXY_PID=""
  QWEN4_PIDS=()
}
write_summary() {
"${PY_EXE}" -B - "${RUN_DIR}" "${STATUS}" "${FINAL_RC}" <<'PY' 2>&1 | tee -a "${LOG}"
import json, subprocess, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
status = sys.argv[2]
rc = int(sys.argv[3])

calib = {}
if (run_dir / "calibration" / "calibration_summary.json").is_file():
    calib = json.loads((run_dir / "calibration" / "calibration_summary.json").read_text(encoding="utf-8"))
trial = {}
if (run_dir / "trial" / "runner_summary.json").is_file():
    trial = json.loads((run_dir / "trial" / "runner_summary.json").read_text(encoding="utf-8"))
spot = {}
if (run_dir / "spotcheck_27b" / "spotcheck_27b_summary.json").is_file():
    spot = json.loads((run_dir / "spotcheck_27b" / "spotcheck_27b_summary.json").read_text(encoding="utf-8"))

calls = int(calib.get("api_calls", 0)) + int(trial.get("total_calls", 0)) + int(spot.get("sampled_count", 0))
failures = int(calib.get("tech_failures", 0)) + int(trial.get("total_tech_failures", 0)) + int(spot.get("tech_failed", 0))

print("---")
print(f"status: {status}")
print(f"rc: {rc}")
print(f"calls: {calls}")
print(f"failures: {failures}")
if calib:
    hy = calib["vs_t023_hybrid"]
    print(f"calib_agreement_hybrid: {hy['agreement']}")
    print(f"calib_kappa_hybrid: {hy['kappa']}")
    ag = calib["vs_agnes_unk_as_false"]
    print(f"calib_agreement_agnes: {ag['agreement']}")
    print(f"calib_kappa_agnes: {ag['kappa']}")
    api_sub = calib.get("api_only_subset", {}).get("vs_agnes_unk_as_false")
    if api_sub:
        print(f"calib_api_only_agreement_agnes: {api_sub['agreement']}")
        print(f"calib_api_only_kappa_agnes: {api_sub['kappa']}")
    ps = calib.get("parse_stats")
    if ps:
        print(f"calib_parse_rescued: {ps.get('rescued_total', 0)}")
        print(f"calib_control_char_rejected: {ps.get('control_char_rejected', 0)}")
if trial:
    print(f"trial_elapsed_s: {trial['elapsed_seconds']}")
    print(f"trial_window_max: {trial['api_window_max_limit']}")
    print(f"trial_est_full_hours: {trial['estimated_full_hours']}")
    for k in ("generate", "review", "equivalence", "student", "grade"):
        st = trial["aggregate_stages"][k]
        print(f"stage_{k}_calls: {st['calls']}")
        print(f"stage_{k}_tech_failures: {st['tech_failures']}")
        if "truncation_rate" in st:
            print(f"stage_{k}_truncation_rate: {st['truncation_rate']}")
        if k in ("generate", "review", "equivalence"):
            print(f"stage_{k}_tok_median: {st.get('completion_tokens_median')}")
            print(f"stage_{k}_tok_p90: {st.get('completion_tokens_p90')}")
            print(f"stage_{k}_tok_max: {st.get('completion_tokens_max')}")
            print(f"stage_{k}_tok_gt_8192: {st.get('completion_tokens_gt_8192', 0)}")
        if k != "student":
            print(f"stage_{k}_parse_failed: {st.get('parse_failed', 0)}")
            print(f"stage_{k}_parse_rescued: {st.get('parse_rescued', 0)}")
            print(f"stage_{k}_control_char_rejected: {st.get('control_char_rejected', 0)}")
if spot:
    print(f"spotcheck_hybrid_match_rate: {spot['hybrid_match_rate']}")

gpus_mem = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True
).strip().replace("\n", " | ")
print(f"gpus_after_release: {gpus_mem}")
PY
}

SUMMARY_WRITTEN=0
on_exit() {
  local rc=$?
  set +e
  if [[ -f "${STATUS_FILE:-}" ]]; then
    read -r STATUS FINAL_RC < "${STATUS_FILE}"
  elif [[ "${rc}" -ne 0 ]]; then
    FINAL_RC="${rc}"
  fi
  stop_all
  if [[ "${STATUS}" != "T046_STAGE1_PREFLIGHT_RESOURCE_FAIL" ]]; then
    wait_gpus_free "0,1,2,3,4,5,6,7" || true
  fi
  if [[ "${SUMMARY_WRITTEN}" -eq 0 ]]; then
    SUMMARY_WRITTEN=1
    write_summary || true
  fi
}
trap on_exit EXIT INT TERM

pick_ports() {
  "${PY_EXE}" -B - "$1" <<'PY'
import socket, sys
n = int(sys.argv[1])
socks = []
ports = []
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

wait_gpus_free() {
  local gpus_csv="$1"
  "${PY_EXE}" -B - "${gpus_csv}" <<'PY'
import subprocess, sys, time
targets = {int(x) for x in sys.argv[1].split(",")}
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

STATUS_FILE="${RUN_DIR}/.stage1_status"
rm -f "${STATUS_FILE}"
STATUS="T046_STAGE1_FAILED"
FINAL_RC=1
: > "${LOG}"
exec > >(tee -a "${LOG}") 2>&1
  echo "[t046_stage1] start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) run_dir=${RUN_DIR}"
  if [[ -f "${CODE_ROOT}/SHA256SUMS" ]]; then
    (cd "${CODE_ROOT}" && sha256sum -c SHA256SUMS >/dev/null && echo "T046_KIT_SHA256SUMS_OK")
  fi

  # Verify pro5000-fast grader libraries + run unit tests
  "${PY_EXE}" -B - <<'PY'
import importlib.metadata as md
mv = md.version("math-verify")
lx = md.version("latex2sympy2_extended")
print(f"pro5000_fast_math_verify: {mv}")
print(f"pro5000_fast_latex2sympy2_extended: {lx}")
assert mv == "0.8.0", f"Expected math-verify==0.8.0, got {mv}"
assert lx == "1.10.2", f"Expected latex2sympy2_extended==1.10.2, got {lx}"
PY
  "${PY_EXE}" -B -m unittest discover -s "${CODE_ROOT}/tests_stream" -p "test_qwen4_datagen.py" 2>&1 | tail -n 5
  "${PY_EXE}" -B -m unittest "${CODE_ROOT}/tests_stream/test_pipeline.py" "${CODE_ROOT}/tests_stream/test_api_window.py" 2>&1 | tail -n 5

  # Step 1: Check 8 GPUs empty and host memory / /dev/shm sufficient
  if ! "${PY_EXE}" -B "${SCRIPT_DIR}/qwen4_model_setup.py" check --model-dir "${QWEN4_MODEL_DIR}"; then
    echo "T046_STAGE1_PREFLIGHT_RESOURCE_FAIL 2" > "${STATUS_FILE}"
    exit 2
  fi

  # Step 0 gaps (idempotent if already computed)
  if [[ ! -f "${RUN_DIR}/stage0_gaps/gaps_summary.json" ]]; then
    "${PY_EXE}" -B "${SCRIPT_DIR}/gap_and_inputs.py" \
      --base "${BASE}" \
      --out-dir "${RUN_DIR}/stage0_gaps" \
      --trial-per-band 10 \
      --trial-seed 42
  fi

  # Step 1b (CPU-only): re-parse any stored prior calibration raw responses before touching GPUs
  if [[ -d "${RUN_DIR}/calibration" ]]; then
    rm -rf "${RUN_DIR}/calibration_cpu_recheck"
    if ! "${PY_EXE}" -B "${SCRIPT_DIR}/cpu_recheck_calibration.py" \
      --base "${BASE}" \
      --calibration-dir "${RUN_DIR}/calibration" \
      --out-dir "${RUN_DIR}/calibration_cpu_recheck" \
      --min-rescued-agree-agnes 104; then
      echo "T046_STAGE1_STOP_CPU_RECHECK 2" > "${STATUS_FILE}"
      exit 2
    fi
  fi

  # Step 2a: Create isolated vllm-qwen4 venv (never touches pro5000-fast)
  if [[ ! -x "${QWEN4_PY}" ]]; then
    BASE_PY="$(readlink -f "${PY_EXE}")"
    "${BASE_PY}" -m venv "${QWEN4_ENV_DIR}"
    if [[ ! -x "${QWEN4_ENV_DIR}/bin/pip" ]]; then
      "${QWEN4_PY}" -m ensurepip --upgrade
    fi
  fi
  if ! "${QWEN4_PY}" -B -c "import huggingface_hub, aiohttp, tiktoken; from vllm.model_executor.models import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()" 2>/dev/null; then
    "${QWEN4_PY}" -m pip install -i https://mirrors.aliyun.com/pypi/simple -U pip wheel setuptools
    "${QWEN4_PY}" -m pip install -i https://mirrors.aliyun.com/pypi/simple -U "transformers>=5.26.0" tiktoken huggingface_hub aiohttp
    if ! "${QWEN4_PY}" -B -c "from vllm.model_executor.models import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()" 2>/dev/null; then
      if ! "${QWEN4_PY}" -m pip install -i https://mirrors.aliyun.com/pypi/simple -U vllm; then
        true
      fi
      if ! "${QWEN4_PY}" -B -c "from vllm.model_executor.models import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()" 2>/dev/null; then
        "${QWEN4_PY}" -m pip install --pre -U vllm -i https://mirrors.aliyun.com/pypi/simple --extra-index-url https://wheels.vllm.ai/nightly
      fi
    fi
  fi
  "${QWEN4_PY}" -B - <<'PY'
import importlib.metadata as md
from vllm.model_executor.models import ModelRegistry
assert "Qwen4MoeForConditionalGeneration" in ModelRegistry.get_supported_archs(), "vllm lacks Qwen4MoeForConditionalGeneration"
print(f"vllm_qwen4_version: {md.version('vllm')}")
print(f"transformers_qwen4_version: {md.version('transformers')}")
PY

  # Step 2b: Download Qwen4-35B-A3B BF16 to /dev/shm and verify SHA-256
  "${QWEN4_PY}" -B "${SCRIPT_DIR}/qwen4_model_setup.py" download --model-dir "${QWEN4_MODEL_DIR}"

  # Re-check all 8 GPUs are still idle right before launching vLLM (protects concurrent jobs)
  if ! "${PY_EXE}" -B "${SCRIPT_DIR}/qwen4_model_setup.py" check --model-dir "${QWEN4_MODEL_DIR}"; then
    echo "T046_STAGE1_PREFLIGHT_RESOURCE_FAIL 2" > "${STATUS_FILE}"
    exit 2
  fi

  # Step 2c: Launch 2 x Qwen4 (TP=2 on GPU 0,1 and GPU 2,3) behind serving_proxy
  read -r Q4_P0 Q4_P1 Q4_PROXY_P STU_P0 STU_P1 STU_P2 STU_P3 STU_PROXY_P J27_P <<<"$(pick_ports 9)"
  EXTRA_Q4_FLAGS=()
  if "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server --help 2>&1 | grep -q -- "--language-model-only"; then
    EXTRA_Q4_FLAGS+=("--language-model-only")
  fi

  for pair_idx in 0 1; do
    if [[ "${pair_idx}" -eq 0 ]]; then
      GPUS="0,1"; PORT="${Q4_P0}"
    else
      GPUS="2,3"; PORT="${Q4_P1}"
    fi
    CUDA_VISIBLE_DEVICES="${GPUS}" VLLM_USE_FLASHINFER_SAMPLER=0 LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
      "${QWEN4_PY}" -B -m vllm.entrypoints.openai.api_server \
      --model "${QWEN4_MODEL_DIR}" \
      --served-model-name "qwen4-35b-a3b" \
      --host 127.0.0.1 --port "${PORT}" \
      --dtype bfloat16 \
      --gpu-memory-utilization 0.90 \
      --max-model-len 32768 \
      --max-num-seqs 256 \
      --tensor-parallel-size 2 \
      --trust-remote-code \
      --enable-prefix-caching \
      --reasoning-parser qwen4 \
      --moe-backend triton \
      --disable-flashinfer-autotune \
      "${EXTRA_Q4_FLAGS[@]}" \
      >"${RUN_DIR}/logs/vllm_qwen4_${pair_idx}.log" 2>&1 &
    QWEN4_PIDS+=("$!")
  done

  "${QWEN4_PY}" -B "${SCRIPT_DIR}/serving_proxy.py" \
    --host 127.0.0.1 --port "${Q4_PROXY_P}" \
    --backends "http://127.0.0.1:${Q4_P0}" "http://127.0.0.1:${Q4_P1}" \
    --log-jsonl "${RUN_DIR}/logs/qwen4_proxy.jsonl" \
    >"${RUN_DIR}/logs/qwen4_proxy.log" 2>&1 &
  QWEN4_PROXY_PID="$!"

  # Run 55-file local SHA-256 verification concurrently with Qwen4 server startup
  "${PY_EXE}" -B "${SCRIPT_DIR}/qwen4_model_setup.py" sha256-manifest \
    --model-dir "${QWEN4_MODEL_DIR}" \
    --out "${RUN_DIR}/qwen4_weights_sha256.json" &
  SHA256_PID="$!"

  wait_url "http://127.0.0.1:${Q4_P0}/v1/models" 900 "${QWEN4_PIDS[0]}"
  wait_url "http://127.0.0.1:${Q4_P1}/v1/models" 900 "${QWEN4_PIDS[1]}"
  wait_url "http://127.0.0.1:${Q4_PROXY_P}/v1/models" 60 "${QWEN4_PROXY_PID}"
  echo "QWEN4_READY proxy_port=${Q4_PROXY_P}"
  if ! wait "${SHA256_PID}"; then
    echo "T046_STAGE1_WEIGHT_SHA256_FAIL 2" > "${STATUS_FILE}"
    exit 2
  fi
  SHA256_PID=""

  # Step 3: Calibration on 2,848 T-023 dev responses (also smoke-tests thinking toggle)
  rm -rf "${RUN_DIR}/calibration"
  if ! "${PY_EXE}" -B "${SCRIPT_DIR}/calibrate_grader.py" \
    --base "${BASE}" \
    --api-base "http://127.0.0.1:${Q4_PROXY_P}/v1" \
    --api-model "qwen4-35b-a3b" \
    --out-dir "${RUN_DIR}/calibration" \
    --workers 32; then
    echo "T046_STAGE1_STOP_CALIBRATION 2" > "${STATUS_FILE}"
    exit 2
  fi

  # Step 4: Launch 4 x Student (GPU 4, 5, 6, 7) behind serving_proxy and run 3x10 trial
  STU_PORTS=("${STU_P0}" "${STU_P1}" "${STU_P2}" "${STU_P3}")
  STU_BACKENDS=()
  for s_idx in 0 1 2 3; do
    GPU_ID=$((4 + s_idx))
    PORT="${STU_PORTS[$s_idx]}"
    STU_BACKENDS+=("http://127.0.0.1:${PORT}")
    CUDA_VISIBLE_DEVICES="${GPU_ID}" \
      "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
      --model "${STUDENT_MODEL_DIR}" \
      --served-model-name "student-8b" \
      --host 127.0.0.1 --port "${PORT}" \
      --dtype bfloat16 \
      --gpu-memory-utilization 0.90 \
      --max-model-len 32768 \
      --max-num-seqs 256 \
      --tensor-parallel-size 1 \
      --enable-chunked-prefill \
      --enable-prefix-caching \
      >"${RUN_DIR}/logs/vllm_student_${s_idx}.log" 2>&1 &
    STUDENT_PIDS+=("$!")
  done

  "${QWEN4_PY}" -B "${SCRIPT_DIR}/serving_proxy.py" \
    --host 127.0.0.1 --port "${STU_PROXY_P}" \
    --backends "${STU_BACKENDS[@]}" \
    --log-jsonl "${RUN_DIR}/logs/student_proxy.jsonl" \
    >"${RUN_DIR}/logs/student_proxy.log" 2>&1 &
  STUDENT_PROXY_PID="$!"

  for s_idx in 0 1 2 3; do
    wait_url "http://127.0.0.1:${STU_PORTS[$s_idx]}/v1/models" 600 "${STUDENT_PIDS[$s_idx]}"
  done
  wait_url "http://127.0.0.1:${STU_PROXY_P}/v1/models" 60 "${STUDENT_PROXY_PID}"
  echo "STUDENT_READY proxy_port=${STU_PROXY_P}"

  if [[ -d "${RUN_DIR}/trial" && ! -f "${RUN_DIR}/trial_rewrite_recheck/rewrite_recheck_summary.json" ]]; then
    "${PY_EXE}" -B "${SCRIPT_DIR}/cpu_recheck_trial_rewrites.py"       --trial-dir "${RUN_DIR}/trial"       --out-dir "${RUN_DIR}/trial_rewrite_recheck" || true
  fi
  rm -rf "${RUN_DIR}/trial" "${RUN_DIR}/spotcheck_27b"
  if ! "${PY_EXE}" -B "${SCRIPT_DIR}/runner.py" \
    --base "${BASE}" \
    --run-dir "${RUN_DIR}/trial" \
    --easier-input "${RUN_DIR}/stage0_gaps/trial_inputs/trial_sources_easier.jsonl" \
    --mixed-input "${RUN_DIR}/stage0_gaps/trial_inputs/trial_sources_mixed.jsonl" \
    --harder-input "${RUN_DIR}/stage0_gaps/trial_inputs/trial_sources_harder.jsonl" \
    --api-base "http://127.0.0.1:${Q4_PROXY_P}/v1" \
    --api-model "qwen4-35b-a3b" \
    --student-base "http://127.0.0.1:${STU_PROXY_P}/v1" \
    --student-model "student-8b" \
    --gaps-summary "${RUN_DIR}/stage0_gaps/gaps_summary.json" \
    --qwen4-proxy-log "${RUN_DIR}/logs/qwen4_proxy.jsonl" \
    --student-proxy-log "${RUN_DIR}/logs/student_proxy.jsonl"; then
    echo "T046_STAGE1_STOP_TRIAL 2" > "${STATUS_FILE}"
    exit 2
  fi

  # Step 5: Stop Students, verify GPU 4,5 free, launch 27B TP=2 on GPU 4,5, spot-check up to 50 candidates
  stop_students
  wait_gpus_free "4,5,6,7"
  CUDA_VISIBLE_DEVICES="4,5" \
    "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server \
    --model "${JUDGE27B_MODEL_DIR}" \
    --served-model-name "judge-local" \
    --host 127.0.0.1 --port "${J27_P}" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 32768 \
    --max-num-seqs 256 \
    --tensor-parallel-size 2 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    >"${RUN_DIR}/logs/vllm_27b_spotcheck.log" 2>&1 &
  JUDGE27B_PID="$!"
  wait_url "http://127.0.0.1:${J27_P}/v1/models" 600 "${JUDGE27B_PID}"

  if ! "${PY_EXE}" -B "${SCRIPT_DIR}/spotcheck_27b.py" \
    --exports "${RUN_DIR}/trial/easier/export_easier.jsonl" "${RUN_DIR}/trial/mixed/export_mixed.jsonl" "${RUN_DIR}/trial/harder/export_harder.jsonl" \
    --judge-base "http://127.0.0.1:${J27_P}/v1" \
    --judge-model "judge-local" \
    --api-base "http://127.0.0.1:${Q4_PROXY_P}/v1" \
    --api-model "qwen4-35b-a3b" \
    --out-dir "${RUN_DIR}/spotcheck_27b" \
    --sample-n 50 \
    --seed 42; then
    echo "T046_STAGE1_STOP_SPOTCHECK 2" > "${STATUS_FILE}"
    exit 2
  fi

  echo "T046_STAGE1_DONE 0" > "${STATUS_FILE}"
  STATUS="T046_STAGE1_DONE"
  FINAL_RC=0

exit "${FINAL_RC}"
