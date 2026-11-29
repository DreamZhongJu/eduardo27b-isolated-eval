#!/usr/bin/env bash
# Stage 2 runner for T-032 on Pro 5000:
#   --step p1                    (1 idle GPU, bf16, MATH500 + GSM8K x base_4b, a_group_step100, route_a_step100)
#   --step p2_sample             (0 GPUs, stratified 50+50 blind sampling)
#   --step p2_export_claude_pass1 (0 GPUs, export all 100 blind dialogues for Claude Pass 1)
#   --step p2_export_claude_pass2 (0 GPUs, export shuffled 30 blind dialogues for Claude Pass 2)
#   --step p2_calibrate          (reuses shared 27B [concurrency<=8] or starts TP=2 on 2 idle GPUs)
#   --step p3                    (reuses shared 27B [concurrency<=8] or starts TP=2 on 2 idle GPUs)
#   --step p3_routea             (supplement P3 with Route A 494 dialogues once T-033 Stage 2 completes)
#   --step p2_routea_2rater_oos  (0 GPUs, 0 Agnes: Route A 50 two-rater comparison + out-of-sample check
#                                 of existing P3 27B / T-033 ① Agnes verdicts; reads existing outputs only)
#   --step status                (print latest run status & aggregate summary)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PRO5000_BASE:-${HOME}/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
PYTHON_BIN="${PYTHON_BIN:-${ENV_DIR}/bin/python}"
VLLM_BIN="${VLLM_BIN:-${ENV_DIR}/bin/vllm}"

BASE_4B="${BASE_4B_MODEL:-/data/models/Qwen3.5-4B}"
STEP100_DIR="${A_GROUP_STEP100:-${BASE}/runs/stage3_formal_20261121_144311/exports/step_100}"
ROUTE_A_STEP100_DIR="${ROUTE_A_STEP100:-${BASE}/runs/t026_stage3_formal_20261126_140508/exports/step_100}"
JUDGE_MODEL_DIR="${JUDGE_MODEL_DIR:-/dev/shm/zhujie_a_group/Qwen3.6-27B}"
AGROUP_494_JSON="${AGROUP_494_JSON:-${BASE}/runs/eval_author494_agroup_full_20261123_134421/a_group_step100/transfer_eval_a_group_step100_author494_pro5000_20261123_134533.json}"
M27B_494_JSON="${M27B_494_JSON:-${BASE}/runs/t022_27b_pro5000_20261125_102341/full494/transfer_eval_eduardo_27b_author494_pro5000_full494_20261125_103810.json}"
ROUTEA_494_JSON="${ROUTEA_494_JSON:-}"

STEP=""
RUN_DIR="${BASE}/runs/t032_stage2"
SHARED_JUDGE_URL=""
JUDGE_PORT="18991"
JUDGE_CONCURRENCY=""
AGNES_MAX_CONCURRENCY="8"
CLAUDE_PASS1_CSV=""
CLAUDE_PASS2_CSV=""
ROUTEA_CSV=""
RUN_AGNES_AUX="0"
SECOND_RATER_CSV=""
P3_27B_ITEMS="${P3_27B_ITEMS:-${BASE}/runs/t032_stage2_r2/p3/routea_p3_rejudge_items.json}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --step) STEP="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --shared-judge-api-base) SHARED_JUDGE_URL="$2"; shift 2 ;;
    --judge-port) JUDGE_PORT="$2"; shift 2 ;;
    --judge-concurrency) JUDGE_CONCURRENCY="$2"; shift 2 ;;
    --agnes-max-concurrency) AGNES_MAX_CONCURRENCY="$2"; shift 2 ;;
    --routea-494-json) ROUTEA_494_JSON="$2"; shift 2 ;;
    --claude-pass1-csv) CLAUDE_PASS1_CSV="$2"; shift 2 ;;
    --claude-pass2-csv) CLAUDE_PASS2_CSV="$2"; shift 2 ;;
    --routea-csv) ROUTEA_CSV="$2"; shift 2 ;;
    --run-agnes-aux) RUN_AGNES_AUX="1"; shift 1 ;;
    --second-rater-csv) SECOND_RATER_CSV="$2"; shift 2 ;;
    --p3-27b-items) P3_27B_ITEMS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ -n "${SHARED_JUDGE_URL}" ]; then
  if [ -z "${JUDGE_CONCURRENCY}" ]; then
    JUDGE_CONCURRENCY="8"
  elif [ "${JUDGE_CONCURRENCY}" -gt 8 ]; then
    echo "ERROR: shared 27B concurrency must be <= 8 (got ${JUDGE_CONCURRENCY})" >&2
    exit 2
  fi
else
  JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-16}"
fi

unset LD_LIBRARY_PATH HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES GEMINI_API_KEY || true
if [ "${STEP}" != "p2_calibrate_agnes" ] && [ "${STEP}" != "p3_agnes" ] && [ "${STEP}" != "p2_routea_eval" ]; then
  unset AGNES_API_KEY || true
fi
export LD_LIBRARY_PATH="${ENV_DIR}/lib"
export PATH="${ENV_DIR}/bin:${PATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="${HERE}"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/cache/hf" TRITON_CACHE_DIR="${BASE}/cache/triton" \
       TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor" VLLM_CACHE_ROOT="${BASE}/cache/vllm" XDG_CACHE_HOME="${BASE}/cache/xdg"
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}" "${RUN_DIR}"

JUDGE_PID=""
J_URL=""

kill_process_tree() {
  local root_pid="$1"
  [ -n "${root_pid}" ] || return 0
  # Kill child processes first, then process group / root process (SIGTERM -> SIGKILL)
  pkill -TERM -P "${root_pid}" 2>/dev/null || true
  kill -TERM -- "-${root_pid}" 2>/dev/null || kill -TERM "${root_pid}" 2>/dev/null || true
  for _ in 1 2 3 4 5; do
    if ! kill -0 "${root_pid}" 2>/dev/null && ! pgrep -P "${root_pid}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  pkill -KILL -P "${root_pid}" 2>/dev/null || true
  kill -KILL -- "-${root_pid}" 2>/dev/null || kill -KILL "${root_pid}" 2>/dev/null || true
  wait "${root_pid}" 2>/dev/null || true
}

cleanup() {
  if [ -n "${JUDGE_PID}" ]; then
    kill_process_tree "${JUDGE_PID}"
    JUDGE_PID=""
  fi
}
trap cleanup EXIT INT TERM HUP

assert_port_free() {
  local port="$1"
  "${PYTHON_BIN}" -B - "${port}" <<'PY'
import socket, sys
port = int(sys.argv[1])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.bind(("127.0.0.1", port))
except OSError as exc:
    raise SystemExit(f"ERROR: port 127.0.0.1:{port} is already in use ({exc}); refusing to start a second server")
finally:
    s.close()
PY
}

ensure_judge_server() {
  # IMPORTANT: Must be called directly in parent shell (NEVER inside $(...)),
  # so JUDGE_PID is visible to the EXIT/INT/TERM cleanup trap.
  if [ -n "${SHARED_JUDGE_URL}" ]; then
    J_URL="${SHARED_JUDGE_URL}"
    return 0
  fi
  assert_port_free "${JUDGE_PORT}"
  local gpus
  gpus="$("${PYTHON_BIN}" -B - <<'PY'
import sys
from common_utils import detect_idle_gpus
info = detect_idle_gpus()
idle = info["idle_gpus"]
if len(idle) < 2 or len(info["busy_gpus"]) + 2 > 8:
    raise SystemExit(
        f"ERROR: need >=2 idle GPUs and total occupied <=8 for 27B TP=2, got idle={idle} busy={info['busy_gpus']}"
    )
print(f"{idle[0]},{idle[1]}")
PY
)"
  setsid env CUDA_VISIBLE_DEVICES="${gpus}" "${VLLM_BIN}" serve "${JUDGE_MODEL_DIR}" \
    --host 127.0.0.1 --port "${JUDGE_PORT}" --served-model-name "Qwen3.6-27B" \
    --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 32768 --max-num-seqs 256 \
    --gpu-memory-utilization 0.90 --enable-chunked-prefill --enable-prefix-caching \
    > "${RUN_DIR}/judge_27b_server.log" 2>&1 < /dev/null &
  JUDGE_PID=$!
  "${PYTHON_BIN}" -B - "${JUDGE_PID}" "${JUDGE_PORT}" <<'PY'
import os, sys, time, urllib.request
pid, port = int(sys.argv[1]), int(sys.argv[2])
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    os.kill(pid, 0)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            if r.status == 200:
                sys.exit(0)
    except OSError:
        pass
    time.sleep(5)
raise SystemExit("ERROR: 27B server startup timeout")
PY
  J_URL="http://127.0.0.1:${JUDGE_PORT}/v1"
}

case "${STEP}" in
  p1)
    GPU_ID="$("${PYTHON_BIN}" -B - <<'PY'
from common_utils import detect_idle_gpus
info = detect_idle_gpus()
idle = info["idle_gpus"]
if not idle or len(info["busy_gpus"]) + 1 > 8:
    raise SystemExit(
        f"ERROR: need >=1 idle GPU and total occupied <=8 for P1, got idle={idle} busy={info['busy_gpus']}"
    )
print(idle[0])
PY
)"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" -B "${HERE}/p1_math_checkup.py" \
      --models "base_4b=${BASE_4B},a_group_step100=${STEP100_DIR},route_a_step100=${ROUTE_A_STEP100_DIR}" \
      --benchmarks math500,gsm8k \
      --data-dir "${BASE}/data/routeE_benchmarks" \
      --out-dir "${RUN_DIR}/p1" \
      --require-math-verify
    ;;
  p2_sample)
    "${PYTHON_BIN}" -B "${HERE}/p2_gold_sampling.py" \
      --agroup-json "${AGROUP_494_JSON}" \
      --model27b-json "${M27B_494_JSON}" \
      --out-dir "${RUN_DIR}/p2_gold" \
      --per-model 50 --claude-n 30 --seed 42
    ;;
  p2_export_claude_pass1)
    "${PYTHON_BIN}" -B "${HERE}/p2_export_claude30.py" \
      --pass 1 \
      --blind-jsonl "${RUN_DIR}/p2_gold/blind_dialogues_100.jsonl" \
      --out-dir "${RUN_DIR}/p2_claude_pass1_export"
    ;;
  p2_export_claude_pass2)
    "${PYTHON_BIN}" -B "${HERE}/p2_export_claude30.py" \
      --pass 2 \
      --blind-jsonl "${RUN_DIR}/p2_gold/blind_dialogues_100.jsonl" \
      --claude-ids-json "${RUN_DIR}/p2_gold/claude_30_ids.json" \
      --out-dir "${RUN_DIR}/p2_claude_pass2_export"
    ;;
  p2_calibrate)
    ensure_judge_server
    P1_CSV="${CLAUDE_PASS1_CSV:-${RUN_DIR}/p2_gold/annotations_claude_100.csv}"
    P2_CSV="${CLAUDE_PASS2_CSV:-${RUN_DIR}/p2_gold/annotations_claude2_30.csv}"
    "${PYTHON_BIN}" -B "${HERE}/p2_calibrate_consistency.py" \
      --gold-dir "${RUN_DIR}/p2_gold" \
      --claude-pass1-csv "${P1_CSV}" \
      --claude-pass2-csv "${P2_CSV}" \
      --out-dir "${RUN_DIR}/p2_calibrated" \
      --judge-api-base "${J_URL}" \
      --judge-concurrency "${JUDGE_CONCURRENCY}" \
      --require-math-verify
    ;;
  p2_calibrate_agnes)
    P1_CSV="${CLAUDE_PASS1_CSV:-${RUN_DIR}/p2_gold/annotations_claude_100.csv}"
    P2_CSV="${CLAUDE_PASS2_CSV:-${RUN_DIR}/p2_gold/annotations_claude2_30.csv}"
    "${PYTHON_BIN}" -B "${HERE}/p2_calibrate_consistency.py" \
      --gold-dir "${RUN_DIR}/p2_gold" \
      --claude-pass1-csv "${P1_CSV}" \
      --claude-pass2-csv "${P2_CSV}" \
      --out-dir "${RUN_DIR}/p2_calibrated_agnes" \
      --judge-backend agnes \
      --agnes-max-concurrency "${AGNES_MAX_CONCURRENCY}" \
      --only-layer2 \
      --require-math-verify
    ;;
  p3_agnes)
    EXTRA_P3_ARGS=()
    if [ -n "${ROUTEA_494_JSON}" ] && [ -f "${ROUTEA_494_JSON}" ]; then
      EXTRA_P3_ARGS+=(--routea-json "${ROUTEA_494_JSON}")
    fi
    "${PYTHON_BIN}" -B "${HERE}/p3_rejudge_494.py" \
      --agroup-json "${AGROUP_494_JSON}" \
      --model27b-json "${M27B_494_JSON}" \
      "${EXTRA_P3_ARGS[@]}" \
      --out-dir "${RUN_DIR}/p3_agnes" \
      --judge-backend agnes \
      --agnes-max-concurrency "${AGNES_MAX_CONCURRENCY}" \
      --require-math-verify
    ;;
  p2_routea_export)
    if [ -z "${ROUTEA_494_JSON}" ] || [ ! -f "${ROUTEA_494_JSON}" ]; then
      echo "ERROR: --step p2_routea_export requires an existing --routea-494-json file" >&2
      exit 2
    fi
    "${PYTHON_BIN}" -B "${HERE}/p2_routea_blind50.py" export \
      --p2-gold-dir "${RUN_DIR}/p2_gold" \
      --routea-json "${ROUTEA_494_JSON}" \
      --out-dir "${RUN_DIR}/p2_routea_50"
    ;;
  p2_routea_eval)
    RA_CSV="${ROUTEA_CSV:-${RUN_DIR}/p2_routea_50/annotations_claude_routeA_50.csv}"
    EXTRA_EVAL_ARGS=()
    if [ "${RUN_AGNES_AUX}" = "1" ]; then
      EXTRA_EVAL_ARGS+=(--run-agnes-aux --agnes-max-concurrency "${AGNES_MAX_CONCURRENCY}")
    fi
    if [ -n "${SHARED_JUDGE_URL}" ]; then
      EXTRA_EVAL_ARGS+=(--vllm-judge-api-base "${SHARED_JUDGE_URL}" --vllm-judge-concurrency "${JUDGE_CONCURRENCY}")
    fi
    "${PYTHON_BIN}" -B "${HERE}/p2_routea_blind50.py" evaluate \
      --p2-gold-dir "${RUN_DIR}/p2_gold" \
      --routea-dir "${RUN_DIR}/p2_routea_50" \
      --routea-csv "${RA_CSV}" \
      --out-dir "${RUN_DIR}/p2_routea_50_eval" \
      "${EXTRA_EVAL_ARGS[@]}" \
      --require-math-verify
    ;;
  p2_routea_2rater_oos)
    RA_CSV="${ROUTEA_CSV:-${RUN_DIR}/p2_routea_50/annotations_claude_routeA_50.csv}"
    OOS_OUT="${RUN_DIR}/p2_routea_50_eval_2rater"
    for f in "${RA_CSV}" "${SECOND_RATER_CSV}" "${P3_27B_ITEMS}" "${ROUTEA_494_JSON}"; do
      if [ -z "${f}" ] || [ ! -f "${f}" ]; then
        echo "ERROR: --step p2_routea_2rater_oos missing input '${f}' (need --routea-csv, --second-rater-csv, --p3-27b-items, --routea-494-json)" >&2
        exit 2
      fi
    done
    if [ -e "${OOS_OUT}/routea_50_paired_report.json" ]; then
      echo "ERROR: ${OOS_OUT}/routea_50_paired_report.json already exists; refusing to overwrite" >&2
      exit 2
    fi
    # No --vllm-judge-api-base / --run-agnes-aux here: no judge calls, AGNES_API_KEY is unset above.
    "${PYTHON_BIN}" -B "${HERE}/p2_routea_blind50.py" evaluate \
      --p2-gold-dir "${RUN_DIR}/p2_gold" \
      --routea-dir "${RUN_DIR}/p2_routea_50" \
      --routea-csv "${RA_CSV}" \
      --second-rater "${SECOND_RATER_CSV}" \
      --judge-27b-p3-items "${P3_27B_ITEMS}" \
      --agnes-t033-json "${ROUTEA_494_JSON}" \
      --out-dir "${OOS_OUT}"
    ;;
  p3)
    ensure_judge_server
    EXTRA_P3_ARGS=()
    if [ -n "${ROUTEA_494_JSON}" ] && [ -f "${ROUTEA_494_JSON}" ]; then
      EXTRA_P3_ARGS+=(--routea-json "${ROUTEA_494_JSON}")
    fi
    "${PYTHON_BIN}" -B "${HERE}/p3_rejudge_494.py" \
      --agroup-json "${AGROUP_494_JSON}" \
      --model27b-json "${M27B_494_JSON}" \
      "${EXTRA_P3_ARGS[@]}" \
      --out-dir "${RUN_DIR}/p3" \
      --judge-api-base "${J_URL}" \
      --judge-concurrency "${JUDGE_CONCURRENCY}" \
      --require-math-verify
    ;;
  p3_routea)
    if [ -z "${ROUTEA_494_JSON}" ] || [ ! -f "${ROUTEA_494_JSON}" ]; then
      echo "ERROR: --step p3_routea requires an existing --routea-494-json file (got '${ROUTEA_494_JSON}')" >&2
      exit 2
    fi
    ensure_judge_server
    "${PYTHON_BIN}" -B "${HERE}/p3_rejudge_494.py" \
      --routea-json "${ROUTEA_494_JSON}" \
      --out-dir "${RUN_DIR}/p3" \
      --judge-api-base "${J_URL}" \
      --judge-concurrency "${JUDGE_CONCURRENCY}" \
      --require-math-verify
    ;;
  status)
    for f in "${RUN_DIR}/p1/p1_checkup_summary.json" "${RUN_DIR}/p2_calibrated/p2_calibration_report.json" "${RUN_DIR}/p3/p3_rejudge_summary.json"; do
      if [ -f "${f}" ]; then
        echo "FOUND=${f}"
      else
        echo "PENDING=${f}"
      fi
    done
    ;;
  *)
    echo "Usage: $0 --step {p1|p2_sample|p2_export_claude_pass1|p2_export_claude_pass2|p2_calibrate|p3|p3_routea|p2_routea_2rater_oos|status} [options]" >&2
    exit 2
    ;;
esac
