#!/usr/bin/env bash
# J-002 Step 2-3 Pro 5000 handoff launcher (item 16 fixes: shared 10,800s deadline,
# 120s teardown margin, bounded cleanup, strict release verification, ref_failed_4x hook).
set -euo pipefail

DRY_RUN=0
MODE=""
MANIFEST=""
DEV_MANIFEST=""
RUN_DIR=""
SMOKE_TIMING_JSON=""
RESERVE_MANIFEST=""
DEADLINE_EPOCH=""
LIMIT=0
MAX_WALL_SECONDS=10800
TEARDOWN_MARGIN_SECONDS=120

BASE_DIR="${BASE_DIR:-/data/users/zhujie/bzhang/a_group_pro5000}"
SHM_ROOT="${SHM_ROOT:-/dev/shm/zhujie_a_group}"
PY_BIN="${PY_BIN:-$BASE_DIR/envs/pro5000-fast/bin/python}"
QWEN4_PY_BIN="${QWEN4_PY_BIN:-$BASE_DIR/envs/vllm-qwen4/bin/python}"
FAST_ENV_DIR="${FAST_ENV_DIR:-$(dirname "$(dirname "$PY_BIN")")}"
QWEN4_ENV_DIR="${QWEN4_ENV_DIR:-$(dirname "$(dirname "$QWEN4_PY_BIN")")}"
FAST_LD_LIBRARY_PATH="${FAST_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
QWEN4_LD_LIBRARY_PATH="${QWEN4_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
LOCAL_NO_PROXY="127.0.0.1,localhost,::1"
DEPS_SITE="${DEPS_SITE:-$BASE_DIR/runs/t074_grpo27b_v1/deps_l2s154/site}"
MODEL_QWEN36="${MODEL_QWEN36:-$SHM_ROOT/weights/Qwen3.6-27B}"
MODEL_QWEN4="${MODEL_QWEN4:-$SHM_ROOT/Qwen4-35B-A3B}"
MODEL_LLAMA8B="${MODEL_LLAMA8B:-$SHM_ROOT/weights/Meta-Llama-3.1-8B-Instruct}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_QWEN36}"
GPU_TEACHER="${GPU_TEACHER:-0,1,2,3}"
GPU_JUDGE="${GPU_JUDGE:-4,5}"
GPU_STUDENT="${GPU_STUDENT:-6,7}"
PORT_TEACHER="${PORT_TEACHER:-19101}"
PORT_JUDGE="${PORT_JUDGE:-19110}"
PORT_STUDENT="${PORT_STUDENT:-19121}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --mode) MODE="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --dev-manifest) DEV_MANIFEST="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --smoke-timing-json) SMOKE_TIMING_JSON="$2"; shift 2 ;;
    --reserve-manifest) RESERVE_MANIFEST="$2"; shift 2 ;;
    --deadline-epoch) DEADLINE_EPOCH="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$MODE" || -z "$MANIFEST" || -z "$DEV_MANIFEST" || -z "$RUN_DIR" ]]; then
  echo "Usage: $0 --mode <smoke|full> --manifest <train.jsonl> --dev-manifest <dev.jsonl> --run-dir </dev/shm/zhujie_a_group/...> [--smoke-timing-json <timing.json>] [--reserve-manifest <reserve.jsonl>] [--deadline-epoch <unix_ts>] [--limit N] [--dry-run]" >&2
  exit 2
fi
if [[ "$MODE" == "full" && "$LIMIT" -gt 0 ]]; then
  echo "status: REFUSED_LIMIT_IN_FULL_MODE" >&2
  exit 2
fi

ALL_GIDS="$(echo "${GPU_TEACHER},${GPU_JUDGE},${GPU_STUDENT}" | tr ',' '\n')"
TOTAL_GIDS="$(echo "$ALL_GIDS" | sed '/^$/d' | wc -l)"
UNIQ_GIDS="$(echo "$ALL_GIDS" | sed '/^$/d' | sort -u | wc -l)"
if [[ "$TOTAL_GIDS" -gt 8 || "$TOTAL_GIDS" -ne "$UNIQ_GIDS" ]]; then
  echo "status: INVALID_GPU_LAYOUT total=$TOTAL_GIDS uniq=$UNIQ_GIDS" >&2
  exit 2
fi

NOW_EPOCH="$(date +%s)"
# Resolve shared deadline across smoke + full (never silently reset to 10,800s in mode=full!)
RECORDED_DEADLINE_EPOCH=""
if [[ -n "$SMOKE_TIMING_JSON" && -f "$SMOKE_TIMING_JSON" ]]; then
  RECORDED_DEADLINE_EPOCH="$("$PY_BIN" -B -c "
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text(encoding='utf-8'))
val = d.get('deadline_epoch')
if val is None:
    sib = p.parent.parent / 'deadline.json'
    if sib.is_file():
        val = json.loads(sib.read_text(encoding='utf-8')).get('deadline_epoch')
print('' if val is None else int(val))
" "$SMOKE_TIMING_JSON")"
fi
if [[ "$MODE" == "full" && -n "$RECORDED_DEADLINE_EPOCH" && -n "$DEADLINE_EPOCH" ]]; then
  if [[ "$DEADLINE_EPOCH" -gt "$RECORDED_DEADLINE_EPOCH" ]]; then
    echo "status: CANNOT_EXTEND_SHARED_DEADLINE_EPOCH explicit=$DEADLINE_EPOCH recorded=$RECORDED_DEADLINE_EPOCH" >&2
    exit 2
  fi
fi
if [[ -z "$DEADLINE_EPOCH" && -n "$RECORDED_DEADLINE_EPOCH" ]]; then
  DEADLINE_EPOCH="$RECORDED_DEADLINE_EPOCH"
fi

if [[ "$MODE" == "full" ]]; then
  if [[ -z "$DEADLINE_EPOCH" ]]; then
    echo "status: MISSING_SHARED_DEADLINE_EPOCH" >&2
    exit 2
  fi
else
  if [[ -z "$DEADLINE_EPOCH" ]]; then
    DEADLINE_EPOCH="$((NOW_EPOCH + MAX_WALL_SECONDS))"
  fi
fi

if ! [[ "$DEADLINE_EPOCH" =~ ^[0-9]+$ ]]; then
  echo "status: INVALID_DEADLINE_EPOCH val=$DEADLINE_EPOCH" >&2
  exit 2
fi
MAX_ALLOWED_DEADLINE="$((NOW_EPOCH + MAX_WALL_SECONDS))"
if [[ "$DEADLINE_EPOCH" -gt "$MAX_ALLOWED_DEADLINE" ]]; then
  echo "status: DEADLINE_EXCEEDS_10800S_CAP" >&2
  exit 2
fi
if [[ "$DEADLINE_EPOCH" -le "$((NOW_EPOCH + TEARDOWN_MARGIN_SECONDS))" ]]; then
  echo "status: DEADLINE_EXHAUSTED" >&2
  exit 124
fi

ACTIVE_PIDS=()
RUN_DIR_OWNED=0

remaining_seconds() {
  local now
  now="$(date +%s)"
  echo "$((DEADLINE_EPOCH - now))"
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  local residual_pid=0
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    if [[ -n "$pid" ]]; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  local waited=0
  while [[ "$waited" -lt 15 ]]; do
    local alive=0
    for pid in "${ACTIVE_PIDS[@]:-}"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    [[ "$alive" -eq 0 ]] && break
    sleep 1
    waited="$((waited + 1))"
  done
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
  done
  local kw=0
  while [[ "$kw" -lt 5 ]]; do
    local alive2=0
    for pid in "${ACTIVE_PIDS[@]:-}"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then alive2=1; fi
    done
    [[ "$alive2" -eq 0 ]] && break
    sleep 1
    kw="$((kw + 1))"
  done
  for pid in "${ACTIVE_PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      residual_pid=1
      echo "residual_active_pid: $pid" >&2
    fi
  done
  if [[ "$DRY_RUN" -eq 0 ]]; then
    local gpu_release_ok=1
    if ! command -v nvidia-smi >/dev/null 2>&1; then
      echo "status: GPU_RELEASE_QUERY_UNAVAILABLE" >&2
      gpu_release_ok=0
    else
      local smi_out
      if ! smi_out="$(nvidia-smi --id="${GPU_TEACHER},${GPU_JUDGE},${GPU_STUDENT}" --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)"; then
        echo "status: GPU_RELEASE_QUERY_FAILED" >&2
        gpu_release_ok=0
      else
        local apps
        apps="$(echo "$smi_out" | sed '/^$/d' | wc -l)"
        echo "gpu_release_check_active_apps: $apps"
        if [[ "$apps" -ne 0 ]]; then
          echo "status: GPU_RELEASE_BUSY apps=$apps" >&2
          gpu_release_ok=0
        fi
      fi
    fi
    if [[ "$residual_pid" -ne 0 || "$gpu_release_ok" -ne 1 ]]; then
      echo "status: GPU_RELEASE_FAILED_OR_BUSY" >&2
      if [[ "$rc" -eq 0 ]]; then rc=4; fi
    fi
    if [[ "$RUN_DIR_OWNED" -eq 1 && -d "$RUN_DIR" ]]; then
      local rel_bool="false"; [[ "$gpu_release_ok" -eq 1 && "$residual_pid" -eq 0 ]] && rel_bool="true"
      local fin_ts; fin_ts="$(date +%s)"
      local ot_bool="false"
      if [[ -n "${DEADLINE_EPOCH:-}" && "$fin_ts" -le "$DEADLINE_EPOCH" ]]; then ot_bool="true"; fi
      if [[ "$ot_bool" != "true" && "$rc" -eq 0 ]]; then rc=124; fi
      (set -C; umask 077; echo "{\"launcher_rc\": $rc, \"cli_rc\": ${CLI_RC:-null}, \"outcome_rc\": ${OC_RC:-null}, \"gpu_release_ok\": $rel_bool, \"on_time_release\": $ot_bool, \"residual_pid\": $residual_pid, \"deadline_epoch\": ${DEADLINE_EPOCH:-null}, \"finished_epoch\": $fin_ts}" > "$RUN_DIR/final_run_verdict.json") || true
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

# 1. Strict handoff preflight (always runs, even in --dry-run)
PF_ARGS=(
  --manifest "$MANIFEST"
  --dev-manifest "$DEV_MANIFEST"
  --run-dir "$RUN_DIR"
  --mode "$MODE"
  --deadline-epoch "$DEADLINE_EPOCH"
  --model-qwen36 "$MODEL_QWEN36"
  --model-qwen4 "$MODEL_QWEN4"
  --model-llama8b "$MODEL_LLAMA8B"
  --example-attempts 16
  --teacher-slots 8
  --hw-attempts 8
)
[[ -n "$SMOKE_TIMING_JSON" ]] && PF_ARGS+=(--smoke-timing-json "$SMOKE_TIMING_JSON")
[[ -n "$RESERVE_MANIFEST" ]] && PF_ARGS+=(--reserve-manifest "$RESERVE_MANIFEST")
[[ "$DRY_RUN" -eq 0 ]] && PF_ARGS+=(--check-model-dirs)

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}" "$PY_BIN" -B "$SCRIPT_DIR/preflight_handoff_check.py" "${PF_ARGS[@]}"

# Pre-check remaining budget against smoke timing before full launch
if [[ "$MODE" == "full" ]]; then
  REM_BUDGET="$(( $(remaining_seconds) - TEARDOWN_MARGIN_SECONDS ))"
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}" "$PY_BIN" -B -c "
import json, pathlib, sys
from t093_error_explanation.selection import decide_budget_problem_count
from t093_error_explanation.manifest import load_manifest
tm = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
rows = load_manifest(pathlib.Path(sys.argv[2]), expected_split='train')
rem_s = float(sys.argv[3])
info = decide_budget_problem_count(
    available_problems=len(rows),
    smoke_problem_count=int(tm['smoke_problems']),
    smoke_ref_s=float(tm.get('ref_seconds', 0.0)),
    smoke_example_s=float(tm['example_seconds']),
    smoke_teacher_s=float(tm['teacher_seconds']),
    smoke_hw_eval_s=float(tm['hw_eval_seconds']),
    max_budget_s=rem_s,
)
print(json.dumps({'remaining_budget_check': info}, ensure_ascii=False))
if info['status'] != 'OK':
    raise SystemExit(2)
" "$SMOKE_TIMING_JSON" "$MANIFEST" "$REM_BUDGET"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "status: HANDOFF_DRY_RUN_OK"
  echo "fast_ld_library_prefix: ${FAST_ENV_DIR}/lib"
  echo "qwen4_ld_library_prefix: ${QWEN4_ENV_DIR}/lib"
  echo "local_no_proxy: ${LOCAL_NO_PROXY}"
  echo "deadline_epoch: $DEADLINE_EPOCH"
  echo "remaining_seconds: $(remaining_seconds)"
  echo "teardown_margin_seconds: $TEARDOWN_MARGIN_SECONDS"
  echo "gpu_teacher: $GPU_TEACHER port=$PORT_TEACHER tp=4 model=$MODEL_QWEN36"
  echo "gpu_judge: $GPU_JUDGE port=$PORT_JUDGE tp=2 model=$MODEL_QWEN4"
  echo "gpu_student: $GPU_STUDENT port=$PORT_STUDENT tp=2 model=$MODEL_LLAMA8B"
  echo "phase_order: A_ref -> B_example16 -> C_teacher8_think_off -> D_hw_eval_2x8"
  exit 0
fi

# 1b. Live-only subprocess libstdc++/CXXABI_1.3.15 preflight check (does NOT modify shared envs or proxies)
check_env_libstdcxx() {
  local label="$1" env_dir="$2" py_bin="$3"
  local libcpp="${env_dir}/lib/libstdc++.so.6"
  if [[ ! -f "$libcpp" ]]; then
    echo "status: MISSING_ENV_LIBSTDCXX label=$label path=$libcpp" >&2
    exit 2
  fi
  LD_LIBRARY_PATH="${env_dir}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" "$py_bin" -B -c "
import ctypes, pathlib, sys
p = pathlib.Path(sys.argv[1])
ctypes.CDLL(str(p))
data = p.read_bytes()
if b'CXXABI_1.3.15' not in data:
    raise RuntimeError(f'CXXABI_1.3.15 missing in {p}')
print(f'libstdcxx_ok: {sys.argv[2]} ({p})')
" "$libcpp" "$label"
}
check_env_libstdcxx "pro5000-fast" "$FAST_ENV_DIR" "$PY_BIN"
check_env_libstdcxx "vllm-qwen4" "$QWEN4_ENV_DIR" "$QWEN4_PY_BIN"

# 2. Live-only idle GPU check (memory.used < 500 MiB & 0 compute apps)
command -v timeout >/dev/null 2>&1 || { echo "status: MISSING_TIMEOUT_BIN" >&2; exit 2; }
for gid in ${GPU_TEACHER//,/ } ${GPU_JUDGE//,/ } ${GPU_STUDENT//,/ }; do
  used="$(nvidia-smi --id="$gid" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  apps="$(nvidia-smi --id="$gid" --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l)"
  if [[ "$used" -ge 500 || "$apps" -gt 0 ]]; then
    echo "status: GPU_NOT_IDLE gid=$gid used_mib=$used apps=$apps" >&2
    exit 2
  fi
done

# 3. Live-only /dev/shm free space (>= 15 GiB) and quota readout
SHM_FREE_KB="$(df -Pk "$SHM_ROOT" | awk 'NR==2{print $4}')"
SHM_FREE_GIB="$(awk -v k="$SHM_FREE_KB" 'BEGIN{printf "%.2f", k/1048576}')"
echo "shm_free_gib: $SHM_FREE_GIB"
awk -v g="$SHM_FREE_GIB" 'BEGIN{exit (g+0 >= 15.0 ? 0 : 1)}' || { echo "status: SHM_BELOW_15G" >&2; exit 2; }
mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"
chmod 700 "$RUN_DIR"
RUN_DIR_OWNED=1
(umask 077; echo "{\"deadline_epoch\": $DEADLINE_EPOCH, \"max_wall_seconds\": $MAX_WALL_SECONDS}" > "$RUN_DIR/deadline.json")
if command -v quota >/dev/null 2>&1; then quota -s 2>/dev/null | head -n 6 || echo "quota_unavailable"; else echo "quota_unavailable"; fi

# 4. Launch 3 vLLM services in own process groups (setsid); Qwen4 uses T-074 verified env & flags
command -v setsid >/dev/null 2>&1 || { echo "status: MISSING_SETSID_BIN" >&2; exit 2; }
setsid env CUDA_VISIBLE_DEVICES="$GPU_TEACHER" LD_LIBRARY_PATH="$FAST_LD_LIBRARY_PATH" NO_PROXY="$LOCAL_NO_PROXY" no_proxy="$LOCAL_NO_PROXY" "$PY_BIN" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_QWEN36" --served-model-name Qwen3.6-27B --host 127.0.0.1 --port "$PORT_TEACHER" \
  --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.75 --max-num-seqs 64 \
  > "$RUN_DIR/srv_teacher.log" 2>&1 &
PID_TEACHER="$!"
ACTIVE_PIDS+=("$PID_TEACHER")

setsid env CUDA_VISIBLE_DEVICES="$GPU_JUDGE" LD_LIBRARY_PATH="$QWEN4_LD_LIBRARY_PATH" NO_PROXY="$LOCAL_NO_PROXY" no_proxy="$LOCAL_NO_PROXY" VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH="" "$QWEN4_PY_BIN" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_QWEN4" --served-model-name Qwen4-35B-A3B --host 127.0.0.1 --port "$PORT_JUDGE" \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 128 \
  --language-model-only --default-chat-template-kwargs '{"enable_thinking":false}' \
  > "$RUN_DIR/srv_judge.log" 2>&1 &
PID_JUDGE="$!"
ACTIVE_PIDS+=("$PID_JUDGE")

setsid env CUDA_VISIBLE_DEVICES="$GPU_STUDENT" LD_LIBRARY_PATH="$FAST_LD_LIBRARY_PATH" NO_PROXY="$LOCAL_NO_PROXY" no_proxy="$LOCAL_NO_PROXY" "$PY_BIN" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_LLAMA8B" --served-model-name Meta-Llama-3.1-8B-Instruct --host 127.0.0.1 --port "$PORT_STUDENT" \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.80 --max-num-seqs 128 \
  > "$RUN_DIR/srv_student.log" 2>&1 &
PID_STUDENT="$!"
ACTIVE_PIDS+=("$PID_STUDENT")

wait_health() {
  local port="$1" label="$2" pid="$3"
  while true; do
    if ! kill -0 "$pid" 2>/dev/null; then echo "status: SERVICE_EXITED_EARLY_$label pid=$pid" >&2; exit 1; fi
    if [[ "$(remaining_seconds)" -le "$((TEARDOWN_MARGIN_SECONDS + 30))" ]]; then echo "status: DEADLINE_BEFORE_READY_$label" >&2; exit 124; fi
    if "$PY_BIN" -c "import urllib.request; r=urllib.request.urlopen('http://127.0.0.1:${port}/health',timeout=3); assert r.status==200" 2>/dev/null; then
      echo "service_ready: $label port=$port pid=$pid"
      return 0
    fi
    sleep 3
  done
}
wait_health "$PORT_TEACHER" "teacher" "$PID_TEACHER"
wait_health "$PORT_JUDGE" "judge" "$PID_JUDGE"
wait_health "$PORT_STUDENT" "student" "$PID_STUDENT"

# 5. Execute kit-v2 cli.py (A -> B -> C -> D) leaving 120s teardown margin inside shared deadline
REM="$(( $(remaining_seconds) - TEARDOWN_MARGIN_SECONDS ))"
if [[ "$REM" -le 30 ]]; then echo "status: DEADLINE_EXCEEDED_BEFORE_CLI" >&2; exit 124; fi
CLI_DIR="$RUN_DIR/pipeline_out"
CLI_ARGS=(
  --mode "$MODE"
  --manifest "$MANIFEST"
  --dev-manifest "$DEV_MANIFEST"
  --run-dir "$CLI_DIR"
  --teacher-url "http://127.0.0.1:${PORT_TEACHER}/v1"
  --student-url "http://127.0.0.1:${PORT_STUDENT}/v1"
  --judge-url "http://127.0.0.1:${PORT_JUDGE}/v1"
  --tokenizer-path "$TOKENIZER_PATH"
  --example-attempts 16
  --teacher-slots 8
  --hw-attempts 8
)
[[ -n "$SMOKE_TIMING_JSON" ]] && CLI_ARGS+=(--smoke-timing-json "$SMOKE_TIMING_JSON")
[[ "$MODE" == "full" ]] && CLI_ARGS+=(--max-budget-s "$REM")
[[ "$LIMIT" -gt 0 ]] && CLI_ARGS+=(--limit "$LIMIT")

export PYTHONPATH="${DEPS_SITE}:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$FAST_LD_LIBRARY_PATH"
export NO_PROXY="$LOCAL_NO_PROXY"
export no_proxy="$LOCAL_NO_PROXY"
CLI_RC=0
timeout --signal=TERM --kill-after=30 "$REM" "$PY_BIN" -B -m t093_error_explanation.cli "${CLI_ARGS[@]}" || CLI_RC=$?

# 6. Post-run outcome check: always stamp shared deadline into timing.json & stop if ref_failed_4x > 0
OC_RC=0
OC_ARGS=(
  --cli-run-dir "$CLI_DIR"
  --manifest "$MANIFEST"
  --dev-manifest "$DEV_MANIFEST"
  --out-dir "$RUN_DIR/outcome_check"
  --deadline-epoch "$DEADLINE_EPOCH"
  --cli-rc "$CLI_RC"
)
[[ -n "$RESERVE_MANIFEST" ]] && OC_ARGS+=(--reserve-manifest "$RESERVE_MANIFEST")
if [[ -f "$CLI_DIR/summary.json" ]]; then
  "$PY_BIN" -B "$SCRIPT_DIR/check_step2_3_outcome.py" "${OC_ARGS[@]}" || OC_RC=$?
fi
if [[ "$CLI_RC" -ne 0 ]]; then exit "$CLI_RC"; fi
if [[ "$OC_RC" -ne 0 ]]; then exit "$OC_RC"; fi
