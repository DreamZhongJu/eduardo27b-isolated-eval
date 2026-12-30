#!/usr/bin/env bash
# J-002 Step 4 wrapper (items 18 & 19): shared 10,800s deadline, 120s teardown margin,
# live disk readout, bounded setsid cleanup, strict task-only GPU release check.
set -euo pipefail
umask 077

SUBCMD="${1:-}"
shift || true
if [[ "$SUBCMD" != "prepare" && "$SUBCMD" != "eval-dev" && "$SUBCMD" != "run-dev" ]]; then
  echo "Usage: $0 <prepare|eval-dev|run-dev> [args...]" >&2
  exit 2
fi
BASE_DIR="${BASE_DIR:-/data/users/zhujie/bzhang/a_group_pro5000}"
PY_BIN="${PY_BIN:-$BASE_DIR/envs/pro5000-fast/bin/python}"
FAST_ENV_DIR="${FAST_ENV_DIR:-$(dirname "$(dirname "$PY_BIN")")}"
FAST_LD_LIBRARY_PATH="${FAST_ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
LOCAL_NO_PROXY="127.0.0.1,localhost,::1"
MAX_WALL_SECONDS="${MAX_WALL_SECONDS:-10800}"
TEARDOWN_MARGIN_SECONDS=120
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

NOW_EPOCH="$(date +%s)"
PLAN_DL=""
prev=""
for tok in "$@"; do
  if [[ "$prev" == "--step4-plan-json" && -f "$tok" ]]; then
    PLAN_DL="$("$PY_BIN" -B -c "import json,pathlib,sys; d=json.loads(pathlib.Path(sys.argv[1]).read_text()); print('' if d.get('deadline_epoch') is None else int(d['deadline_epoch']))" "$tok" 2>/dev/null || true)"
  fi
  prev="$tok"
done
if [[ -n "$PLAN_DL" && -n "${DEADLINE_EPOCH:-}" && "$DEADLINE_EPOCH" -gt "$PLAN_DL" ]]; then
  echo "status: CANNOT_EXTEND_STEP4_DEADLINE_EPOCH explicit=$DEADLINE_EPOCH plan=$PLAN_DL" >&2
  exit 2
fi
DEADLINE_EPOCH="${DEADLINE_EPOCH:-${PLAN_DL:-$((NOW_EPOCH + MAX_WALL_SECONDS))}}"
if [[ "$DEADLINE_EPOCH" -gt "$((NOW_EPOCH + MAX_WALL_SECONDS))" ]]; then
  echo "status: DEADLINE_EXCEEDS_10800S_CAP" >&2
  exit 2
fi
REM="$((DEADLINE_EPOCH - NOW_EPOCH - TEARDOWN_MARGIN_SECONDS))"
if [[ "$REM" -le 30 ]]; then
  echo "status: DEADLINE_EXHAUSTED" >&2
  exit 124
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$FAST_LD_LIBRARY_PATH"
export NO_PROXY="$LOCAL_NO_PROXY"
export no_proxy="$LOCAL_NO_PROXY"
if command -v quota >/dev/null 2>&1; then quota -s 2>/dev/null | head -n 6 || echo "quota_unavailable"; else echo "quota_unavailable"; fi
df -Pk /dev/shm/zhujie_a_group 2>/dev/null | awk 'NR==2{printf "shm_free_gib: %.2f\n", $4/1048576}' || echo "shm_df_unavailable"

CHILD_PID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$CHILD_PID" ]]; then
    kill -TERM -- "-$CHILD_PID" 2>/dev/null || kill -TERM "$CHILD_PID" 2>/dev/null || true
    local w=0
    while [[ "$w" -lt 15 ]]; do
      kill -0 "$CHILD_PID" 2>/dev/null || break
      sleep 1; w="$((w + 1))"
    done
    if kill -0 "$CHILD_PID" 2>/dev/null; then
      kill -KILL -- "-$CHILD_PID" 2>/dev/null || kill -KILL "$CHILD_PID" 2>/dev/null || true
    fi
  fi
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    echo "status: RESIDUAL_PROCESS_ALIVE pid=$CHILD_PID" >&2
    if [[ "$rc" -eq 0 ]]; then rc=4; fi
  fi
  if [[ "${SKIP_GPU_RELEASE_CHECK:-0}" -eq 0 ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
      echo "status: GPU_RELEASE_QUERY_UNAVAILABLE" >&2
      if [[ "$rc" -eq 0 ]]; then rc=4; fi
    else
      local smi_out
      if ! smi_out="$(nvidia-smi --id="$GPU_IDS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null)"; then
        echo "status: GPU_RELEASE_QUERY_FAILED" >&2
        if [[ "$rc" -eq 0 ]]; then rc=4; fi
      else
        local apps
        apps="$(echo "$smi_out" | sed '/^$/d' | wc -l)"
        echo "gpu_release_check: ${apps} active_apps"
        if [[ "$apps" -ne 0 ]]; then
          echo "status: GPU_RELEASE_BUSY apps=$apps" >&2
          if [[ "$rc" -eq 0 ]]; then rc=4; fi
        fi
      fi
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

if [[ "$SUBCMD" == "prepare" || "$SUBCMD" == "run-dev" ]]; then
  setsid timeout --signal=TERM --kill-after=30 "$REM" "$PY_BIN" -B -m step4_lora.step4_cli "$SUBCMD" --deadline-epoch "$DEADLINE_EPOCH" "$@" &
else
  setsid timeout --signal=TERM --kill-after=30 "$REM" "$PY_BIN" -B -m step4_lora.step4_cli "$SUBCMD" "$@" &
fi
CHILD_PID="$!"
rc=0
wait "$CHILD_PID" || rc=$?
CHILD_PID=""
exit "$rc"
