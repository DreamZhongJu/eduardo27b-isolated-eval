#!/usr/bin/env bash
# T-074 inbox 24. The only background job is the one-shot two-pass judge.
set -euo pipefail
umask 077
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ "$KIT" == */runs/t074_grpo27b_v1/kit_rejudge_v9_24 ]] || exit 2
BASE="${KIT%/runs/t074_grpo27b_v1/kit_rejudge_v9_24}"
ROOT="$BASE/runs/t074_grpo27b_v1"
RUN="$ROOT/rejudge_rework1_v9"
LOCK="$ROOT/.rejudge_rework1_launched.lock"
ENV_DIR="$BASE/envs/pro5000-fast"
PY="$ENV_DIR/bin/python"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy VLLM_API_KEY OPENAI_API_KEY OPENAI_BASE_URL
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="$ENV_DIR/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="$KIT:$KIT/training/a_group_pro5000:$BASE/source/EduardoRL"
export TMPDIR="$BASE/tmp" HF_HOME="$BASE/hf_cache" TRITON_CACHE_DIR="$BASE/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$BASE/torchinductor_cache" VLLM_CACHE_ROOT="$BASE/vllm_cache"
export XDG_CACHE_HOME="$BASE/xdg_cache"
cd "$KIT"
for arg in "$@"; do
    [[ "$arg" != --base* ]] || exit 2
done
test -x "$PY"
if [[ ${1:-} == --background ]]; then
    shift
    if [[ -e "$LOCK" || -L "$LOCK" || -e "$RUN" || -L "$RUN" ]]; then
        printf 'status: T074_REJUDGE_REFUSED\nrc: 1\nstage: duplicate\ncalls: 0\nfailures: 0\n'
        exit 1
    fi
    LOG="$KIT/launcher.log"
    set -C
    nohup bash "$KIT/training/t074_grpo27b/run_rejudge_rework1.sh" "$@" </dev/null >"$LOG" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if [[ -s "$RUN/rejudge_progress.json" ]] && grep -qx "PID=$pid" "$LOCK"; then
            printf 'status: T074_REJUDGE_STARTED\nrc: 0\npid: %s\ngpus: 4,5\n' "$pid"
            exit 0
        fi
        sleep 0.25
    done
    rc=0
    wait "$pid" || rc=$?
    printf 'status: T074_REJUDGE_LAUNCH_EXIT\nrc: %d\n' "$rc"
    grep -E '^(stage: [a-z][a-z0-9_]*|(calls|calls_completed|calls_in_flight|requests_completed|requests_in_flight|lessons_in_flight|preflight_excluded_lessons|failures|parse_failed|blocked_lessons|blocked_turns|teacher_blocked_turns|student_blocked_turns|matching_exception_lessons): [0-9]+)$' "$LOG" || true
    exit "$rc"
fi
# Redirection before interpreter startup prevents warnings/tracebacks on the public channel.
exec 3>&1 >/dev/null 2>&1
exec "$PY" -B -c '
import os, sys
os.set_inheritable(3, False)
with os.fdopen(3, "w") as out:
    try:
        from training.t074_grpo27b.rejudge_rework1 import main
        rc = main(output=out)
    except SystemExit:
        rc = 2
        out.write("status: T074_REJUDGE_REFUSED\nrc: 2\nstage: args\ncalls: 0\nfailures: 0\n")
    except Exception:
        rc = 1
        out.write("status: T074_REJUDGE_REFUSED\nrc: 1\nstage: bootstrap\ncalls: 0\nfailures: 0\n")
sys.exit(rc)
' --base "$BASE" "$@"
