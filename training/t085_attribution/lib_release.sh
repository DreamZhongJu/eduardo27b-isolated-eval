# Process-group release helpers for run_stage1.sh (审核单第三节第 1 项). Sourced, not executed.
# Every server is started with setsid, so its pid is also its group id and session id. Signals go to
# the group, not to the leader: workers must be stopped even when the leader has already died.

T085_PGIDS=()
T085_TERM_WAIT="${T085_TERM_WAIT:-20}"
T085_KILL_WAIT="${T085_KILL_WAIT:-15}"
T085_GPU_WAIT="${T085_GPU_WAIT:-60}"

# Every release line also goes to a file: after Ctrl-C a "| tee" is usually already gone.
t085_say() {
  echo "$*" 2>/dev/null || true
  if [[ -n "${T085_RELEASE_RECEIPT:-}" ]]; then echo "$*" >> "${T085_RELEASE_RECEIPT}" || true; fi
}

t085_members() {  # live (non-zombie) pids whose process group or session is $1, or $1 itself
  ps -eo pid=,pgid=,sid=,stat= | awk -v g="$1" '($1 == g || $2 == g || $3 == g) && $4 !~ /^Z/ {print $1}'
}

t085_all_members() {
  local g
  for g in "${T085_PGIDS[@]:-}"; do [[ -n "${g}" ]] && t085_members "${g}"; done
  return 0
}

t085_signal_all() {
  local sig="$1" g pid
  for g in "${T085_PGIDS[@]:-}"; do
    [[ -n "${g}" ]] || continue
    [[ -n "$(t085_members "${g}")" ]] || continue
    kill "-${sig}" -- "-${g}" 2>/dev/null || true
    # Workers that moved to their own group are still in the server's session.
    for pid in $(t085_members "${g}"); do kill "-${sig}" "${pid}" 2>/dev/null || true; done
  done
}

t085_wait_gone() {
  local limit="$1" t0="${SECONDS}"
  while [[ -n "$(t085_all_members)" ]]; do
    (( SECONDS - t0 >= limit )) && return 1
    sleep 0.5
  done
  return 0
}

# t085_release_all <command that exits 0 when all 8 GPUs are free>
t085_release_all() {
  # A second Ctrl-C must not interrupt the release, and neither may printing to a closed pipe.
  trap '' INT TERM HUP PIPE
  local left t0 gpus_ok=False procs_ok=True
  if (( ${#T085_PGIDS[@]} == 0 )); then
    t085_say "release: no server was started"
    return 0
  fi
  t085_signal_all TERM
  t085_say "release: stopping ${#T085_PGIDS[@]} process groups"
  if ! t085_wait_gone "${T085_TERM_WAIT}"; then
    t085_signal_all KILL
    t085_wait_gone "${T085_KILL_WAIT}" || true
  fi
  left="$(t085_all_members | sort -u | wc -l)"
  (( left == 0 )) || procs_ok=False
  t0="${SECONDS}"
  while true; do
    if "$@" >/dev/null 2>&1; then gpus_ok=True; break; fi
    (( SECONDS - t0 >= T085_GPU_WAIT )) && break
    sleep 2
  done
  t085_say "release_processes_left: ${left}"
  t085_say "release_8_gpus_free: ${gpus_ok}"
  [[ "${procs_ok}" == True && "${gpus_ok}" == True ]]
}
