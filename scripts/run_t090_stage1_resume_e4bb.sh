#!/usr/bin/env bash
# T-090 Stage 1 single exam-tail resume wrapper (pinned to e4bb3b4e05ed8020d98c371b4a54e9936aba9c4d).
# Implements Audit T-090 Stage 0 lines 276-281:
#   - Exam-phase sporadic failures ONLY (0 < old_failures <= max(1, floor(old_calls * 0.01))),
#     all 6 adapters already trained with loss_decreased==True, summary not yet written.
#   - Copies OLD_RUN_DIR verbatim into brand-new NEW_RUN_DIR (OLD_RUN_DIR kept untouched as evidence).
#   - Sets ONLY T090_RUN_DIR=${NEW_RUN_DIR} (all other T090_* cleared), 2h cap, strict done check.
#   - Reports first-run vs resume cumulative failures separately.
# Usage: bash -s -- <reserved_other_gib>   (mandatory non-negative number, e.g. 0 or 1.5)
set -uo pipefail
umask 077

RESERVED_OTHER_GIB="${1:-}"
if [ -z "${RESERVED_OTHER_GIB}" ] || [ "$#" -ne 1 ]; then
  echo "ERROR: usage requires exactly 1 arg: <reserved_other_gib> (non-negative float, e.g. 0)"
  echo "resume_rc=2"
  exit 2
fi
if ! printf '%s\n' "${RESERVED_OTHER_GIB}" | grep -Eq '^[0-9]+(\.[0-9]+)?$'; then
  echo "ERROR: invalid reserved_other_gib=${RESERVED_OTHER_GIB}"
  echo "resume_rc=2"
  exit 2
fi

unset PYTHONPATH LD_LIBRARY_PATH
for v in $(compgen -e PRO5000_ || true); do unset "$v"; done
for v in $(compgen -e T090_ || true); do unset "$v"; done
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

COMMIT="e4bb3b4e05ed8020d98c371b4a54e9936aba9c4d"
BASE="/data/users/zhujie/bzhang/a_group_pro5000"
ENV_DIR="${BASE}/envs/pro5000-fast"
QWEN4_ENV_DIR="${BASE}/envs/vllm-qwen4"
PY_EXE="${ENV_DIR}/bin/python"
OLD_RUN_DIR="${BASE}/runs/t090_closed_book_v2"
NEW_RUN_DIR="${BASE}/runs/t090_closed_book_v2_resume1"
SRC_DIR="${BASE}/runs/t090_stage1_v2_resume1_src_e4bb3b4e"
PREFLIGHT_DIR="${BASE}/runs/t090_stage1_v2_resume1_preflight_e4bb3b4e"
EDU_REPO="${BASE}/source/EduardoRL"
OLD_SUMMARY="${OLD_RUN_DIR}/prepared/prep_summary.json"
OLD_LEDGER="${OLD_RUN_DIR}/exam/exam_attempts_ledger.jsonl"

echo "stage1_mode=exam_resume_once"
echo "commit=${COMMIT}"
echo "old_run_dir=${OLD_RUN_DIR}"
echo "new_run_dir=${NEW_RUN_DIR}"
echo "src_dir=${SRC_DIR}"
echo "preflight_dir=${PREFLIGHT_DIR}"
echo "reserved_other_gib=${RESERVED_OTHER_GIB}"

# 1. Quota check: net free >= 2.0 GiB (copy adds ~0.9 GiB, same >= 2 GiB floor applies)
Q="$(quota -s 2>&1)"
QRC=$?
printf '%s\n' "${Q}"
if [ "${QRC}" -ne 0 ]; then
  echo "ERROR: quota_rc=${QRC}"
  echo "resume_rc=2"
  exit 2
fi

printf '%s\n' "${Q}" | awk -v res="${RESERVED_OTHER_GIB}" '
function gib(v, n, u) {
  sub(/\*$/, "", v)
  if (!match(v, /^[0-9]+(\.[0-9]+)?[KMGTkmgt]?$/)) return -1
  u = substr(v, length(v), 1)
  n = v + 0
  if (u == "K" || u == "k") return n / 1048576
  if (u == "M" || u == "m") return n / 1024
  if (u == "G" || u == "g") return n
  if (u == "T" || u == "t") return n * 1024
  return n / 1048576
}
BEGIN { rows = 0; used = -1; soft = -1; pend = "" }
{ sub(/^[ \t]+/, "") }
/^\/[^ \t]+[ \t]*$/ { pend = $1; next }
{
  if (pend != "") { line = pend " " $0; pend = "" } else { line = $0 }
  if (line ~ /^\/[^ \t]+[ \t]+/) {
    split(line, a, /[ \t]+/)
    rows++
    fs = a[1]
    used = gib(a[2])
    soft = gib(a[3])
  }
}
END {
  if (rows != 1 || used < 0 || soft <= 0) {
    print "ERROR: quota_parse_failed rows=" rows
    exit 2
  }
  free = soft - used
  net = free - (res + 0)
  printf "quota_check: fs=%s used_gib=%.3f soft_gib=%.3f free_soft_gib=%.3f reserved_other_gib=%.3f net_free_gib=%.3f\n", fs, used, soft, free, res + 0, net
  if (net < 2.0) {
    print "ERROR: quota_net_free_below_2gib"
    exit 2
  }
}
' || { echo "resume_rc=2"; exit 2; }

# 2. Enforce new dirs do not exist and old run is strictly eligible for exam-tail resume
if [ -e "${NEW_RUN_DIR}" ]; then
  echo "ERROR: new_run_dir_already_exists=${NEW_RUN_DIR}"
  echo "resume_rc=2"
  exit 2
fi
if [ -e "${SRC_DIR}" ]; then
  echo "ERROR: src_dir_already_exists=${SRC_DIR}"
  echo "resume_rc=2"
  exit 2
fi
if [ -e "${PREFLIGHT_DIR}" ]; then
  echo "ERROR: preflight_dir_already_exists=${PREFLIGHT_DIR}"
  echo "resume_rc=2"
  exit 2
fi
if [ ! -d "${OLD_RUN_DIR}" ] || [ ! -d "${OLD_RUN_DIR}/deps_l2s154/site" ]; then
  echo "ERROR: old_run_dir_or_site_missing=${OLD_RUN_DIR}"
  echo "resume_rc=2"
  exit 2
fi
if [ -e "${OLD_RUN_DIR}/summary/t090_stage1_summary.json" ]; then
  echo "ERROR: old_run_already_completed=${OLD_RUN_DIR}/summary/t090_stage1_summary.json"
  echo "resume_rc=2"
  exit 2
fi
if [ ! -s "${EDU_REPO}/eduardo/configs/prompts/student_prompt.txt" ]; then
  echo "ERROR: student_prompt_missing=${EDU_REPO}/eduardo/configs/prompts/student_prompt.txt"
  echo "resume_rc=2"
  exit 2
fi

OLD_STATS="$("${PY_EXE}" -B - "${OLD_RUN_DIR}" <<'PY'
import json
import sys
from pathlib import Path

old_rd = Path(sys.argv[1])
req_files = [
    old_rd / "prepared" / "prep_summary.json",
    old_rd / "prepared" / "run_binding.json",
    old_rd / "exam" / "exam_run_manifest.json",
    old_rd / "exam" / "exam_records.jsonl",
    old_rd / "exam" / "exam_attempts_ledger.jsonl",
]
for p in req_files:
    if not p.is_file():
        print(f"ERROR: resume_missing_required={p}")
        raise SystemExit(2)

for ep in (1, 4, 16):
    for h in ("A", "B"):
        ad = old_rd / "adapters" / f"student-ep{ep}-{h}"
        mp = ad / "adapter_manifest.json"
        wp = ad / "adapter_model.safetensors"
        cp = ad / "adapter_config.json"
        if not (mp.is_file() and wp.is_file() and cp.is_file()):
            print(f"ERROR: resume_incomplete_adapter=student-ep{ep}-{h}")
            raise SystemExit(2)
        m = json.loads(mp.read_text(encoding="utf-8"))
        if not m.get("loss_decreased"):
            print(f"ERROR: resume_adapter_loss_not_decreased=student-ep{ep}-{h}")
            raise SystemExit(2)

calls = 0
fails = 0
for ln in (old_rd / "exam" / "exam_attempts_ledger.jsonl").read_text(encoding="utf-8").splitlines():
    if not ln.strip():
        continue
    ev = json.loads(ln)
    calls += int(ev.get("n_attempts", 0))
    fails += int(ev.get("n_failed", 0))

limit = max(1.0, calls * 0.01)
if calls < 62496 or fails <= 0 or fails > limit:
    print(f"ERROR: resume_ledger_not_eligible calls={calls} min_calls=62496 failures={fails} stop_limit={limit:.2f}")
    raise SystemExit(2)

print(f"{calls} {fails} {limit:.2f}")
PY
)"
OLD_RC=$?
if [ "${OLD_RC}" -ne 0 ]; then
  printf '%s\n' "${OLD_STATS}"
  echo "resume_rc=${OLD_RC}"
  exit "${OLD_RC}"
fi
read -r OLD_CALLS OLD_FAILS OLD_LIMIT <<< "${OLD_STATS}"
echo "old_ledger_check: ok=True old_calls=${OLD_CALLS} old_failures=${OLD_FAILS} stop_limit=${OLD_LIMIT}"

# 3. Download pinned e4bb3b4e into fresh SRC_DIR and cd into it
mkdir -p "${SRC_DIR}" || { echo "ERROR: mkdir_src_failed=${SRC_DIR}"; echo "resume_rc=2"; exit 2; }
if ! curl -fsSL --retry 3 --connect-timeout 15 --max-time 120 \
  "https://gh-proxy.org/https://github.com/DreamZhongJu/eduardo27b-isolated-eval/archive/${COMMIT}.tar.gz" \
  | tar -xzf - --strip-components=1 -C "${SRC_DIR}"; then
  echo "ERROR: download_or_extract_failed partial_dir_left=${SRC_DIR}"
  echo "resume_rc=2"
  exit 2
fi
if [ ! -f "${SRC_DIR}/scripts/run_stage1.sh" ] || [ ! -f "${SRC_DIR}/t090_closed_book/stage1_runner.py" ]; then
  echo "ERROR: extracted_files_missing partial_dir_left=${SRC_DIR}"
  echo "resume_rc=2"
  exit 2
fi
printf '%s\n' "${COMMIT}" > "${SRC_DIR}/.t090_commit" || { echo "ERROR: write_commit_marker_failed"; echo "resume_rc=2"; exit 2; }
cd "${SRC_DIR}" || { echo "ERROR: cd_src_failed=${SRC_DIR}"; echo "resume_rc=2"; exit 2; }
echo "cwd_after_cd=$(pwd)"

# 4. Copy OLD_RUN_DIR verbatim into NEW_RUN_DIR (OLD_RUN_DIR untouched as evidence)
cp -a "${OLD_RUN_DIR}" "${NEW_RUN_DIR}" || { echo "ERROR: copy_old_to_new_failed partial_dir_left=${NEW_RUN_DIR}"; echo "resume_rc=2"; exit 2; }
NEW_SITE_DIR="${NEW_RUN_DIR}/deps_l2s154/site"
if [ ! -d "${NEW_SITE_DIR}" ] || [ ! -f "${NEW_RUN_DIR}/exam/exam_attempts_ledger.jsonl" ]; then
  echo "ERROR: copied_run_dir_incomplete=${NEW_RUN_DIR}"
  echo "resume_rc=2"
  exit 2
fi
echo "copied_old_to_new: ok=True"

# 5. Preflight 0-GPU prep-only into PREFLIGHT_DIR, verify exact match + shared_source_ids==0
CUDA_VISIBLE_DEVICES="" PYTHONPATH="${NEW_SITE_DIR}:${SRC_DIR}:${EDU_REPO}" "${PY_EXE}" -B -m t090_closed_book.stage1_runner \
  --mode prep-only \
  --run-dir "${PREFLIGHT_DIR}" \
  --synth-jsonl "${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl" \
  --t023-jsonl "${BASE}/runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl" \
  --source-pretest-jsonl "${BASE}/runs/t031_stage2_20261128_095549/source_pretest_measured.jsonl" \
  --student-dir "${BASE}/weights/Meta-Llama-3.1-8B-Instruct" \
  --t053-tokenizer-dir "${BASE}/weights/Qwen3.6-27B" \
  --expected-candidate-problems 504 \
  --latex2sympy2-dir "${NEW_SITE_DIR}" \
  --eduardo-repo "${EDU_REPO}" \
  --sample-n 200 \
  --seed 42 \
  --max-seq-len 4096
PREP_RC=$?
if [ "${PREP_RC}" -ne 0 ]; then
  echo "ERROR: preflight_prep_failed_rc=${PREP_RC}"
  echo "resume_rc=${PREP_RC}"
  exit "${PREP_RC}"
fi

CUDA_VISIBLE_DEVICES="" PYTHONPATH="${NEW_SITE_DIR}:${SRC_DIR}:${EDU_REPO}" "${PY_EXE}" -B - \
  "${OLD_SUMMARY}" \
  "${PREFLIGHT_DIR}/prepared/prep_summary.json" \
  "${PREFLIGHT_DIR}/prepared/train_examples_half_A.jsonl" \
  "${PREFLIGHT_DIR}/prepared/train_examples_half_B.jsonl" <<'PY'
import json
import sys
from pathlib import Path

old_p, new_p, ex_a_p, ex_b_p = [Path(x) for x in sys.argv[1:5]]
old_d = json.loads(old_p.read_text(encoding="utf-8"))
new_d = json.loads(new_p.read_text(encoding="utf-8"))
for k in ("selection", "train_half_A", "train_half_B"):
    if new_d.get(k) != old_d.get(k):
        print(f"ERROR: resume_prep_summary_mismatch field={k}")
        raise SystemExit(2)

rows_a = [ln for ln in ex_a_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
rows_b = [ln for ln in ex_b_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
sa = {str(json.loads(ln)["source_id"]) for ln in rows_a}
sb = {str(json.loads(ln)["source_id"]) for ln in rows_b}
shared = len(sa & sb)
if shared != 0 or len(sa) != 100 or len(sb) != 100 or len(rows_a) != 200 or len(rows_b) != 200:
    print(f"ERROR: resume_half_overlap_failed shared={shared} probs_A={len(sa)} probs_B={len(sb)} dlg_A={len(rows_a)} dlg_B={len(rows_b)}")
    raise SystemExit(2)
print(f"resume_prep_match_check: ok=True shared_source_ids={shared} probs_A={len(sa)} probs_B={len(sb)} dlg_A={len(rows_a)} dlg_B={len(rows_b)}")
PY
MATCH_RC=$?
if [ "${MATCH_RC}" -ne 0 ]; then
  echo "resume_rc=${MATCH_RC}"
  exit "${MATCH_RC}"
fi

# 6. 0-GPU real grading self-test + 3-package check
CUDA_VISIBLE_DEVICES="" PYTHONPATH="${NEW_SITE_DIR}:${SRC_DIR}:${EDU_REPO}" "${PY_EXE}" -B - "${NEW_SITE_DIR}" "${ENV_DIR}" "${QWEN4_ENV_DIR}" <<'PY'
import sys
from t090_closed_book.deps_check import check_pinned_grading_deps
from eduardo.utils import grade_math_answer

deps = check_pinned_grading_deps(
    expected_l2s_dir=sys.argv[1],
    forbidden_env_roots=(sys.argv[2], sys.argv[3]),
)
r_ok = grade_math_answer("The answer is \\boxed{4}.", "4")
r_bad = grade_math_answer("The answer is \\boxed{5}.", "4")
r_nobox = grade_math_answer("The answer is 4.", "4")
ok = (
    isinstance(r_ok, dict) and "acc" in r_ok and float(r_ok["acc"]) == 1.0 and int(r_ok.get("incorrect_format", 0)) == 0
    and isinstance(r_bad, dict) and "acc" in r_bad and float(r_bad["acc"]) == 0.0 and int(r_bad.get("incorrect_format", 0)) == 0
    and isinstance(r_nobox, dict) and "acc" in r_nobox and float(r_nobox["acc"]) == 0.0 and int(r_nobox.get("incorrect_format", 0)) == 1
)
print(f"grader_selftest: ok={ok} deps_ok={deps['ok']} right_acc={float(r_ok['acc'])} wrong_acc={float(r_bad['acc'])} nobox_acc={float(r_nobox['acc'])} nobox_inc_fmt={int(r_nobox.get('incorrect_format', -1))}")
if not ok:
    print("ERROR: grader_selftest_failed")
    raise SystemExit(2)
PY
GR_RC=$?
if [ "${GR_RC}" -ne 0 ]; then
  echo "resume_rc=${GR_RC}"
  exit "${GR_RC}"
fi

# 6b. 0-GPU env check under SAME LD_LIBRARY_PATH/PYTHONPATH (vLLM --help, curl, nvidia-smi)
if ! CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${ENV_DIR}/lib" PYTHONPATH="${NEW_SITE_DIR}:${SRC_DIR}:${EDU_REPO}" \
  "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server --help >/dev/null; then
  echo "ERROR: vllm_api_server_help_failed"
  echo "resume_rc=2"
  exit 2
fi
if ! command -v curl >/dev/null 2>&1 || ! curl --version >/dev/null; then
  echo "ERROR: curl_check_failed"
  echo "resume_rc=2"
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null; then
  echo "ERROR: nvidia_smi_check_failed"
  echo "resume_rc=2"
  exit 2
fi
echo "env_selftest: ok=True vllm_help_rc=0 curl_ok=True nvidia_smi_ok=True ld_lib_path=${ENV_DIR}/lib"

# 7. Confirm >= 6 free GPUs
FREE_GPUS=()
mapfile -t BUSY_BUS < <(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader,nounits 2>/dev/null | sed 's/ //g' || true)
while IFS=',' read -r idx bus mem; do
  idx="${idx// /}"; bus="${bus// /}"; mem="${mem// /}"
  [ -z "${idx}" ] && continue
  busy=0
  for b in "${BUSY_BUS[@]:-}"; do
    [ "${b}" = "${bus}" ] && busy=1
  done
  if [ "${busy}" -eq 0 ] && [ "${mem}" -lt 500 ]; then
    FREE_GPUS+=("${idx}")
  fi
done < <(nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv,noheader,nounits)
if [ "${#FREE_GPUS[@]}" -lt 6 ]; then
  echo "ERROR: need 6 free GPUs, found ${#FREE_GPUS[@]} (${FREE_GPUS[*]:-none})"
  echo "resume_rc=3"
  exit 3
fi
echo "gpu_preflight: ok=True free_count=${#FREE_GPUS[@]} free_indices=${FREE_GPUS[*]}"

# Launch with ONLY T090_RUN_DIR=${NEW_RUN_DIR} set (all other settings identical), 2h cap
mkdir -p "${NEW_RUN_DIR}/logs" || { echo "ERROR: mkdir_logs_failed"; echo "resume_rc=2"; exit 2; }
RESUME_LOG="${NEW_RUN_DIR}/logs/stage1_wrapper_resume1.log"
echo "resume_launch_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) limit_sec=7200"
T090_RUN_DIR="${NEW_RUN_DIR}" LD_LIBRARY_PATH="${ENV_DIR}/lib" timeout -s TERM -k 60 7200 bash "${SRC_DIR}/scripts/run_stage1.sh" --confirm-stage1-approved 2>&1 | tee "${RESUME_LOG}"
RUN_RC=${PIPESTATUS[0]}
echo "resume_end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) inner_rc=${RUN_RC}"

SEEN_DONE=0
grep -qx 'status: T090_STAGE1_DONE' "${RESUME_LOG}" && SEEN_DONE=1 || true
echo "seen_t090_stage1_done=${SEEN_DONE}"

"${PY_EXE}" -B - "${NEW_RUN_DIR}/exam/exam_attempts_ledger.jsonl" "${OLD_CALLS}" "${OLD_FAILS}" <<'PY' || true
import json
import sys
from pathlib import Path

lp = Path(sys.argv[1])
old_c, old_f = int(sys.argv[2]), int(sys.argv[3])
tot_c, tot_f = 0, 0
for ln in lp.read_text(encoding="utf-8").splitlines():
    if not ln.strip():
        continue
    ev = json.loads(ln)
    tot_c += int(ev.get("n_attempts", 0))
    tot_f += int(ev.get("n_failed", 0))
print(
    f"cumulative_ledger_after: first_calls={old_c} first_failures={old_f} "
    f"resume_calls={tot_c - old_c} resume_failures={tot_f - old_f} "
    f"total_calls={tot_c} total_failures={tot_f}"
)
PY

echo "---GPU_AFTER---"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true
echo "---QUOTA_AFTER---"
quota -s || true

FINAL_RC="${RUN_RC}"
if [ "${FINAL_RC}" -eq 0 ] && [ "${SEEN_DONE}" -ne 1 ]; then
  echo "ERROR: resume_exited_0_without_T090_STAGE1_DONE"
  FINAL_RC=4
fi
echo "resume_rc=${FINAL_RC}"
exit "${FINAL_RC}"
