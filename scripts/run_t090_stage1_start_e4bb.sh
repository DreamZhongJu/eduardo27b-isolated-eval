#!/usr/bin/env bash
# T-090 Stage 1 first-run wrapper (pinned to e4bb3b4e05ed8020d98c371b4a54e9936aba9c4d).
# Implements all 6 handoff conditions + shared-problem=0 check + 2h cap + strict done check.
# Does NOT modify t090_closed_book/ or scripts/run_stage1.sh.
# Usage: bash -s -- <reserved_other_gib>   (mandatory non-negative number, e.g. 0 or 1.5)
set -uo pipefail
umask 077

RESERVED_OTHER_GIB="${1:-}"
if [ -z "${RESERVED_OTHER_GIB}" ] || [ "$#" -ne 1 ]; then
  echo "ERROR: usage requires exactly 1 arg: <reserved_other_gib> (non-negative float, e.g. 0)"
  echo "stage1_rc=2"
  exit 2
fi
if ! printf '%s\n' "${RESERVED_OTHER_GIB}" | grep -Eq '^[0-9]+(\.[0-9]+)?$'; then
  echo "ERROR: invalid reserved_other_gib=${RESERVED_OTHER_GIB}"
  echo "stage1_rc=2"
  exit 2
fi

# Condition 2: clear inherited PYTHONPATH, LD_LIBRARY_PATH, ALL T090_*, ALL PRO5000_*, and proxy env vars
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
OLD_BASE_RUN_DIR="${BASE}/runs/t090_closed_book_v1"
OLD_SITE_DIR="${OLD_BASE_RUN_DIR}/deps_l2s154/site"
BASE_SUMMARY="${OLD_BASE_RUN_DIR}/prepared/prep_summary.json"
RUN_DIR="${BASE}/runs/t090_closed_book_v2"
SITE_DIR="${RUN_DIR}/deps_l2s154/site"
SRC_DIR="${BASE}/runs/t090_stage1_v2_src_e4bb3b4e"
PREFLIGHT_DIR="${BASE}/runs/t090_stage1_v2_preflight_e4bb3b4e"
EDU_REPO="${BASE}/source/EduardoRL"
STAGE1_LOG="${RUN_DIR}/logs/stage1_wrapper_first.log"

echo "stage1_mode=first"
echo "commit=${COMMIT}"
echo "old_base_run_dir=${OLD_BASE_RUN_DIR}"
echo "run_dir=${RUN_DIR}"
echo "src_dir=${SRC_DIR}"
echo "preflight_dir=${PREFLIGHT_DIR}"
echo "reserved_other_gib=${RESERVED_OTHER_GIB}"

# Condition 3: quota net free >= 2.0 GiB (soft limit - used - reserved_other_gib)
Q="$(quota -s 2>&1)"
QRC=$?
printf '%s\n' "${Q}"
if [ "${QRC}" -ne 0 ]; then
  echo "ERROR: quota_rc=${QRC}"
  echo "stage1_rc=2"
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
' || { echo "stage1_rc=2"; exit 2; }

# Pre-checks on existing stage-0 outputs (OLD_BASE_RUN_DIR stays untouched)
if [ ! -d "${OLD_SITE_DIR}" ]; then
  echo "ERROR: isolated_site_missing=${OLD_SITE_DIR}"
  echo "stage1_rc=2"
  exit 2
fi
if [ ! -s "${BASE_SUMMARY}" ]; then
  echo "ERROR: baseline_prep_summary_missing=${BASE_SUMMARY}"
  echo "stage1_rc=2"
  exit 2
fi
if [ ! -s "${EDU_REPO}/eduardo/configs/prompts/student_prompt.txt" ]; then
  echo "ERROR: student_prompt_missing=${EDU_REPO}/eduardo/configs/prompts/student_prompt.txt"
  echo "stage1_rc=2"
  exit 2
fi
if [ -e "${RUN_DIR}" ]; then
  echo "ERROR: run_dir_already_exists=${RUN_DIR}"
  echo "stage1_rc=2"
  exit 2
fi
if [ -e "${SRC_DIR}" ]; then
  echo "ERROR: src_dir_already_exists=${SRC_DIR}"
  echo "stage1_rc=2"
  exit 2
fi
if [ -e "${PREFLIGHT_DIR}" ]; then
  echo "ERROR: preflight_dir_already_exists=${PREFLIGHT_DIR}"
  echo "stage1_rc=2"
  exit 2
fi

# Copy ONLY the isolated grading site into fresh RUN_DIR (OLD_BASE_RUN_DIR untouched; ep1 re-trains fresh)
mkdir -p "${RUN_DIR}/deps_l2s154" || { echo "ERROR: mkdir_run_deps_failed=${RUN_DIR}"; echo "stage1_rc=2"; exit 2; }
cp -a "${OLD_SITE_DIR}" "${SITE_DIR}" || { echo "ERROR: copy_site_failed=${SITE_DIR}"; echo "stage1_rc=2"; exit 2; }
echo "copied_grading_site: ok=True from=${OLD_SITE_DIR} to=${SITE_DIR}"

# Condition 1: download pinned e4bb3b4e into fresh SRC_DIR and cd into it
mkdir -p "${SRC_DIR}" || { echo "ERROR: mkdir_src_failed=${SRC_DIR}"; echo "stage1_rc=2"; exit 2; }
if ! curl -fsSL --retry 3 --connect-timeout 15 --max-time 120 \
  "https://gh-proxy.org/https://github.com/DreamZhongJu/eduardo27b-isolated-eval/archive/${COMMIT}.tar.gz" \
  | tar -xzf - --strip-components=1 -C "${SRC_DIR}"; then
  echo "ERROR: download_or_extract_failed partial_dir_left=${SRC_DIR}"
  echo "stage1_rc=2"
  exit 2
fi
if [ ! -f "${SRC_DIR}/scripts/run_stage1.sh" ] || [ ! -f "${SRC_DIR}/t090_closed_book/stage1_runner.py" ]; then
  echo "ERROR: extracted_files_missing partial_dir_left=${SRC_DIR}"
  echo "stage1_rc=2"
  exit 2
fi
printf '%s\n' "${COMMIT}" > "${SRC_DIR}/.t090_commit" || { echo "ERROR: write_commit_marker_failed"; echo "stage1_rc=2"; exit 2; }
cd "${SRC_DIR}" || { echo "ERROR: cd_src_failed=${SRC_DIR}"; echo "stage1_rc=2"; exit 2; }
echo "cwd_after_cd=$(pwd)"

# Condition 4: run 0-GPU prep-only in isolated PREFLIGHT_DIR and match baseline receipt item-by-item
CUDA_VISIBLE_DEVICES="" PYTHONPATH="${SITE_DIR}:${SRC_DIR}:${EDU_REPO}" "${PY_EXE}" -B -m t090_closed_book.stage1_runner \
  --mode prep-only \
  --run-dir "${PREFLIGHT_DIR}" \
  --synth-jsonl "${BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl" \
  --t023-jsonl "${BASE}/runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl" \
  --source-pretest-jsonl "${BASE}/runs/t031_stage2_20261128_095549/source_pretest_measured.jsonl" \
  --student-dir "${BASE}/weights/Meta-Llama-3.1-8B-Instruct" \
  --t053-tokenizer-dir "${BASE}/weights/Qwen3.6-27B" \
  --expected-candidate-problems 504 \
  --latex2sympy2-dir "${SITE_DIR}" \
  --eduardo-repo "${EDU_REPO}" \
  --sample-n 200 \
  --seed 42 \
  --max-seq-len 4096
PREP_RC=$?
if [ "${PREP_RC}" -ne 0 ]; then
  echo "ERROR: preflight_prep_failed_rc=${PREP_RC}"
  echo "stage1_rc=${PREP_RC}"
  exit "${PREP_RC}"
fi

# Compare prep_summary.json against baseline + dual-review table, AND check shared_source_ids==0 + turn histograms
CUDA_VISIBLE_DEVICES="" PYTHONPATH="${SITE_DIR}:${SRC_DIR}:${EDU_REPO}" "${PY_EXE}" -B - \
  "${BASE_SUMMARY}" \
  "${PREFLIGHT_DIR}/prepared/prep_summary.json" \
  "${PREFLIGHT_DIR}/prepared/train_examples_half_A.jsonl" \
  "${PREFLIGHT_DIR}/prepared/train_examples_half_B.jsonl" <<'PY'
import collections
import json
import sys
from pathlib import Path

base_p, new_p, ex_a_p, ex_b_p = [Path(x) for x in sys.argv[1:5]]
base_d = json.loads(base_p.read_text(encoding="utf-8"))
new_d = json.loads(new_p.read_text(encoding="utf-8"))

# 1. Exact equality against baseline t090-20261229-232755 (ignore only binding_path)
for k in ("selection", "train_half_A", "train_half_B"):
    if new_d.get(k) != base_d.get(k):
        print(f"ERROR: prep_summary_mismatch field={k}")
        raise SystemExit(2)

# 2. Explicit dual-review table assertions (Audit T-090 Stage 0 Section 1 lines 216-230)
s = new_d["selection"]
coll = s["candidate_orig_collision_stats"]
ps = s["post_split_check"]
hbh = s["hw_by_half"]
checks = [
    ("t053_seg_ge2_problems", s["t053_seg_ge2_problems"], 505),
    ("t053_turn_clean_candidate_problems", s["t053_turn_clean_candidate_problems"], 504),
    ("t053_turn_failed_problems_count", s["t053_turn_failed_problems_count"], 1),
    ("dropped_union_all_total", coll.get("dropped_union_all_total", 0), 24),
    ("dropped_union_author_total", coll.get("dropped_union_author_total", 0), 21),
    ("dropped_union_self_total", coll.get("dropped_union_self_total", 0), 3),
    ("hit_own_all_total", coll.get("hit_own_all_total", 0), 24),
    ("hit_other_all_total", coll.get("hit_other_all_total", 0), 0),
    ("hit_both_all_total", coll.get("hit_both_all_total", 0), 0),
    ("problems_emptied_by_collision_drop", s["problems_emptied_by_collision_drop"], 0),
    ("backfilled_vs_old_sample_count", s["backfilled_vs_old_sample_count"], 1),
    ("half_a_problems", s["half_a_problems"], 100),
    ("half_b_problems", s["half_b_problems"], 100),
    ("post_split_ok", ps["ok"], True),
    ("orig_vs_orig_cross_half", ps["orig_vs_orig_cross_half"], 0),
    ("hw_vs_all_selected_orig", ps["hw_vs_all_selected_orig"], 0),
    ("hw_total", s["hw_total"], 358),
    ("hw_self_total", s["hw_self_total"], 197),
    ("hw_author_total", s["hw_author_total"], 161),
    ("half_A_probs_with_self", hbh["A"]["probs_with_self"], 98),
    ("half_B_probs_with_self", hbh["B"]["probs_with_self"], 99),
    ("orig_total", s["orig_total"], 200),
    ("orig_pre_ge90", s["orig_pre_ge90"], 7),
    ("hw_pre_ge90_total", s["hw_pre_ge90_total"], 28),
    ("hw_pre_ge90_self", s["hw_pre_ge90_self"], 21),
    ("hw_pre_ge90_author", s["hw_pre_ge90_author"], 7),
    ("official_exam_calls_7models_k16", s["official_exam_calls_7models_k16"], 62496),
]
for name, got, exp in checks:
    if got != exp:
        print(f"ERROR: receipt_value_mismatch {name}: got={got!r} exp={exp!r}")
        raise SystemExit(2)
if int(ps.get("min_hw_per_problem", 0)) < 1:
    print(f"ERROR: min_hw_per_problem_lt_1: {ps.get('min_hw_per_problem')!r}")
    raise SystemExit(2)
half_max_lens = []
for h in ("A", "B"):
    hm = new_d[f"train_half_{h}"]
    ts = hm["token_length_stats"]
    if hm["n_examples"] != 200 or hm["n_unique_problems"] != 100:
        print(f"ERROR: half_{h}_counts_mismatch: n_examples={hm['n_examples']} n_unique={hm['n_unique_problems']}")
        raise SystemExit(2)
    if ts.get("checked") is not True or ts.get("over_max_seq_len") != 0:
        print(f"ERROR: half_{h}_tok_check_mismatch: checked={ts.get('checked')} over={ts.get('over_max_seq_len')}")
        raise SystemExit(2)
    half_max_lens.append(int(ts["max"]))
if max(half_max_lens) != 3366:
    print(f"ERROR: overall_max_tokens_mismatch: got={max(half_max_lens)} halves={half_max_lens} exp=3366")
    raise SystemExit(2)
print(f"prep_match_check: ok=True matched_baseline=True checks=27 half_max_tokens={half_max_lens}")

# 3. Shared problem count == 0 + turn-count distributions ONLY (ZERO source_ids or plaintext!)
def load_meta(p: Path):
    sids = set()
    n_rows = 0
    h_stu = collections.Counter()
    h_loss = collections.Counter()
    h_tea = collections.Counter()
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        n_rows += 1
        sids.add(str(r["source_id"]))
        st = r.get("stats") or {}
        h_stu[int(st.get("student_turns_kept", 0))] += 1
        h_loss[int(st.get("student_loss_turns", 0))] += 1
        h_tea[int(st.get("teacher_turns_kept", 0))] += 1
    return sids, n_rows, dict(sorted(h_stu.items())), dict(sorted(h_loss.items())), dict(sorted(h_tea.items()))

sa, na, h_sa, h_la, h_ta = load_meta(ex_a_p)
sb, nb, h_sb, h_lb, h_tb = load_meta(ex_b_p)
shared = len(sa & sb)
if shared != 0 or len(sa) != 100 or len(sb) != 100 or na != 200 or nb != 200:
    print(f"ERROR: half_overlap_check_failed shared={shared} probs_A={len(sa)} probs_B={len(sb)} dlg_A={na} dlg_B={nb}")
    raise SystemExit(2)
print(f"half_overlap_check: ok=True shared_source_ids={shared} probs_A={len(sa)} probs_B={len(sb)} dialogues_A={na} dialogues_B={nb}")
print(f"turn_hist_A: student_kept={json.dumps(h_sa)} student_loss={json.dumps(h_la)} teacher_kept={json.dumps(h_ta)}")
print(f"turn_hist_B: student_kept={json.dumps(h_sb)} student_loss={json.dumps(h_lb)} teacher_kept={json.dumps(h_tb)}")
PY
MATCH_RC=$?
if [ "${MATCH_RC}" -ne 0 ]; then
  echo "stage1_rc=${MATCH_RC}"
  exit "${MATCH_RC}"
fi

# Condition 5: 0-GPU real grading self-test (3 synthetic arithmetic cases + 3-package check)
CUDA_VISIBLE_DEVICES="" PYTHONPATH="${SITE_DIR}:${SRC_DIR}:${EDU_REPO}" "${PY_EXE}" -B - "${SITE_DIR}" "${ENV_DIR}" "${QWEN4_ENV_DIR}" <<'PY'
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
for tag, res in (("right", r_ok), ("wrong", r_bad), ("nobox", r_nobox)):
    if not isinstance(res, dict) or "acc" not in res:
        print(f"ERROR: grader_selftest_bad_schema case={tag}")
        raise SystemExit(2)
ok = (
    float(r_ok["acc"]) == 1.0
    and int(r_ok.get("incorrect_format", 0)) == 0
    and float(r_bad["acc"]) == 0.0
    and int(r_bad.get("incorrect_format", 0)) == 0
    and float(r_nobox["acc"]) == 0.0
    and int(r_nobox.get("incorrect_format", 0)) == 1
)
print(
    f"grader_selftest: ok={ok} deps_ok={deps['ok']} "
    f"right_acc={float(r_ok['acc'])} wrong_acc={float(r_bad['acc'])} "
    f"nobox_acc={float(r_nobox['acc'])} nobox_inc_fmt={int(r_nobox.get('incorrect_format', -1))}"
)
if not ok:
    print("ERROR: grader_selftest_failed")
    raise SystemExit(2)
PY
GR_RC=$?
if [ "${GR_RC}" -ne 0 ]; then
  echo "stage1_rc=${GR_RC}"
  exit "${GR_RC}"
fi

# Condition 5b: 0-GPU env check under SAME LD_LIBRARY_PATH/PYTHONPATH (vLLM --help, curl, nvidia-smi)
if ! CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${ENV_DIR}/lib" PYTHONPATH="${SITE_DIR}:${SRC_DIR}:${EDU_REPO}" \
  "${PY_EXE}" -B -m vllm.entrypoints.openai.api_server --help >/dev/null; then
  echo "ERROR: vllm_api_server_help_failed"
  echo "stage1_rc=2"
  exit 2
fi
if ! command -v curl >/dev/null 2>&1 || ! curl --version >/dev/null; then
  echo "ERROR: curl_check_failed"
  echo "stage1_rc=2"
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null; then
  echo "ERROR: nvidia_smi_check_failed"
  echo "stage1_rc=2"
  exit 2
fi
echo "env_selftest: ok=True vllm_help_rc=0 curl_ok=True nvidia_smi_ok=True ld_lib_path=${ENV_DIR}/lib"

# Condition 6: confirm >= 6 free GPUs (< 500 MiB and no compute processes)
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
  echo "stage1_rc=3"
  exit 3
fi
echo "gpu_preflight: ok=True free_count=${#FREE_GPUS[@]} free_indices=${FREE_GPUS[*]}"

# Launch Stage 1 with 2-hour wall-clock limit (7200s); T090_* are all unset
mkdir -p "${RUN_DIR}/logs" || { echo "ERROR: mkdir_logs_failed"; echo "stage1_rc=2"; exit 2; }
if [ -e "${STAGE1_LOG}" ]; then
  echo "ERROR: stage1_log_already_exists=${STAGE1_LOG}"
  echo "stage1_rc=2"
  exit 2
fi
echo "stage1_launch_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) limit_sec=7200"
T090_RUN_DIR="${RUN_DIR}" LD_LIBRARY_PATH="${ENV_DIR}/lib" timeout -s TERM -k 60 7200 bash "${SRC_DIR}/scripts/run_stage1.sh" --confirm-stage1-approved 2>&1 | tee "${STAGE1_LOG}"
RUN_RC=${PIPESTATUS[0]}
echo "stage1_end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) inner_rc=${RUN_RC}"

SEEN_SMOKE=0
SEEN_DONE=0
grep -qx 'status: T090_SMOKE_VERIFY_OK' "${STAGE1_LOG}" && SEEN_SMOKE=1 || true
grep -qx 'status: T090_STAGE1_DONE' "${STAGE1_LOG}" && SEEN_DONE=1 || true
echo "seen_t090_smoke_verify_ok=${SEEN_SMOKE}"
echo "seen_t090_stage1_done=${SEEN_DONE}"

echo "---GPU_AFTER---"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || true
echo "---QUOTA_AFTER---"
quota -s || true

FINAL_RC="${RUN_RC}"
if [ "${FINAL_RC}" -eq 0 ] && [ "${SEEN_DONE}" -ne 1 ]; then
  echo "ERROR: run_stage1_exited_0_without_T090_STAGE1_DONE"
  FINAL_RC=4
fi
echo "stage1_rc=${FINAL_RC}"
exit "${FINAL_RC}"
