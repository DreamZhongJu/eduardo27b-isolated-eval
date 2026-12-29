#!/usr/bin/env bash
# T-090 Stage 0 zero-GPU prep-only wrapper (pinned to f885e246ea9ee073840ec4b53ff6ff1dd29b9448).
# Calls stage1_runner --mode prep-only directly (no run_stage1.sh, no --skip-*, no T090_* overrides).
# Pure ASCII, no delete/move/privilege/process-signal/decode/upload. Never prints plaintext files.
set -uo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
unset PYTHONPATH
for v in $(compgen -e T090_ || true); do unset "$v"; done
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true

COMMIT="f885e246ea9ee073840ec4b53ff6ff1dd29b9448"
BASE="/data/users/zhujie/bzhang/a_group_pro5000"
ENV_DIR="${BASE}/envs/pro5000-fast"
PY_EXE="${ENV_DIR}/bin/python"
RUN_DIR="${BASE}/runs/t090_closed_book_v1"
SITE_DIR="${RUN_DIR}/deps_l2s154/site"
SRC_DIR="${RUN_DIR}/src_f885e246"
EDU_REPO="${BASE}/source/EduardoRL"

echo "commit=${COMMIT}"
Q="$(quota -s 2>&1)"
QRC=$?
printf '%s\n' "${Q}"
if [ "${QRC}" -ne 0 ]; then
  echo "ERROR: quota_rc=${QRC}"
  echo "prep_rc=2"
  exit 2
fi

printf '%s\n' "${Q}" | awk '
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
  printf "quota_check: fs=%s used_gib=%.3f soft_gib=%.3f free_soft_gib=%.3f\n", fs, used, soft, free
  if (free < 1.0) {
    print "ERROR: quota_free_below_1gib"
    exit 2
  }
}
' || { echo "prep_rc=2"; exit 2; }

if [ ! -d "${SRC_DIR}" ] || [ ! -f "${SRC_DIR}/.t090_commit" ] || [ "$(cat "${SRC_DIR}/.t090_commit")" != "${COMMIT}" ]; then
  echo "ERROR: src_missing_or_commit_mismatch=${SRC_DIR}"
  echo "prep_rc=2"
  exit 2
fi
if [ ! -d "${SITE_DIR}" ]; then
  echo "ERROR: isolated_site_missing=${SITE_DIR}"
  echo "prep_rc=2"
  exit 2
fi
if [ ! -s "${EDU_REPO}/eduardo/configs/prompts/student_prompt.txt" ]; then
  echo "ERROR: student_prompt_missing=${EDU_REPO}/eduardo/configs/prompts/student_prompt.txt"
  echo "prep_rc=2"
  exit 2
fi

PYTHONPATH="${SITE_DIR}:${SRC_DIR}:${EDU_REPO}" "${PY_EXE}" -B -m t090_closed_book.stage1_runner \
  --mode prep-only \
  --run-dir "${RUN_DIR}" \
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
  echo "ERROR: prep_failed_rc=${PREP_RC}"
  echo "prep_rc=${PREP_RC}"
  exit "${PREP_RC}"
fi

echo "---PREP_SUMMARY_JSON---"
cat "${RUN_DIR}/prepared/prep_summary.json" || { echo "ERROR: read_prep_summary_failed"; echo "prep_rc=2"; exit 2; }
echo "---QUOTA_AFTER---"
quota -s || { echo "ERROR: quota_after_rc=$?"; echo "prep_rc=2"; exit 2; }
echo "prep_rc=0"
