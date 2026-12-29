#!/usr/bin/env bash
# T-090 Stage 0 zero-GPU isolated installer wrapper (pinned to f885e246ea9ee073840ec4b53ff6ff1dd29b9448).
# Pure ASCII, no delete/move/privilege/process-signal/decode/upload. Stops if target dir exists.
set -uo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=""
export PIP_USER=0
export PIP_NO_CACHE_DIR=1
unset PYTHONPATH PRO5000_BASE PRO5000_ENV_DIR PRO5000_QWEN4_ENV_DIR PRO5000_PY
for v in $(compgen -e T090_ || true); do unset "$v"; done

COMMIT="f885e246ea9ee073840ec4b53ff6ff1dd29b9448"
BASE="/data/users/zhujie/bzhang/a_group_pro5000"
ENV_DIR="${BASE}/envs/pro5000-fast"
PY_EXE="${ENV_DIR}/bin/python"
RUN_DIR="${BASE}/runs/t090_closed_book_v1"
SITE_DIR="${RUN_DIR}/deps_l2s154/site"
SRC_DIR="${RUN_DIR}/src_f885e246"

echo "commit=${COMMIT}"
Q="$(quota -s 2>&1)"
QRC=$?
printf '%s\n' "${Q}"
if [ "${QRC}" -ne 0 ]; then
  echo "ERROR: quota_rc=${QRC}"
  echo "install_rc=2"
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
' || { echo "install_rc=2"; exit 2; }

if [ -e "${SITE_DIR}" ]; then
  echo "ERROR: site_dir_already_exists=${SITE_DIR}"
  echo "install_rc=2"
  exit 2
fi
if [ -e "${SRC_DIR}" ]; then
  echo "ERROR: src_dir_already_exists=${SRC_DIR}"
  echo "install_rc=2"
  exit 2
fi

mkdir -p "${SRC_DIR}" || { echo "ERROR: mkdir_src_failed=${SRC_DIR}"; echo "install_rc=2"; exit 2; }
if ! curl -fsSL --retry 3 --connect-timeout 15 --max-time 120 \
  "https://gh-proxy.org/https://github.com/DreamZhongJu/eduardo27b-isolated-eval/archive/${COMMIT}.tar.gz" \
  | tar -xzf - --strip-components=1 -C "${SRC_DIR}"; then
  echo "ERROR: download_or_extract_failed partial_dir_left=${SRC_DIR}"
  echo "install_rc=2"
  exit 2
fi

if [ ! -f "${SRC_DIR}/scripts/install_l2s154_isolated.sh" ] || [ ! -f "${SRC_DIR}/t090_closed_book/stage1_runner.py" ]; then
  echo "ERROR: extracted_files_missing partial_dir_left=${SRC_DIR}"
  echo "install_rc=2"
  exit 2
fi
printf '%s\n' "${COMMIT}" > "${SRC_DIR}/.t090_commit" || { echo "ERROR: write_commit_marker_failed"; echo "install_rc=2"; exit 2; }

bash "${SRC_DIR}/scripts/install_l2s154_isolated.sh" --confirm-install
INST_RC=$?
if [ "${INST_RC}" -ne 0 ]; then
  echo "ERROR: install_script_rc=${INST_RC}"
  echo "install_rc=${INST_RC}"
  exit "${INST_RC}"
fi

PYTHONPATH="${SITE_DIR}:${SRC_DIR}" "${PY_EXE}" -B - "${SITE_DIR}" "${ENV_DIR}" <<'PY'
import importlib
import importlib.metadata as md
import os
import sys

site_real = os.path.realpath(sys.argv[1])
env_real = os.path.realpath(sys.argv[2])
checks = [
    ("math-verify", "math_verify", "0.8.0", env_real),
    ("latex2sympy2-extended", "latex2sympy2_extended", "1.10.2", env_real),
    ("latex2sympy2", "latex2sympy2", "1.5.4", site_real),
]
bad = []
for dist, mod_name, exp_ver, exp_root in checks:
    av = str(md.version(dist))
    mf = os.path.realpath(getattr(importlib.import_module(mod_name), "__file__", "") or "")
    in_root = bool(mf) and (mf == exp_root or mf.startswith(exp_root.rstrip(os.sep) + os.sep))
    print(f"pkg_check: name={dist} version={av} expected={exp_ver} in_root={in_root} from={mf}")
    if av != exp_ver or not in_root:
        bad.append(dist)
if bad:
    print(f"ERROR: bad_packages={bad}")
    raise SystemExit(2)
PY
CHK_RC=$?
if [ "${CHK_RC}" -ne 0 ]; then
  echo "install_rc=${CHK_RC}"
  exit "${CHK_RC}"
fi

echo "QUOTA_AFTER:"
quota -s || { echo "ERROR: quota_after_rc=$?"; echo "install_rc=2"; exit 2; }
echo "install_rc=0"
