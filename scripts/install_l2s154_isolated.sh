#!/usr/bin/env bash
# T-090 isolated latex2sympy2==1.5.4 installer (PREPARED ONLY — DO NOT RUN until approved!).
# Installs strictly into a dedicated directory outside pro5000-fast and vllm-qwen4.
set -euo pipefail

if [[ "${1:-}" != "--confirm-install" ]]; then
  echo "ERROR: Pass --confirm-install only after reviewer approval to install on Pro 5000." >&2
  exit 3
fi

BASE="${PRO5000_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"
ENV_DIR="${PRO5000_ENV_DIR:-${BASE}/envs/pro5000-fast}"
QWEN4_ENV_DIR="${PRO5000_QWEN4_ENV_DIR:-${BASE}/envs/vllm-qwen4}"
PY_EXE="${PRO5000_PY:-${ENV_DIR}/bin/python}"
RUN_DIR="${T090_RUN_DIR:-${BASE}/runs/t090_closed_book_v1}"
SITE_DIR="${T090_L2S154_DIR:-${RUN_DIR}/deps_l2s154/site}"
INDEX_URL="${T090_PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "${SITE_DIR}"
SITE_REAL="$(realpath -e -- "${SITE_DIR}")"
for env_root in "${ENV_DIR}" "${QWEN4_ENV_DIR}"; do
  if [[ -e "${env_root}" ]]; then
    er="$(realpath -e -- "${env_root}")"
    if [[ "${SITE_REAL}" == "${er}" || "${SITE_REAL}" == "${er}/"* ]]; then
      echo "ERROR: site dir ${SITE_REAL} overlaps ${er}" >&2
      exit 2
    fi
  fi
done

"${PY_EXE}" -B -m pip install \
  --target "${SITE_REAL}" \
  --no-deps \
  --index-url "${INDEX_URL}" \
  "latex2sympy2==1.5.4"

PYTHONPATH="${SITE_REAL}:${CODE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  CUDA_VISIBLE_DEVICES="" "${PY_EXE}" -B - "${SITE_REAL}" "${ENV_DIR}" "${QWEN4_ENV_DIR}" <<'PY'
import sys
from t090_closed_book.deps_check import check_pinned_grading_deps
res = check_pinned_grading_deps(
    expected_l2s_dir=sys.argv[1],
    forbidden_env_roots=(sys.argv[2], sys.argv[3]),
)
for k, v in sorted(res["packages"].items()):
    print(f"pkg_{k.replace('-', '_')}: {v['actual_version']} from={v['import_file']}")
print("status: T090_L2S154_INSTALL_OK")
print("rc: 0")
PY
