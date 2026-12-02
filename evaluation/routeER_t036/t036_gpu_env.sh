# Sourced by run_t036_a2_2.sh / run_t036_a2_3.sh: the same environment as T-038's run_headroom_test.sh, then the
# shared preflight (kit sums, GPUs, free space, unit tests, T-035 must be finished).
umask 077
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy CUDA_VISIBLE_DEVICES GEMINI_API_KEY || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="${ENV_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${T038_KIT}:${T038_KIT}/training/a_group_pro5000:${BASE}/source/EduardoRL"
export TMPDIR="${BASE}/tmp" HF_HOME="${BASE}/cache/hf" TRITON_CACHE_DIR="${BASE}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${BASE}/cache/inductor" VLLM_CACHE_ROOT="${BASE}/cache/vllm" XDG_CACHE_HOME="${BASE}/cache/xdg"
mkdir -p "${RUN_DIR}" "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}"
echo $$ > "${RUN_DIR}/run.pid"

echo "[preflight] kit=${HERE_DIR} sha256sums_ok=$(cd "${HERE_DIR}" && sha256sum -c --quiet SHA256SUMS >/dev/null 2>&1 && echo yes || echo NO) t038_kit=${T038_KIT}"
echo "[preflight] gpus: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';')"
echo "[preflight] shm_free_gb=$(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9) data_free_gb=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9)"
UT="$(cd "${HERE_DIR}" && "${PY_BIN}" -B -m unittest test_t036 2>&1 | tail -n 3 | tr '\n' ' ')"
echo "[preflight] unittests: ${UT}"
case "${UT}" in
  *OK*) ;;
  *) echo "status: T036_UNITTEST_FAILED"; echo "rc: 1"; echo "calls: 0"; echo "failures: 1"; exit 1 ;;
esac
if pgrep -f "stage4_routea2_formal" >/dev/null 2>&1; then
  echo "status: T036_T035_STILL_RUNNING"; echo "rc: 2"; echo "calls: 0"; echo "failures: 0"; exit 2
fi
