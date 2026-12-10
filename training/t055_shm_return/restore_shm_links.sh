#!/usr/bin/env bash
set -euo pipefail

# T-055 Reboot Recovery Script (replaces T-043 cache offload repair command).
# Idempotently recreates /dev/shm/zhujie_a_group/ and the 9 compatibility symlinks
# pointing to persistent /data targets after a Pro 5000 reboot.
# NEVER deletes any files or directories; refuses to overwrite non-matching paths.

umask 077

SHM_GROUP="${T055_SHM_GROUP:-/dev/shm/zhujie_a_group}"
DATA_BASE="${T055_DATA_BASE:-/data/users/zhujie/bzhang/a_group_pro5000}"

if [[ -L "${SHM_GROUP}" ]]; then
  echo "ERROR: SHM_GROUP is a symlink: ${SHM_GROUP}" >&2
  exit 2
fi
mkdir -p "${SHM_GROUP}"
chmod 700 "${SHM_GROUP}"

ITEMS=(
  "Qwen3.6-27B:weights/Qwen3.6-27B"
  "t026_archive:shm_archive/t026_archive"
  "t035_ckpt:shm_archive/t035_ckpt"
  "t036_a2_lora:shm_archive/t036_a2_lora"
  "t036_ra_lora:shm_archive/t036_ra_lora"
  "t052_work:shm_archive/t052_work"
  "Qwen4-35B-A3B:weights/Qwen4-35B-A3B"
  "Eduardo-27b-3bbf17e:weights/Eduardo-27b-3bbf17e"
  "Meta-Llama-3.1-8B-Instruct:weights/Meta-Llama-3.1-8B-Instruct"
)

CREATED=0
SKIPPED=0
FAILURES=0

for entry in "${ITEMS[@]}"; do
  NAME="${entry%%:*}"
  REL="${entry#*:}"
  TARGET="${DATA_BASE}/${REL}"
  LINK="${SHM_GROUP}/${NAME}"

  if [[ ! -d "${TARGET}" || -L "${TARGET}" ]]; then
    echo "[FAIL] ${NAME}: persistent /data target missing or symlink: ${TARGET}" >&2
    FAILURES=$((FAILURES + 1))
    continue
  fi

  if [[ -L "${LINK}" ]]; then
    CUR="$(readlink "${LINK}")"
    if [[ "${CUR%/}" == "${TARGET%/}" ]]; then
      echo "[SKIP] ${NAME}: already linked ${LINK} -> ${TARGET}"
      SKIPPED=$((SKIPPED + 1))
    else
      echo "[FAIL] ${NAME}: symlink points elsewhere: ${LINK} -> ${CUR} (expected ${TARGET})" >&2
      FAILURES=$((FAILURES + 1))
    fi
  elif [[ -e "${LINK}" ]]; then
    echo "[FAIL] ${NAME}: non-symlink path exists (refusing to overwrite): ${LINK}" >&2
    FAILURES=$((FAILURES + 1))
  else
    ln -s "${TARGET}" "${LINK}"
    echo "[CREATED] ${NAME}: ${LINK} -> ${TARGET}"
    CREATED=$((CREATED + 1))
  fi
done

if [[ "${FAILURES}" -gt 0 ]]; then
  echo "status: RESTORE_LINKS_FAILED"
  echo "rc: 2"
  echo "created: ${CREATED}"
  echo "skipped: ${SKIPPED}"
  echo "failures: ${FAILURES}"
  exit 2
fi

echo "status: RESTORE_LINKS_OK"
echo "rc: 0"
echo "created: ${CREATED}"
echo "skipped: ${SKIPPED}"
echo "failures: 0"
exit 0
