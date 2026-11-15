#!/usr/bin/env bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=/public/home/gdzhou/bzhang/cu04-v100-student-20261115-v3
python=/public/home/gdzhou/bzhang/math-transfer/envs/math-transfer-vllm066/bin/python
exec "$python" "$root/slurm_student_orchestrator.py" --run
