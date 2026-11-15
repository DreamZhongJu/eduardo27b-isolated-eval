#!/usr/bin/env bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=/public/home/jhli/bzhang/cu04-v100-student-20261115-v2
python=/public/home/jhli/bzhang/envs/math-transfer-vllm066/bin/python
exec "$python" "$root/slurm_student_orchestrator.py" --run
