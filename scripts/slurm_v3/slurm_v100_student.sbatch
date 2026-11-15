#!/usr/bin/env bash
#SBATCH -J math-student-2v100
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gres=gpu:TeslaV100-SXM2-32GB:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH -o /public/home/gdzhou/bzhang/cu04-v100-student-20261115-v3/slurm-%j.log
set -euo pipefail
umask 077
root=/public/home/gdzhou/bzhang/cu04-v100-student-20261115-v3
exec bash "$root/start-services.sh"
