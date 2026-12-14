#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/rho_model_families_l16
exec 9>results/rho_model_families_l16/evaluation.lock
flock -n 9
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=''
export MPLCONFIGDIR=/tmp/rho_model_families_matplotlib
/media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python -u scripts/eval_rho_model_families_l16.py >> results/rho_model_families_l16/run.log 2>&1
/media/aguarda/roivfc/miniconda3/bin/python3 -u scripts/report_rho_model_families_l16.py >> results/rho_model_families_l16/run.log 2>&1
