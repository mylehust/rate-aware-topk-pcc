#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/rho_partial_citi_gpu_l16
exec 9>results/rho_partial_citi_gpu_l16/evaluation.lock
if ! flock -n 9; then
  echo 'CITIUSP GPU replay is already running.' >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
exec /media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python -u \
  scripts/eval_rho_partial_all_sequences_cpu.py --device cuda --dataset CITIUSP_vox13 \
  --out results/rho_partial_citi_gpu_l16 >> rho_partial_citi_gpu_l16.log 2>&1
