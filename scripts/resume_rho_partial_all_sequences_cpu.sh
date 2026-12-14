#!/usr/bin/env bash
# Single-writer CPU replay launcher; safe to run under nohup or tmux.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/rho_partial_all_sequences_cpu_l16
exec 9>results/rho_partial_all_sequences_cpu_l16/evaluation.lock
if ! flock -n 9; then
  echo 'CPU evaluation already running; refusing a second writer.' >&2
  exit 1
fi
echo "$$" > results/rho_partial_all_sequences_cpu_l16/evaluation.pid
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
exec /media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python -u \
  scripts/eval_rho_partial_all_sequences_cpu.py
