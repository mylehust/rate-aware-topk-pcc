#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
exec /media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python -u \
  scripts/run_rho_partial_train_codec.py "$@" >> rho_partial_train_codec_l16.log 2>&1
