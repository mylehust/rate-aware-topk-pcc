#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
HGB_CODEC_PYTHON=/media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python
"$HGB_CODEC_PYTHON" -u scripts/run_rho_l16_hgb_codec.py \
  --dataset Thaidancer_viewdep_vox12 --rate 3 --rate 4
"$HGB_CODEC_PYTHON" -u scripts/run_rho_l16_hgb_codec.py
