#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
RHO_DEV_PYTHON=/media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python
RHO_DEV_OUT=results/topk_block_dataset_l16_development_v3
mkdir -p "$RHO_DEV_OUT"
exec 9>"$RHO_DEV_OUT/run.lock"
flock -n 9 || { echo 'Another development-v3 run is active'; exit 1; }
trap 'printf "FAILED: inspect rho_l16_development_v3.log\n" > "$RHO_DEV_OUT/STATUS.txt"' ERR
printf 'SMOKE_TEST: six development sequences, frozen payloads\n' > "$RHO_DEV_OUT/STATUS.txt"
"$RHO_DEV_PYTHON" -u scripts/collect_rho_l16_development_v3.py --limit-per-sequence-rate 1
printf 'COLLECTING: 43,375 labels, directional curves and candidate caches; resumable\n' > "$RHO_DEV_OUT/STATUS.txt"
"$RHO_DEV_PYTHON" -u scripts/collect_rho_l16_development_v3.py
printf 'VALIDATING: six-sequence LOSO, weighting and feature ablations, exact block D1\n' > "$RHO_DEV_OUT/STATUS.txt"
"$RHO_DEV_PYTHON" -u scripts/validate_rho_l16_development_v3.py
printf 'COMPLETE: offline validation and experimental all-six bundle; codec evaluation pending\n' > "$RHO_DEV_OUT/STATUS.txt"
