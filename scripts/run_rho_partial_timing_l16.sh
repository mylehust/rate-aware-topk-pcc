#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/rho_partial_codec_benchmark_l16
exec 9>results/rho_partial_codec_benchmark_l16/evaluation.lock
if ! flock -n 9; then
  echo 'Timing benchmark already running.' >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
printf '\nBENCHMARK START %s\n' "$(date -Iseconds)" >> rho_partial_codec_benchmark_l16.log
set +e
/media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python -u \
  scripts/benchmark_rho_partial_model_gpu.py --repetitions 10 --extend-repetitions \
  >> rho_partial_codec_benchmark_l16.log 2>&1
benchmark_exit=$?
printf '\nBENCHMARK EXIT %s code=%s\n' "$(date -Iseconds)" "$benchmark_exit" >> rho_partial_codec_benchmark_l16.log
exit "$benchmark_exit"
