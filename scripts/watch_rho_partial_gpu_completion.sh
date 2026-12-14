#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MPLCONFIGDIR=/tmp/rho_partial_gpu_completion_mpl
export OPENBLAS_NUM_THREADS=2
exec /media/aguarda/roivfc/miniconda3/bin/python3 -u scripts/merge_rho_partial_gpu_completion.py --watch \
  >> rho_partial_gpu_completion_report.log 2>&1
