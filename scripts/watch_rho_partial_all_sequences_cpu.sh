#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/rho_partial_all_sequences_cpu_l16
exec 8>results/rho_partial_all_sequences_cpu_l16/report.lock
if ! flock -n 8; then
  echo 'Report watcher already running.'
  exit 0
fi
echo "$$" > results/rho_partial_all_sequences_cpu_l16/report.pid
export MPLCONFIGDIR=/tmp/rho_all_sequences_cpu_mpl
export OPENBLAS_NUM_THREADS=2
exec python3 -u scripts/report_rho_partial_all_sequences_cpu.py --watch
