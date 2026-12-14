#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-/media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python}"
OUT_ROOT="${OUT_ROOT:-results/fixed_topk_param_sweep_small_v2}"
DATA_DIR="${DATA_DIR:-data/ply_all}"
BASELINE_METRICS="${BASELINE_METRICS:-results/psnr_eval_baseline_d1d2/metrics_baseline_d1d2.csv}"

SWEEP_METRICS="$OUT_ROOT/metrics_d1_boxer_shiva_sweep.csv"
COMBINED_METRICS="$OUT_ROOT/metrics_d1_boxer_shiva_with_default.csv"

EXPERIMENT_ARGS=(
  --experiment p005_f25_p3
  --experiment p010_f20_p5
  --experiment p005_f30_p3
  --experiment p010_f25_p3
  --experiment p010_f30_p3
  --experiment p010_f30_p5
)

EXCLUDE_ARGS=(
  --exclude_dataset House_without_roof_00057_vox12
  --exclude_dataset soldier_vox10_0690
  --exclude_dataset Thaidancer_viewdep_vox12
  --exclude_dataset Facade_00009_vox12
  --exclude_dataset CITIUSP_vox13
  --exclude_dataset EPFL_vox13
  --exclude_dataset Arco_Valentino_Dense_vox12
  --exclude_dataset ULB_Unicorn_vox13_n
)

echo "==> Computing sweep D1 metrics for boxer + Shiva only"
rm -f "$SWEEP_METRICS"
"$PY" evaluate_psnr_sweep.py \
  --summary_csv "$OUT_ROOT/summary.csv" \
  --data_dir "$DATA_DIR" \
  --out_csv "$SWEEP_METRICS" \
  "${EXCLUDE_ARGS[@]}" \
  "${EXPERIMENT_ARGS[@]}"

echo "==> Combining with existing default metrics"
"$PY" - <<'PY'
import csv
import os

out_root = os.environ.get("OUT_ROOT", "results/fixed_topk_param_sweep_small_v2")
baseline_metrics = os.environ.get("BASELINE_METRICS", "results/psnr_eval_baseline_d1d2/metrics_baseline_d1d2.csv")
sweep_metrics = os.path.join(out_root, "metrics_d1_boxer_shiva_sweep.csv")
combined = os.path.join(out_root, "metrics_d1_boxer_shiva_with_default.csv")
datasets = {"boxer_viewdep_vox12", "Shiva_00035_vox12"}

with open(sweep_metrics, newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    sweep_rows = list(reader)

if fieldnames is None:
    raise RuntimeError(f"Empty metrics file: {sweep_metrics}")

baseline_rows = []
with open(baseline_metrics, newline="") as f:
    for row in csv.DictReader(f):
        if row.get("status") != "ok" or row.get("dataset") not in datasets:
            continue
        out = {name: row.get(name, "") for name in fieldnames}
        out["experiment"] = "default"
        if "latent_channels" in out:
            out["latent_channels"] = "16"
        if "psnr_thresh" in out:
            out["psnr_thresh"] = "0.025"
        if "factor" in out:
            out["factor"] = "2"
        if "patience_label" in out:
            out["patience_label"] = "5"
        baseline_rows.append(out)

with open(combined, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(baseline_rows)
    for row in sweep_rows:
        if row.get("status") == "ok":
            writer.writerow(row)

print(combined)
PY

echo "==> Computing D1 BD-Rate / BD-PSNR"
"$PY" compute_bd_sweep.py \
  --metrics_csv "$COMBINED_METRICS" \
  --baseline_experiment default \
  --metric d1_psnr_ab \
  --out_csv "$OUT_ROOT/bd_d1_boxer_shiva.csv" \
  --decimal_comma_csv "$OUT_ROOT/bd_d1_boxer_shiva_decimal_comma.csv"

echo "==> Formatting D1 BD report"
"$PY" format_bd_sweep_report.py \
  --bd_csv "$OUT_ROOT/bd_d1_boxer_shiva.csv" \
  --out_csv "$OUT_ROOT/bd_d1_boxer_shiva_report.csv" \
  --decimal_comma_csv "$OUT_ROOT/bd_d1_boxer_shiva_report_decimal_comma.csv" \
  --only_ok

echo "DONE BD D1 boxer + Shiva"
echo "$OUT_ROOT/bd_d1_boxer_shiva_decimal_comma.csv"
echo "$OUT_ROOT/bd_d1_boxer_shiva_report_decimal_comma.csv"
