#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$ROOT_DIR/.torch_extensions}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
DATA_DIR="${DATA_DIR:-data/ply_all}"
OUT_ROOT="${OUT_ROOT:-results/topk_block_dataset_v1}"
MODEL_DIR="${MODEL_DIR:-models/Codec_quantized}"
DATASETS="${DATASETS:-soldier_vox10_0690 Facade_00009_vox12 Shiva_00035_vox12 boxer_viewdep_vox12}"
RATES="${RATES:-0 1 2 3 4}"
MAX_BLOCKS="${MAX_BLOCKS:-}"
LABEL_SEARCH="${LABEL_SEARCH:-grid}"
GRID_STEP="${GRID_STEP:-0.1}"
MAX_TOPK="${MAX_TOPK:-10.0}"
POLICY_PSNR_TOLERANCE="${POLICY_PSNR_TOLERANCE:-0.02}"
POLICY_EVAL_WEIGHT="${POLICY_EVAL_WEIGHT:-0.002}"
CUDA_FLAG="${CUDA_FLAG:---cuda}"

mkdir -p "$OUT_ROOT"

rate_args=()
for r in $RATES; do
  rate_args+=(--rate_idx "$r")
done

max_block_args=()
if [[ -n "$MAX_BLOCKS" ]]; then
  max_block_args+=(--max_blocks "$MAX_BLOCKS")
fi

for dataset in $DATASETS; do
  input_ply="$DATA_DIR/${dataset}.ply"
  output_csv="$OUT_ROOT/${dataset}_blocks.csv"

  if [[ ! -f "$input_ply" ]]; then
    echo "skip missing input: $input_ply"
    continue
  fi

  echo "===== COLLECT $dataset -> $output_csv ====="
  "$PYTHON_BIN" collect_topk_tree_data.py \
    -i "$input_ply" \
    -o "$output_csv" \
    --model_dir "$MODEL_DIR" \
    "${rate_args[@]}" \
    --label_search "$LABEL_SEARCH" \
    --grid_step "$GRID_STEP" \
    --max_topk "$MAX_TOPK" \
    --collect_policy_labels \
    --policy default:0.025:2.0 \
    --policy balanced:0.05:2.5 \
    --policy fast:0.10:3.0 \
    --policy very_fast:0.10:4.0 \
    --policy_psnr_tolerance "$POLICY_PSNR_TOLERANCE" \
    --policy_eval_weight "$POLICY_EVAL_WEIGHT" \
    --resume \
    "${max_block_args[@]}" \
    $CUDA_FLAG
done

echo "DONE: $OUT_ROOT"
