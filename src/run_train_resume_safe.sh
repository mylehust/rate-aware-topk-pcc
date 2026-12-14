#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Environment setup
# ============================================================

source /media/aguarda/roivfc/miniconda3/etc/profile.d/conda.sh
conda activate jpeg_pcc_vm_4090_cu118

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST="8.6+PTX"
export OMP_NUM_THREADS=12
export MAX_JOBS=2

# Giảm fragmentation: max_split_size_mb:512 tránh chia pool quá nhỏ gây OOM ảo.
# (expandable_segments chỉ có từ PyTorch 2.0+ nên không dùng ở đây với torch 1.13)
# (max_split_size_mb:64 cũ quá nhỏ — phản tác dụng với MinkowskiEngine sparse ops)
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Đưa cache/tmp sang /media/aguarda để tránh ghi vào phân vùng /
export TMPDIR=/media/aguarda/minh_work/tmp
export TEMP=/media/aguarda/minh_work/tmp
export TMP=/media/aguarda/minh_work/tmp
export TORCH_EXTENSIONS_DIR=/media/aguarda/minh_work/cache/torch_extensions_jpeg_pcc_4090_cu118
export XDG_CACHE_HOME=/media/aguarda/minh_work/cache/xdg
export PIP_CACHE_DIR=/media/aguarda/minh_work/cache/pip

mkdir -p "$TMPDIR"
mkdir -p "$TORCH_EXTENSIONS_DIR"
mkdir -p "$XDG_CACHE_HOME"
mkdir -p "$PIP_CACHE_DIR"

# ============================================================
# Project paths
# ============================================================

dataset_dir="/media/aguarda/minh_work/jpeg-pleno-pc-vm/dataset"

declare -a lmbd_ext=("0.0025" "0.005" "0.01" "0.025" "0.05")

test=Codec_L16
test_sr=SR

cd /media/aguarda/minh_work/jpeg-pleno-pc-vm/src

mkdir -p ../logs/nohup
mkdir -p ../models/$test
mkdir -p ../logs/$test
mkdir -p ../data/dump

# ============================================================
# Helper: GPU memory check
# ============================================================

check_gpu_memory () {
  echo "=== GPU memory check ==="
  nvidia-smi

  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')

  echo "GPU memory used: ${used} MiB / ${total} MiB"

  if [ "$used" -gt 2000 ]; then
    echo "ERROR: GPU memory is not clean enough before training. Used ${used} MiB."
    echo "Please check nvidia-smi and kill unrelated GPU processes before training."
    exit 1
  fi
}

# ============================================================
# Environment check
# ============================================================

echo "=== Environment check ==="
which python

python - <<'PY'
import torch
import numpy as np
import MinkowskiEngine as ME

print("numpy:", np.__version__)
print("torch:", torch.__version__, torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
print("MinkowskiEngine OK")
PY

echo "=== Disk check ==="
df -h / /media/aguarda

echo "=== GPU check before training ==="
check_gpu_memory

# ============================================================
# 1. Resume lambda 0.0025 from checkpoint epoch 87
# ============================================================

first_lmbd=${lmbd_ext[0]}
first_ckpt="../models/$test/${first_lmbd}/checkpoint-0087.pth.tar"

if [ ! -f "$first_ckpt" ]; then
  echo "ERROR: checkpoint not found: $first_ckpt"
  echo "Available checkpoints:"
  find "../models/$test" -type f -name "*.pth.tar" | sort | tail -n 30
  exit 1
fi

echo "=== Resume coding model lambda ${first_lmbd} from ${first_ckpt} ==="

check_gpu_memory

python train.py -v \
  -d "$dataset_dir/training_data_64/" \
  --val_data "$dataset_dir/validation_data_64/" \
  --model_dir "../models/$test/${first_lmbd}/" \
  --logs "../logs/$test/${first_lmbd}_resume/" \
  --num_filters 32 \
  --latent_channels 16 \
  --lambda ${first_lmbd} \
  --epochs 500 \
  --batch-size 6 \
  --val-batch-size 2 \
  --num-workers 12 \
  --cuda --save \
  --checkpoint "$first_ckpt" \
  --geo_loss_type Focal \
  --fl_alpha 0.5 \
  --patience 25 \
  2>&1 | tee "../logs/nohup/train_${test}_${first_lmbd}_resume.log"

echo "=== Done resume lambda ${first_lmbd} at $(date) ==="

# ============================================================
# 2. Train remaining lambda models from previous lambda checkpoint
# ============================================================

for i in {1..4}
do
  prev=${lmbd_ext[$(($i-1))]}
  cur=${lmbd_ext[$i]}

  prev_ckpt="../models/$test/${prev}.pth.tar"

  if [ ! -f "$prev_ckpt" ]; then
    echo "ERROR: previous lambda checkpoint not found: $prev_ckpt"
    echo "Available checkpoints:"
    find "../models/$test" -type f -name "*.pth.tar" | sort | tail -n 30
    exit 1
  fi

  echo "=== Train coding model lambda $cur from checkpoint $prev_ckpt ==="

  check_gpu_memory

  python train.py -v \
    -d "$dataset_dir/training_data_64/" \
    --val_data "$dataset_dir/validation_data_64/" \
    --model_dir "../models/$test/${cur}/" \
    --logs "../logs/$test/${cur}/" \
    --num_filters 32 \
    --latent_channels 16 \
    --lambda ${cur} \
    --epochs 500 \
    --batch-size 6 \
    --val-batch-size 2 \
    --num-workers 12 \
    --cuda --save \
    --checkpoint "$prev_ckpt" \
    --geo_loss_type Focal \
    --fl_alpha 0.5 \
    --patience 25 \
    2>&1 | tee "../logs/nohup/train_${test}_${cur}.log"

  echo "=== Done lambda $cur at $(date) ==="
done

# ============================================================
# 3. Dump latent data for calibration dataset
# ============================================================

echo "=== Dump latent data for calibration dataset ==="

check_gpu_memory

python vm_dump.py compress \
  -i "$dataset_dir/calibration_data_geo/" \
  -o "../data/dump/" \
  --model_dir "../models/$test/" \
  2>&1 | tee "../logs/nohup/vm_dump_${test}.log"

# ============================================================
# 4. Quantize coding models
# ============================================================

echo "=== Quantize coding models ==="

python search_quantizer.py \
  --dumped_data_dir "../data/dump/" \
  --model_dir "../models/$test" \
  --quantized_models_dir "../models/${test}_quantized" \
  2>&1 | tee "../logs/nohup/search_quantizer_${test}.log"

# ============================================================
# 5. Train SR model SF_2
# ============================================================

echo "=== Train SR model SF_2 ==="

check_gpu_memory

python train_sr.py -v \
  -d "$dataset_dir/training_data_64/" \
  --val_data "$dataset_dir/validation_data_64/" \
  --model_dir "../models/$test_sr/SF_2/" \
  --logs "../logs/$test_sr/SF_2/" \
  --sfactor 2 \
  --blk_size 64 \
  --epochs 500 \
  --batch-size 4 \
  --val-batch-size 1 \
  --cuda --save \
  --geo_loss_type Focal \
  --fl_alpha 0.5 \
  --patience 25 \
  2>&1 | tee "../logs/nohup/train_${test_sr}_SF2.log"

# ============================================================
# 6. Train SR model SF_4
# ============================================================

echo "=== Train SR model SF_4 ==="

check_gpu_memory

python train_sr.py -v \
  -d "$dataset_dir/training_data_128/" \
  --val_data "$dataset_dir/validation_data_128/" \
  --model_dir "../models/$test_sr/SF_4/" \
  --logs "../logs/$test_sr/SF_4/" \
  --sfactor 4 \
  --blk_size 128 \
  --epochs 500 \
  --batch-size 2 \
  --val-batch-size 1 \
  --cuda --save \
  --geo_loss_type Focal \
  --fl_alpha 0.5 \
  --patience 25 \
  2>&1 | tee "../logs/nohup/train_${test_sr}_SF4.log"

echo "=== ALL DONE at $(date) ==="
