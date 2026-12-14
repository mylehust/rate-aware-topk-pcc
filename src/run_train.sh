#!/usr/bin/env bash
set -euo pipefail

source /media/aguarda/roivfc/miniconda3/etc/profile.d/conda.sh
conda activate jpeg_pcc_vm_4090_cu118

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST="8.6+PTX"
export TORCH_EXTENSIONS_DIR=/tmp/torch_extensions_jpeg_pcc_4090_cu118
export OMP_NUM_THREADS=12
export MAX_JOBS=2

dataset_dir="/media/aguarda/minh_work/jpeg-pleno-pc-vm/dataset"

declare -a lmbd_ext=("0.0025" "0.005" "0.01" "0.025" "0.05")

test=Codec_L16
test_sr=SR

cd /media/aguarda/minh_work/jpeg-pleno-pc-vm/src

mkdir -p ../logs/nohup
mkdir -p ../models/$test
mkdir -p ../logs/$test
mkdir -p ../data/dump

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

echo "=== Train coding model lambda ${lmbd_ext[0]} from scratch ==="
python train.py -v \
  -d "$dataset_dir/training_data_64/" \
  --val_data "$dataset_dir/validation_data_64/" \
  --model_dir "../models/$test/${lmbd_ext[0]}/" \
  --logs "../logs/$test/${lmbd_ext[0]}/" \
  --num_filters 32 \
  --latent_channels 16 \
  --lambda ${lmbd_ext[0]} \
  --epochs 500 \
  --batch-size 8 \
  --num-workers 12 \
  --cuda --save \
  --geo_loss_type Focal \
  --fl_alpha 0.5 \
  --patience 25 \
  2>&1 | tee "../logs/nohup/train_${test}_${lmbd_ext[0]}.log"

for i in {1..4}
do
  prev=${lmbd_ext[$(($i-1))]}
  cur=${lmbd_ext[$i]}

  echo "=== Train coding model lambda $cur from checkpoint lambda $prev ==="

  python train.py -v \
    -d "$dataset_dir/training_data_64/" \
    --val_data "$dataset_dir/validation_data_64/" \
    --model_dir "../models/$test/${cur}/" \
    --logs "../logs/$test/${cur}/" \
    --num_filters 32 \
    --latent_channels 16 \
    --lambda ${cur} \
    --epochs 500 \
    --batch-size 8 \
    --num-workers 12 \
    --cuda --save \
    --checkpoint "../models/$test/${prev}.pth.tar" \
    --geo_loss_type Focal \
    --fl_alpha 0.5 \
    --patience 25 \
    2>&1 | tee "../logs/nohup/train_${test}_${cur}.log"
done

echo "=== Dump latent data for calibration dataset ==="
python vm_dump.py compress \
  -i "$dataset_dir/calibration_data_geo/" \
  -o "../data/dump/" \
  --model_dir "../models/$test/" \
  2>&1 | tee "../logs/nohup/vm_dump_${test}.log"

echo "=== Quantize coding models ==="
python search_quantizer.py \
  --dumped_data_dir "../data/dump/" \
  --model_dir "../models/$test" \
  --quantized_models_dir "../models/${test}_quantized" \
  2>&1 | tee "../logs/nohup/search_quantizer_${test}.log"

echo "=== Train SR model SF_2 ==="
python train_sr.py -v \
  -d "$dataset_dir/training_data_64/" \
  --val_data "$dataset_dir/validation_data_64/" \
  --model_dir "../models/$test_sr/SF_2/" \
  --logs "../logs/$test_sr/SF_2/" \
  --sfactor 2 \
  --blk_size 64 \
  --epochs 500 \
  --batch-size 4 \
  --cuda --save \
  --geo_loss_type Focal \
  --fl_alpha 0.5 \
  --patience 25 \
  2>&1 | tee "../logs/nohup/train_${test_sr}_SF2.log"

echo "=== Train SR model SF_4 ==="
python train_sr.py -v \
  -d "$dataset_dir/training_data_128/" \
  --val_data "$dataset_dir/validation_data_128/" \
  --model_dir "../models/$test_sr/SF_4/" \
  --logs "../logs/$test_sr/SF_4/" \
  --sfactor 4 \
  --blk_size 128 \
  --epochs 500 \
  --batch-size 2 \
  --cuda --save \
  --geo_loss_type Focal \
  --fl_alpha 0.5 \
  --patience 25 \
  2>&1 | tee "../logs/nohup/train_${test_sr}_SF4.log"

echo "=== ALL DONE at $(date) ==="