#!/usr/bin/env bash
# Collect and train rho models using only the 16-latent codec. Original data stay untouched.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$PWD/.torch_extensions}"
export CODEC_PYTHON="${CODEC_PYTHON:-/media/aguarda/roivfc/miniconda3/envs/jpeg_pcc_vm_4090_cu118/bin/python}"
export RHO_L16_MODEL_DIR="${RHO_L16_MODEL_DIR:-models/ES12_Codec/Lats+Hyper_16_quantized}"
export RHO_L16_ROOT="${RHO_L16_ROOT:-results/topk_block_dataset_l16_v1}"
export RHO_L16_CHECK_ONLY=0
if [[ "${1:-}" == "--check-only" ]]; then
  export RHO_L16_CHECK_ONLY=1
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash scripts/retrain_rho_l16.sh [--check-only]" >&2
  exit 2
fi

"$CODEC_PYTHON" -u - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path('src').resolve()))
import torch

names = ['EPFL_vox13', 'Facade_00009_vox12', 'Shiva_00035_vox12',
         'boxer_viewdep_vox12', 'soldier_vox10_0690']
model_dir = Path(os.environ['RHO_L16_MODEL_DIR'])
out = Path(os.environ['RHO_L16_ROOT'])
check_only = os.environ['RHO_L16_CHECK_ONLY'] == '1'
checkpoints = []
for rate, weight in enumerate(['0.05', '0.025', '0.01', '0.005', '0.0025']):
    path = model_dir / f'{weight}.pth.tar'
    state = torch.load(path, map_location='cpu')['state_dict']
    channels = int(state['analysis_transform.conv3.kernel'].shape[-1])
    if channels != 16:
        raise ValueError(f'{path}: expected 16 latent channels, got {channels}')
    checkpoints.append(dict(rate=rate, path=str(path.resolve()),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print(f'Validated R{rate}: latent_channels={channels}, {path}', flush=True)
for name in names:
    if not (Path('data/ply_all') / f'{name}.ply').is_file():
        raise FileNotFoundError(name)
manifest = dict(codec_model_dir=str(model_dir.resolve()), latent_channels=16,
                checkpoints=checkpoints, datasets=names, rates=list(range(5)),
                block_size=128, scale=1, q_step=1., metric='d1', pruning=False,
                label_search='grid', grid_step=.1, max_rho=10., policy_labels=False)
path = out / 'collection_config.json'
if path.exists():
    if json.loads(path.read_text()) != manifest:
        raise ValueError('Collection configuration changed. Use a NEW RHO_L16_ROOT.')
elif out.exists() and list(out.glob('*_blocks.csv')):
    raise ValueError('Existing CSVs have no provenance manifest. Use a NEW RHO_L16_ROOT.')
if not check_only:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing to silently collect on CPU')
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2)+'\n')
print('Configuration and input checks passed.', flush=True)
PY

if [[ "$RHO_L16_CHECK_ONLY" == 1 ]]; then
  echo "Check only: no data collected, no training started."
  exit 0
fi

for sequence in EPFL_vox13 Facade_00009_vox12 Shiva_00035_vox12 boxer_viewdep_vox12 soldier_vox10_0690; do
  echo "===== COLLECT L16: $sequence, R0-R4 ====="
  "$CODEC_PYTHON" -u collect_topk_tree_data.py \
    -i "data/ply_all/${sequence}.ply" \
    -o "${RHO_L16_ROOT}/${sequence}_blocks.csv" \
    --model_dir "$RHO_L16_MODEL_DIR" --latent_channels 16 \
    --rate_idx 0 --rate_idx 1 --rate_idx 2 --rate_idx 3 --rate_idx 4 \
    --blk_size 128 --scale 1 --q_step 1 --topk_metric d1 \
    --label_search grid --grid_step 0.1 --max_topk 10 \
    --cuda --resume
done

echo "===== VALIDATE AND MERGE L16 DATA ====="
"$CODEC_PYTHON" -u - <<'PY'
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ['RHO_L16_ROOT'])
manifest = json.loads((root / 'collection_config.json').read_text())
frames = []
for name in manifest['datasets']:
    frame = pd.read_csv(root / f'{name}_blocks.csv')
    if frame.empty or not frame.pc_name.eq(name).all():
        raise ValueError(f'Wrong or empty sequence: {name}')
    if not frame.latent_channels.eq(16).all():
        raise ValueError(f'Non-L16 rows in {name}')
    if set(frame.rate_idx.unique()) != set(range(5)):
        raise ValueError(f'Missing/invalid rates in {name}')
    if frame.duplicated(['pc_name', 'block_id', 'rate_idx']).any():
        raise ValueError(f'Duplicate block/rate keys in {name}')
    if not frame.groupby('block_id').rate_idx.nunique().eq(5).all():
        raise ValueError(f'Incomplete rate coverage in {name}')
    print(f'{name}: {len(frame)} rows, {frame.block_id.nunique()} blocks, all 16 latent')
    frames.append(frame)
data = pd.concat(frames, ignore_index=True)
columns = ['num_points', 'rate_idx', 'score_q50', 'score_entropy',
           'score_max', 'score_std', 'candidate_ratio', 'rho_label']
if not np.isfinite(data[columns].to_numpy()).all() or (data.rho_label <= 0).any():
    raise ValueError('Invalid features or rho labels; training not started')
temp = root / 'all_blocks.csv.tmp'
data.to_csv(temp, index=False)
temp.replace(root / 'all_blocks.csv')
print(f'Validated and merged {len(data)} rows -> {root / "all_blocks.csv"}')
PY

echo "===== TRAIN M6/M7 RIDGE AND EXTRATREES, LOSO ====="
"$CODEC_PYTHON" -u scripts/train_topk_rho_step2.py \
  --csv "$RHO_L16_ROOT/all_blocks.csv" --out_dir "$RHO_L16_ROOT/step2_rho"

echo "===== TRAIN SAVED CAP + LOG-RHO MODELS, LOSO ====="
"$CODEC_PYTHON" -u scripts/train_topk_rho_hurdle.py --root "$RHO_L16_ROOT"

"$CODEC_PYTHON" -u - <<'PY'
import json
import os
from pathlib import Path
import joblib

root = Path(os.environ['RHO_L16_ROOT'])
manifest = json.loads((root / 'collection_config.json').read_text())
for name in manifest['datasets']:
    path = root / 'step3_rho_hurdle/models' / f'{name}.joblib'
    bundle = joblib.load(path)
    if bundle['holdout'] != name:
        raise ValueError(f'Wrong holdout: {path}')
    bundle['codec_metadata'] = manifest
    joblib.dump(bundle, path, compress=3)
    print(f'Saved L16 model (excluding {name}): {path}')
PY

echo "===== DONE: L16 COLLECTION AND TRAINING ====="
echo "Dataset: $RHO_L16_ROOT/all_blocks.csv"
echo "Metrics: $RHO_L16_ROOT/step2_rho/rho_step2_summary.csv"
echo "Saved models: $RHO_L16_ROOT/step3_rho_hurdle/models/"
