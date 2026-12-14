#!/usr/bin/env python3
"""Freeze the existing L16 M6 hurdle configuration on the five training sequences."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from train_topk_rho_hurdle import FEATURES

TRAIN = ['EPFL_vox13', 'Facade_00009_vox12', 'Shiva_00035_vox12',
         'boxer_viewdep_vox12', 'soldier_vox10_0690']
EXTERNAL = ['RWT70 – StMichael', 'RWT130 – Bouquet', 'Thaidancer_viewdep_vox12',
            'CITIUSP_vox13', 'House_without_roof_00057_vox12']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('results/topk_block_dataset_l16_v1'))
    args = ap.parse_args()
    source = args.root/'all_blocks.csv'
    codec = json.loads((args.root/'collection_config.json').read_text())
    data = pd.read_csv(source)
    if set(data.pc_name.unique()) != set(TRAIN) or set(TRAIN) & set(EXTERNAL):
        raise ValueError('Train/test sequence overlap or wrong training data')
    if not data.latent_channels.eq(16).all() or codec['latent_channels'] != 16:
        raise ValueError('Only L16 training data are allowed')
    if not np.isfinite(data[FEATURES+['rho_label']]).all().all() or (data.rho_label <= 0).any():
        raise ValueError('Invalid training data')
    if data.duplicated(['pc_name', 'block_id', 'rate_idx']).any():
        raise ValueError('Duplicate training keys')
    params = dict(n_estimators=300, min_samples_leaf=10, max_features=.8, random_state=0, n_jobs=-1)
    metadata = dict(training_csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        training_rows=len(data), training_sequences=TRAIN, external_test_sequences=EXTERNAL,
        features=FEATURES, tree_parameters=params, threshold=.5, cap=10., regression_target='log(rho)',
        configuration='fixed existing hurdle configuration; no external data used for selection')
    out = args.root/'final_model'
    out.mkdir(parents=True, exist_ok=True)
    path = out/'topk_rho_l16_all5.joblib'
    if path.exists():
        old = joblib.load(path)
        if old.get('final_training_metadata') != metadata or old.get('codec_metadata') != codec:
            raise ValueError('Frozen final model differs; do not overwrite a model already used on external test')
        print(f'Reusing frozen final model: {path}', flush=True)
        return
    cap = (data.rho_label-10).abs() <= .500001/data.num_points
    clf = ExtraTreesClassifier(**params).fit(data[FEATURES], cap)
    reg = ExtraTreesRegressor(**params).fit(data.loc[~cap, FEATURES], np.log(data.loc[~cap, 'rho_label']))
    bundle = dict(classifier=clf, regressor=reg, features=FEATURES, cap=10., threshold=.5,
                  training_sequences=TRAIN, holdout=None, codec_metadata=codec, final_training_metadata=metadata)
    temp = path.with_suffix('.joblib.tmp')
    joblib.dump(bundle, temp, compress=3)
    temp.replace(path)
    (out/'training_manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(f'Trained on {len(data)} rows from the five ORIGINAL sequences only.', flush=True)
    print(f'Frozen final model: {path}', flush=True)


if __name__ == '__main__':
    main()
