"""Freeze the M6 HGB q50 hurdle candidate on the five original sequences."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from eval_rho_l16_followup import M6, classifier, regressor
from train_rho_l16_final import TRAIN, EXTERNAL


def main():
    root = Path('results/topk_block_dataset_l16_v1')
    source = root/'all_blocks.csv'
    out = Path('results/rho_l16_followup/hgb_final_model')
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(source)
    assert len(data)==42070 and data.latent_channels.eq(16).all()
    assert set(data.pc_name.unique())==set(TRAIN) and not set(TRAIN)&set(EXTERNAL)
    assert np.isfinite(data[M6+['rho_label']].to_numpy()).all() and data.rho_label.gt(0).all()
    assert not data.duplicated(['pc_name','block_id','rate_idx']).any()
    codec = json.loads((root/'collection_config.json').read_text())
    params = dict(max_iter=200, max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=1., early_stopping=False, random_state=0)
    metadata = dict(training_csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        training_rows=len(data), training_sequences=TRAIN, external_test_sequences=EXTERNAL,
        features=M6, classifier='HistGradientBoostingClassifier', regressor='HistGradientBoostingRegressor',
        parameters=params, regressor_loss='quantile', quantile=.5, regression_target='log(rho)',
        cap=10., threshold=.5, validation_config='M6_HGB_logq50_fixed05',
        selection_scope='Original five-sequence LOSO; no external labels used in fitting or threshold tuning',
        experiment_note='Follow-up after previous external results were inspected; external rerun is a development comparison')
    path = out/'topk_rho_l16_hgb_q50_all5.joblib'
    if path.exists():
        old = joblib.load(path)
        assert old['final_training_metadata']==metadata and old['codec_metadata']==codec
        print('Reusing frozen HGB bundle:',path,flush=True)
        return
    cap = (data.rho_label-10).abs()<=.500001/data.num_points
    clf = classifier('HGB').fit(data[M6],cap)
    reg = regressor('HGB_logq50').fit(data.loc[~cap,M6],np.log(data.loc[~cap,'rho_label']))
    bundle = dict(classifier=clf,regressor=reg,features=M6,cap=10.,threshold=.5,
                  training_sequences=TRAIN,holdout=None,codec_metadata=codec,
                  final_training_metadata=metadata)
    tmp=path.with_suffix('.joblib.tmp')
    joblib.dump(bundle,tmp,compress=3);tmp.replace(path)
    (out/'training_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    # Check compatibility with the existing direct-rho codec adapter.
    import sys
    sys.path.insert(0,str(Path('src').resolve()))
    from rho_direct import predict_rho, validate_bundle
    bundle=validate_bundle(joblib.load(path))
    for _,row in data.groupby(['pc_name','rate_idx']).head(1).iterrows():
        values=row[M6].to_numpy(float)
        n,m=int(row.num_points),int(row.num_candidates)
        prediction=predict_rho(bundle,values,n,m)
        p=clf.predict_proba(pd.DataFrame([values],columns=M6))[0,list(clf.classes_).index(True)]
        raw=10. if p>=.5 else float(np.exp(reg.predict(pd.DataFrame([values],columns=M6))[0]))
        expected_k=max(1,min(m,round(n*min(10.,max(1/n,raw)))))
        assert prediction['k']==expected_k
        assert prediction['branch'] in ['cap','regressor']
    (out/'adapter_verification.txt').write_text('25 sequence/rate adapter checks passed; only original training rows used.\n')
    print('Frozen HGB model and codec adapter verified:',path,flush=True)


if __name__=='__main__':
    main()
