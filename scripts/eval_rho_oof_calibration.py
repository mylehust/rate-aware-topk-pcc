"""Evaluate per-rate calibration using inner OOF only, with outer sequence folds."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression

from eval_rho_l16_followup import M6

OUT=Path('results/rho_l16_oracle_sensitivity/calibration_validation')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'inner_oof').mkdir(exist_ok=True)
    source=Path('results/topk_block_dataset_l16_v1/all_blocks.csv')
    df=pd.read_csv(source)
    base=pd.read_csv('results/topk_block_dataset_l16_v1/step3_rho_hurdle/predictions.csv')
    assert len(df)==42070 and not df.pc_name.str.contains('Thaidancer').any()
    df['at_cap']=(df.rho_label-10).abs()<=.500001/df.num_points
    keys=['pc_name','block_id','rate_idx']
    assert not df.duplicated(keys).any()
    manifest=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        base='Original M6 ET hurdle, 300 trees, leaf10, max_features0.8, seed0, threshold0.5',
        mappings=['isotonic','positive_loglinear'],scopes=['all','predicted_rho_le2'],
        per_rate=True,equal_sequence_weights=True,min_fit_rows=20,min_fit_sequences=2,
        validation='Outer leave-one-sequence-out; mappings fitted only on inner OOF of the four outer training sequences',
        no_external_data=True)
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    mp.write_text(json.dumps(manifest,indent=2)+'\n')
    predictions=[];mapping_rows=[]
    for outer in sorted(df.pc_name.unique()):
        train=df[df.pc_name.ne(outer)]
        test=base[base.pc_name.eq(outer)].copy()
        cache=OUT/'inner_oof'/f'{outer}.csv'
        if cache.exists():inner=pd.read_csv(cache)
        else:
            proba=pd.read_csv(Path('results/rho_l16_followup/nested_validation/inner_oof')/f'{outer}_M6_ET.csv')
            pieces=[]
            for holdout in sorted(train.pc_name.unique()):
                fitting=train[train.pc_name.ne(holdout)&~train.at_cap]
                held=train[train.pc_name.eq(holdout)].copy()
                reg=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=10,max_features=.8,random_state=0,n_jobs=4)
                reg.fit(fitting[M6],np.log(fitting.rho_label))
                held['noncap_rho_pred']=np.clip(np.exp(reg.predict(held[M6])),1/held.num_points.to_numpy(),10.)
                held=held.merge(proba[keys+['cap_probability']],on=keys,validate='one_to_one')
                held['rho_pred']=np.where(held.cap_probability>=.5,10.,held.noncap_rho_pred)
                pieces.append(held[keys+['num_points','rho_label','rho_pred']])
                print('Inner regressor',outer,holdout,flush=True)
            inner=pd.concat(pieces,ignore_index=True)
            inner.to_csv(cache,index=False)
        assert outer not in set(inner.pc_name) and inner.pc_name.nunique()==4
        identity=test[keys+['num_points','rho_label','rho_pred']].copy()
        identity['method']='identity';predictions.append(identity)
        for scope in ['all','predicted_rho_le2']:
            for method in ['isotonic','positive_loglinear']:
                result=identity.copy();result['method']=f'{method}_{scope}'
                for rate in range(5):
                    fitting=inner[inner.rate_idx.eq(rate)]
                    evaluate=result.rate_idx.eq(rate)
                    if scope=='predicted_rho_le2':
                        fitting=fitting[fitting.rho_pred<=2]
                        evaluate &= result.rho_pred<=2
                    info=dict(outer_holdout=outer,rate_idx=rate,scope=scope,mapping=method,
                        fit_rows=len(fitting),fit_sequences=fitting.pc_name.nunique(),applied_rows=int(evaluate.sum()))
                    if len(fitting)<20 or fitting.pc_name.nunique()<2 or fitting.rho_pred.nunique()<2:
                        mapping_rows.append(dict(**info,status='identity_insufficient_support'));continue
                    w=fitting.pc_name.map(1/fitting.pc_name.value_counts()).to_numpy()
                    x=np.log(fitting.rho_pred.to_numpy());y=np.log(fitting.rho_label.to_numpy())
                    target=np.log(result.loc[evaluate,'rho_pred'].to_numpy())
                    if method=='isotonic':
                        model=IsotonicRegression(out_of_bounds='clip').fit(x,y,sample_weight=w)
                        calibrated=model.predict(target) if len(target) else target
                        info['slope']='';info['intercept']=''
                    else:
                        model=LinearRegression(positive=True).fit(x.reshape(-1,1),y,sample_weight=w)
                        calibrated=model.predict(target.reshape(-1,1)) if len(target) else target
                        info['slope']=float(model.coef_[0]);info['intercept']=float(model.intercept_)
                    result.loc[evaluate,'rho_pred']=np.clip(np.exp(calibrated),
                        1/result.loc[evaluate,'num_points'].to_numpy(),10.)
                    mapping_rows.append(dict(**info,status='fitted_inner_oof'))
                predictions.append(result)
        print('Completed calibration holdout',outer,flush=True)
    result=pd.concat(predictions,ignore_index=True)
    assert result.groupby('method').size().eq(42070).all()
    result.to_csv(OUT/'predictions.csv.gz',index=False,compression='gzip')
    pd.DataFrame(mapping_rows).to_csv(OUT/'mapping_fit_details.csv',index=False)
    metrics=[]
    for (method,seq),group in result.groupby(['method','pc_name']):
        for subset in ['all','true_rho_le1_2']:
            g=group if subset=='all' else group[group.rho_label<=1.2]
            error=g.rho_pred-g.rho_label
            metrics.append(dict(method=method,pc_name=seq,subset=subset,n=len(g),
                mae=float(error.abs().mean()),bias=float(error.mean()),
                mean_abs_log_ratio=float(np.abs(np.log(g.rho_pred/g.rho_label)).mean())))
    metric=pd.DataFrame(metrics)
    metric.to_csv(OUT/'metrics_by_sequence.csv',index=False)
    summary=metric.groupby(['method','subset']).agg(macro_mae=('mae','mean'),macro_bias=('bias','mean'),
        macro_mean_abs_log_ratio=('mean_abs_log_ratio','mean')).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    (OUT/'README.md').write_text('''# Nested OOF calibration validation

No Thaidancer or other external rows are used. Base model family/features/threshold stay fixed. Per-rate isotonic and positive-slope affine mappings fit log(rho_pred) to log(rho_label). Fit data are inner OOF predictions of the four outer training sequences. Evaluation is on the outer held-out sequence using its original saved base-model predictions.

Two predeclared scopes: all predictions, or predictions <=2 (scope uses predicted rho, never the unknown true rho). Mappings use equal sequence weights within rate and require at least 20 rows and two sequences; otherwise identity is retained. The <=1.2 true-label subset is an evaluation-only diagnostic, not an inference gate.

This compares prediction error only. It does not prove better PSNR or time. Calibration learns from cross-sequence prediction errors, which need not match final all-five model errors on a new sequence. No new calibrated codec or final fitted calibrator is deployed by this script. The external collection has already guided development; do not call its subsequent evaluation untouched.
''',encoding='utf-8')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
