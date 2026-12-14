"""Fixed-configuration LOSO comparison, original five L16 sequences only.

No external/adaptation rows, no resampling, no tuning using the outer holdout.
All training/prediction timing is CPU elapsed time, not codec timing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
FEATURES=['num_points','rate_idx','score_q50','score_entropy','score_max','score_std','candidate_ratio']
CONFIGS=['rate_median','ridge_raw','et_raw','et_hurdle','hgb_q50_hurdle','knn_hurdle','svm_hurdle']
SEQUENCES=['EPFL_vox13','Facade_00009_vox12','Shiva_00035_vox12','boxer_viewdep_vox12','soldier_vox10_0690']


def write_json(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def options():
    return dict(
        et=dict(n_estimators=300,min_samples_leaf=10,max_features=.8,random_state=0,n_jobs=4),
        hgb=dict(max_iter=200,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,early_stopping=False,random_state=0),
        knn=dict(n_neighbors=15,weights='distance',algorithm='kd_tree',p=2,n_jobs=4),
        svc=dict(C=1.,kernel='rbf',gamma='scale',probability=False,cache_size=512),
        svr=dict(C=10.,kernel='rbf',gamma='scale',epsilon=.05,cache_size=512))


def estimators(config):
    p=options()
    if config=='svr_raw':
        return None,make_pipeline(StandardScaler(),SVR(**p['svr']))
    if config=='ridge_raw':
        return None,make_pipeline(StandardScaler(),Ridge(alpha=10.))
    if config=='et_raw':
        return None,ExtraTreesRegressor(**p['et'])
    if config=='et_hurdle':
        return ExtraTreesClassifier(**p['et']),ExtraTreesRegressor(**p['et'])
    if config=='hgb_q50_hurdle':
        return HistGradientBoostingClassifier(**p['hgb']),HistGradientBoostingRegressor(loss='quantile',quantile=.5,**p['hgb'])
    if config=='knn_hurdle':
        return (make_pipeline(StandardScaler(),KNeighborsClassifier(**p['knn'])),
                make_pipeline(StandardScaler(),KNeighborsRegressor(**p['knn'])))
    if config=='svm_hurdle':
        return (make_pipeline(StandardScaler(),SVC(**p['svc'])),
                make_pipeline(StandardScaler(),SVR(**p['svr'])))
    raise ValueError(config)


def scores(g):
    error=g.rho_pred.to_numpy()-g.rho_label.to_numpy()
    truth=g.rho_label.to_numpy()
    total=((truth-truth.mean())**2).sum()
    tn,fp,fn,tp=confusion_matrix(g.at_cap,g.cap_pred,labels=[False,True]).ravel()
    return dict(n=len(g),mae=float(np.abs(error).mean()),rmse=float(np.sqrt((error**2).mean())),
                bias=float(error.mean()),median_relative_error_percent=float(np.median(np.abs(error)/truth)*100),
                r2=float(1-(error**2).sum()/total) if total>1e-12 else None,
                tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),
                cap_precision=float(tp/(tp+fp)) if tp+fp else None,
                cap_recall=float(tp/(tp+fn)) if tp+fn else None)


def summarize(out):
    folds=[json.loads(p.read_text()) for p in (out/'folds').glob('*.json')]
    if not folds:
        return
    table=pd.DataFrame(folds)
    table.to_csv(out/'metrics_by_sequence.csv',index=False)
    summary=table.groupby('config').agg(n_sequences=('sequence','nunique'),macro_mae=('mae','mean'),
        macro_rmse=('rmse','mean'),macro_bias=('bias','mean'),
        mean_train_sec=('train_sec','mean'),mean_predict_ms_per_block=('predict_ms_per_block','mean')).reset_index()
    summary['complete']=summary.n_sequences.eq(5)
    summary.sort_values(['complete','macro_mae'],ascending=[False,True]).to_csv(out/'model_comparison.csv',index=False)
    rate=[]
    for path in (out/'folds').glob('*.csv.gz'):
        g=pd.read_csv(path)
        for r,part in g.groupby('rate_idx'):
            rate.append(dict(config=part.config.iloc[0],sequence=part.pc_name.iloc[0],rate_idx=int(r),**scores(part)))
    pd.DataFrame(rate).to_csv(out/'metrics_by_sequence_rate.csv',index=False)
    planned=len(json.loads((out/'protocol.json').read_text())['configs'])*len(SEQUENCES)
    write_json(out/'STATUS.json',dict(completed_folds=len(table),planned_folds=planned,
               completed_models=summary.loc[summary.complete,'config'].tolist(),running=len(table)<planned))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results/rho_model_families_l16')
    ap.add_argument('--models',nargs='+',choices=CONFIGS+['svr_raw'],default=CONFIGS)
    args=ap.parse_args()
    out=args.out.resolve();(out/'folds').mkdir(parents=True,exist_ok=True)
    source=ROOT/'results/topk_block_dataset_l16_v1/all_blocks.csv'
    df=pd.read_csv(source)
    assert len(df)==42070 and df.latent_channels.eq(16).all()
    assert set(df.pc_name)==set(SEQUENCES)
    assert np.isfinite(df[FEATURES+['rho_label']]).all().all() and df.rho_label.gt(0).all()
    assert not df.duplicated(['pc_name','block_id','rate_idx']).any()
    df['at_cap']=abs(df.rho_label-10.)<=.500001/df.num_points
    protocol=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        rows=len(df),sequences=SEQUENCES,features=FEATURES,configs=args.models,parameters=options(),
        ridge_alpha=10.,cap=10.,cap_tolerance='.500001/N',seed=0,sklearn=sklearn.__version__,
        split='LOSO: exclude all rates of the entire held-out sequence',
        preprocessing='No excluded rows. StandardScaler in Ridge, KNN and SVM pipelines fits training data only. Regressor scaler fits non-cap training rows only.',
        training='Uniform sample weight; full fold data; no downsampling. Parameters declared before running, no outer-fold tuning.',
        routing='ET/HGB/KNN: P(cap)>=0.5. SVC: decision_function>=0 (no probability calibration). Raw models: no classifier.',
        target=('Raw rho for single-stage regressors. log(rho) for non-cap regressors. Predictions clipped to [1/N,10].' if 'svr_raw' in args.models else 'Raw rho for Ridge/ET single-stage. log(rho) for non-cap regressors. Predictions clipped to [1/N,10].'),
        timing='CPU elapsed fit and one batch prediction; no codec/GPU timings. Thread pools limited to four. Inference is batch throughput, not per-block latency.',
        scope='Original five-sequence model-family comparison; not validation of the model adapted with Thaidancer. No claim of optimal hyperparameters or codec superiority.')
    path=out/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==protocol,'Protocol changed; use a different output directory'
    write_json(path,protocol)
    for config in args.models:
        for holdout in SEQUENCES:
            stem=out/'folds'/f'{config}__{holdout}'
            if stem.with_suffix('.json').exists():
                continue
            train=df[df.pc_name.ne(holdout)];test=df[df.pc_name.eq(holdout)]
            write_json(out/'RUNNING.json',dict(config=config,holdout=holdout,stage='fit',n_train=len(train),n_test=len(test)))
            print('FIT',config,holdout,len(train),'train',len(test),'test',flush=True)
            start=time.perf_counter()
            if config=='rate_median':
                medians=train.groupby('rate_idx').rho_label.median()
            else:
                clf,reg=estimators(config)
                if clf is not None:
                    clf.fit(train[FEATURES],train.at_cap)
                    noncap=train[~train.at_cap]
                    reg.fit(noncap[FEATURES],np.log(noncap.rho_label))
                else:
                    reg.fit(train[FEATURES],train.rho_label)
            train_sec=time.perf_counter()-start
            write_json(out/'RUNNING.json',dict(config=config,holdout=holdout,stage='predict',train_sec=train_sec))
            start=time.perf_counter()
            if config=='rate_median':
                rho=test.rate_idx.map(medians).to_numpy()
                cap_pred=abs(rho-10.)<=.500001/test.num_points.to_numpy()
            elif clf is None:
                rho=reg.predict(test[FEATURES])
                cap_pred=abs(rho-10.)<=.500001/test.num_points.to_numpy()
            else:
                if config=='svm_hurdle':
                    cap_pred=clf.decision_function(test[FEATURES])>=0
                else:
                    positive=int(np.flatnonzero(clf.classes_==True)[0])
                    cap_pred=clf.predict_proba(test[FEATURES])[:,positive]>=.5
                rho=np.where(cap_pred,10.,np.exp(reg.predict(test[FEATURES])))
            rho=np.clip(rho,1/test.num_points.to_numpy(),10.)
            predict_sec=time.perf_counter()-start
            piece=test[['pc_name','block_id','rate_idx','num_points','rho_label','at_cap']].copy()
            piece['config']=config;piece['rho_pred']=rho;piece['cap_pred']=cap_pred
            result=dict(config=config,sequence=holdout,n_train=len(train),train_sec=train_sec,
                        predict_sec=predict_sec,predict_ms_per_block=1000*predict_sec/len(test),**scores(piece))
            piece.to_csv(stem.with_suffix('.csv.gz'),index=False,compression='gzip')
            write_json(stem.with_suffix('.json'),result)
            print('DONE',config,holdout,'MAE',result['mae'],'train_sec',train_sec,flush=True)
            if config!='rate_median':
                del clf,reg
            summarize(out)
    write_json(out/'COMPLETE.json',dict(folds=len(args.models)*len(SEQUENCES),rows=42070,models=args.models))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
