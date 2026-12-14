"""Select a fixed ExtraTrees feature configuration by TRAIN-sequence LOSO PSNR regret.

This LOSO is model-selection validation, not an untouched final test. Estimated
block D1 regret uses interpolation of saved directional MSE, not global-cloud PSNR.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'results/topk_block_dataset_l16_refined_v2'
M6=['num_points','rate_idx','score_q50','score_entropy','score_max','score_std','candidate_ratio']
EXTRA=['soft_ratio','count_ratio_05','count_ratio_09']
CONFIGS={'M6':M6,'M6_without_rate':[f for f in M6 if f!='rate_idx'],
         'M6_soft_counts':M6+EXTRA,'M6_soft_counts_without_rate':[f for f in M6 if f!='rate_idx']+EXTRA}
PARAMS=dict(n_estimators=300,min_samples_leaf=10,max_features=.8,random_state=0,n_jobs=8)

def fit(data,features):
    cap=abs(data.rho_label-10)<=.500001/data.num_points
    clf=ExtraTreesClassifier(**PARAMS).fit(data[features],cap)
    reg=ExtraTreesRegressor(**PARAMS).fit(data.loc[~cap,features],np.log(data.loc[~cap,'rho_label']))
    return dict(classifier=clf,regressor=reg,features=features,cap=10.,threshold=.5)

def predict(bundle,data):
    clf=bundle['classifier'];features=bundle['features']
    classes=list(clf.classes_)
    p=clf.predict_proba(data[features])[:,classes.index(True)] if True in classes else np.zeros(len(data))
    rho=np.exp(bundle['regressor'].predict(data[features]));rho[p>=.5]=10.
    rho=np.minimum(10.,np.maximum(1/data.num_points.to_numpy(),rho))
    k=np.minimum(data.num_candidates.to_numpy(),np.maximum(1,np.rint(rho*data.num_points.to_numpy()))).astype(int)
    return p,rho,k

def estimate(curve,k):
    ks=curve['k'];outside=k<ks[0] or k>ks[-1]
    a=float(np.interp(k,ks,curve['mse_ab']));b=float(np.interp(k,ks,curve['mse_ba']))
    oracle=float(np.min(np.maximum(curve['mse_ab'],curve['mse_ba'])))
    mse=max(a,b)
    raw=(0. if mse==oracle else (np.inf if oracle==0 else 10*np.log10(mse/oracle)))
    regret=np.inf if outside else max(0.,raw)
    pos=int(np.searchsorted(ks,k));exact=pos<len(ks) and ks[pos]==k
    left=pos if exact else max(0,pos-1);right=min(pos,len(ks)-1)
    gap=float(np.log(ks[right]/ks[left]))
    fine=curve['k'][curve['fine_mask']]
    return dict(estimated_regret_db=regret,selection_regret_capped30_db=min(30.,regret),
        outside_curve=bool(outside),nonfinite_regret=bool(not np.isfinite(regret)),
        optimistic_interpolation=bool(raw<0),exact_curve_k=bool(exact),interpolation_log_k_gap=gap,
        inside_refined_interval=bool(len(fine) and fine[0]<=k<=fine[-1]))

def aggregate(predictions):
    records=[]
    for (config,seq,rate),g in predictions.groupby(['config','pc_name','rate_idx']):
        positive=g.cap_true;pred=g.cap_pred;tp=int((positive&pred).sum())
        finite=g.estimated_regret_db[np.isfinite(g.estimated_regret_db)]
        records.append(dict(config=config,sequence=seq,rate=int(rate),n=len(g),
            rho_mae=float(abs(g.rho_pred-g.rho_label).mean()),
            estimated_regret_finite_mean_db=float(finite.mean()) if len(finite) else np.nan,
            selection_regret_capped30_db=g.selection_regret_capped30_db.mean(),
            nonfinite_regret_count=int(g.nonfinite_regret.sum()),outside_curve_count=int(g.outside_curve.sum()),
            hit_005db_percent=100*float((g.estimated_regret_db<=.05).mean()),
            inside_refined_interval_percent=100*g.inside_refined_interval.mean(),
            precision_cap=tp/int(pred.sum()) if pred.sum() else np.nan,
            recall_cap=tp/int(positive.sum()) if positive.sum() else np.nan))
    return pd.DataFrame(records)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=DEFAULT)
    args=ap.parse_args();root=args.root
    complete=json.loads((root/'COLLECTION_COMPLETE.json').read_text())
    path=root/'all_blocks.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()==complete['all_blocks_sha256']
    data=pd.read_csv(path)
    manifest=json.loads((root/'collection_manifest.json').read_text());sequences=manifest['codec']['datasets']
    assert len(data)==42070 and set(data.pc_name.unique())==set(sequences)
    assert np.isfinite(data[list(dict.fromkeys(M6+EXTRA))+['rho_label']].to_numpy()).all()
    out=root/'validation';out.mkdir(exist_ok=True)
    protocol=dict(configurations=CONFIGS,parameters=PARAMS,threshold=.5,regression_target='log(rho)',
        selection_metric='Mean capped-at-30dB nonnegative estimated block-D1 regret, first per sequence then equally across five sequences',
        nonfinite_policy='Perfect oracle but imperfect prediction, or prediction outside saved curve => infinite regret, capped30 only for selection; counts separately reported',
        curve_interpolation='Linear directional MSE versus integer K; symmetric=max(MSE_AB,MSE_BA); estimates, not exact PSNR or full-cloud quality',
        validation_scope='Original five-sequence LOSO for model selection; no external labels, thresholds fixed before validation',
        external_status='Previously inspected external datasets are development comparisons; need additional untouched content for a final independent test',
        training_data_sha256=complete['all_blocks_sha256'])
    protocol_path=out/'protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text())==protocol
    else:protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
    parts=[]
    for seq in sequences:
        train=data[~data.pc_name.eq(seq)];test=data[data.pc_name.eq(seq)].reset_index(drop=True)
        cached=None
        for name,features in CONFIGS.items():
            dest=out/f'{name}__{seq}.csv'
            if dest.exists():parts.append(pd.read_csv(dest));continue
            print('FIT',name,'held-out validation:',seq,'train',len(train),'valid',len(test),flush=True)
            model=fit(train,features);p,rho,k=predict(model,test)
            if cached is None:
                cached=[]
                for rel in test.curve_file:
                    with np.load(root/rel) as c:cached.append({key:c[key].copy() for key in ['k','mse_ab','mse_ba','fine_mask']})
            result=test[['pc_name','rate_idx','block_id','rho_label','num_points','soft_ratio']].copy()
            result['config']=name;result['cap_true']=abs(test.rho_label-10)<=.500001/test.num_points
            result['cap_pred']=p>=.5;result['cap_probability']=p;result['rho_raw_pred']=rho
            result['k_pred']=k;result['rho_pred']=k/test.num_points.to_numpy()
            estimates=pd.DataFrame([estimate(curve,int(value)) for curve,value in zip(cached,k)])
            result=pd.concat([result,estimates],axis=1)
            temp=dest.with_suffix('.csv.tmp');result.to_csv(temp,index=False);temp.replace(dest)
            parts.append(result)
            print('DONE',name,seq,'estimated regret capped30:',estimates.selection_regret_capped30_db.mean(),flush=True)
    predictions=pd.concat(parts,ignore_index=True)
    summary=aggregate(predictions);summary.to_csv(out/'metrics_by_sequence_rate.csv',index=False)
    sequence=predictions.groupby(['config','pc_name']).agg(selection_regret_capped30_db=('selection_regret_capped30_db','mean'),rho_mae=('rho_pred',lambda s:0.)).reset_index()
    # Compute actual MAE separately: groupby aggregation above does not have labels.
    sequence['rho_mae']=[abs(g.rho_pred-g.rho_label).mean() for _,g in predictions.groupby(['config','pc_name'])]
    sequence.to_csv(out/'metrics_by_sequence.csv',index=False)
    ranking=sequence.groupby('config')[['selection_regret_capped30_db','rho_mae']].mean().sort_values(['selection_regret_capped30_db','rho_mae'])
    ranking.to_csv(out/'model_ranking.csv')
    chosen=ranking.index[0]
    print('SELECTED by estimated validation PSNR regret:',chosen,flush=True)
    final=fit(data,CONFIGS[chosen])
    final.update(training_sequences=sequences,holdout=None,codec_metadata=manifest['codec'],
        final_training_metadata=dict(protocol=protocol,chosen_configuration=chosen,rows=len(data),
        deployment_status='Experimental bundle; score-feature adapter and codec evaluation pending'))
    dest=out/'selected_all5.joblib';temp=dest.with_suffix('.joblib.tmp');joblib.dump(final,temp,compress=3);temp.replace(dest)
    # Soft feature sanity check is TRAIN-only and stratified by rate/sequence.
    soft=[]
    for (seq,rate),g in data.groupby(['pc_name','rate_idx']):
        for scope,part in [('all',g),('rho_le_1p2',g[g.rho_label<=1.2])]:
            for feature in EXTRA:
                soft.append(dict(sequence=seq,rate=rate,scope=scope,n=len(part),feature=feature,
                    spearman=part[feature].corr(part.rho_label,method='spearman') if len(part)>1 and part[feature].nunique()>1 and part.rho_label.nunique()>1 else np.nan,
                    median_ratio_to_rho=float((part[feature]/part.rho_label).median()) if len(part) else np.nan))
    pd.DataFrame(soft).to_csv(out/'soft_feature_diagnostics.csv',index=False)
    lines=['# Validation nhãn mịn — LOSO','', 'Đây là validation chọn cấu hình trên năm sequence train. Chưa phải kiểm thử codec trên dataset ngoài.','', '| Cấu hình | Mất D1 block ước lượng, chặn 30 dB (macro sequence) | MAE rho (macro sequence) |','|---|---:|---:|']
    for name,r in ranking.iterrows():lines.append(f'| {name} | {r.selection_regret_capped30_db:.6f} | {r.rho_mae:.6f} |')
    lines+=['',f'Cấu hình được chọn: **{chosen}**. Tất cả dùng ExtraTrees hai tầng, 300 cây, ngưỡng cap cố định 0,5; regressor học log(rho) trên non-cap.', '',
        'Mất D1 ước lượng bằng nội suy MSE hai chiều từ đường đã lưu. Không được hiểu là BD-PSNR hay PSNR toàn cloud. Xem metrics_by_sequence_rate.csv để biết tỉ lệ dự đoán trong vùng quét mịn, ngoài đường và số trường hợp mất mát vô hạn. Các trường hợp oracle hoàn hảo được giữ lại, không loại khỏi test.', '',
        'Bundle mới chưa được tích hợp codec; không thay thế model đang dùng. Chỉ chạy codec sau khi kiểm tra độ chính xác nội suy và kết quả validation.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('COMPLETE validation; bundle saved:',dest,flush=True)

if __name__=='__main__':main()
