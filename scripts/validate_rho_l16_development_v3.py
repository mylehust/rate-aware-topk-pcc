"""Six-sequence LOSO model-selection validation with exact cached-prefix D1.

Thaidancer is development. Four previously inspected outside sequences are
excluded from all fitting and selection, but are not claimed as untouched tests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from export_rho_g_curves import prefix_curve
from validate_rho_l16_refined import M6,EXTRA,PARAMS,predict

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'results/topk_block_dataset_l16_development_v3'
GEOMETRY=['num_points','density','occupancy_entropy','local_density_variance',
    'linearity','planarity','scattering','surface_variation','anisotropy',
    'nn_distance_mean','nn_distance_std','curvature_mean','curvature_std','roughness_mean','roughness_std']
FEATURES={'M6':M6,'M6_without_rate':[f for f in M6 if f!='rate_idx'],
    'M6_soft_counts':M6+EXTRA,'M6_soft_counts_without_rate':[f for f in M6 if f!='rate_idx']+EXTRA,
    'geometry_only':GEOMETRY,'geometry_plus_rate':GEOMETRY+['rate_idx']}
GROUPS={'EPFL_vox13':'high_cap','Facade_00009_vox12':'high_cap','Shiva_00035_vox12':'high_cap',
    'boxer_viewdep_vox12':'intermediate','soldier_vox10_0690':'low_rho','Thaidancer_viewdep_vox12':'low_rho'}

def weights(data):
    counts=data.pc_name.map(data.pc_name.value_counts()).to_numpy(float)
    return len(data)/(data.pc_name.nunique()*counts)

def fit(data,features,balanced):
    cap=abs(data.rho_label-10)<=.500001/data.num_points
    noncap=data.loc[~cap]
    clf=ExtraTreesClassifier(**PARAMS).fit(data[features],cap,sample_weight=weights(data) if balanced else None)
    reg=ExtraTreesRegressor(**PARAMS).fit(noncap[features],np.log(noncap.rho_label),sample_weight=weights(noncap) if balanced else None)
    return dict(classifier=clf,regressor=reg,features=features,cap=10.,threshold=.5)

def regret(oracle,mse):
    if mse==oracle:return 0.
    return max(0.,10*np.log10(mse/oracle)) if oracle>0 else np.inf

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=DEFAULT);args=ap.parse_args();root=args.root
    complete=json.loads((root/'COLLECTION_COMPLETE.json').read_text())
    source=root/'all_blocks.csv';assert hashlib.sha256(source.read_bytes()).hexdigest()==complete['all_blocks_sha256']
    data=pd.read_csv(source);manifest=json.loads((root/'collection_manifest.json').read_text())
    sequences=manifest['codec']['datasets']
    assert len(data)==43375 and set(data.pc_name)==set(GROUPS)==set(sequences)
    cols=list(dict.fromkeys(sum(FEATURES.values(),[])))+['rho_label']
    if not np.isfinite(data[cols].to_numpy()).all():raise ValueError('Invalid development features; no rows silently dropped')
    out=root/'validation';out.mkdir(exist_ok=True)
    configs={f'{name}__{mode}':(features,mode=='sequence_weighted') for name,features in FEATURES.items() for mode in ['unweighted','sequence_weighted']}
    protocol=dict(features=FEATURES,weighting=['unweighted','sequence_weighted'],parameters=PARAMS,cap_threshold=.5,
        weighting_details='Equal total sequence weight separately in classifier training and non-cap regression training; recomputed within each fold. No held-out rows enter fitting.',
        label='Refined sampled-grid oracle, not a guaranteed continuous optimum',
        selection='Mean nonnegative exact block-D1 regret capped at 30 dB, per sequence then macro across six sequences; worst-sequence loss is tie-breaker. Nonfinite counts reported.',
        evaluation='Exact D1 at predicted integer K from fixed candidate caches; not interpolation, not full-cloud PSNR or BD-PSNR',
        cohort='Original five + Thaidancer development. No four outside sequences used in training or selection. Those outside sequences have previously been inspected.',
        validation_role='LOSO for selecting configuration; not an unbiased independent final test',data_sha256=complete['all_blocks_sha256'])
    protocol_path=out/'protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text())==protocol
    else:protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
    parts=[]
    for seq in sequences:
        train=data[~data.pc_name.eq(seq)];test=data[data.pc_name.eq(seq)].reset_index(drop=True)
        pending={}
        for name,(features,balanced) in configs.items():
            dest=out/f'{name}__{seq}.csv'
            if dest.exists():parts.append(pd.read_csv(dest));continue
            ppath=out/f'{name}__{seq}.predictions.csv'
            if ppath.exists():prediction=pd.read_csv(ppath)
            else:
                print('FIT',name,'held-out:',seq,'train',len(train),'valid',len(test),flush=True)
                bundle=fit(train,features,balanced);p,rho,k=predict(bundle,test)
                prediction=test[['pc_name','rate_idx','block_id','rho_label','num_points']].copy()
                prediction['config']=name;prediction['cap_true']=abs(test.rho_label-10)<=.500001/test.num_points
                prediction['cap_pred']=p>=.5;prediction['cap_probability']=p;prediction['rho_raw_pred']=rho
                prediction['k_pred']=k;prediction['rho_pred']=k/test.num_points.to_numpy()
                temp=ppath.with_suffix('.tmp');prediction.to_csv(temp,index=False);temp.replace(ppath)
            assert (prediction.block_id.to_numpy()==test.block_id.to_numpy()).all() and (prediction.rate_idx.to_numpy()==test.rate_idx.to_numpy()).all()
            pending[name]=dict(prediction=prediction,metrics=[])
        if not pending:continue
        for i,row in test.iterrows():
            ks={int(a['prediction'].k_pred.iloc[i]) for a in pending.values()}
            with np.load(root/row.candidate_cache) as cache:
                assert len(cache['original'])==row.num_points
                exact={r['k']:r for r in prefix_curve(cache['original'],cache['candidates'],ks)}
            with np.load(root/row.curve_file) as c:oracle=float(np.min(np.maximum(c['mse_ab'],c['mse_ba'])))
            for name,value in pending.items():
                measurement=exact[int(value['prediction'].k_pred.iloc[i])]
                mse=max(measurement['mse_ab'],measurement['mse_ba']);loss=regret(oracle,mse)
                value['metrics'].append(dict(exact_regret_db=loss,selection_regret_capped30_db=min(30.,loss),
                    oracle_mse=oracle,predicted_mse=mse,nonfinite_regret=not np.isfinite(loss),
                    prediction_better_than_sampled_oracle=mse<oracle-1e-12,psnr_pred=measurement['psnr_sym']))
            if i%100==0:print('EXACT D1',seq,i+1,'/',len(test),flush=True)
        for name,value in pending.items():
            result=pd.concat([value['prediction'],pd.DataFrame(value['metrics'])],axis=1)
            dest=out/f'{name}__{seq}.csv';temp=dest.with_suffix('.csv.tmp');result.to_csv(temp,index=False);temp.replace(dest)
            parts.append(result)
    predictions=pd.concat(parts,ignore_index=True)
    summaries=[]
    for (config,seq,rate),g in predictions.groupby(['config','pc_name','rate_idx']):
        pos=g.cap_true;pred=g.cap_pred;tp=int((pos&pred).sum());finite=g.exact_regret_db[np.isfinite(g.exact_regret_db)]
        summaries.append(dict(config=config,sequence=seq,group=GROUPS[seq],rate=int(rate),n=len(g),
            rho_mae=abs(g.rho_pred-g.rho_label).mean(),selection_regret_capped30_db=g.selection_regret_capped30_db.mean(),
            exact_finite_regret_mean_db=finite.mean() if len(finite) else np.nan,nonfinite_count=int(g.nonfinite_regret.sum()),
            hit_005db_percent=100*(g.exact_regret_db<=.05).mean(),better_than_sampled_oracle_count=int(g.prediction_better_than_sampled_oracle.sum()),
            precision_cap=tp/int(pred.sum()) if pred.sum() else np.nan,recall_cap=tp/int(pos.sum()) if pos.sum() else np.nan))
    summary=pd.DataFrame(summaries);summary.to_csv(out/'metrics_by_sequence_rate.csv',index=False)
    sequence=[]
    for (name,seq),g in predictions.groupby(['config','pc_name']):
        sequence.append(dict(config=name,sequence=seq,group=GROUPS[seq],n=len(g),
            selection_regret_capped30_db=g.selection_regret_capped30_db.mean(),rho_mae=abs(g.rho_pred-g.rho_label).mean(),
            hit_005db_percent=100*(g.exact_regret_db<=.05).mean(),nonfinite_count=int(g.nonfinite_regret.sum())))
    sequence=pd.DataFrame(sequence);sequence.to_csv(out/'metrics_by_sequence.csv',index=False)
    sequence.groupby(['config','group'])[['selection_regret_capped30_db','rho_mae','hit_005db_percent']].mean().to_csv(out/'metrics_by_content_group.csv')
    ranking=[]
    for name,g in sequence.groupby('config'):
        worst=g.loc[g.selection_regret_capped30_db.idxmax()]
        ranking.append(dict(config=name,macro_regret_db=g.selection_regret_capped30_db.mean(),worst_sequence=worst.sequence,
            worst_sequence_regret_db=worst.selection_regret_capped30_db,macro_rho_mae=g.rho_mae.mean(),
            macro_hit_005db_percent=g.hit_005db_percent.mean(),nonfinite_count=int(g.nonfinite_count.sum())))
    ranking=pd.DataFrame(ranking).sort_values(['macro_regret_db','worst_sequence_regret_db','config'])
    ranking.to_csv(out/'model_ranking.csv',index=False)
    chosen=ranking.iloc[0].config;features,balanced=configs[chosen]
    final=fit(data,features,balanced)
    final.update(training_sequences=sequences,holdout=None,codec_metadata=manifest['codec'],
        final_training_metadata=dict(protocol=protocol,chosen_configuration=chosen,rows=len(data),deployment_status='Experimental; codec adapter/evaluation pending'))
    dest=out/'selected_all6.joblib';tmp=dest.with_suffix('.tmp');joblib.dump(final,tmp,compress=3);tmp.replace(dest)
    weight_table=pd.DataFrame(dict(sequence=data.pc_name,num_points=data.num_points,rate=data.rate_idx,weight=weights(data)))
    weight_table.groupby('sequence').agg(rows=('weight','size'),weight_per_row=('weight','first'),total_weight=('weight','sum')).to_csv(out/'training_weights_by_sequence.csv')
    soft=[]
    for (seq,rate),g in data.groupby(['pc_name','rate_idx']):
        for scope,part in [('all',g),('rho_le_1p2',g[g.rho_label<=1.2])]:
            for f in EXTRA:
                soft.append(dict(sequence=seq,rate=rate,scope=scope,feature=f,n=len(part),
                    spearman=part[f].corr(part.rho_label,method='spearman') if len(part)>1 and part[f].nunique()>1 and part.rho_label.nunique()>1 else np.nan,
                    median_ratio_to_rho=(part[f]/part.rho_label).median() if len(part) else np.nan))
    pd.DataFrame(soft).to_csv(out/'soft_feature_diagnostics.csv',index=False)
    lines=['# Validation sáu sequence phát triển','',
        'ExtraTrees hai tầng; 300 cây; cap threshold cố định 0,5; regressor học log(rho) trên non-cap. So trọng số đều theo sequence với không trọng số. D1 được tính chính xác từ candidate tại K dự đoán.', '',
        '| Cấu hình | Mất D1 macro, chặn 30 dB | Sequence tệ nhất | Mất D1 sequence tệ nhất | MAE rho macro |','|---|---:|---|---:|---:|']
    for r in ranking.itertuples():lines.append(f'| {r.config} | {r.macro_regret_db:.5f} | {r.worst_sequence} | {r.worst_sequence_regret_db:.5f} | {r.macro_rho_mae:.5f} |')
    lines+=['',f'Cấu hình được chọn: **{chosen}**. Chưa thay model trong codec.','',
        'Đây là validation chọn cấu hình, không phải test độc lập. Thaidancer đã thuộc development. Bốn dataset ngoài còn lại không tham gia fit/chọn cấu hình nhưng đã được xem kết quả trước đây.', '',
        'D1 block khác PSNR toàn cloud. Mất mát so với oracle tốt nhất trong các K đã quét, không phải tối ưu liên tục tuyệt đối. Oracle MSE=0 nhưng dự đoán MSE>0 cho mất mát vô hạn; chỉ chặn 30 dB cho tiêu chí chọn, vẫn báo số trường hợp vô hạn.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(ranking.to_string(index=False),flush=True);print('COMPLETE six-sequence validation; codec evaluation pending',flush=True)

if __name__=='__main__':main()
