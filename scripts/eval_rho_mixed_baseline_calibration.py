"""Exact full-cloud NN for mixed baseline/model outputs, without tree retraining.

Prespecified subset: first five seeds for EACH split style and four fractions.
Calibration targets are recorded DEFAULT-baseline rho, not grid-oracle labels.
40 partitions x 5 rates x 3 mixed methods. Frozen payload replay, not encode timing.
"""
import argparse
import gzip
import hashlib
import io
import json
import pickle
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from export_rho_g_curves import prefix_curve
from eval_thaidancer_scalar_calibration import CACHE,chosen_k,psnr
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from compute_bd_d1 import bj_delta
OUT=ROOT/'results/rho_mixed_calibration_l16'
SEQ='Thaidancer_viewdep_vox12'

def serialized(content,path):
    stream=io.BytesIO()
    with gzip.GzipFile(filename=str(path),mode='wb',fileobj=stream,mtime=0) as f:pickle.dump(content,f,pickle.HIGHEST_PROTOCOL)
    return stream.getvalue()

def data_and_plans(repeats):
    source=CACHE/'all_blocks.csv';data=pd.read_csv(source)
    pred=pd.read_csv(ROOT/'results/rho_l16_followup/diagnostics/thaidancer_frozen_prediction_vs_oracle.csv')
    data=data.merge(pred[['block_id','rate_idx','raw_rho','rho','k']],on=['block_id','rate_idx'],validate='one_to_one')
    assert len(data)==1305
    assert np.array_equal([chosen_k(r,1.) for r in data.itertuples()],data.k.to_numpy())
    plans=json.loads((ROOT/'results/rho_scalar_calibration_l16/splits.json').read_text())
    selected=[]
    for p in plans:
        if p['repeat']>=repeats:continue
        cal=data[data.block_id.isin(p['calibration_ids'])]
        assert not set(p['calibration_ids'])&set(p['heldout_ids'])
        ratios=(cal.baseline_k/cal.num_points)/cal.raw_rho
        by_rate={str(int(rate)):float(ratios.loc[g.index].median()) for rate,g in cal.groupby('rate_idx')}
        pool=float(ratios[cal.rate_idx.ge(2)].median())
        selected.append({**p,'c_by_rate':by_rate,'c_pool_R234':pool,
            'case':f"{p['kind']}_rep{p['repeat']:02d}_f{round(p['fraction']*100):02d}"})
    return data,selected,source

def counts(row,plan,method):
    if int(row.block_id) in plan['calibration_ids']:return int(row.baseline_k)
    c=1. if method=='mixed_direct' else plan['c_by_rate'][str(int(row.rate_idx))]
    if method=='pooled_R234' and row.rate_idx>=2:c=plan['c_pool_R234']
    return chosen_k(row,c)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repeats',type=int,default=5);args=ap.parse_args()
    assert 1<=args.repeats<=20
    OUT.mkdir(exist_ok=True)
    for d in ['streams','local_metrics']:(OUT/d).mkdir(exist_ok=True)
    data,plans,source=data_and_plans(args.repeats)
    protocol=dict(repeats_per_split=args.repeats,fractions=[.02,.05,.1,.2],splits=['random','spatial_guard1'],
        subset='First prespecified seeds; no selection by quality. All four label budgets retained.',
        calibration='Median((baseline K/N)/raw model rho), fitted only on calibration block IDs. Either five rate scalars, or R0/R1 separately and one scalar pooled across R2/R3/R4.',
        mixture='Calibration blocks use baseline K; EVERY other block (including old guard band) uses model*c. Original cloud remains complete.',
        quality='Exact full-cloud NN, both directions, plus separately grouped held-out owner contributions with full-cloud neighbors; measured bpp from valid same-payload gzip streams.',
        estimate='Separate block-local NN aggregation is compared to exact full-cloud scores, never used to choose settings.',
        time='Replay NN and gzip costs are not encoder time. Historical tuned-baseline times are reference only; no speedup claim for this replay.',
        deployment_status='Diagnostic adaptation on already-inspected Thaidancer; frozen ExtraTrees and original encoder unchanged',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:path.write_text(json.dumps(protocol,indent=2)+'\n')
    (OUT/'plans.json').write_text(json.dumps(plans,indent=2)+'\n')
    tuned=pd.read_csv(ROOT/'results/fixed_topk_param_sweep_small_v2/metrics_d1d2_partial_with_default.csv')
    tuned=tuned[(tuned.dataset==SEQ)&(tuned.experiment=='p010_f20_p5')].sort_values('rate').set_index('rate')
    recorded=pd.read_csv(ROOT/'results/rho_external_l16/comparison.csv');recorded=recorded[recorded.dataset.eq(SEQ)].set_index('rate')
    refs=pd.read_csv(ROOT/'results/rho_external_l16/baseline_reference/summary.csv');refs=refs[refs.dataset.eq(SEQ)].set_index('rate')
    result_path=OUT/'exact_nn_by_case_rate.csv'
    results=pd.read_csv(result_path).to_dict('records') if result_path.exists() else []
    prior={(r['case'],int(r['rate']),r['method']) for r in results}
    methods=['mixed_direct','per_rate','pooled_R234']
    for rate,g in data.groupby('rate_idx'):
        g=g.sort_values('block_id');rows=list(g.itertuples());assert g.block_id.tolist()==list(range(261))
        base_path=Path(refs.loc[rate,'stream_file'])
        with gzip.open(base_path,'rb') as f:base_content=pickle.load(f)
        assert len(serialized(base_content,base_path))==base_path.stat().st_size,'Baseline gzip roundtrip mismatch'
        tpath=Path(tuned.loc[rate,'decoded_file'].replace('.geo.gz.geo_dec.ply','.geo.gz'))
        with gzip.open(tpath,'rb') as f:tuned_content=pickle.load(f)
        assert base_content[-2:]==tuned_content[-2:] and base_content[2:7]==tuned_content[2:7]
        vectors={('reference','baseline'):g.baseline_k.to_numpy(int),('reference','direct'):g.k.to_numpy(int),('reference','tuned'):tuned_content[0][:,0].astype(int)}
        for p in plans:
            for method in methods:vectors[(p['case'],method)]=np.asarray([counts(row,p,method) for row in rows],int)
        # Resume can skip completed rates entirely.
        if all((case,int(rate),method) in prior for case,method in vectors):continue
        blocks=[];orig=[];local=[]
        max_k=np.max(np.stack(list(vectors.values())),axis=0)
        for index,row in enumerate(rows):
            f=OUT/'local_metrics'/f'R{rate}_B{row.block_id}.csv'
            ks={int(v[index]) for v in vectors.values()}
            with np.load(CACHE/row.candidate_cache) as cache:
                original=cache['original'];candidate=cache['candidates']
                if f.exists():table=pd.read_csv(f);missing=ks-set(table.k.astype(int))
                else:table=pd.DataFrame();missing=ks
                if missing:
                    addition=pd.DataFrame(prefix_curve(original,candidate,missing));table=pd.concat([table,addition],ignore_index=True)
                    temp=f.with_suffix('.tmp');table.to_csv(temp,index=False);temp.replace(f)
                offset=np.asarray([row.block_x,row.block_y,row.block_z])*128
                orig.append(original+offset);blocks.append(candidate[:max_k[index]]+offset)
                local.append(table.set_index('k'))
            if index%100==0:print('PREPARE',rate,index+1,'/261',flush=True)
        original=np.concatenate(orig);n=g.num_points.to_numpy(int);n_total=int(n.sum());starts=np.r_[0,np.cumsum(n)[:-1]]
        ori_tree=cKDTree(original)
        ba_prefix=[np.r_[0.,np.cumsum(ori_tree.query(c,workers=8)[0]**2)] for c in blocks]
        planmap={p['case']:p for p in plans}
        for (case,method),ks in vectors.items():
            if (case,int(rate),method) in prior:continue
            tic=time.monotonic();rec=np.concatenate([b[:k] for b,k in zip(blocks,ks)])
            ab_dist2=cKDTree(rec).query(original,workers=8)[0]**2
            ab_sums=np.add.reduceat(ab_dist2,starts)
            ba_sums=np.asarray([prefix[k] for prefix,k in zip(ba_prefix,ks)])
            ab=float(ab_sums.sum()/n_total);ba=float(ba_sums.sum()/ks.sum())
            score=psnr(max(ab,ba));score_ab=psnr(ab)
            local_ab=sum(float(t.loc[k,'mse_ab'])*nn for t,k,nn in zip(local,ks,n))/n_total
            local_ba=sum(float(t.loc[k,'mse_ba'])*k for t,k in zip(local,ks))/ks.sum()
            payload=[ks.astype(base_content[0].dtype).reshape(-1,1)]+list(base_content[1:])
            stream=serialized(payload,base_path)
            # Check the materialized stream, not only its byte count.
            restored=pickle.loads(gzip.decompress(stream))
            assert np.array_equal(restored[0][:,0],ks) and restored[-2:]==base_content[-2:]
            if method in ['baseline','direct','tuned']:
                expected=recorded.loc[rate,'baseline_d1_psnr_sym' if method=='baseline' else 'model_d1_psnr_sym'] if method!='tuned' else tuned.loc[rate,'d1_psnr_sym']
                np.testing.assert_allclose(score,expected,atol=1e-6)
            row=dict(case=case,rate=int(rate),method=method,split='reference',repeat=-1,fraction=0.,n_calibration=0,
                n_heldout=261,c=np.nan,bpp=len(stream)*8/n_total,bytes=len(stream),psnr_sym=score,psnr_ab=score_ab,
                mse_ab=ab,mse_ba=ba,local_aggregate_psnr=psnr(max(local_ab,local_ba)),local_aggregate_psnr_ab=psnr(local_ab),
                nn_replay_sec=time.monotonic()-tic,held_owner_psnr=score,held_local_aggregate_psnr=psnr(max(local_ab,local_ba)))
            if case!='reference':
                p=planmap[case];held=np.isin(g.block_id.to_numpy(),p['heldout_ids'])
                c=1. if method=='mixed_direct' else p['c_by_rate'][str(int(rate))]
                if method=='pooled_R234' and rate>=2:c=p['c_pool_R234']
                held_ab=float(ab_sums[held].sum()/n[held].sum());held_ba=float(ba_sums[held].sum()/ks[held].sum())
                hla=sum(float(local[i].loc[ks[i],'mse_ab'])*n[i] for i in np.flatnonzero(held))/n[held].sum()
                hlb=sum(float(local[i].loc[ks[i],'mse_ba'])*ks[i] for i in np.flatnonzero(held))/ks[held].sum()
                row.update(split=p['kind'],repeat=p['repeat'],fraction=p['fraction'],n_calibration=p['n_calibration'],
                    n_heldout=int(held.sum()),c=c,held_owner_psnr=psnr(max(held_ab,held_ba)),held_local_aggregate_psnr=psnr(max(hla,hlb)))
                path=OUT/'streams'/case/f'{method}_R{rate}.geo.gz';path.parent.mkdir(exist_ok=True)
                path.write_bytes(stream)
            results.append(row)
            pd.DataFrame(results).to_csv(result_path,index=False)
            print('EXACT MIXED',rate,case,method,f'{score:.5f}',flush=True)
    frame=pd.DataFrame(results)
    assert len(frame)==5*(3+len(plans)*3)
    b=frame[(frame.case=='reference')&(frame.method=='baseline')].set_index('rate')
    t=frame[(frame.case=='reference')&(frame.method=='tuned')].set_index('rate')
    frame['delta_vs_default_db']=frame.psnr_sym-frame.rate.map(b.psnr_sym)
    frame['delta_vs_tuned_db']=frame.psnr_sym-frame.rate.map(t.psnr_sym)
    # Estimator error in DELTAS, with the same estimator used for baseline.
    frame['estimated_delta_vs_default_db']=frame.local_aggregate_psnr-frame.rate.map(b.local_aggregate_psnr)
    frame['delta_estimation_error_db']=frame.estimated_delta_vs_default_db-frame.delta_vs_default_db
    frame.to_csv(result_path,index=False)
    bd=[]
    for (case,method),g in frame.groupby(['case','method']):
        if case=='reference' and method=='baseline':continue
        g=g.sort_values('rate')
        entry=dict(case=case,method=method,split=g.split.iloc[0],repeat=int(g.repeat.iloc[0]),fraction=g.fraction.iloc[0])
        for label,anchor in [('default',b),('tuned',t)]:
            for metric in ['sym','ab']:
                p='psnr_'+metric
                valid=bool(np.all(np.diff(g.bpp)>0) and np.all(np.diff(g[p])>0) and np.all(np.diff(anchor[p])>0)
                    and max(anchor[p].min(),g[p].min())<min(anchor[p].max(),g[p].max()))
                entry[f'bd_status_{metric}_vs_{label}']='ok' if valid else 'nonmonotone_or_no_overlap'
                entry[f'bd_rate_{metric}_vs_{label}_percent']=bj_delta(anchor.bpp,anchor[p],g.bpp,g[p],mode=1) if valid else np.nan
                entry[f'bd_psnr_{metric}_vs_{label}_db']=bj_delta(anchor.bpp,anchor[p],g.bpp,g[p],mode=0) if valid else np.nan
        bd.append(entry)
    bd=pd.DataFrame(bd);bd.to_csv(OUT/'bd_by_case.csv',index=False)
    mixed=bd[~bd.case.eq('reference')]
    mixed.groupby(['split','fraction','method']).agg(n_repeats=('repeat','nunique'),n_valid_bd=('bd_rate_sym_vs_tuned_percent','count'),
        bd_rate_vs_default_mean=('bd_rate_sym_vs_default_percent','mean'),bd_rate_vs_default_std=('bd_rate_sym_vs_default_percent','std'),
        bd_rate_vs_tuned_mean=('bd_rate_sym_vs_tuned_percent','mean'),bd_rate_vs_tuned_std=('bd_rate_sym_vs_tuned_percent','std'),
        bd_psnr_vs_tuned_mean=('bd_psnr_sym_vs_tuned_db','mean')).to_csv(OUT/'bd_summary.csv')
    frame[frame.case.ne('reference')].groupby(['split','fraction','method','rate']).agg(delta_vs_default_mean=('delta_vs_default_db','mean'),
        delta_vs_default_std=('delta_vs_default_db','std'),delta_vs_tuned_mean=('delta_vs_tuned_db','mean'),c_mean=('c','mean'),c_std=('c','std')).to_csv(OUT/'quality_summary_by_rate.csv')
    errors=frame[frame.case.ne('reference')].groupby(['method','rate']).delta_estimation_error_db.agg(['mean','std','min','max'])
    errors.to_csv(OUT/'block_estimator_error.csv')
    time_source=pd.read_csv(ROOT/'results/fixed_topk_param_sweep_small_v2/time_report_partial.csv')
    old=time_source[(time_source['PC Name']==SEQ)&(time_source.Test=='p010_f20_p5')]
    saving=100*(1-old.encode_test_sec.sum()/old.encode_default_sec.sum())
    manifest=dict(rows=len(frame),partitions=len(plans),repeats_per_split=args.repeats,
        tuned_historical_encode_saving_percent=float(saving),source_sha256=protocol['source_sha256'],
        tuned_bd_sym_vs_default=float(bd[(bd.case=='reference')&(bd.method=='tuned')].bd_rate_sym_vs_default_percent.iloc[0]))
    (OUT/'COMPLETE.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Cloud hỗn hợp: calibration bằng baseline, còn lại model × c','',
        f'Đã tính NN toàn cloud chính xác cho {len(plans)} phép chia: {args.repeats} seeds đầu của random/spatial × bốn tỉ lệ 2/5/10/20%, đủ năm rate. Cây không train lại; c chỉ học từ baseline K/N của block calibration.', '',
        'R0/R1 luôn fit theo rate. pooled_R234 dùng chung một hệ số cho R2–R4. Toàn bộ block calibration dùng K baseline; các block khác (gồm vùng đệm cũ) dùng model × c. Báo chất lượng toàn cloud thực tế của hỗn hợp, và thêm đóng góp owner của phần giữ lại.', '',
        f'Baseline chỉnh tham số p010_f20_p5: tiết kiệm encode {saving:.3f}% trong lượt đo cũ. BD-Rate D1 đối xứng so default = {manifest["tuned_bd_sym_vs_default"]:+.6f}%; số +0,164% cũ là D1 AB một chiều, không phải cùng metric.', '',
        'Bpp tính từ bitstream gzip thực sự được ghi, giữ nguyên payload neural. Baseline gzip roundtrip cùng số byte; PSNR default/direct/tuned tái tạo khớp số đã đo trong 1e-6 dB. Đây là replay kiểm tra chất lượng, không có thời gian encode hỗn hợp mới. Không dùng nn_replay_sec làm thời gian encode.', '',
        'Xem bd_summary.csv (mean±std qua các seeds), bd_by_case.csv (từng phép chia), quality_summary_by_rate.csv và block_estimator_error.csv. Các mean/std mô tả các phép chia chồng lấn, không phải test độc lập.', '',
        'Chưa được kết luận vượt baseline chỉnh tham số về thời gian khi chưa có benchmark codec end-to-end cùng phiên, gồm chi phí chạy baseline trên block calibration và suy luận ML. Thaidancer đã là dữ liệu phát triển.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('COMPLETE exact mixed-cloud quality',flush=True)

if __name__=='__main__':main()
