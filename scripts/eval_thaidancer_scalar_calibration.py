"""Frozen-model scalar adaptation: exact global diagnostic and held-out replay.

Spatial calibration regions are half-spaces of occupied block centers; a one-block
Chebyshev guard band is excluded from evaluation. Random comparison has no guard.
No ExtraTrees fitting. All model/label choices and reporting roles are explicit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from export_rho_g_curves import prefix_curve

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/rho_scalar_calibration_l16'
CACHE=OUT/'thaidancer_cache'
FACTORS=np.round(np.arange(.90,1.0001,.01),2)
FRACTIONS=[.02,.05,.10,.20]

def psnr(mse,peak=4095.):return np.inf if mse==0 else float(10*np.log10(3*peak**2/mse))

def chosen_k(row,c):
    return max(1,min(int(row.num_candidates),int(row.num_points*10),round(row.num_points*min(10.,max(1/row.num_points,row.raw_rho*c)))))

def delta(a,b):return 0. if a==b else a-b

def make_splits(data):
    geo=data[data.rate_idx.eq(0)].sort_values('block_id')
    ids=geo.block_id.to_numpy(int);coords=geo[['block_x','block_y','block_z']].to_numpy(float)
    assert len(ids)==261 and len(np.unique(coords,axis=0))==261
    plans=[]
    for kind in ['random','spatial_guard1']:
        for repeat in range(20):
            rng=np.random.default_rng(repeat)
            if kind=='random':order=rng.permutation(len(ids))
            else:
                direction=rng.normal(size=3);direction/=np.linalg.norm(direction)
                order=np.argsort(coords@direction,kind='stable')
            for fraction in FRACTIONS:
                count=max(1,round(len(ids)*fraction));cal=ids[order[:count]]
                is_cal=np.isin(ids,cal);held=~is_cal
                if kind=='spatial_guard1':
                    dist=np.max(abs(coords[:,None,:]-coords[is_cal][None,:,:]),axis=2)
                    held&=np.min(dist,axis=1)>1
                assert held.sum()>0 and not np.any(np.isin(ids[held],cal))
                selected=data[data.block_id.isin(cal)]
                coefficients={str(rate):float((g.rho_label/g.raw_rho).median()) for rate,g in selected.groupby('rate_idx')}
                common=float((selected.rho_label/selected.raw_rho).median())
                plans.append(dict(kind=kind,repeat=repeat,fraction=fraction,calibration_ids=cal.tolist(),heldout_ids=ids[held].tolist(),
                    n_calibration=count,n_heldout=int(held.sum()),n_guard=int((~is_cal&~held).sum()),
                    calibration_block_rates=len(selected),label_evaluations=int(selected.label_evals.sum()),
                    c_common=common,c_by_rate=coefficients))
    return plans

def global_diagnostic(data,peak):
    destination=OUT/'global_constant_c_rd.csv'
    existing=pd.read_csv(destination).to_dict('records') if destination.exists() else []
    prior={(int(r['rate']),r['method']) for r in existing}
    recorded_reference=pd.read_csv(ROOT/'results/rho_external_l16/comparison.csv')
    recorded_reference=recorded_reference[recorded_reference.dataset.eq('Thaidancer_viewdep_vox12')].set_index('rate')
    for rate,g in data.groupby('rate_idx'):
        methods={'baseline':None,'fine_oracle':None,**{f'c_{c:.2f}':float(c) for c in FACTORS}}
        if all((int(rate),method) in prior for method in methods):continue
        blocks=[];original=[]
        for row in g.itertuples():
            with np.load(CACHE/row.candidate_cache) as cache:
                offset=np.asarray([row.block_x,row.block_y,row.block_z])*128
                original.append(cache['original']+offset)
                ks={method:(int(row.baseline_k) if method=='baseline' else int(row.k_label) if method=='fine_oracle' else chosen_k(row,c)) for method,c in methods.items()}
                blocks.append((cache['candidates'][:max(ks.values())]+offset,ks))
        original=np.concatenate(original);tree=cKDTree(original)
        prefix_ba=[np.r_[0.,np.cumsum(tree.query(candidates,workers=8)[0]**2)] for candidates,_ in blocks]
        for method in methods:
            if (int(rate),method) in prior:continue
            rec=np.concatenate([candidates[:ks[method]] for candidates,ks in blocks])
            ab=float(np.mean(cKDTree(rec).query(original,workers=8)[0]**2))
            ba=float(sum(prefix[ks[method]] for prefix,(_,ks) in zip(prefix_ba,blocks))/len(rec))
            score=psnr(max(ab,ba),peak)
            if method in ['baseline','c_1.00']:
                column='baseline_d1_psnr_sym' if method=='baseline' else 'model_d1_psnr_sym'
                np.testing.assert_allclose(score,recorded_reference.loc[rate,column],atol=1e-6)
            existing.append(dict(rate=int(rate),method=method,c=methods[method] if methods[method] is not None else np.nan,
                original_points=len(original),decoded_points=len(rec),mse_ab=ab,mse_ba=ba,psnr_sym=score))
            pd.DataFrame(existing).to_csv(destination,index=False)
            print('GLOBAL',rate,method,score,flush=True)
    result=pd.DataFrame(existing)
    recorded=pd.read_csv(ROOT/'results/rho_external_l16/comparison.csv');recorded=recorded[recorded.dataset.eq('Thaidancer_viewdep_vox12')].set_index('rate')
    for rate,g in result.groupby('rate'):
        b=float(g[g.method.eq('baseline')].psnr_sym.iloc[0])
        m=float(g[g.method.eq('c_1.00')].psnr_sym.iloc[0])
        np.testing.assert_allclose(b,recorded.loc[rate,'baseline_d1_psnr_sym'],atol=1e-6)
        np.testing.assert_allclose(m,recorded.loc[rate,'model_d1_psnr_sym'],atol=1e-6)
    base=result[result.method.eq('baseline')].set_index('rate').psnr_sym
    result['delta_vs_baseline_db']=result.psnr_sym-result.rate.map(base)
    result.to_csv(destination,index=False)
    return result

def heldout_replay(data,plans,peak,coefficients):
    destination=OUT/'heldout_results.csv'
    if destination.exists():return pd.read_csv(destination)
    # Per-block exact metrics are resumable; no interpolation at calibrated K.
    metric_dir=OUT/'heldout_block_metrics';metric_dir.mkdir(exist_ok=True)
    lookup={}
    for index,row in enumerate(data.itertuples()):
        file=metric_dir/f'R{row.rate_idx}_B{row.block_id}.csv'
        if file.exists():table=pd.read_csv(file)
        else:
            ks={int(row.baseline_k),int(row.k_label),chosen_k(row,1.)}
            prior_c=coefficients[str(row.rate_idx)] if row.rho<=2 else 1.
            ks.add(chosen_k(row,prior_c))
            for plan in plans:
                if int(row.block_id) in plan['heldout_ids']:
                    ks.add(chosen_k(row,plan['c_common']))
                    ks.add(chosen_k(row,plan['c_by_rate'][str(row.rate_idx)]))
            with np.load(CACHE/row.candidate_cache) as cache:table=pd.DataFrame(prefix_curve(cache['original'],cache['candidates'],ks))
            tmp=file.with_suffix('.tmp');table.to_csv(tmp,index=False);tmp.replace(file)
        lookup[(int(row.rate_idx),int(row.block_id))]=table.set_index('k')
        if index%50==0:print('HELDOUT exact block metrics',index+1,'/1305',flush=True)
    results=[]
    for plan in plans:
        for rate,part in data[data.block_id.isin(plan['heldout_ids'])].groupby('rate_idx'):
            methods={'baseline':None,'direct':1.,'fine_oracle':None,'adapt_common':plan['c_common'],
                'adapt_by_rate':plan['c_by_rate'][str(rate)],'train_oof_lowpred_by_rate':coefficients[str(rate)]}
            measurements={}
            for method,c in methods.items():
                ab=ba=0.;n=k_total=0;rho_errors=[];per_block_psnr=[]
                for row in part.itertuples():
                    if method=='baseline':k=int(row.baseline_k)
                    elif method=='fine_oracle':k=int(row.k_label)
                    else:k=chosen_k(row,1. if method=='train_oof_lowpred_by_rate' and row.rho>2 else c)
                    metric=lookup[(int(rate),int(row.block_id))].loc[k]
                    ab+=metric.mse_ab*row.num_points;ba+=metric.mse_ba*k;n+=int(row.num_points);k_total+=k
                    rho_errors.append(abs(k/row.num_points-row.rho_label))
                    per_block_psnr.append(float(metric.psnr_sym))
                score=psnr(max(ab/n,ba/k_total),peak)
                measurements[method]=dict(aggregate_psnr_estimate=score,mse_ab=ab/n,mse_ba=ba/k_total,
                    original_points=n,decoded_points=k_total,rho_mae=float(np.mean(rho_errors)))
            for method,m in measurements.items():
                results.append(dict(split=plan['kind'],repeat=plan['repeat'],fraction=plan['fraction'],rate=int(rate),method=method,
                    n_calibration=plan['n_calibration'],n_heldout=plan['n_heldout'],n_guard=plan['n_guard'],
                    calibration_block_rates=plan['calibration_block_rates'],label_evaluations=plan['label_evaluations'],c=(plan['c_common'] if method=='adapt_common' else plan['c_by_rate'][str(rate)] if method=='adapt_by_rate' else coefficients[str(rate)] if method=='train_oof_lowpred_by_rate' else np.nan),
                    delta_vs_baseline_db=delta(m['aggregate_psnr_estimate'],measurements['baseline']['aggregate_psnr_estimate']),
                    delta_vs_direct_db=delta(m['aggregate_psnr_estimate'],measurements['direct']['aggregate_psnr_estimate']),**m))
    frame=pd.DataFrame(results);frame.to_csv(destination,index=False);return frame

def main():
    OUT.mkdir(exist_ok=True)
    completed=json.loads((CACHE/'COLLECTION_COMPLETE.json').read_text());source=CACHE/'all_blocks.csv'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==completed['all_blocks_sha256']
    data=pd.read_csv(source);assert len(data)==1305 and data.pc_name.eq('Thaidancer_viewdep_vox12').all()
    predicted=pd.read_csv(ROOT/'results/rho_l16_followup/diagnostics/thaidancer_frozen_prediction_vs_oracle.csv')
    data=data.merge(predicted[['block_id','rate_idx','raw_rho','rho','k']],on=['block_id','rate_idx'],validate='one_to_one')
    assert np.array_equal([chosen_k(r,1.) for r in data.itertuples()],data.k.to_numpy())
    metrics=pd.read_csv(ROOT/'results/rho_external_l16/metrics_d1d2.csv');peak=float(metrics[metrics.dataset.eq('Thaidancer_viewdep_vox12')].peak.iloc[0])
    coefficients=json.loads((OUT/'train_only_coefficients.json').read_text())['coefficients_by_rate']
    plans=make_splits(data)
    protocol=dict(data_sha256=completed['all_blocks_sha256'],factor_grid=FACTORS.tolist(),fractions=FRACTIONS,repeats=20,
        calibration='c=median(fine rho_label/raw rho prediction); common or five rate coefficients. Same calibration block IDs across all rates. No trees refit.',
        spatial_split='Random projection of block centers; nearest round(fraction*261) blocks from one end. Exclude all held-out blocks within Chebyshev distance<=1 block of calibration region.',
        random_split='Nested random permutation per repeat, no buffer. Same label budget; held-out sizes differ and are reported.',
        global_diagnostic='Full Thaidancer clouds, exact cross-block NN, all labels/content used diagnostically; not a held-out score or chosen deployable c.',
        heldout_metric='Only held-out blocks. Sum MSE_AB*N divided by total N; sum MSE_BA*K divided by total K; max directions then PSNR. Block-local NN, approximate merged-cloud quality, not exact global PSNR.',
        uncertainty='20 repeats overlap; reported std is descriptive variability, not independent-test standard error',
        cohort='Thaidancer already inspected; diagnostic/adaptation experiment, no fresh independent-test claim',peak=peak)
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:p.write_text(json.dumps(protocol,indent=2)+'\n')
    (OUT/'splits.json').write_text(json.dumps(plans,indent=2)+'\n')
    global_curves=global_diagnostic(data,peak)
    held=heldout_replay(data,plans,peak,coefficients)
    summary=held.groupby(['split','fraction','rate','method']).agg(n_repeats=('repeat','nunique'),
        delta_vs_baseline_mean_db=('delta_vs_baseline_db','mean'),delta_vs_baseline_std_db=('delta_vs_baseline_db','std'),
        delta_vs_direct_mean_db=('delta_vs_direct_db','mean'),delta_vs_direct_std_db=('delta_vs_direct_db','std'),
        n_heldout_mean=('n_heldout','mean'),n_calibration=('n_calibration','first'),n_guard_mean=('n_guard','mean'),
        c_mean=('c','mean'),c_std=('c','std')).reset_index()
    summary.to_csv(OUT/'heldout_summary_by_rate.csv',index=False)
    macro=held.groupby(['split','fraction','repeat','method']).agg(delta_vs_baseline_db=('delta_vs_baseline_db','mean'),delta_vs_direct_db=('delta_vs_direct_db','mean')).reset_index()
    macro.groupby(['split','fraction','method']).agg(delta_vs_baseline_mean_db=('delta_vs_baseline_db','mean'),delta_vs_baseline_std_db=('delta_vs_baseline_db','std'),delta_vs_direct_mean_db=('delta_vs_direct_db','mean'),delta_vs_direct_std_db=('delta_vs_direct_db','std')).to_csv(OUT/'heldout_macro_summary.csv')
    lines=['# Hiệu chỉnh hệ số cho ExtraTrees — Thaidancer L16','',
        'Không train lại cây. Chẩn đoán c hằng dùng toàn cloud và nearest neighbor xuyên biên; mô phỏng adaptation chỉ đánh giá block giữ lại. Nhãn hiệu chỉnh đã làm mịn, gồm cả K baseline trong các K tham chiếu.', '',
        '## Hệ số hằng: chẩn đoán trên toàn bộ Thaidancer','',
        '| Rate | c tốt nhất trong lưới 0,90–1,00 | D1 model c=1 − baseline | D1 tại c tốt nhất − baseline | D1 tại c=0,94 − baseline |','|---|---:|---:|---:|---:|']
    for rate,g in global_curves.groupby('rate'):
        scan=g[g.method.str.startswith('c_')];best=scan.loc[scan.psnr_sym.idxmax()];direct=scan[scan.method.eq('c_1.00')].iloc[0]
        c94=scan[scan.method.eq('c_0.94')].iloc[0]
        lines.append(f'| R{rate} | {best.c:.2f} | {direct.delta_vs_baseline_db:+.4f} | {best.delta_vs_baseline_db:+.4f} | {c94.delta_vs_baseline_db:+.4f} |')
    lines+=['', 'Hệ số tốt nhất trong bảng được nhìn từ toàn bộ Thaidancer, chỉ là chẩn đoán. Không dùng nó làm hệ số học cho các phép chia giữ lại.', '',
        '## Adaptation: kết quả tổng hợp','',
        'Xem heldout_macro_summary.csv và heldout_summary_by_rate.csv: trung bình và độ lệch chuẩn qua 20 phép chia, đủ các tỉ lệ 2/5/10/20%, hai kiểu chia và hai cách học hệ số. Hiển thị cả direct, baseline, fine oracle và hệ số từ train OOF.', '',
        'Sai số gộp chỉ dùng block giữ lại; tính riêng hai chiều và trọng số N/K. Không coi đây là PSNR toàn cloud chính xác vì không tính NN xuyên biên block. Không báo BD-Rate từ đại lượng ước lượng này.', '',
        'Spatial dùng guard band một block; random không có guard. Số block test khác nhau nên chênh lệch không chỉ do ngẫu nhiên hay không; xem n_heldout và n_guard. Các phép chia lặp chồng lấn, std không phải sai số chuẩn của 20 dataset độc lập.', '',
        'Chi phí thu nhãn chưa được quy ra thời gian encode: báo số block-rate có nhãn và label_evaluations trong heldout_results.csv. Đây không phải phép đo speedup online.', '',
        'Hệ số OOF chỉ học từ năm sequence nguồn, gate rho_pred≤2; không dùng nhãn Thaidancer. Thaidancer đã được phân tích trước nên không gọi là test mới độc lập. Các số OOF là từ model train bốn sequence, chưa bảo đảm hệ số chuyển sang model train năm sequence.']
    macro_summary=pd.read_csv(OUT/'heldout_macro_summary.csv')
    lines+=['', '### Chênh D1 ước lượng so với baseline trên block giữ lại', '',
        '| Chia | Nhãn (% block) | Hệ số | Trung bình ± std qua 20 phép chia (dB) |',
        '|---|---:|---|---:|']
    for r in macro_summary[macro_summary.method.isin(['direct','adapt_common','adapt_by_rate','train_oof_lowpred_by_rate'])].itertuples():
        lines.append(f'| {r.split} | {100*r.fraction:.0f}% | {r.method} | {r.delta_vs_baseline_mean_db:+.4f} ± {r.delta_vs_baseline_std_db:.4f} |')
    spot_path=OUT/'heldout_exact_nn_spot_check.csv'
    if spot_path.exists():
        spot=pd.read_csv(spot_path)
        discrepancy=float(spot.delta_estimation_error_db.abs().max())
        warning=['', '## Phát hiện quan trọng về thước đo held-out', '',
            f'Spot check spatial/repeat=0/10% cho thấy sai số của chênh D1 ước lượng có thể tới {discrepancy:.4f} dB. Do đó các mean±std dựa trên cộng MSE block ở dưới không được dùng để kết luận chất lượng toàn cloud hoặc chọn cấu hình triển khai.', '',
            '[Bảng NN chính xác và giải thích](HELDOUT_NN_CHECK.md). Chỉ các block giữ lại được đưa vào cả original lẫn reconstruction; không dùng điểm hiệu chỉnh/vùng đệm. Cần kiểm tra NN chính xác nhiều phép chia để xác nhận độ ổn định.', '',
            '| Rate | Direct − baseline, NN chính xác | Hệ số theo rate − baseline, NN chính xác |', '|---|---:|---:|']
        for rate,g in spot.groupby('rate'):
            d=float(g[g.method.eq('direct')].exact_delta_vs_baseline_db.iloc[0]);a=float(g[g.method.eq('adapt_by_rate')].exact_delta_vs_baseline_db.iloc[0])
            warning.append(f'| R{rate} | {d:+.4f} | {a:+.4f} |')
        lines=lines[:2]+warning+lines[2:]
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(block_rates=1305,global_rows=len(global_curves),heldout_rows=len(held),repeats=20,data_sha256=completed['all_blocks_sha256']),indent=2)+'\n')
    print('COMPLETE scalar calibration diagnostic',flush=True)

if __name__=='__main__':main()
