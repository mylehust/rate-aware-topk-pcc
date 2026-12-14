"""Exact cross-block held-out NN spot check: spatial, repeat 0, 10% calibration.

This fixed first split checks the block-aggregate estimator; it does not replace
20-repeat uncertainty estimates or claim an independent final test.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from eval_thaidancer_scalar_calibration import OUT,CACHE,chosen_k,psnr


def main():
    data=pd.read_csv(CACHE/'all_blocks.csv')
    root=Path(__file__).resolve().parents[1]
    pred=pd.read_csv(root/'results/rho_l16_followup/diagnostics/thaidancer_frozen_prediction_vs_oracle.csv')
    data=data.merge(pred[['block_id','rate_idx','raw_rho']],on=['block_id','rate_idx'],validate='one_to_one')
    plans=json.loads((OUT/'splits.json').read_text())
    plan=next(p for p in plans if p['kind']=='spatial_guard1' and p['repeat']==0 and p['fraction']==.1)
    held=pd.read_csv(OUT/'heldout_results.csv')
    held=held[(held.split=='spatial_guard1')&(held.repeat==0)&(held.fraction==.1)]
    destination=OUT/'heldout_exact_nn_spot_check.csv'
    result=pd.read_csv(destination).to_dict('records') if destination.exists() else []
    existing={(int(r['rate']),r['method']) for r in result}
    for rate,g in data[data.block_id.isin(plan['heldout_ids'])].groupby('rate_idx'):
        methods=['baseline','direct','adapt_common','adapt_by_rate']
        if all((int(rate),m) in existing for m in methods):continue
        original=[];blocks=[]
        for row in g.itertuples():
            with np.load(CACHE/row.candidate_cache) as cache:
                offset=np.asarray([row.block_x,row.block_y,row.block_z])*128
                original.append(cache['original']+offset)
                ks={'baseline':int(row.baseline_k),'direct':chosen_k(row,1.),'adapt_common':chosen_k(row,plan['c_common']),
                    'adapt_by_rate':chosen_k(row,plan['c_by_rate'][str(rate)])}
                blocks.append((cache['candidates'][:max(ks.values())]+offset,ks))
        original=np.concatenate(original);tree=cKDTree(original)
        ba=[np.r_[0.,np.cumsum(tree.query(c,workers=8)[0]**2)] for c,_ in blocks]
        for method in methods:
            if (int(rate),method) in existing:continue
            rec=np.concatenate([c[:k[method]] for c,k in blocks])
            ab=float(np.mean(cKDTree(rec).query(original,workers=8)[0]**2))
            mse_ba=float(sum(prefix[k[method]] for prefix,(_,k) in zip(ba,blocks))/len(rec))
            estimate=held[(held.rate==rate)&(held.method==method)].iloc[0]
            result.append(dict(rate=int(rate),method=method,n_heldout=plan['n_heldout'],exact_heldout_psnr=psnr(max(ab,mse_ba)),
                local_aggregate_psnr=estimate.aggregate_psnr_estimate,estimated_delta_vs_baseline_db=estimate.delta_vs_baseline_db))
            pd.DataFrame(result).to_csv(destination,index=False)
            print('EXACT HELDOUT NN',rate,method,flush=True)
    frame=pd.DataFrame(result)
    baseline=frame[frame.method.eq('baseline')].set_index('rate').exact_heldout_psnr
    frame['exact_delta_vs_baseline_db']=frame.exact_heldout_psnr-frame.rate.map(baseline)
    frame['delta_estimation_error_db']=frame.estimated_delta_vs_baseline_db-frame.exact_delta_vs_baseline_db
    frame.to_csv(destination,index=False)
    lines=['# Kiểm tra sai số ước lượng MSE theo block','',
        'Phép chia cố định: spatial_guard1, repeat=0, hiệu chỉnh 10%. Original và reconstruction chỉ gồm block giữ lại; nearest neighbor được tìm xuyên các block giữ lại. Không có điểm từ vùng hiệu chỉnh hoặc vùng đệm. Đây là spot check, không thay cho 20 phép chia.', '',
        '| Rate | Phương án | ΔD1 ước lượng theo block | ΔD1 held-out NN chính xác |','|---|---|---:|---:|']
    for r in frame.itertuples():lines.append(f'| R{r.rate} | {r.method} | {r.estimated_delta_vs_baseline_db:+.4f} | {r.exact_delta_vs_baseline_db:+.4f} |')
    lines+=['', 'Nếu hai cột chênh lớn, không dùng mean±std của ước lượng block như bằng chứng chất lượng toàn cloud. Cần đo chính xác nhiều phép chia trước khi chọn cấu hình triển khai.']
    (OUT/'HELDOUT_NN_CHECK.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
