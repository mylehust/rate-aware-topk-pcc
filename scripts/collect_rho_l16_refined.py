"""Resume fine D1 label collection on TRAIN sequences only, using frozen payloads.

Global 0.1 grid + log-spaced local grid (max log step .0025) in the
neighboring coarse interval; include recorded baseline K. Save every curve.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from export_rho_g_curves import prefix_curve

OUT=ROOT/'results/topk_block_dataset_l16_refined_v2'
SOURCE=ROOT/'results/topk_block_dataset_l16_v1/all_blocks.csv'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def fine_rhos(center,step):
    lo=max(.1,center-.1);hi=min(10.,center+.1)
    return np.exp(np.linspace(np.log(lo),np.log(hi),max(2,int(np.ceil(np.log(hi/lo)/step))+1)))

def refine(block,candidates,baseline_k,step):
    n=len(block);m=len(candidates)
    k_for=lambda rho:max(1,min(m,round(n*rho)))
    coarse=set(k_for(r) for r in np.arange(.1,10.0001,.1))
    initial=prefix_curve(block,candidates,coarse|{baseline_k,k_for(1.)})
    best_coarse=min((r for r in initial if r['k'] in coarse),key=lambda r:(max(r['mse_ab'],r['mse_ba']),r['k']))
    fine=set(k_for(r) for r in fine_rhos(best_coarse['rho'],step))
    known={r['k']:r for r in initial}
    missing=fine-set(known)
    if missing:known.update({r['k']:r for r in prefix_curve(block,candidates,missing)})
    rows=[known[k] for k in sorted(known)]
    best=min(rows,key=lambda r:(max(r['mse_ab'],r['mse_ba']),r['k']))
    arrays={key:np.asarray([r[key] for r in rows]) for key in rows[0]}
    arrays['fine_mask']=np.asarray([r['k'] in fine for r in rows])
    arrays['coarse_mask']=np.asarray([r['k'] in coarse for r in rows])
    arrays['baseline_k']=np.asarray(baseline_k)
    return best,arrays,best_coarse

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--log-step',type=float,default=.0025)
    ap.add_argument('--limit-per-sequence-rate',type=int,default=0,help='Smoke test only; resumable into full collection')
    args=ap.parse_args();os.chdir(ROOT)
    if not 0<args.log_step<=.01:raise ValueError('Invalid log step')
    import torch,dl_coding_model,pc2vox,loss_functions
    from collect_topk_tree_data import compute_score_features
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no silent CPU fallback')
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    for d in ['curves','blocks']:(out/d).mkdir(exist_ok=True)
    codec=json.loads((SOURCE.parent/'collection_config.json').read_text())
    data=pd.read_csv(SOURCE)
    assert set(data.pc_name.unique())==set(codec['datasets']) and len(data)==42070
    assert data.latent_channels.eq(16).all() and not data.duplicated(['pc_name','rate_idx','block_id']).any()
    for r in codec['checkpoints']:assert sha(r['path'])==r['sha256']
    refs=pd.read_csv(ROOT/'results/baseline_LatsHyper16_gpu_fixed_v4/summary.csv')
    references={(r.dataset,int(r.rate)):r.stream_file for r in refs.itertuples() if r.dataset in codec['datasets']}
    manifest=dict(version=2,training_source_sha256=sha(SOURCE),codec=codec,log_step=args.log_step,
        grid='0.1..10 step0.1, then log grid in coarse optimum +/-0.1; recorded baseline K and rho=1 also included',
        label='Minimum max directional D1 MSE among all tested K; ties choose smaller K',
        metric_peak=127,external_policy='No external sequences collected, fitted or selected here',
        references={f'{seq}_R{rate}':dict(path=path,sha256=sha(path)) for (seq,rate),path in sorted(references.items())},
        new_features=['soft_ratio','count_ratio_05','count_ratio_09'],
        note='Confidence scores are not assumed calibrated probabilities. Local refinement is not a guaranteed continuous global optimum.')
    mp=out/'collection_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Use a new directory for changed configuration'
    else:save_json(mp,manifest)
    started=time.monotonic();completed=0
    # Small sequence first makes a complete sanity check available early.
    order=sorted(codec['datasets'],key=lambda seq:int(data.pc_name.eq(seq).sum()))
    for seq in order:
        selected=data[data.pc_name.eq(seq)]
        ids=sorted(selected.block_id.unique())
        if args.limit_per_sequence_rate:ids=ids[:args.limit_per_sequence_rate]
        if all((out/'blocks'/f'{seq}_R{rate}_B{bid}.json').exists() for rate in range(5) for bid in ids):continue
        print('LOAD',seq,flush=True)
        source=ROOT/f'data/ply_all/{seq}.ply'
        source_sha=sha(source)
        points=pc2vox.load_pc(str(source))[0]
        grid=(points//128).astype(np.int64);base=int(grid.max())+1
        codes=(grid[:,0]*base+grid[:,1])*base+grid[:,2]
        sort=np.argsort(codes,kind='stable');sorted_codes=codes[sort]
        del grid,codes
        lookup=selected[selected.rate_idx.eq(0)].set_index('block_id')
        blocks={}
        for bid in ids:
            r=lookup.loc[bid];origin=r[['block_x','block_y','block_z']].to_numpy(np.int64)
            code=(origin[0]*base+origin[1])*base+origin[2]
            lo,hi=np.searchsorted(sorted_codes,[code,code],side='left')[0],np.searchsorted(sorted_codes,code,side='right')
            block=points[sort[lo:hi]].astype(np.int32)-origin*128
            assert len(block)==int(r.num_points)
            blocks[bid]=block
        del points,sort,sorted_codes
        for rate in range(5):
            pending=[bid for bid in ids if not (out/'blocks'/f'{seq}_R{rate}_B{bid}.json').exists()]
            if not pending:continue
            state=torch.load(codec['checkpoints'][rate]['path'],map_location='cpu')['state_dict']
            assert int(state['analysis_transform.conv3.kernel'].shape[-1])==16
            model=dl_coding_model.CodingModel(int(state['analysis_transform.conv0.kernel'].shape[-1]),1,latent_channels=16,with_pruning=False)
            model.load_state_dict(state);model.to('cuda');model.eval()
            with gzip.open(references[(seq,rate)],'rb') as f:stream=pickle.load(f)
            assert stream[2:7]==[rate,1,1,128,False]
            rows=selected[selected.rate_idx.eq(rate)].set_index('block_id')
            for bid in pending:
                block=blocks[bid];old=rows.loc[bid];n=len(block)
                stem=f'{seq}_R{rate}_B{bid}'
                coords=np.unique(block//8,axis=0)*8
                coords=np.column_stack([np.zeros(len(coords),dtype=np.int32),coords]).astype(np.int32)
                with torch.no_grad():
                    decoded=model.decompress(stream[-2][bid],torch.tensor(1.,device='cuda'),torch.tensor(coords,dtype=torch.int32,device='cuda'),is_integer_pipeline=True)['x_hat']
                raw_scores=decoded.F[:,0]
                candidates=decoded.C[torch.argsort(raw_scores,descending=True)][:,1:].cpu().numpy()
                scores=raw_scores.cpu().numpy();m=len(candidates)
                assert m==int(old.num_candidates) and np.isfinite(scores).all()
                features=compute_score_features(scores,n)
                features.update(soft_ratio=float(np.sum(scores,dtype=np.float64)/n),count_ratio_05=float(np.count_nonzero(scores>.5)/n),count_ratio_09=float(np.count_nonzero(scores>.9)/n))
                baseline_k=int(stream[0][bid,0])
                candidates=candidates[:min(m,round(10*n))]
                best,curve,coarse=refine(block,candidates,baseline_k,args.log_step)
                # Verify actual directional distances and best label, not only the curve code.
                if bid==pending[0]:
                    _,a,b=loss_functions.point2point(block,candidates[:best['k']])
                    np.testing.assert_allclose([a,b],[best['mse_ab'],best['mse_ba']],atol=1e-9,rtol=1e-12)
                baseline_idx=np.flatnonzero(curve['k']==baseline_k)[0]
                assert max(best['mse_ab'],best['mse_ba'])<=max(curve['mse_ab'][baseline_idx],curve['mse_ba'][baseline_idx])+1e-12
                row=old.to_dict();row.update(pc_name=seq,block_id=int(bid),rate_idx=rate,
                    old_rho_label=float(old.rho_label),old_k_label=int(old.k_label),old_label_psnr_sym=float(old.label_psnr_sym))
                row.update(features)
                row.update(rho_label=best['rho'],k_label=best['k'],label_psnr_ab=best['psnr_ab'],label_psnr_ba=best['psnr_ba'],label_psnr_sym=best['psnr_sym'],label_psnr_gap=best['g'],label_evals=len(curve['k']),baseline_k=baseline_k,
                    coarse_replayed_rho=coarse['rho'],curve_file=f'curves/{stem}.npz',source_ply_sha256=source_sha)
                curve_path=out/'curves'/f'{stem}.npz'
                with curve_path.with_suffix('.npz.tmp').open('wb') as f:np.savez_compressed(f,**curve)
                curve_path.with_suffix('.npz.tmp').replace(curve_path)
                save_json(out/'blocks'/f'{stem}.json',row)
                completed+=1
                if completed%10==0 or bid==pending[0]:print(f'COLLECTED {seq} R{rate} B{bid}; new={completed}; elapsed={time.monotonic()-started:.1f}s',flush=True)
                del decoded,raw_scores,candidates,scores
            del model,stream;torch.cuda.empty_cache()
    records=[json.loads(p.read_text()) for p in sorted((out/'blocks').glob('*.json'))]
    merged=pd.DataFrame(records)
    if len(merged)==len(data):
        assert set(zip(merged.pc_name,merged.rate_idx,merged.block_id))==set(zip(data.pc_name,data.rate_idx,data.block_id))
        temp=out/'all_blocks.csv.tmp';merged.to_csv(temp,index=False);temp.replace(out/'all_blocks.csv')
        save_json(out/'COLLECTION_COMPLETE.json',dict(rows=len(merged),training_source_sha256=sha(SOURCE),all_blocks_sha256=sha(out/'all_blocks.csv')))
        print('COMPLETE 42070 refined TRAIN labels and saved curves',flush=True)
    else:print(f'SMOKE TEST complete; {len(merged)}/42070 rows saved; full training disabled until complete',flush=True)

if __name__=='__main__':main()
