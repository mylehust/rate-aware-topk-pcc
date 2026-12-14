"""Matched candidate replay for baseline / original / partial-trained rho.

Frozen saved features and neural payload; CPU candidate ordering for ALL three
methods. This avoids mixing GPU prefix ordering with new CPU decoded points.
CPU by default; optional CUDA runs use a separate output and protocol.
No codec timing claim or retraining. Resumable per block/rate.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import json
import pickle
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from train_rho_thaidancer_partial import predict
from compute_bd_d1 import bj_delta

OUT = ROOT/'results/rho_partial_all_sequences_cpu_l16'
REF = ROOT/'results/rho_external_l16'
MODEL = ROOT/'results/rho_thaidancer_partial_train_l16/topk_rho_l16_all5_plus_thaidancer10.joblib'
DATASETS = ['RWT70 – StMichael', 'RWT130 – Bouquet', 'Thaidancer_viewdep_vox12',
            'House_without_roof_00057_vox12', 'CITIUSP_vox13']
METHODS = ['baseline', 'original_model', 'partial_train_model']


def save_json(path, value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack(payload, filename):
    buffer=io.BytesIO()
    with gzip.GzipFile(filename=str(filename),fileobj=buffer,mode='wb',mtime=0) as f:
        pickle.dump(payload,f,pickle.HIGHEST_PROTOCOL)
    return buffer.getvalue()


def update_reports(device='cpu'):
    scores_path=OUT/'metrics.csv'
    if not scores_path.exists():
        return
    scores=pd.read_csv(scores_path)
    bd=[]
    for seq in DATASETS:
        base=scores[scores.dataset.eq(seq)&scores.method.eq('baseline')].sort_values('rate')
        if len(base)!=5:
            continue
        for method in METHODS[1:]:
            curve=scores[scores.dataset.eq(seq)&scores.method.eq(method)].sort_values('rate')
            if len(curve)!=5:
                continue
            row=dict(dataset=seq,method=method,scope='full_cloud_adaptation_development' if seq.startswith('Thaidancer') else 'no_sequence_labels_used_in_training')
            for metric in ['d1','d2']:
                column=metric+'_psnr_sym'
                if curve[column].isna().any() or base[column].isna().any():
                    row[metric+'_bd_rate_percent']=np.nan
                    row[metric+'_bd_psnr_db']=np.nan
                else:
                    row[metric+'_bd_rate_percent']=bj_delta(base.bpp,base[column],curve.bpp,curve[column],mode=1)
                    row[metric+'_bd_psnr_db']=bj_delta(base.bpp,base[column],curve.bpp,curve[column],mode=0)
            bd.append(row)
    pd.DataFrame(bd).to_csv(OUT/'bd_comparison.csv',index=False)
    comparison=[]
    for (seq,rate),group in scores.groupby(['dataset','rate']):
        if len(group)!=3:
            continue
        g=group.set_index('method')
        a,b,c=(g.loc[m] for m in METHODS)
        comparison.append(dict(dataset=seq,rate=int(rate),baseline_bpp=a.bpp,old_bpp=b.bpp,new_bpp=c.bpp,
            baseline_d1_psnr=a.d1_psnr_sym,old_d1_psnr=b.d1_psnr_sym,new_d1_psnr=c.d1_psnr_sym,
            new_minus_baseline_d1_db=c.d1_psnr_sym-a.d1_psnr_sym,
            new_minus_old_d1_db=c.d1_psnr_sym-b.d1_psnr_sym,
            bpp_change_vs_old_percent=100*(c.bpp/b.bpp-1)))
    pd.DataFrame(comparison).to_csv(OUT/'comparison_by_rate.csv',index=False)
    save_json(OUT/'STATUS.json',dict(completed_sequence_rates=len(comparison),planned=len(DATASETS)*5,
        completed_bd_curves=len(bd),gpu_used=device=='cuda',codec_time_measured=False))


def main():
    global OUT, DATASETS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--dataset',action='append',choices=DATASETS)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.device=='cpu':
        os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.dataset:
        DATASETS=args.dataset
    if args.out is not None:
        OUT=args.out.resolve()
    elif args.device=='cuda':
        OUT=ROOT/'results/rho_partial_all_sequences_gpu_l16'
    device_label=args.device.upper()
    OUT.mkdir(exist_ok=True)
    for name in ['streams','prefix_cache','decoded','work','predictions']:
        (OUT/name).mkdir(exist_ok=True)
    bundle=joblib.load(MODEL)
    old_model=joblib.load(ROOT/'results/topk_block_dataset_l16_v1/final_model/topk_rho_l16_all5.joblib')
    for b in [bundle,old_model]:
        b['classifier'].n_jobs=b['regressor'].n_jobs=8
    codec=bundle['codec_metadata']
    assert codec['latent_channels']==16 and bundle['adaptation_metadata']['seed']==0
    for checkpoint in codec['checkpoints']:
        assert sha(checkpoint['path'])==checkpoint['sha256']
    protocol=dict(model_sha256=sha(MODEL),codec=codec,datasets=DATASETS,
        model='Fixed seed-0 model trained on original 42070 samples plus 130 samples from 26 Thaidancer blocks.',
        features='Frozen historical block features. Both rho models evaluated on exactly the same X; original predictions checked against saved K.',
        candidate_backend=f'{device_label} decoding of identical frozen neural strings, one decode per block shared by all three K choices. {device_label} sort for ALL methods.',
        reference=f'Recorded baseline K, original-model K and new-model K. Baseline and original-model PSNR recomputed on {device_label}, not copied from historical GPU scores.',
        bitrate='Actual serialized gzip stream bytes; same neural payload and codec metadata, only K replaced.',
        quality=f'Exact global NN for D1 and D2 where source normals exist. Same {device_label} backend for all methods; historical CPU/GPU quality difference reported separately.',
        scope='Four other contents: no labels used to train. Thaidancer full cloud includes training blocks, adaptation development only. All contents previously inspected.',
        timing='No encode/decode timing measurement. CPU replay duration is NOT an encoder/decoder benchmark.')
    path=OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==protocol
    save_json(path,protocol)
    refs=pd.read_csv(REF/'baseline_reference/summary.csv')
    old_refs=pd.read_csv(REF/'summary.csv')
    historical=pd.read_csv(REF/'comparison.csv')
    tasks=[]
    bitrate=[]
    # Finish all 25 bitrate points before the potentially expensive CPU decodes.
    for seq in DATASETS:
        alias=re.sub(r'[^A-Za-z0-9_]+','_',seq).strip('_')
        for rate in range(5):
            a=refs[refs.dataset.eq(seq)&refs.rate.eq(rate)].iloc[0]
            b=old_refs[old_refs.dataset.eq(seq)&old_refs.rate.eq(rate)].iloc[0]
            x=pd.read_csv(REF/f'model/R{rate}/{alias}/{alias}.rho_predictions.csv').sort_values('block_id').reset_index(drop=True)
            with gzip.open(a.stream_file,'rb') as f:
                base=pickle.load(f)
            with gzip.open(b.stream_file,'rb') as f:
                previous=pickle.load(f)
            assert base[2:7]==previous[2:7] and base[-2:]==previous[-2:]
            assert base[3]==1 and base[4]==1 and base[5]==128 and base[6] is False
            np.testing.assert_array_equal(x.block_id,np.arange(len(x)))
            _,_,original_k=predict(old_model,x)
            np.testing.assert_array_equal(original_k,previous[0][:,0])
            raw,prob,new_k=predict(bundle,x)
            new_k=np.asarray(new_k,dtype=int)
            x['new_raw_rho'],x['new_cap_probability'],x['new_k']=raw,prob,new_k
            x.to_csv(OUT/f'predictions/{alias}_R{rate}.csv',index=False)
            payload=list(base)
            payload[0]=new_k.astype(base[0].dtype).reshape(-1,1)
            packed=pack(payload,a.stream_file)
            stream=OUT/f'streams/{alias}_R{rate}.geo.gz'
            stream.write_bytes(packed)
            restored=pickle.loads(gzip.decompress(packed))
            assert restored[-2:]==base[-2:] and restored[2:7]==base[2:7]
            np.testing.assert_array_equal(restored[0][:,0],new_k)
            n=int(x.num_points.sum())
            sizes=dict(baseline=Path(a.stream_file).stat().st_size,original_model=Path(b.stream_file).stat().st_size,partial_train_model=len(packed))
            for method,size in sizes.items():
                bitrate.append(dict(dataset=seq,rate=rate,method=method,bytes=size,bpp=size*8/n))
            tasks.append((seq,alias,rate,a,b))
    pd.DataFrame(bitrate).to_csv(OUT/'bpp_all_sequences.csv',index=False)
    print(f'BITRATE COMPLETE: {len(tasks)} configurations, {len(bitrate)} method points',flush=True)
    import torch,pc2vox,dl_coding_model,sparse_utils
    from pyntcloud import PyntCloud
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; refusing silent CPU fallback')
    score_file=OUT/'metrics.csv'
    scores=pd.read_csv(score_file).to_dict('records') if score_file.exists() else []
    completed={(r['dataset'],int(r['rate']),r['method']) for r in scores}
    for seq in DATASETS:
        selected=[task for task in tasks if task[0]==seq and not all((seq,task[2],m) in completed for m in METHODS)]
        if not selected:
            continue
        print('LOAD ORIGINAL',seq,flush=True)
        cloud=PyntCloud.from_file(str(ROOT/f'data/ply_all/{seq}.ply'))
        original=cloud.xyz.astype(np.float64)
        normals=cloud.points[['nx','ny','nz']].to_numpy(float) if {'nx','ny','nz'}.issubset(cloud.points.columns) else None
        del cloud
        original_tree=cKDTree(original)
        peak=float(2**int(re.search(r'vox(\d+)',seq).group(1))-1) if re.search(r'vox(\d+)',seq) else float(2**np.ceil(np.log2(np.ptp(original,axis=0).max()))-1)
        for _,alias,rate,a,b in selected:
            start=time.monotonic()
            x=pd.read_csv(OUT/f'predictions/{alias}_R{rate}.csv')
            assert int(x.num_points.sum())==len(original)
            with gzip.open(a.stream_file,'rb') as f:
                base=pickle.load(f)
            with gzip.open(b.stream_file,'rb') as f:
                previous=pickle.load(f)
            counts=dict(baseline=base[0][:,0].astype(int),original_model=previous[0][:,0].astype(int),partial_train_model=x.new_k.to_numpy(int))
            maxima=np.max(np.stack(list(counts.values())),axis=0)
            bounds=np.r_[0,np.cumsum(maxima)]
            cache=OUT/f'prefix_cache/{alias}_R{rate}.npy'
            state_file=cache.with_suffix('.json')
            state=json.loads(state_file.read_text()) if state_file.exists() else dict(completed_blocks=0,total_blocks=len(x))
            if not cache.exists():
                assert state['completed_blocks']==0
                prefixes=np.lib.format.open_memmap(cache,mode='w+',dtype=np.int32,shape=(int(bounds[-1]),3))
            else:
                prefixes=np.lib.format.open_memmap(cache,mode='r+')
                assert prefixes.shape==(int(bounds[-1]),3)
            if state['completed_blocks']<len(x):
                work=OUT/'work'/f'{alias}_R{rate}'
                work.mkdir(exist_ok=True)
                bottle=sparse_utils.decompress_coordinates(base[-1],str(work))
                bottle_blocks,block_map,_=pc2vox.pc2blocks(bottle,16)
                assert len(bottle_blocks)==len(x)
                checkpoint=torch.load(codec['checkpoints'][rate]['path'],map_location='cpu')['state_dict']
                model=dl_coding_model.CodingModel(int(checkpoint['analysis_transform.conv0.kernel'].shape[-1]),1,latent_channels=16,with_pruning=False)
                model.load_state_dict(checkpoint)
                model.to(args.device)
                model.eval()
                for bid in range(state['completed_blocks'],len(x)):
                    coords=np.column_stack([np.zeros(len(bottle_blocks[bid]),dtype=np.int32),bottle_blocks[bid]*8]).astype(np.int32)
                    with torch.no_grad():
                        decoded=model.decompress(base[-2][bid],torch.tensor(1.,device=args.device),torch.tensor(coords,device=args.device),is_integer_pipeline=True)['x_hat']
                    assert len(decoded.F)==int(x.iloc[bid].num_candidates)
                    order=torch.argsort(decoded.F[:,0],descending=True)
                    points=decoded.C[order[:maxima[bid]],1:].cpu().numpy()+block_map[bid]*128
                    prefixes[bounds[bid]:bounds[bid+1]]=points
                    del decoded,order,points
                    if args.device=='cuda':
                        torch.cuda.empty_cache()
                    if (bid+1)%25==0 or bid+1==len(x):
                        prefixes.flush()
                        state['completed_blocks']=bid+1
                        save_json(state_file,state)
                        save_json(OUT/'RUNNING.json',dict(dataset=seq,rate=rate,stage=args.device+'_neural_decode',completed_blocks=bid+1,total_blocks=len(x),gpu_used=args.device=='cuda'))
                        print(device_label+' DECODE',seq,'R'+str(rate),bid+1,'/',len(x),flush=True)
                del model,checkpoint,bottle,bottle_blocks
                if args.device=='cuda':
                    torch.cuda.empty_cache()
            for method in METHODS:
                if (seq,rate,method) in completed:
                    continue
                ks=counts[method]
                rec=np.empty((int(ks.sum()),3),dtype=np.int32)
                offset=0
                for bid,k in enumerate(ks):
                    rec[offset:offset+k]=prefixes[bounds[bid]:bounds[bid]+k]
                    offset+=k
                save_json(OUT/'RUNNING.json',dict(dataset=seq,rate=rate,stage='exact_nn',method=method,gpu_used=args.device=='cuda'))
                # Query in chunks to limit temporary point/normal arrays.
                ba=d2ba=0.
                for lo in range(0,len(rec),250000):
                    chunk=rec[lo:lo+250000]
                    distance,index=original_tree.query(chunk,workers=8)
                    ba+=float(np.square(distance).sum())
                    if normals is not None:
                        d2ba+=float(np.square(np.sum((original[index]-chunk)*normals[index],axis=1)).sum())
                ba/=len(rec)
                rec_tree=cKDTree(rec)
                ab=d2ab=0.
                for lo in range(0,len(original),250000):
                    chunk=original[lo:lo+250000]
                    distance,index=rec_tree.query(chunk,workers=8)
                    ab+=float(np.square(distance).sum())
                    if normals is not None:
                        d2ab+=float(np.square(np.sum((rec[index]-chunk)*normals[lo:lo+len(chunk)],axis=1)).sum())
                ab/=len(original)
                d1=10*np.log10(3*peak**2/max(ab,ba))
                d2=10*np.log10(3*peak**2/max(d2ab/len(original),d2ba/len(rec))) if normals is not None else np.nan
                bit=next(r for r in bitrate if r['dataset']==seq and r['rate']==rate and r['method']==method)
                hist=historical[historical.dataset.eq(seq)&historical.rate.eq(rate)].iloc[0]
                old_score=hist.baseline_d1_psnr_sym if method=='baseline' else hist.model_d1_psnr_sym if method=='original_model' else np.nan
                scores.append(dict(**bit,original_points=len(original),decoded_points=len(rec),peak=peak,
                    d1_mse_ab=ab,d1_mse_ba=ba,d1_psnr_sym=d1,d2_psnr_sym=d2,
                    **{'d1_'+args.device+'_minus_historical_gpu_db':d1-old_score},
                    neural_backend=args.device,features='frozen historical X',codec_time_measured=False))
                pd.DataFrame(scores).to_csv(score_file,index=False)
                completed.add((seq,rate,method))
                update_reports(args.device)
                print('SCORE',seq,rate,method,'bpp',bit['bpp'],'D1',d1,flush=True)
                del rec,rec_tree
            del prefixes
            print('RATE COMPLETE',seq,rate,'replay_seconds',time.monotonic()-start,flush=True)
        del original_tree,original,normals
    update_reports(args.device)
    save_json(OUT/'COMPLETE.json',dict(sequence_rates=len(DATASETS)*5,metric_rows=len(scores),gpu_used=args.device=='cuda',codec_time_measured=False))
    save_json(OUT/'RUNNING.json',dict(stage='complete',gpu_used=args.device=='cuda'))
    print('ALL SEQUENCES COMPLETE',flush=True)


if __name__=='__main__':
    main()
