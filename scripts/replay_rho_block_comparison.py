"""Fixed-latent block replay: recorded baseline K, grid oracle K, ExtraTrees K.

Pilot samples only. Local block MSE is not claimed to be global-cloud MSE.
Exact selected-block global contributions are computed from full saved clouds.
"""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from export_rho_g_curves import prefix_curve

OUT=ROOT/'results/rho_block_replay_l16'
EXTERNAL=ROOT/'results/rho_external_l16'
THAI='Thaidancer_viewdep_vox12'
PLAN={'RWT70 – StMichael':[0],'RWT130 – Bouquet':[0],THAI:[0,1,2,3,4],
      'CITIUSP_vox13':[0,4],'House_without_roof_00057_vox12':[0,4]}


def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def write(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def alias(seq):return re.sub(r'[^A-Za-z0-9_]+','_',seq).strip('_')


def main():
    import torch,pc2vox,dl_coding_model
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    os.chdir(ROOT)
    OUT.mkdir(parents=True,exist_ok=True)
    for folder in ['blocks','cache','curves']:(OUT/folder).mkdir(exist_ok=True)
    codec=json.loads((ROOT/'results/topk_block_dataset_l16_v1/collection_config.json').read_text())
    for entry in codec['checkpoints']:
        assert hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()==entry['sha256']
    base={(r['dataset'],int(r['rate'])):r for r in read(EXTERNAL/'baseline_reference/summary.csv')}
    et={(r['dataset'],int(r['rate'])):r for r in read(EXTERNAL/'summary.csv')}
    thai_labels=pd.read_csv(ROOT/'results/rho_l16_followup/thaidancer_oracle/Thaidancer_viewdep_vox12_blocks.csv')
    pilot=json.loads((ROOT/'results/rho_g_curve_pilot_l16/manifest.json').read_text())
    selection={}
    for seq,rates in PLAN.items():
        pred=read(EXTERNAL/f'model/R{rates[0]}/{alias(seq)}/{alias(seq)}.rho_predictions.csv')
        ids=sorted(int(r['block_id']) for r in pred)
        count=16 if seq.startswith('RWT') else 8
        selection[seq]=(pilot['selection'][seq] if seq==THAI else sorted(np.random.default_rng(0).choice(ids,min(count,len(ids)),replace=False).astype(int).tolist()))
    manifest=dict(plan=PLAN,selection=selection,seed=0,
        additional_house_r4_blocks=[262,582],codec=codec,
        design='Uniform block sample; House R4 adds the two known HGB mismatch blocks, tagged separately',
        baseline='Actual recorded num_dec_pts, not rerun search',model='Frozen original ExtraTrees outputs, not refit',
        oracle='Existing full Thaidancer grid labels; exact grid scan of fixed baseline candidate prefixes elsewhere',
        metric='D1 symmetric, block peak127; global directional contributions use complete saved clouds')
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    mp.write_text(json.dumps(manifest,indent=2)+'\n')
    for seq,rates in PLAN.items():
        print('Loading source',seq,flush=True)
        points=pc2vox.load_pc(str(ROOT/f'data/ply_all/{seq}.ply'))[0]
        grid=points//128
        origins=np.unique(grid,axis=0)
        c=int(grid.max())+1
        codes=(grid[:,0].astype(np.int64)*c+grid[:,1])*c+grid[:,2]
        requested=set(selection[seq])|({262,582} if seq.startswith('House') else set())
        original_indices={bid:np.flatnonzero(codes==int((origins[bid,0]*c+origins[bid,1])*c+origins[bid,2])) for bid in requested}
        blocks={bid:points[index].astype(np.int32)-origins[bid]*128 for bid,index in original_indices.items()}
        del grid,codes
        for rate in rates:
            ids=sorted(set(selection[seq])|({262,582} if seq.startswith('House') and rate==4 else set()))
            prefix=f'{alias(seq)}_R{rate}'
            with gzip.open(base[(seq,rate)]['stream_file'],'rb') as f:baseline_stream=pickle.load(f)
            with gzip.open(et[(seq,rate)]['stream_file'],'rb') as f:et_stream=pickle.load(f)
            assert baseline_stream[2:7]==et_stream[2:7] and baseline_stream[-2:]==et_stream[-2:]
            predictions={int(r['block_id']):r for r in read(EXTERNAL/f'model/R{rate}/{alias(seq)}/{alias(seq)}.rho_predictions.csv')}
            assert len(origins)==len(baseline_stream[0])==len(predictions)
            for bid in ids:
                assert len(blocks[bid])==int(predictions[bid]['num_points'])
            pending=[bid for bid in ids if not (OUT/'blocks'/f'{prefix}_B{bid}.json').exists()]
            if pending:
                state=torch.load(codec['checkpoints'][rate]['path'],map_location='cpu')['state_dict']
                model=dl_coding_model.CodingModel(int(state['analysis_transform.conv0.kernel'].shape[-1]),1,latent_channels=16,with_pruning=False)
                model.load_state_dict(state);model.to('cuda');model.eval()
                for bid in pending:
                    block=blocks[bid];prediction=predictions[bid];n=len(block);m=int(prediction['num_candidates'])
                    stem=f'{prefix}_B{bid}'
                    cached=ROOT/f'results/rho_g_curve_pilot_l16/cache/{seq}_R{rate}_B{bid}.npz'
                    if seq==THAI and cached.exists():
                        cache=np.load(cached);assert np.array_equal(cache['original'],block)
                        candidates=cache['candidates']
                    else:
                        coords=np.unique(block//8,axis=0)*8
                        coords=np.column_stack([np.zeros(len(coords),dtype=np.int32),coords]).astype(np.int32)
                        with torch.no_grad():decoded=model.decompress(baseline_stream[-2][bid],torch.tensor(1.).to('cuda'),torch.tensor(coords,dtype=torch.int32,device='cuda'),is_integer_pipeline=True)['x_hat']
                        scores=decoded.F[:,0]
                        candidates=decoded.C[torch.argsort(scores,descending=True)][:,1:].cpu().numpy()
                        assert len(candidates)==m
                        candidates=candidates[:min(m,round(10*n))]
                        del decoded,scores
                    kbase=int(baseline_stream[0][bid,0]);ket=int(et_stream[0][bid,0])
                    assert ket==int(prediction['k']) and 1<=kbase<=len(candidates) and 1<=ket<=len(candidates)
                    if seq==THAI:
                        label=thai_labels[thai_labels.rate_idx.eq(rate)&thai_labels.block_id.eq(bid)].iloc[0]
                        koracle=int(label.k_label);ks=[kbase,ket,koracle]
                    else:
                        grid_ks=set(max(1,min(m,round(n*rho))) for rho in np.arange(.1,10.0001,.1))
                        ks=sorted(grid_ks|{kbase,ket})
                    curve=prefix_curve(block,candidates,ks)
                    write(OUT/'curves'/f'{stem}.csv',curve)
                    if seq!=THAI:
                        optimum=max((r for r in curve if r['k'] in grid_ks),key=lambda r:r['psnr_sym'])
                        koracle=optimum['k']
                    lookup={r['k']:r for r in curve}
                    record=dict(dataset=seq,rate=rate,block_id=bid,
                        sample_group='random' if bid in selection[seq] else 'targeted_payload_mismatch',
                        n=n,m=m,origin_x=int(origins[bid,0]),origin_y=int(origins[bid,1]),origin_z=int(origins[bid,2]),
                        baseline=dict(lookup[kbase]),oracle=dict(lookup[koracle]),extratrees=dict(lookup[ket]),
                        model_raw_rho=float(prediction['raw_rho']),model_cap_probability=float(prediction['cap_probability']),
                        model_branch=prediction['branch'],oracle_cap=abs(koracle/n-10)<=.500001/n,
                        baseline_total_points=int(np.sum(baseline_stream[0])),extratrees_total_points=int(np.sum(et_stream[0])),
                        original_total_points=len(points),neural_payload_equal=True)
                    (OUT/'blocks'/f'{stem}.json').write_text(json.dumps(record,indent=2)+'\n')
                    np.savez_compressed(OUT/'cache'/f'{stem}.npz',original=block,candidates=candidates)
                    print('REPLAY',stem,'K',kbase,koracle,ket,flush=True)
                    torch.cuda.empty_cache()
                del model;torch.cuda.empty_cache()
            # Exact GLOBAL directional MSE contributions for selected blocks.
            global_path=OUT/f'{prefix}_global_contributions.csv'
            if not global_path.exists():
                original_tree=cKDTree(points)
                global_rows=[]
                methods={'baseline':(base[(seq,rate)]['decoded_file'],baseline_stream[0]),
                         'extratrees':(et[(seq,rate)]['decoded_file'],et_stream[0])}
                if seq==THAI and rate in [3,4]:
                    oracle_stream=ROOT/f'results/rho_l16_oracle_sensitivity/oracle/R{rate}/{seq}/{seq}.geo.gz'
                    with gzip.open(oracle_stream,'rb') as f:oracle=pickle.load(f)
                    methods['oracle']=(str(oracle_stream)+'.geo_dec.ply',oracle[0])
                for method,(decoded_file,counts) in methods.items():
                    reconstructed=pc2vox.load_pc(str(decoded_file))[0]
                    counts=counts[:,0].astype(int);assert len(reconstructed)==int(counts.sum())
                    boundaries=np.r_[0,np.cumsum(counts)]
                    reconstructed_tree=cKDTree(reconstructed)
                    for bid in ids:
                        original_part=points[original_indices[bid]]
                        reconstructed_part=reconstructed[boundaries[bid]:boundaries[bid+1]]
                        d_ab=reconstructed_tree.query(original_part)[0]**2
                        d_ba=original_tree.query(reconstructed_part)[0]**2
                        global_rows.append(dict(dataset=seq,rate=rate,block_id=bid,method=method,
                            n=len(original_part),k=len(reconstructed_part),
                            global_nn_sse_ab=float(d_ab.sum()),global_nn_sse_ba=float(d_ba.sum()),
                            contribution_global_mse_ab=float(d_ab.sum()/len(points)),
                            contribution_global_mse_ba=float(d_ba.sum()/len(reconstructed)),
                            original_total_points=len(points),decoded_total_points=len(reconstructed)))
                    del reconstructed_tree,reconstructed
                write(global_path,global_rows)
                del original_tree
            print('COMPLETE',seq,rate,flush=True)
        del points,blocks
    print('DONE block replay and exact selected-block global contributions',flush=True)


if __name__=='__main__':main()
