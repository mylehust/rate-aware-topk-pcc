"""Geometry encoder: baseline on spatial calibration blocks, scalar-corrected ML elsewhere.

Per-rate calibration is computed ONLINE from this encode, not loaded oracle labels.
Original codec modules/bitstream decoder remain unchanged.
"""
import csv
import gzip
import json
import os
import pickle
import traceback
from time import perf_counter
import joblib
import MinkowskiEngine as ME
import numpy as np
import torch
from tqdm import tqdm
import dl_coding_model,pc2vox,sparse_utils,topk
from geo_coding import decoder
from rho_direct import features_from_scores,predict_rho,validate_bundle
LAMBDAS=['0.05','0.025','0.01','0.005','0.0025']


def encoder(args,in_geo,in_normals,out_base_name,connection):
    try:
        device=torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')
        bundle=validate_bundle(joblib.load(args.rho_model),jobs=args.rho_jobs)
        plan=json.loads(open(args.rho_calibration_plan).read());cal=set(map(int,plan['calibration_ids']))
        bottleneck=ME.utils.sparse_quantize(torch.tensor(in_geo.astype(np.int32)).contiguous(),quantization_size=8)
        bottleneck_stream=sparse_utils.compress_coordinates(bottleneck,os.path.dirname(out_base_name))
        blocks,block_map,_=pc2vox.pc2blocks(in_geo,args.blk_size,normals=None)
        _,bottle_map,_=pc2vox.pc2blocks(bottleneck.cpu().numpy(),args.blk_size//8)
        if not np.array_equal(block_map,bottle_map):raise ValueError('Bottleneck block-map mismatch')
        if not cal or not cal.issubset(set(range(len(blocks)))) or len(cal)==len(blocks):raise ValueError('Invalid calibration block IDs')
        state=torch.load(os.path.join(args.model_dir,LAMBDAS[args.rate_idx]+'.pth.tar'),map_location=device)['state_dict']
        model=dl_coding_model.CodingModel(args.num_filters,1,latent_channels=args.latent_channels,with_pruning=False)
        model.load_state_dict(state);model.to(device);model.eval()
        counts=np.zeros((len(blocks),1),dtype=int);streams=[];candidates=[];records=[];ratios=[]
        for i,block in enumerate(tqdm(blocks)):
            x=sparse_utils.point2sparse(block,device);q=torch.tensor(args.q_step).to(device)
            with torch.no_grad():encoded=model.compress(x,q,is_integer_pipeline=True)
            if args.cuda:torch.cuda.empty_cache()
            with torch.no_grad():decoded=model.decompress(encoded['strings'],q,encoded['coordinates'],is_integer_pipeline=True)['x_hat']
            if args.cuda:torch.cuda.empty_cache()
            scores=decoded.F[:,0];geo=decoded.C[torch.argsort(scores,descending=True)][:,1:].cpu().numpy()
            raw_scores=scores.detach().cpu().numpy();tic=perf_counter()
            features=features_from_scores(raw_scores,len(block),args.rate_idx);feature_ms=1000*(perf_counter()-tic)
            tic=perf_counter();pred=predict_rho(bundle,features,len(block),len(geo),mode=args.rho_mode,cap_threshold=args.rho_cap_threshold)
            prediction_ms=1000*(perf_counter()-tic);base_k=0;search_ms=0.
            if i in cal:
                tic=perf_counter()
                rho=topk.fast_topk_optimization(block,None,geo,len(block),'d1',args.blk_size,psnr_thresh=.025,multiplying_factor=2,initial_rho=1,max_rho=10)
                search_ms=1000*(perf_counter()-tic)
                base_k=max(1,min(len(geo),round(len(block)*rho)))
                ratios.append((base_k/len(block))/pred['raw_rho'])
            records.append(dict(block_id=i,rate_idx=args.rate_idx,num_points=len(block),num_candidates=len(geo),
                raw_rho=pred['raw_rho'],uncorrected_k=pred['k'],baseline_calibration_k=base_k,is_calibration=i in cal,
                features_ms=feature_ms,prediction_ms=prediction_ms,calibration_search_ms=search_ms))
            streams.append(encoded['strings']);candidates.append(geo[:min(len(geo),10*len(block))])
            del decoded,scores,x
        c=float(np.median(ratios))
        if not np.isfinite(c) or c<=0:raise ValueError('Invalid fitted scalar')
        reconstruction=[]
        for i,(r,geo) in enumerate(zip(records,candidates)):
            k=r['baseline_calibration_k'] if r['is_calibration'] else max(1,min(r['num_candidates'],round(r['num_points']*min(10.,max(1/r['num_points'],r['raw_rho']*c)))))
            assert 1<=k<=len(geo)
            counts[i,0]=k;r.update(c=c,k=k,rho=k/r['num_points'])
            reconstruction.append(geo[:k]+args.blk_size*block_map[i])
        with open(out_base_name+'.rho_predictions.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        with open(out_base_name+'.rho_calibration.json','w') as f:json.dump(dict(c=c,calibration_ids=sorted(cal),
            label_source='Online default-baseline search on calibration blocks only',psnr_thresh=.025,factor=2.,initial_rho=1.,max_rho=10.,
            calibration_search_ms=sum(r['calibration_search_ms'] for r in records)),f,indent=2)
        out_geo=np.concatenate(reconstruction)
        with gzip.open(out_base_name+'.geo.gz','wb') as f:
            pickle.dump([counts,None,args.rate_idx,1,args.q_step,args.blk_size,False,args.color_rate_idx,streams,bottleneck_stream],f,pickle.HIGHEST_PROTOCOL)
        pc2vox.save_pc(out_base_name+'.geo_enc.ply',out_geo);connection.send(out_geo)
    except Exception:
        traceback.print_exc();connection.send(None)
