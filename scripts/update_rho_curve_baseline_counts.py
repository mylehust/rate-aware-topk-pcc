"""Instrument the actual baseline search; preserve exporter helper statistics."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import loss_functions
import topk


def main():
    folder=ROOT/'results/rho_g_curve_pilot_l16'
    for path in sorted((folder/'blocks').glob('*.json')):
        record=json.loads(path.read_text())
        if record.get('baseline_implementation')=='instrumented_src_topk_fast':continue
        cache=np.load(folder/'cache'/f'{path.stem}.npz')
        original,candidates=cache['original'],cache['candidates']
        calls=[];getter=loss_functions.get_metrics;metric=getter('d1')
        def tracked(a,b,norm=None):
            values=metric(a,b,norm)
            calls.append(dict(actual_k=len(b),mse_sym=float(values[0]),
                psnr_ab=float(loss_functions.psnr(values[1],127)),
                psnr_ba=float(loss_functions.psnr(values[2],127))))
            return values
        loss_functions.get_metrics=lambda name:tracked
        try:
            rho=topk.fast_topk_optimization(original,None,candidates,len(original),'d1',128,
                psnr_thresh=.025,multiplying_factor=2,initial_rho=1,max_rho=10)
        finally:loss_functions.get_metrics=getter
        selected=calls[int(np.argmax([min(r['psnr_ab'],r['psnr_ba']) for r in calls]))]
        record['baseline_export_helper']=record['baseline']
        record['baseline']=dict(rho=float(rho),k=round(len(original)*rho),
            actual_k=selected['actual_k'],psnr_sym=min(selected['psnr_ab'],selected['psnr_ba']),
            psnr_ab=selected['psnr_ab'],psnr_ba=selected['psnr_ba'],evals=len(calls),
            empty_output=selected['actual_k']==0)
        record['baseline_implementation']='instrumented_src_topk_fast'
        path.write_text(json.dumps(record,indent=2)+'\n')
        print(path.stem,'baseline calls',len(calls),flush=True)
    print('DONE baseline counts from actual source search',flush=True)


if __name__=='__main__':main()
