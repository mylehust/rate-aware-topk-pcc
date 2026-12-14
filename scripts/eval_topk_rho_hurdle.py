#!/usr/bin/env python3
"""Decode a reproducible LOSO sample and measure PSNR and search calls."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_topk_tree_data as collect
from topk_rho_search import psnr_delta, psnr_hit, search


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('results/topk_block_dataset_v1'))
    ap.add_argument('--blocks_per_cell', type=int, default=5, help='0 evaluates all blocks')
    ap.add_argument('--cuda', action='store_true')
    args = ap.parse_args()
    if args.blocks_per_cell < 0:
        raise ValueError('blocks_per_cell must be nonnegative')
    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda' if args.cuda else 'cpu')
    out = args.root / 'step3_rho_hurdle'
    pred = pd.read_csv(out / 'predictions.csv')
    if args.blocks_per_cell:
        pred = pd.concat([g.sample(n=min(len(g), args.blocks_per_cell), random_state=0)
                          for _, g in pred.groupby(['pc_name', 'rate_idx'])])
    path = out / f'offline_{args.blocks_per_cell}_blocks_per_cell.csv'
    path.with_suffix('.json').write_text(json.dumps(dict(
        blocks_per_sequence_rate=args.blocks_per_cell, sampling_seed=0,
        metric='D1', block_size=128, scale=1, q_step=1, pruning=False,
        check_gap_db=.025, hit_tolerance_db=.02, cap=10,
        baseline='fast search from rho=1, factor=2',
        fallback='continue search from predicted rho, reuse first evaluation',
        first_accept='abs(gap)<=0.025 OR rho_pred=10 and gap<0 (cap boundary)',
        hit='oracle_grid_psnr - evaluated_psnr <= 0.02 dB',
        excluded_from_search_counts=['model decoding', 'oracle reproduction check', 'ML feature extraction and prediction'],
        note='Pilot sample, equal block count per sequence/rate; savings measure distortion evaluations, not encode time.'
    ), indent=2))
    done = set()
    if path.exists() and path.stat().st_size:
        old = pd.read_csv(path)
        done = set(zip(old.pc_name, old.rate_idx, old.block_id))
    fields = ['pc_name', 'rate_idx', 'block_id', 'cap_pred', 'at_cap', 'rho_pred',
              'baseline_evals', 'pipeline_evals', 'first_accepted', 'fallback',
              'first_hit', 'final_hit', 'baseline_hit', 'oracle_psnr', 'first_psnr',
              'final_psnr', 'baseline_psnr', 'first_gap', 'oracle_reproduction_error']
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not done:
            writer.writeheader()
            f.flush()
        for seq, seqrows in pred.groupby('pc_name'):
            points, _, _ = collect.pc2vox.load_pc(f'data/ply_all/{seq}.ply', with_normals=False)
            blocks, _, _ = collect.pc2vox.pc2blocks(points, 128, normals=None)
            for rate, rows in seqrows.groupby('rate_idx'):
                rows = rows[[ (seq, rate, int(i)) not in done for i in rows.block_id ]]
                if rows.empty:
                    continue
                model, _, _ = collect.load_model('models/Codec_quantized', None, None, int(rate), False, device)
                for row in rows.itertuples():
                    block = blocks[int(row.block_id)]
                    if len(block) != row.num_points:
                        raise ValueError('Block count does not match training data')
                    x = collect.sparse_utils.point2sparse(block, device)
                    q = torch.tensor(1.).to(device)
                    with torch.no_grad():
                        encoded = model.compress(x, q, is_integer_pipeline=True)
                        decoded = model.decompress(encoded['strings'], q, encoded['coordinates'], is_integer_pipeline=True)['x_hat']
                    scores = decoded.F[:, 0]
                    geo = decoded.C[torch.argsort(scores, descending=True)][:, 1:].cpu().numpy()
                    if len(geo) != row.num_candidates or abs(float(scores.mean()) - row.score_mean) > 1e-5:
                        raise ValueError('Decoded candidates/features do not match training configuration')
                    def evaluate(k):
                        _, ab, ba = collect.loss_functions.point2point(block, geo[:k])
                        return collect.loss_functions.psnr(ab, 127), collect.loss_functions.psnr(ba, 127)
                    # Diagnostic oracle evaluation is excluded from deployable search counts.
                    oracle = min(evaluate(int(row.k_label)))
                    mismatch = abs(psnr_delta(oracle, row.label_psnr_sym))
                    if mismatch > .001:
                        raise ValueError(f'Oracle PSNR mismatch: {mismatch}')
                    baseline = search(evaluate, len(block), len(geo))
                    pipeline = search(evaluate, len(block), len(geo), float(row.rho_pred))
                    record = dict(pc_name=seq, rate_idx=rate, block_id=row.block_id,
                        cap_pred=row.cap_pred, at_cap=row.at_cap, rho_pred=row.rho_pred,
                        baseline_evals=baseline['evals'], pipeline_evals=pipeline['evals'],
                        first_accepted=pipeline['first_accepted'], fallback=pipeline['fallback'],
                        first_hit=psnr_hit(pipeline['first_psnr'], oracle),
                        final_hit=psnr_hit(pipeline['psnr_sym'], oracle),
                        baseline_hit=psnr_hit(baseline['psnr_sym'], oracle),
                        oracle_psnr=oracle, first_psnr=pipeline['first_psnr'],
                        final_psnr=pipeline['psnr_sym'], baseline_psnr=baseline['psnr_sym'],
                        first_gap=pipeline['first_gap'], oracle_reproduction_error=mismatch)
                    writer.writerow(record)
                    f.flush()
                    print(f'{seq} R{rate} block {row.block_id}: calls {baseline["evals"]}->{pipeline["evals"]}, hit={record["final_hit"]}', flush=True)
                del model
                if args.cuda:
                    torch.cuda.empty_cache()
    result = pd.read_csv(path)
    for name, keys in [('by_sequence_rate', ['pc_name', 'rate_idx']), ('by_rate', ['rate_idx'])]:
        summary = result.groupby(keys).agg(n=('block_id', 'size'),
            baseline_evals=('baseline_evals', 'mean'), pipeline_evals=('pipeline_evals', 'mean'),
            first_accept_rate=('first_accepted', 'mean'), fallback_rate=('fallback', 'mean'),
            first_hit_rate=('first_hit', 'mean'), final_hit_rate=('final_hit', 'mean'),
            baseline_hit_rate=('baseline_hit', 'mean'))
        summary['eval_savings_percent'] = 100 * (1-summary.pipeline_evals/summary.baseline_evals)
        summary.to_csv(path.with_name(path.stem + '_' + name + '.csv'))
    print(result[['baseline_evals', 'pipeline_evals', 'first_accepted', 'fallback', 'first_hit', 'final_hit', 'baseline_hit']].mean().to_string())


if __name__ == '__main__':
    main()
