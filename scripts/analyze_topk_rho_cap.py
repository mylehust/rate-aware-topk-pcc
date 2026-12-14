#!/usr/bin/env python3
"""Cap diagnostics and leakage-free rate-median baseline for saved LOSO predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('results/topk_block_dataset_v1'))
    args = ap.parse_args()
    out = args.root / 'rho_cap_analysis'
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.root / 'all_blocks.csv')
    keys = ['pc_name', 'block_id', 'rate_idx']
    if data.duplicated(keys).any():
        raise ValueError('Duplicate block/rate keys')
    # Grid search stores the realized K/N, so allow half a point of rounding.
    data['at_cap'] = (data.rho_label - 10).abs() <= (0.500001 / data.num_points)
    cap = data.groupby('rate_idx').agg(n=('at_cap', 'size'), cap_blocks=('at_cap', 'sum'))
    cap['cap_percent'] = 100 * cap.cap_blocks / cap.n
    cap.to_csv(out / 'cap_fraction_by_rate.csv')
    seqcap = data.groupby(['pc_name', 'rate_idx']).agg(n=('at_cap', 'size'), cap_blocks=('at_cap', 'sum'))
    seqcap['cap_percent'] = 100 * seqcap.cap_blocks / seqcap.n
    seqcap.to_csv(out / 'cap_fraction_by_sequence_rate.csv')

    folds = []
    for sequence in sorted(data.pc_name.unique()):
        train = data[data.pc_name != sequence]
        test = data[data.pc_name == sequence].copy()
        # Use all TRAIN labels at this rate, including capped labels.
        medians = train.groupby('rate_idx').rho_label.median()
        test['rate_median_pred'] = test.rate_idx.map(medians)
        folds.append(test[keys + ['rho_label', 'at_cap', 'rate_median_pred']])
    baseline = pd.concat(folds, ignore_index=True)
    baseline['baseline_abs_error'] = (baseline.rho_label - baseline.rate_median_pred).abs()
    baseline.to_csv(out / 'rate_only_loso_predictions.csv', index=False)

    frames = []
    for run in ['step2_rho', 'step2_rho_per_rate']:
        pred = pd.read_csv(args.root / run / 'rho_step2_predictions.csv')
        pred = pred[(pred.feature_group == 'M6_score_q50_entropy') & (pred.model == 'extratrees')]
        paired = baseline.merge(pred[keys + ['rho_pred']], on=keys, validate='one_to_one')
        if len(paired) != len(baseline):
            raise ValueError('Missing predictions')
        paired['model_abs_error'] = (paired.rho_label - paired.rho_pred).abs()
        paired['run'] = run
        for population, mask in [('all', np.ones(len(paired), dtype=bool)), ('non_cap', ~paired.at_cap), ('cap', paired.at_cap)]:
            part = paired.loc[mask].copy()
            part['population'] = population
            frames.append(part)
    paired = pd.concat(frames, ignore_index=True)
    seq = paired.groupby(['run', 'population', 'pc_name', 'rate_idx'], as_index=False).agg(
        n=('rho_label', 'size'), rate_only_mae=('baseline_abs_error', 'mean'),
        m6_mae=('model_abs_error', 'mean'))
    seq['m6_minus_rate_only'] = seq.m6_mae - seq.rate_only_mae
    seq.to_csv(out / 'comparison_by_sequence_rate.csv', index=False)
    pooled = paired.groupby(['run', 'population', 'rate_idx'], as_index=False).agg(
        n=('rho_label', 'size'), rate_only_mae=('baseline_abs_error', 'mean'),
        m6_mae=('model_abs_error', 'mean'))
    pooled['m6_minus_rate_only'] = pooled.m6_mae - pooled.rate_only_mae
    pooled.to_csv(out / 'comparison_pooled_by_rate.csv', index=False)
    macro = seq.groupby(['run', 'population', 'rate_idx'], as_index=False).agg(
        n_sequences=('pc_name', 'size'), rate_only_mae=('rate_only_mae', 'mean'), m6_mae=('m6_mae', 'mean'))
    macro['m6_minus_rate_only'] = macro.m6_mae - macro.rate_only_mae
    macro.to_csv(out / 'comparison_equal_sequence_by_rate.csv', index=False)
    (out / 'README.md').write_text(
        '# Rho cap diagnostics\n\n'
        'Cap means realized rho is within half a point / N of 10. '
        'The rate-only baseline uses the median of all training labels at the same rate, '
        'excluding the entire held-out sequence. Non-cap filtering applies only to evaluation.\n\n'
        'Model: M6 ExtraTrees. Negative m6_minus_rate_only favors M6. '
        'Pooled tables weight blocks equally; equal-sequence tables weight each nonempty sequence equally. '
        'Empty sequence/population cells are omitted.\n\n'
        'Saved CSVs contain PSNR only at the oracle and selected policy rho, not at the model-predicted rho. '
        'A PSNR hit rate and search iteration savings require re-evaluating decoded candidates; '
        'they cannot be inferred from rho error alone.\n')
    print(cap.to_string())
    print(pooled[(pooled.run == 'step2_rho') & (pooled.population == 'non_cap')].to_string(index=False))


if __name__ == '__main__':
    main()
