#!/usr/bin/env python3
"""Nested sequence validation for cap thresholds and uncertainty gating."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from topk_rho_hurdle_policy import FEATURES, distribution
from train_topk_rho_hurdle import classification_metrics


def fit(data):
    options = dict(n_estimators=300, min_samples_leaf=10, max_features=.8,
                   random_state=0, n_jobs=-1)
    clf = ExtraTreesClassifier(**options).fit(data[FEATURES].to_numpy(), data.at_cap)
    nc = data[~data.at_cap]
    reg = ExtraTreesRegressor(**options).fit(nc[FEATURES].to_numpy(), np.log(nc.rho_label))
    return clf, reg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('results/topk_block_dataset_v1'))
    ap.add_argument('--fp_cost', type=float, default=3.)
    ap.add_argument('--fn_cost', type=float, default=1.)
    args = ap.parse_args()
    out = args.root / 'step4_rho_guarded'
    (out / 'models').mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.root / 'all_blocks.csv')
    valid = np.isfinite(data[FEATURES + ['rho_label']]).all(axis=1) & (data.rho_label > 0) & (data.num_points > 0)
    # Invalid training data are explicitly logged; held-out rows are never dropped.
    data['valid_training'] = valid
    data['at_cap'] = (data.rho_label-10).abs() <= .500001 / data.num_points
    predictions, configs, scores, audits = [], [], [], []
    for holdout in sorted(data.pc_name.unique()):
        train = data[(data.pc_name != holdout) & data.valid_training]
        inner_predictions = []
        for inner in sorted(train.pc_name.unique()):
            inner_train = train[train.pc_name != inner]
            inner_test = train[train.pc_name == inner].copy()
            clf, reg = fit(inner_train)
            p, rho, std = distribution(clf, reg, inner_test[FEATURES].to_numpy())
            inner_test['cap_probability'], inner_test['noncap_rho_pred'], inner_test['relative_std'] = p, rho, std
            inner_predictions.append(inner_test[['pc_name', 'rate_idx', 'at_cap', 'cap_probability', 'relative_std']])
            audits.append(dict(outer_holdout=holdout, inner_holdout=inner,
                training_sequences=' '.join(sorted(inner_train.pc_name.unique())),
                n_train=len(inner_train), n_validation=len(inner_test)))
            print(f'Outer {holdout}, inner {inner} done', flush=True)
        inner = pd.concat(inner_predictions, ignore_index=True)
        thresholds, std_limits, bounds = {}, {}, {}
        for rate, rows in inner.groupby('rate_idx'):
            candidates = []
            for threshold in np.r_[np.arange(.05, 1., .05), 1.01]:
                predicted = rows.cap_probability >= threshold
                cost = args.fp_cost * (predicted & ~rows.at_cap) + args.fn_cost * (~predicted & rows.at_cap)
                # Equal sequence weight in inner validation, rather than EPFL-dominated pooling.
                risk = cost.groupby(rows.pc_name).mean().mean()
                candidates.append((risk, -float(threshold)))
                scores.append(dict(outer_holdout=holdout, rate_idx=rate,
                                   threshold=threshold, inner_cost=risk))
            threshold = -min(candidates)[1]
            thresholds[int(rate)] = threshold
            uncertainty_rows = rows.loc[~rows.at_cap, 'relative_std']
            std_limits[int(rate)] = float(uncertainty_rows.quantile(.9))
            rate_train = train[train.rate_idx == rate][FEATURES].to_numpy()
            bounds[int(rate)] = (rate_train.min(axis=0), rate_train.max(axis=0))
            configs.append(dict(holdout=holdout, rate_idx=rate, cap_threshold=threshold,
                relative_std_limit=std_limits[int(rate)], fp_cost=args.fp_cost, fn_cost=args.fn_cost,
                n_train=len(rate_train), dropped_train_rows=int(((data.pc_name != holdout) & ~data.valid_training & (data.rate_idx == rate)).sum())))
        clf, reg = fit(train)
        bundle = dict(classifier=clf, regressor=reg, features=FEATURES, thresholds=thresholds,
                      std_limits=std_limits, bounds=bounds, holdout=holdout)
        joblib.dump(bundle, out / 'models' / f'{holdout}.joblib', compress=3)
        test = data[data.pc_name == holdout].copy()
        test['cap_probability'] = np.nan
        test['noncap_rho_pred'] = np.nan
        test['relative_std'] = np.nan
        v = test.valid_training
        p, rho, std = distribution(clf, reg, test.loc[v, FEATURES].to_numpy())
        test.loc[v, 'cap_probability'] = p
        test.loc[v, 'noncap_rho_pred'] = rho
        test.loc[v, 'relative_std'] = std
        test['cap_threshold'] = test.rate_idx.map(thresholds)
        test['cap_pred'] = test.cap_probability >= test.cap_threshold
        test['rho_pred'] = np.where(test.cap_pred, 10., test.noncap_rho_pred)
        predictions.append(test)
        print(f'Outer {holdout} complete', flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(out / 'predictions.csv', index=False)
    pd.DataFrame(configs).to_csv(out / 'training_only_thresholds.csv', index=False)
    pd.DataFrame(scores).to_csv(out / 'inner_threshold_costs.csv', index=False)
    pd.DataFrame(audits).to_csv(out / 'nested_split_audit.csv', index=False)
    metrics = [dict(pc_name=seq, rate_idx=rate, **classification_metrics(g))
               for (seq, rate), g in pred.groupby(['pc_name', 'rate_idx'])]
    pd.DataFrame(metrics).to_csv(out / 'classifier_by_sequence_rate.csv', index=False)
    (out / 'README.md').write_text(
        '# Guarded rho pipeline\n\n'
        'Five outer LOSO folds, with inner LOSO on the four training sequences. '
        'M6, 300 ExtraTrees, leaf=10, max_features=.8, seed=0 are fixed. '
        'Cap threshold per rate minimizes inner equal-sequence mean classification cost; '
        f'FP cost={args.fp_cost}, FN cost={args.fn_cost}. These are surrogate routing costs, not measured bits or distortion. '
        'Ties choose higher cap threshold. 1.01 disables cap predictions. '
        'Relative rho std uses exp(per-tree log predictions), std/mean. Its limit is '
        'the 90th percentile of inner OOF true non-cap rows at each rate (fixed coverage heuristic, not calibrated confidence). '
        'Feature-drift gate uses outer TRAIN min/max per rate, plus 5% range margin. '
        'No outer holdout labels select thresholds or gates. Invalid held-out features go to baseline.\n')


if __name__ == '__main__':
    main()
