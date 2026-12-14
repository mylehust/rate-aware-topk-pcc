#!/usr/bin/env python3
"""LOSO cap classifier and non-cap log-rho regression, using M6 features."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import confusion_matrix

FEATURES = ['num_points', 'rate_idx', 'score_q50', 'score_entropy',
            'score_max', 'score_std', 'candidate_ratio']


def classification_metrics(group):
    tn, fp, fn, tp = confusion_matrix(group.at_cap, group.cap_pred, labels=[False, True]).ravel()
    return dict(n=len(group), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / (tp + fp) if tp + fp else np.nan,
                recall=tp / (tp + fn) if tp + fn else np.nan,
                false_positive_rate=fp / (fp + tn) if fp + tn else np.nan,
                false_negative_rate=fn / (fn + tp) if fn + tp else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('results/topk_block_dataset_v1'))
    args = ap.parse_args()
    out = args.root / 'step3_rho_hurdle'
    (out / 'models').mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.root / 'all_blocks.csv')
    if df.duplicated(['pc_name', 'block_id', 'rate_idx']).any():
        raise ValueError('Duplicate block/rate keys')
    if not np.isfinite(df[FEATURES + ['rho_label']].to_numpy()).all() or (df.rho_label <= 0).any():
        raise ValueError('Missing/nonfinite features or nonpositive labels')
    df['at_cap'] = (df.rho_label - 10).abs() <= 0.500001 / df.num_points
    predictions = []
    for holdout in sorted(df.pc_name.unique()):
        train = df[df.pc_name != holdout]
        test = df[df.pc_name == holdout].copy()
        noncap = train[~train.at_cap]
        clf = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=10,
                                   max_features=0.8, random_state=0, n_jobs=-1)
        reg = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=10,
                                  max_features=0.8, random_state=0, n_jobs=-1)
        clf.fit(train[FEATURES], train.at_cap)
        reg.fit(noncap[FEATURES], np.log(noncap.rho_label))
        positive = np.flatnonzero(clf.classes_ == True)
        test['cap_probability'] = clf.predict_proba(test[FEATURES])[:, positive[0]] if len(positive) else 0.
        test['cap_pred'] = test.cap_probability >= 0.5
        test['noncap_rho_pred'] = np.clip(np.exp(reg.predict(test[FEATURES])), 1. / test.num_points, 10.)
        test['rho_pred'] = np.where(test.cap_pred, 10., test.noncap_rho_pred)
        medians = noncap.groupby('rate_idx').rho_label.median()
        test['noncap_rate_median'] = test.rate_idx.map(medians)
        if test.noncap_rate_median.isna().any():
            raise ValueError('No non-cap training labels for some rate')
        predictions.append(test)
        joblib.dump(dict(classifier=clf, regressor=reg, features=FEATURES,
                         holdout=holdout, cap=10., threshold=0.5), out / 'models' / f'{holdout}.joblib')
        print(f'Completed holdout {holdout}', flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(out / 'predictions.csv', index=False)
    metrics = []
    regression = []
    for (seq, rate), part in pred.groupby(['pc_name', 'rate_idx']):
        metrics.append(dict(pc_name=seq, rate_idx=rate, **classification_metrics(part)))
        nc = part[~part.at_cap]
        regression.append(dict(pc_name=seq, rate_idx=rate, n=len(nc),
            log_regressor_mae=(nc.noncap_rho_pred - nc.rho_label).abs().mean(),
            noncap_median_mae=(nc.noncap_rate_median - nc.rho_label).abs().mean(),
            pipeline_mae=(part.rho_pred - part.rho_label).abs().mean()))
    pd.DataFrame(metrics).to_csv(out / 'classifier_by_sequence_rate.csv', index=False)
    pd.DataFrame([dict(rate_idx=r, **classification_metrics(g)) for r, g in pred.groupby('rate_idx')]).to_csv(
        out / 'classifier_by_rate.csv', index=False)
    pd.DataFrame(regression).to_csv(out / 'regressor_by_sequence_rate.csv', index=False)
    rows = []
    for rate, part in pred[~pred.at_cap].groupby('rate_idx'):
        rows.append(dict(rate_idx=rate, n=len(part),
            log_regressor_mae=(part.noncap_rho_pred - part.rho_label).abs().mean(),
            noncap_median_mae=(part.noncap_rate_median - part.rho_label).abs().mean()))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / 'regressor_by_rate.csv', index=False)
    (out / 'README.md').write_text(
        '# Cap classifier + log-rho regressor\n\n'
        'LOSO: all rates of the held-out sequence are excluded from both models and baseline. '
        'M6 features, 300 ExtraTrees, min_samples_leaf=10, max_features=0.8, seed=0. '
        'Classifier threshold is fixed at 0.5, without holdout tuning or class weighting. '
        'Cap labels allow half a point/N of rounding around rho=10. '
        'Regressor fits log(rho) on non-cap training labels only. '
        'Baseline is the median of non-cap training labels at the same rate. '
        'Regressor metrics use true non-cap test blocks, independently of classifier routing. '
        'Undefined precision/recall is blank. Saved models are fold-specific evaluation models.\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
