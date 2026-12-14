"""Nested sequence validation of bpp, precision gating, boosting and asymmetric loss.

Only the five original L16 training sequences are read. External diagnostics
are separate. All configurations are predeclared and kept in the report.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.metrics import confusion_matrix

M6 = ['num_points', 'rate_idx', 'score_q50', 'score_entropy', 'score_max', 'score_std', 'candidate_ratio']
FEATURE_SETS = {'M6': M6, 'M6_bpp': M6+['bpp_block']}
REGRESSORS = {'ET_logmean': 'ET', 'HGB_logmean': 'HGB',
              'HGB_logq50': 'HGB', 'HGB_logq75': 'HGB'}


def classifier(family):
    if family == 'ET':
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=10,
            max_features=.8, random_state=0, n_jobs=4)
    return HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=15,
        min_samples_leaf=20, l2_regularization=1., early_stopping=False, random_state=0)


def regressor(name):
    if name == 'ET_logmean':
        return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=10,
            max_features=.8, random_state=0, n_jobs=4)
    params = dict(max_iter=200, max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=1., early_stopping=False, random_state=0)
    if name.endswith('q50') or name.endswith('q75'):
        return HistGradientBoostingRegressor(loss='quantile', quantile=.5 if name.endswith('q50') else .75, **params)
    return HistGradientBoostingRegressor(loss='squared_error', **params)


def probability(model, x):
    positive = np.flatnonzero(model.classes_ == True)
    return model.predict_proba(x)[:, positive[0]] if len(positive) else np.zeros(len(x))


def tune_thresholds(oof, target=.95):
    selected, curves = {}, []
    for rate, group in oof.groupby('rate_idx'):
        # Equal source-sequence weight within rate; never use outer test labels.
        weights = group.pc_name.map(1/group.pc_name.value_counts()).to_numpy()
        truth = group.at_cap.to_numpy(bool)
        feasible = []
        for threshold in np.r_[np.arange(.05, 1.00001, .025), 1.000001]:
            pred = group.cap_probability.to_numpy() >= threshold
            tp = weights[pred & truth].sum()
            pred_mass = weights[pred].sum()
            precision = tp/pred_mass if pred_mass else np.nan
            recall = tp/weights[truth].sum() if truth.any() else np.nan
            coverage = pred_mass/weights.sum()
            row = dict(rate_idx=int(rate), threshold=float(threshold), precision=precision,
                       recall=recall, coverage=coverage, n_predicted_cap=int(pred.sum()))
            curves.append(row)
            if np.isfinite(precision) and precision >= target and coverage >= .01 and pred.sum() >= 10:
                feasible.append(row)
        if feasible:
            best = max(feasible, key=lambda r: (r['recall'], r['precision'], r['threshold']))
            selected[int(rate)] = dict(**best, reason='inner_precision_target_met')
        else:
            selected[int(rate)] = dict(rate_idx=int(rate), threshold=1.000001,
                precision=np.nan, recall=0. if truth.any() else np.nan, coverage=0.,
                n_predicted_cap=0, reason='no_supported_inner_threshold_disable_cap')
    return selected, pd.DataFrame(curves)


def metrics(group):
    error = group.rho_pred.to_numpy()-group.rho_label.to_numpy()
    under = np.maximum(-error, 0.)
    over = np.maximum(error, 0.)
    tn, fp, fn, tp = confusion_matrix(group.at_cap, group.cap_pred, labels=[False, True]).ravel()
    return dict(n=len(group), mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                bias=float(error.mean()), under_fraction=float((error < -1e-8).mean()),
                mean_under=float(under.mean()), mean_over=float(over.mean()),
                asymmetric_rho_loss=float((3*under+over).mean()),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                precision=tp/(tp+fp) if tp+fp else np.nan,
                recall=tp/(tp+fn) if tp+fn else np.nan)


def summarize(out):
    paths = sorted((out/'folds').glob('*.csv.gz'))
    if not paths:
        return
    data = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    rows = []
    for (config, seq), group in data.groupby(['config', 'pc_name']):
        rows.append(dict(config=config, pc_name=seq, **metrics(group)))
    folds = pd.DataFrame(rows)
    folds.to_csv(out/'validation_by_sequence.csv', index=False)
    rows = []
    for (config, seq, rate), group in data.groupby(['config', 'pc_name', 'rate_idx']):
        rows.append(dict(config=config, pc_name=seq, rate_idx=rate, **metrics(group)))
    pd.DataFrame(rows).to_csv(out/'validation_by_sequence_rate.csv', index=False)
    summary = folds.groupby('config').agg(n_sequences=('pc_name','nunique'), macro_mae=('mae','mean'),
        macro_rmse=('rmse','mean'), macro_bias=('bias','mean'),
        macro_under_fraction=('under_fraction','mean'), macro_mean_under=('mean_under','mean'),
        macro_mean_over=('mean_over','mean'), macro_asymmetric_rho_loss=('asymmetric_rho_loss','mean'))
    summary = summary.sort_values('macro_mae')
    summary.to_csv(out/'validation_summary.csv')
    print(summary.to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('results/rho_l16_followup/nested_validation'))
    args = ap.parse_args()
    out = args.out
    for folder in ['folds', 'inner_oof', 'thresholds']:
        (out/folder).mkdir(parents=True, exist_ok=True)
    source = Path('results/topk_block_dataset_l16_v1/all_blocks.csv')
    provenance = dict(source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        sklearn=sklearn.__version__, feature_sets=FEATURE_SETS, regressors=list(REGRESSORS),
        seed=0, precision_target=.95, min_inner_coverage=.01, min_inner_predictions=10,
        underprediction_cost_ratio=3, quantile_targets=[.5,.75], hgb_iter=200, hgb_leaves=15,
        hgb_l2=1., hgb_min_samples_leaf=20, et_trees=300, et_leaf=10, et_max_features=.8,
        early_stopping=False, training_excludes_external=True,
        note='Post-test development; no codec deployment or external model selection.')
    manifest = out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != provenance:
        raise ValueError('Configuration changed; use another output directory')
    manifest.write_text(json.dumps(provenance, indent=2)+'\n')
    df = pd.read_csv(source)
    assert len(df) == 42070 and df.latent_channels.eq(16).all()
    assert np.isfinite(df[M6+['bpp_block', 'rho_label']].to_numpy()).all()
    assert not df.duplicated(['pc_name','block_id','rate_idx']).any()
    df['at_cap'] = (df.rho_label-10).abs() <= .500001/df.num_points
    keys = ['pc_name','block_id','rate_idx','num_points','rho_label','at_cap']
    started = time.perf_counter()
    for holdout in sorted(df.pc_name.unique()):
        output = out/'folds'/f'{holdout}.csv.gz'
        if output.exists():
            print('Resume completed fold', holdout, flush=True)
            continue
        train = df[df.pc_name.ne(holdout)]
        test = df[df.pc_name.eq(holdout)]
        outputs = []
        for feature_set, features in FEATURE_SETS.items():
            for family in ['ET','HGB']:
                cache = out/'inner_oof'/f'{holdout}_{feature_set}_{family}.csv'
                if cache.exists():
                    oof = pd.read_csv(cache)
                else:
                    pieces = []
                    for inner_holdout in sorted(train.pc_name.unique()):
                        inner_train = train[train.pc_name.ne(inner_holdout)]
                        inner_test = train[train.pc_name.eq(inner_holdout)]
                        clf = classifier(family).fit(inner_train[features], inner_train.at_cap)
                        piece = inner_test[keys].copy()
                        piece['cap_probability'] = probability(clf, inner_test[features])
                        pieces.append(piece)
                        print('inner', holdout, feature_set, family, inner_holdout, flush=True)
                    oof = pd.concat(pieces, ignore_index=True)
                    oof.to_csv(cache, index=False)
                assert holdout not in set(oof.pc_name)
                selected, curves = tune_thresholds(oof)
                stem = f'{holdout}_{feature_set}_{family}'
                curves.to_csv(out/'thresholds'/f'{stem}_curve.csv', index=False)
                pd.DataFrame(selected.values()).to_csv(out/'thresholds'/f'{stem}_selected.csv', index=False)
                clf = classifier(family).fit(train[features], train.at_cap)
                proba = probability(clf, test[features])
                for reg_name, reg_family in REGRESSORS.items():
                    if reg_family != family:
                        continue
                    noncap = train[~train.at_cap]
                    reg = regressor(reg_name).fit(noncap[features], np.log(noncap.rho_label))
                    rho = np.clip(np.exp(reg.predict(test[features])), 1/test.num_points.to_numpy(), 10.)
                    for strategy in ['fixed05','inner_precision95']:
                        threshold = (np.full(len(test), .5) if strategy == 'fixed05' else
                                     test.rate_idx.map({r:v['threshold'] for r,v in selected.items()}).to_numpy())
                        piece = test[keys].copy()
                        piece['config'] = f'{feature_set}_{reg_name}_{strategy}'
                        piece['cap_probability'] = proba
                        piece['cap_threshold'] = threshold
                        piece['cap_pred'] = proba >= threshold
                        piece['noncap_rho_pred'] = rho
                        piece['rho_pred'] = np.where(piece.cap_pred, 10., rho)
                        outputs.append(piece)
                    print('outer', holdout, feature_set, reg_name,
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
        result = pd.concat(outputs, ignore_index=True)
        assert result.groupby('config').size().eq(len(test)).all()
        temp = output.with_name(output.name+'.tmp')
        result.to_csv(temp, compression='gzip', index=False)
        temp.replace(output)
        summarize(out)
    summarize(out)
    print('DONE nested validation', flush=True)


if __name__ == '__main__':
    main()
