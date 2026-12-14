"""Direct rho inference: no distortion metric, search, snap, or confidence gate."""
import numpy as np

FEATURES = ['num_points', 'rate_idx', 'score_q50', 'score_entropy',
            'score_max', 'score_std', 'candidate_ratio']


def features_from_scores(scores, n, rate):
    s = np.asarray(scores, dtype=np.float64)
    if n <= 0 or not len(s):
        return np.full(len(FEATURES), np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        entropy = -np.mean(s*np.log2(s+1e-12) + (1-s)*np.log2(1-s+1e-12))
    return np.asarray([n, rate, np.median(s), entropy, s.max(), s.std(), len(s)/n])


def validate_bundle(bundle, jobs=1):
    if bundle.get('features') != FEATURES or 'regressor' not in bundle:
        raise ValueError('Expected an M6 classifier/log-rho-regressor bundle')
    for key in ['classifier', 'regressor']:
        model = bundle.get(key)
        if model is not None and hasattr(model, 'n_jobs'):
            model.n_jobs = jobs
    return bundle


def _input(model, values):
    if hasattr(model, 'feature_names_in_'):
        import pandas as pd
        return pd.DataFrame([values], columns=FEATURES)
    return values.reshape(1, -1)


def predict_rho(bundle, values, n, m, mode='hurdle', cap_threshold=None):
    """Return realized K/N and K; invalid model inputs use fixed rho=1, never search."""
    if n <= 0 or m <= 0:
        return dict(rho=1., raw_rho=1., k=0, branch='empty', cap_probability=None)
    values = np.asarray(values, dtype=float)
    branch, probability = 'regressor', None
    if values.shape != (len(FEATURES),) or not np.isfinite(values).all():
        raw, branch = 1., 'invalid_features_rho1'
    else:
        rate = int(values[1])
        is_cap = False
        if mode == 'hurdle':
            clf = bundle['classifier']
            positive = np.flatnonzero(clf.classes_ == True)
            probability = float(clf.predict_proba(_input(clf, values))[0, positive[0]]) if len(positive) else 0.
            threshold = cap_threshold
            if threshold is None:
                threshold = bundle.get('thresholds', {}).get(rate, bundle.get('threshold', .5))
            is_cap = probability >= threshold
        elif mode != 'regressor':
            raise ValueError(f'Unknown rho mode: {mode}')
        if is_cap:
            raw, branch = 10., 'cap'
        else:
            reg = bundle['regressor']
            with np.errstate(over='ignore', invalid='ignore'):
                raw = float(np.exp(reg.predict(_input(reg, values))[0]))
            if not np.isfinite(raw) or raw <= 0:
                raw, branch = 1., 'invalid_prediction_rho1'
    rho = min(10., max(1./n, raw))
    k = max(1, min(m, round(n*rho)))
    return dict(rho=k/n, raw_rho=raw, k=k, branch=branch, cap_probability=probability)
