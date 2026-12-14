"""Safe block-level proposals; invalid features route to baseline search."""
import numpy as np

FEATURES = ['num_points', 'rate_idx', 'score_q50', 'score_entropy',
            'score_max', 'score_std', 'candidate_ratio']


def distribution(clf, reg, x):
    positive = np.flatnonzero(clf.classes_ == True)
    probability = clf.predict_proba(x)[:, positive[0]] if len(positive) else np.zeros(len(x))
    logs = np.stack([tree.predict(x) for tree in reg.estimators_])
    rho = np.exp(logs.mean(axis=0))
    tree_rho = np.exp(logs)
    relative_std = tree_rho.std(axis=0) / np.maximum(tree_rho.mean(axis=0), 1e-12)
    return probability, rho, relative_std


def propose(bundle, values, gated=True):
    try:
        x = np.asarray(values, dtype=float).reshape(1, -1)
    except (TypeError, ValueError):
        return dict(use_model=False, reason='invalid_features')
    if x.shape[1] != len(FEATURES) or not np.isfinite(x).all() or x[0, 0] <= 0:
        return dict(use_model=False, reason='invalid_features')
    rate = int(x[0, 1])
    if x[0, 1] != rate or rate not in bundle['thresholds']:
        return dict(use_model=False, reason='unknown_rate')
    if x[0, 0] < 3:
        return dict(use_model=False, reason='small_block')
    if gated:
        lo, hi = bundle['bounds'][rate]
        margin = .05 * (hi-lo)
        if ((x[0] < lo-margin) | (x[0] > hi+margin)).any():
            return dict(use_model=False, reason='feature_drift')
    clf = bundle['classifier']
    positive = np.flatnonzero(clf.classes_ == True)
    p = float(clf.predict_proba(x)[0, positive[0]]) if len(positive) else 0.
    cap = bool(p >= (bundle['thresholds'][rate] if gated else .5))
    if cap:
        return dict(use_model=True, rho=10., reason='model', cap_probability=p, cap_pred=True)
    # Only non-cap proposals need regressor uncertainty.
    logs = np.array([tree.predict(x)[0] for tree in bundle['regressor'].estimators_])
    tree_rho = np.exp(logs)
    rho = float(np.exp(logs.mean()))
    std = float(tree_rho.std() / max(tree_rho.mean(), 1e-12))
    if gated and std > bundle['std_limits'][rate]:
        return dict(use_model=False, reason='rho_std')
    return dict(use_model=True, rho=rho, reason='model',
                cap_probability=p, cap_pred=False, relative_std=std)
