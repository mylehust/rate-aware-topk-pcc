"""Counted Top-K search shared by offline evaluation and synthetic checks."""
import math


def psnr_gap(ab, ba):
    return 0. if ab == ba else ab-ba


def psnr_hit(value, reference, tolerance=.02):
    return value >= reference-tolerance


def psnr_delta(value, reference):
    return 0. if value == reference else value-reference


def search(evaluate_k, num_points, num_candidates, initial_rho=1., threshold=.025, cap=10.):
    if num_points <= 0 or num_candidates <= 0 or initial_rho <= 0:
        raise ValueError('Positive point counts and initial rho required')
    rho = min(initial_rho, cap)
    lower = upper = None
    tested = {}
    first = None
    while True:
        k = max(1, min(num_candidates, round(num_points * rho)))
        if k in tested:
            break
        ab, ba = evaluate_k(k)
        row = dict(k=k, rho=k / num_points, psnr_sym=min(ab, ba), gap=psnr_gap(ab, ba))
        tested[k] = row
        if first is None:
            first = row
        if abs(row['gap']) <= threshold:
            break
        if row['gap'] < 0:
            lower = rho
            if upper is None:
                if rho >= cap:
                    break
                rho = min(rho * 2, cap)
            else:
                rho = (lower + upper) / 2
        else:
            upper = rho
            rho = max(1. / num_points, rho / 2) if lower is None else (lower + upper) / 2
    best = max(tested.values(), key=lambda r: r['psnr_sym'])
    # At cap, a negative gap terminates the original search as well.
    accepted = abs(first['gap']) <= threshold or (initial_rho >= cap and first['gap'] < 0)
    return dict(**best, evals=len(tested), first_psnr=first['psnr_sym'],
                first_gap=first['gap'], first_accepted=accepted, fallback=len(tested) > 1)


def guarded_search(evaluate_k, num_points, num_candidates, propose, threshold=.025,
                   cap=10., snap_epsilon=.1):
    """Try rho=1, at most one ML proposal, then resume the BASELINE trajectory.

    A cache reuses both checks. Rejection never seeds new bounds or warm-starts
    the baseline, so the number of actual metric calls is <= baseline + 1.
    Propose is lazy: invalid features can return use_model=False and skip ML.
    """
    if num_points <= 0 or num_candidates <= 0:
        return dict(k=0, rho=1., psnr_sym=float('-inf'), gap=float('nan'),
                    evals=0, fallback=True, model_checked=False, reason='empty_block', snapped=False)
    cache = {}
    def cached(k):
        if k not in cache:
            cache[k] = evaluate_k(k)
        return cache[k]
    base_k = max(1, min(num_candidates, round(num_points)))
    ab, ba = cached(base_k)
    initial = dict(k=base_k, rho=base_k / num_points, psnr_sym=min(ab, ba), gap=psnr_gap(ab, ba))
    if abs(initial['gap']) <= threshold:
        return dict(**initial, evals=1, fallback=False, model_checked=False,
                    reason='rho1_accepted', snapped=False)
    try:
        proposal = propose()
    except (ValueError, FloatingPointError, OverflowError):
        proposal = dict(use_model=False, reason='invalid_prediction')
    trial = None
    snapped = False
    reason = proposal.get('reason', 'gate')
    if proposal.get('use_model', False):
        rho = float(proposal['rho'])
        if math.isfinite(rho) and rho > 0:
            snapped = abs(rho-1.) <= snap_epsilon
            rho = 1. if snapped else min(cap, rho)
            k = max(1, min(num_candidates, round(num_points * rho)))
            if k != base_k:
                ab, ba = cached(k)
                trial = dict(k=k, rho=k / num_points, psnr_sym=min(ab, ba), gap=psnr_gap(ab, ba))
                if abs(trial['gap']) <= threshold or (rho >= cap and trial['gap'] < 0):
                    best = max([initial, trial], key=lambda x: x['psnr_sym'])
                    return dict(**best, evals=len(cache), fallback=False,
                                model_checked=True, reason='prediction_accepted', snapped=snapped)
                reason = 'prediction_rejected'
            else:
                reason = 'snap_to_rho1' if snapped else 'same_k_as_rho1'
        else:
            reason = 'invalid_prediction'
    baseline = search(cached, num_points, num_candidates, threshold=threshold, cap=cap)
    best = max([baseline, trial] if trial else [baseline], key=lambda x: x['psnr_sym'])
    return dict(k=best['k'], rho=best['rho'], psnr_sym=best['psnr_sym'], gap=best['gap'],
                evals=len(cache), fallback=True, model_checked=trial is not None,
                reason=reason, snapped=snapped)
