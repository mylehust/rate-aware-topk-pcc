"""Run the existing collector with an exact incremental D1 prefix-grid oracle.

Original codec and collector are not edited. Newly added candidate batches
update nearest distances; this avoids recomputing all previous distances.
"""
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_topk_tree_data as original

OLD_ORACLE = original.oracle_grid_search
VERIFIED_REAL_BLOCK = False


def incremental(ori_geo, ori_norm, rec_geo, num_points, metric_name, blk_size, max_rho, step):
    if metric_name != 'd1' or not len(rec_geo):
        return OLD_ORACLE(ori_geo, ori_norm, rec_geo, num_points, metric_name, blk_size, max_rho, step)
    grid = np.arange(step, max_rho+step/2., step)
    ks = [max(1, min(len(rec_geo), round(num_points*rho))) for rho in grid]
    max_k = max(ks)
    distances_ba = cKDTree(ori_geo).query(rec_geo[:max_k], k=1)[0] ** 2
    distances_ab = np.full(len(ori_geo), np.inf)
    previous = 0
    tested = []
    for k in ks:
        if k > previous and np.any(distances_ab > 0):
            positive = distances_ab > 0
            new_distances = cKDTree(rec_geo[previous:k]).query(ori_geo[positive], k=1)[0] ** 2
            distances_ab[positive] = np.minimum(distances_ab[positive], new_distances)
        previous = k
        pa = original.loss_functions.psnr(distances_ab.mean(), blk_size-1)
        pb = original.loss_functions.psnr(distances_ba[:k].mean(), blk_size-1)
        tested.append((k, k/float(num_points), min(pa, pb), pa, pb))
    best = max(tested, key=lambda item:item[2])
    return dict(rho_label=float(best[1]), k_label=int(best[0]), label_psnr_sym=float(best[2]),
                label_psnr_ab=float(best[3]), label_psnr_ba=float(best[4]),
                label_psnr_gap=float(abs(best[3]-best[4])), label_evals=len(tested))


def checked_oracle(*args):
    global VERIFIED_REAL_BLOCK
    result = incremental(*args)
    if not VERIFIED_REAL_BLOCK:
        start = time.perf_counter()
        reference = OLD_ORACLE(*args)
        if result['k_label'] != reference['k_label']:
            raise AssertionError((result, reference))
        for key in ['label_psnr_sym','label_psnr_ab','label_psnr_ba']:
            np.testing.assert_allclose(result[key], reference[key], rtol=0, atol=1e-9)
        print(f'Incremental oracle matches original on first real block; reference took {time.perf_counter()-start:.2f}s', flush=True)
        VERIFIED_REAL_BLOCK = True
    return result


def self_test():
    rng = np.random.default_rng(0)
    cases = []
    for n, m in [(1,1), (3,5), (20,1), (20,60), (101,250)]:
        cases.append((rng.integers(0,32,(n,3)), rng.integers(0,32,(m,3))))
    a = rng.integers(0,32,(50,3))
    cases.extend([(a,a.copy()), (a, np.concatenate([a,a+1,a+2]))])
    for a,b in cases:
        args = (a, None, b, len(a), 'd1', 128, 10., .1)
        fast, slow = incremental(*args), OLD_ORACLE(*args)
        assert fast['k_label'] == slow['k_label'], (fast,slow)
        for key in ['label_psnr_sym','label_psnr_ab','label_psnr_ba']:
            np.testing.assert_allclose(fast[key],slow[key],rtol=0,atol=1e-9)
    print(f'Incremental D1 oracle: {len(cases)} equivalence cases passed', flush=True)


if __name__ == '__main__':
    self_test()
    if '--self-test' not in sys.argv:
        original.oracle_grid_search = checked_oracle
        original.main()
