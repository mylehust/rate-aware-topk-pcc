"""CPU full-cloud RD replay for the fixed seed-0 partial-training model.

Full-cloud scores include training blocks: DEVELOPMENT ONLY. Held-out evidence
remains the separate five-split exact-NN experiment. No encode timing claim.
"""
import gzip
import hashlib
import io
import json
from pathlib import Path
import pickle
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from train_rho_thaidancer_partial import predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compute_bd_d1 import bj_delta

OUT = ROOT / 'results/rho_thaidancer_partial_rd_l16'
CACHE = ROOT / 'results/rho_scalar_calibration_l16/thaidancer_cache'
PILOT = ROOT / 'results/rho_thaidancer_partial_train_l16'
REF = ROOT / 'results/rho_external_l16'
SEQ = 'Thaidancer_viewdep_vox12'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def serialized(payload, name):
    stream = io.BytesIO()
    with gzip.GzipFile(filename=str(name), fileobj=stream, mode='wb', mtime=0) as f:
        pickle.dump(payload, f, pickle.HIGHEST_PROTOCOL)
    return stream.getvalue()


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'streams').mkdir(exist_ok=True)
    model_path = PILOT / 'topk_rho_l16_all5_plus_thaidancer10.joblib'
    bundle = joblib.load(model_path)
    bundle['classifier'].n_jobs = bundle['regressor'].n_jobs = 8
    data = pd.read_csv(CACHE / 'all_blocks.csv')
    assert len(data) == 1305 and bundle['adaptation_metadata']['seed'] == 0
    raw, probability, k = predict(bundle, data)
    data['predicted_rho'], data['predicted_cap_probability'], data['predicted_k'] = raw, probability, k
    held = pd.read_csv(PILOT / 'heldout_predictions.csv')
    check = data.merge(held[['block_id', 'rate_idx', 'partial_train_model_k']], on=['block_id', 'rate_idx'], validate='one_to_one')
    assert len(check) == 955
    np.testing.assert_array_equal(check.predicted_k, check.partial_train_model_k)
    data[['block_id','rate_idx','num_points','predicted_rho','predicted_cap_probability','predicted_k']].to_csv(OUT / 'predictions.csv', index=False)
    protocol = dict(model_sha256=sha(model_path), seed=0, selection='Fixed original pilot, NOT best seed chosen by test quality.',
        adaptation=bundle['adaptation_metadata'], cache_sha256=sha(CACHE / 'all_blocks.csv'),
        scope='Full Thaidancer cloud includes 26 training blocks and 44 guard blocks. DEVELOPMENT RD; not an independent held-out test.',
        quality='Exact global bidirectional point-to-point NN; D1 symmetric PSNR, peak=4095.',
        bitrate='Actual gzip bitstream bytes. Keep full neural payload and codec metadata; replace only K using predictions.',
        timing='CPU replay from cached neural candidates. No GPU encode/decode performed; replay runtime is NOT codec runtime.',
        validation_reference='Separate five-spatial-split held-out NN: results/rho_thaidancer_partial_stability_l16/RESULTS.md')
    manifest = OUT / 'protocol.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == protocol
    manifest.write_text(json.dumps(protocol, indent=2)+'\n')
    baseline = pd.read_csv(REF / 'baseline_reference/summary.csv')
    baseline = baseline[baseline.dataset.eq(SEQ)].set_index('rate')
    previous = pd.read_csv(REF / 'summary.csv')
    previous = previous[previous.dataset.eq(SEQ)].set_index('rate')
    recorded = pd.read_csv(REF / 'comparison.csv')
    recorded = recorded[recorded.dataset.eq(SEQ)].set_index('rate')
    result_path = OUT / 'rd_points.csv'
    results = pd.read_csv(result_path).to_dict('records') if result_path.exists() else []
    done = {(int(r['rate']), r['method']) for r in results}
    audit = []
    for rate, group in data.groupby('rate_idx'):
        group = group.sort_values('block_id')
        assert group.block_id.tolist() == list(range(261))
        base_path = Path(baseline.loc[rate, 'stream_file'])
        old_path = Path(previous.loc[rate, 'stream_file'])
        with gzip.open(base_path, 'rb') as f:
            base = pickle.load(f)
        with gzip.open(old_path, 'rb') as f:
            old = pickle.load(f)
        assert base[2:7] == old[2:7] and base[-2:] == old[-2:]
        assert len(serialized(base, base_path)) == base_path.stat().st_size
        assert len(serialized(old, old_path)) == old_path.stat().st_size
        counts = dict(baseline=base[0][:, 0].astype(int), original_model=old[0][:, 0].astype(int),
                      partial_train_model=group.predicted_k.to_numpy(int))
        np.testing.assert_array_equal(counts['baseline'], group.baseline_k)
        payload = list(base)
        payload[0] = counts['partial_train_model'].astype(base[0].dtype).reshape(-1, 1)
        stream = serialized(payload, base_path)
        restored = pickle.loads(gzip.decompress(stream))
        assert restored[2:7] == base[2:7] and restored[-2:] == base[-2:]
        np.testing.assert_array_equal(restored[0][:, 0], counts['partial_train_model'])
        stream_path = OUT / 'streams' / f'partial_train_R{rate}.geo.gz'
        stream_path.write_bytes(stream)
        sizes = dict(baseline=base_path.stat().st_size, original_model=old_path.stat().st_size,
                     partial_train_model=len(stream))
        audit.append(f'PASS R{rate}: baseline/original gzip sizes reproduced; neural payload/config identical; new serialized K exact.')
        if all((rate, method) in done for method in counts):
            continue
        originals, blocks = [], []
        maxima = np.max(np.stack(list(counts.values())), axis=0)
        for index, row in enumerate(group.itertuples()):
            with np.load(CACHE / row.candidate_cache) as cache:
                assert maxima[index] <= len(cache['candidates'])
                offset = np.array([row.block_x, row.block_y, row.block_z])*128
                originals.append(cache['original']+offset)
                blocks.append(cache['candidates'][:maxima[index]]+offset)
        originals = np.concatenate(originals)
        assert len(originals) == int(group.num_points.sum())
        tree = cKDTree(originals)
        prefixes = [np.r_[0., np.cumsum(tree.query(b, workers=8)[0]**2)] for b in blocks]
        for method, ks in counts.items():
            if (rate, method) in done:
                continue
            rec = np.concatenate([points[:kk] for points, kk in zip(blocks, ks)])
            ab = float(np.mean(cKDTree(rec).query(originals, workers=8)[0]**2))
            ba = float(sum(prefix[kk] for prefix, kk in zip(prefixes, ks))/len(rec))
            score = float(10*np.log10(3*4095.**2/max(ab, ba)))
            bpp = sizes[method]*8/len(originals)
            if method in ['baseline', 'original_model']:
                prefix = 'baseline_' if method == 'baseline' else 'model_'
                np.testing.assert_allclose(score, recorded.loc[rate, prefix+'d1_psnr_sym'], atol=1e-6)
                np.testing.assert_allclose(bpp, recorded.loc[rate, prefix+'bpp'], atol=1e-12)
            results.append(dict(rate=int(rate), method=method, scope='full_cloud_development_includes_training_blocks',
                original_points=len(originals), decoded_points=len(rec), bytes=sizes[method], bpp=bpp,
                mse_ab=ab, mse_ba=ba, d1_psnr_sym=score))
            pd.DataFrame(results).to_csv(result_path, index=False)
            print('RD REPLAY', rate, method, 'bpp', bpp, 'D1', score, flush=True)
        del originals, tree, prefixes, blocks, rec
    points = pd.DataFrame(results)
    base = points[points.method.eq('baseline')].sort_values('rate')
    records = []
    for method in ['original_model', 'partial_train_model']:
        curve = points[points.method.eq(method)].sort_values('rate')
        assert len(curve) == len(base) == 5
        assert (np.diff(curve.bpp)>0).all() and (np.diff(curve.d1_psnr_sym)>0).all()
        records.append(dict(method=method, anchor='baseline',
            bd_rate_percent=bj_delta(base.bpp, base.d1_psnr_sym, curve.bpp, curve.d1_psnr_sym, mode=1),
            bd_psnr_db=bj_delta(base.bpp, base.d1_psnr_sym, curve.bpp, curve.d1_psnr_sym, mode=0),
            scope='full_cloud_development_includes_training_blocks'))
    pd.DataFrame(records).to_csv(OUT / 'bd_comparison.csv', index=False)
    base_score = base.set_index('rate').d1_psnr_sym
    points['delta_vs_baseline_db'] = points.d1_psnr_sym - points.rate.map(base_score)
    points.to_csv(result_path, index=False)
    (OUT / 'verification.txt').write_text('\n'.join(audit)+'\nPASS original/baseline full-cloud D1 and bpp match historical measurements at all rates.\nPASS new K on 191 held-out blocks match independent pilot.\n')
    (OUT / 'COMPLETE.json').write_text(json.dumps(dict(rd_points=15, model_sha256=sha(model_path),
        scope='development_replay', gpu_used=False, measured_codec_time=False), indent=2)+'\n')
    print('COMPLETE', OUT, flush=True)


if __name__ == '__main__':
    main()
