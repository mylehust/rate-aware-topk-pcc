"""Fixed 10% spatial adaptation pilot; retrain trees, evaluate held-out exact NN.

No hold-out label, score, or quality is used to select the split or fit settings.
This is an adaptation experiment on previously inspected content, not a new
independent-sequence test. Replay timings are not codec encode/decode timings.
"""
import hashlib
import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rho_direct import FEATURES

OUT = ROOT / 'results/rho_thaidancer_partial_train_l16'
CACHE = ROOT / 'results/rho_scalar_calibration_l16/thaidancer_cache'
BASE = ROOT / 'results/topk_block_dataset_l16_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict(bundle, frame):
    x = frame[FEATURES]
    positive = np.flatnonzero(bundle['classifier'].classes_ == True)
    prob = (bundle['classifier'].predict_proba(x)[:, positive[0]]
            if len(positive) else np.zeros(len(frame)))
    raw = np.where(prob >= bundle['threshold'], 10.,
                   np.exp(bundle['regressor'].predict(x)))
    k = np.minimum(frame.num_candidates.to_numpy(int),
                   np.maximum(1, np.rint(frame.num_points * np.clip(raw, 0., 10.)).astype(int)))
    return raw, prob, k


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    OUT.mkdir(exist_ok=True)
    old_path = BASE / 'final_model/topk_rho_l16_all5.joblib'
    original_hash = sha(old_path)
    old = joblib.load(old_path)
    old['classifier'].n_jobs = old['regressor'].n_jobs = 8
    source = pd.read_csv(BASE / 'all_blocks.csv')
    thai = pd.read_csv(CACHE / 'all_blocks.csv')
    assert len(source) == 42070 and len(thai) == 1305
    assert source.latent_channels.eq(16).all() and thai.latent_channels.eq(16).all()
    assert not set(source.pc_name) & set(thai.pc_name)
    assert not thai.duplicated(['block_id', 'rate_idx']).any()
    # Fixed seed and fraction, chosen before any adapted predictions are made.
    geo = thai[thai.rate_idx.eq(0)].sort_values('block_id')
    coords = geo[['block_x', 'block_y', 'block_z']].to_numpy(float)
    ids = geo.block_id.to_numpy(int)
    direction = np.random.default_rng(args.seed).normal(size=3)
    direction /= np.linalg.norm(direction)
    train_ids = ids[np.argsort(coords @ direction, kind='stable')[:round(.1 * len(ids))]]
    distance = np.max(abs(coords[:, None] - coords[np.isin(ids, train_ids)][None]), axis=2)
    held_ids = ids[np.min(distance, axis=1) > 1]
    guard_ids = ids[~np.isin(ids, np.r_[train_ids, held_ids])]
    assert not set(train_ids) & set(held_ids)
    added = thai[thai.block_id.isin(train_ids)].copy()
    held = thai[thai.block_id.isin(held_ids)].copy().sort_values(['rate_idx', 'block_id'])
    assert len(added) == len(train_ids) * 5 and len(held) == len(held_ids) * 5
    train = pd.concat([source, added], ignore_index=True)
    assert np.isfinite(train[FEATURES + ['rho_label']]).all().all()
    assert train.rho_label.gt(0).all()
    assert set(train.rate_idx) == set(range(5))
    params = old['final_training_metadata']['tree_parameters'].copy()
    params['n_jobs'] = 8
    protocol = dict(
        seed=args.seed, fraction=.1, train_block_ids=train_ids.tolist(),
        heldout_block_ids=held_ids.tolist(), guard_block_ids=guard_ids.tolist(),
        original_rows=len(source), added_rows=len(added), total_train_rows=len(train),
        test_rows=len(held), features=FEATURES, tree_parameters=params,
        weights='Uniform sample weights, unchanged from original training',
        labels='Original five: existing coarse grid labels. Added Thaidancer: cached refined D1 labels, no baseline-target substitution.',
        split=f'Geometry-only half-space, seed {args.seed}, one-block Chebyshev exclusion band; all rates of a block stay together.',
        selection='Single fixed pilot; no hyperparameter or weight tuning on held-out data.',
        quality='Exact bidirectional NN between ONLY held-out original and reconstructed points, with cross-block neighbors.',
        limitations='Previously inspected Thaidancer; adaptation, not independent external test. No actual encode/decode timing or BD metrics for this subset.',
        original_model_sha256=original_hash, original_csv_sha256=sha(BASE / 'all_blocks.csv'),
        thaidancer_csv_sha256=sha(CACHE / 'all_blocks.csv'))
    pp = OUT / 'protocol.json'
    if pp.exists():
        assert json.loads(pp.read_text()) == protocol, 'Changed protocol: use a new output directory'
    pp.write_text(json.dumps(protocol, indent=2) + '\n')
    model_path = OUT / 'topk_rho_l16_all5_plus_thaidancer10.joblib'
    if model_path.exists():
        adapted = joblib.load(model_path)
        assert adapted['adaptation_metadata'] == protocol
    else:
        cap = (train.rho_label - 10.).abs() <= .500001 / train.num_points
        t = time.perf_counter()
        clf = ExtraTreesClassifier(**params).fit(train[FEATURES], cap)
        reg = ExtraTreesRegressor(**params).fit(train.loc[~cap, FEATURES], np.log(train.loc[~cap, 'rho_label']))
        adapted = dict(classifier=clf, regressor=reg, features=FEATURES, cap=10., threshold=.5,
                       codec_metadata=old['codec_metadata'], adaptation_metadata=protocol,
                       training_sequences=list(train.pc_name.unique()), holdout='Thaidancer spatial held-out blocks')
        joblib.dump(adapted, model_path, compress=3)
        (OUT / 'training_time.json').write_text(json.dumps(dict(training_sec=time.perf_counter()-t)) + '\n')
    print('TRAIN COMPLETE', len(train), 'rows; Thai train/test/guard blocks:',
          len(train_ids), len(held_ids), len(guard_ids), flush=True)
    pred = held.copy()
    metrics = []
    for name, bundle in [('original_model', old), ('partial_train_model', adapted)]:
        raw, probability, k = predict(bundle, pred)
        pred[name + '_rho'] = raw
        pred[name + '_cap_probability'] = probability
        pred[name + '_k'] = k
        for rate, group in pred.groupby('rate_idx'):
            label = group.rho_label.to_numpy()
            estimate = group[name + '_rho'].to_numpy()
            cap = abs(label - 10.) <= .500001 / group.num_points.to_numpy()
            predicted_cap = group[name + '_cap_probability'].to_numpy() >= .5
            metrics.append(dict(rate=int(rate), method=name, blocks=len(group),
                rho_mae=float(np.mean(abs(estimate-label))),
                median_relative_error_percent=float(np.median(abs(estimate/label-1))*100),
                median_signed_relative_error_percent=float(np.median(estimate/label-1)*100),
                true_cap_blocks=int(cap.sum()), predicted_cap_blocks=int(predicted_cap.sum()),
                cap_precision=float(precision_score(cap, predicted_cap, zero_division=0)),
                cap_recall=float(recall_score(cap, predicted_cap, zero_division=0))))
    pred.to_csv(OUT / 'heldout_predictions.csv', index=False)
    pd.DataFrame(metrics).to_csv(OUT / 'rho_metrics_by_rate.csv', index=False)
    # Compare original-model predictions with the previously frozen run.
    reference = pd.read_csv(ROOT / 'results/rho_l16_followup/diagnostics/thaidancer_frozen_prediction_vs_oracle.csv')
    check = pred.merge(reference[['block_id', 'rate_idx', 'raw_rho', 'k']], on=['block_id', 'rate_idx'], validate='one_to_one')
    np.testing.assert_allclose(check.original_model_rho, check.raw_rho, atol=1e-10)
    np.testing.assert_array_equal(check.original_model_k, check.k)
    path = OUT / 'heldout_exact_nn.csv'
    scores = pd.read_csv(path).to_dict('records') if path.exists() else []
    prior = {(r['rate'], r['method']) for r in scores}
    methods = ['baseline', 'original_model', 'partial_train_model']
    for rate, group in pred.groupby('rate_idx'):
        if all((rate, name) in prior for name in methods):
            continue
        original, blocks = [], []
        for row in group.itertuples():
            with np.load(CACHE / row.candidate_cache) as cache:
                offset = np.array([row.block_x, row.block_y, row.block_z])*128
                original.append(cache['original'] + offset)
                counts = dict(baseline=int(row.baseline_k), original_model=int(row.original_model_k),
                              partial_train_model=int(row.partial_train_model_k))
                assert max(counts.values()) <= len(cache['candidates'])
                blocks.append((cache['candidates'][:max(counts.values())] + offset, counts))
        original = np.concatenate(original)
        tree = cKDTree(original)
        prefixes = [np.r_[0., np.cumsum(tree.query(points, workers=8)[0]**2)] for points, _ in blocks]
        for name in methods:
            if (rate, name) in prior:
                continue
            rec = np.concatenate([points[:counts[name]] for points, counts in blocks])
            mse_ab = float(np.mean(cKDTree(rec).query(original, workers=8)[0]**2))
            mse_ba = float(sum(prefix[counts[name]] for prefix, (_, counts) in zip(prefixes, blocks))/len(rec))
            score = float(10*np.log10(3*4095.**2/max(mse_ab, mse_ba)))
            scores.append(dict(rate=int(rate), method=name, original_points=len(original),
                               decoded_points=len(rec), mse_ab=mse_ab, mse_ba=mse_ba, d1_psnr_sym=score))
            pd.DataFrame(scores).to_csv(path, index=False)
            print('EXACT HELD-OUT NN', rate, name, score, flush=True)
        del tree, original, blocks, prefixes, rec
    scores = pd.DataFrame(scores)
    baseline = scores[scores.method.eq('baseline')].set_index('rate').d1_psnr_sym
    scores['delta_vs_baseline_db'] = scores.d1_psnr_sym - scores.rate.map(baseline)
    scores.to_csv(path, index=False)
    combined = pd.DataFrame(metrics).merge(scores, on=['rate', 'method'], validate='one_to_one')
    combined.to_csv(OUT / 'comparison.csv', index=False)
    lines = ['# Train thêm 10% Thaidancer — pilot chia theo vùng', '',
             f'Train: {len(source):,} mẫu gốc + {len(added)} mẫu từ {len(train_ids)} block Thaidancer × 5 rate.',
             f'Test: {len(held_ids)} block × 5 rate. Loại {len(guard_ids)} block vùng đệm khỏi cả train và test.', '',
             'Giữ nguyên ExtraTrees hai tầng, 300 cây/tầng, ngưỡng cap 0,5 và trọng số đều. Không điều chỉnh hệ số c.',
             'Nhãn Thaidancer bổ sung đã làm mịn; nhãn năm sequence cũ giữ nguyên. Chỉ nhãn của block train được dùng để fit.', '',
             'D1 tính NN chính xác xuyên biên chỉ trên các block test; cả ba phương án dùng cùng tập điểm gốc và candidate.', '',
             '| Rate | MAE model cũ | MAE train thêm | ΔD1 cũ − baseline | ΔD1 train thêm − baseline |',
             '|---|---:|---:|---:|---:|']
    for rate, group in combined.groupby('rate'):
        a = group[group.method.eq('original_model')].iloc[0]
        b = group[group.method.eq('partial_train_model')].iloc[0]
        lines.append(f'| R{rate} | {a.rho_mae:.4f} | {b.rho_mae:.4f} | {a.delta_vs_baseline_db:+.4f} dB | {b.delta_vs_baseline_db:+.4f} dB |')
    lines += ['', f'Đây là một phép chia cố định seed={args.seed}, chưa phải trung bình nhiều lần chia. Không chọn lại split theo chất lượng.',
              'Thaidancer đã được xem trước: đây là đánh giá thích nghi có nhãn, không gọi là dataset ngoài độc lập.',
              'Chưa đo thời gian encode/decode thật hoặc bpp/BD-Rate trên subset này. Thời gian replay NN không phải encode time.',
              'Model và encoder gốc không bị sửa. Model mới lưu riêng trong thư mục kết quả này.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    assert sha(old_path) == original_hash
    (OUT / 'COMPLETE.json').write_text(json.dumps(dict(train_rows=len(train), test_rows=len(held),
        original_predictions_match=True, original_model_unchanged=True,
        model_sha256=sha(model_path), exact_nn_rows=len(scores)), indent=2) + '\n')
    print('COMPLETE', OUT / 'RESULTS.md', flush=True)


if __name__ == '__main__':
    main()
