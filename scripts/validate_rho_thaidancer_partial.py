"""Five fixed spatial 10% training splits; CPU-only exact held-out NN validation."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/rho_thaidancer_partial_stability_l16'
PILOT = ROOT / 'results/rho_thaidancer_partial_train_l16'
CACHE = ROOT / 'results/rho_scalar_calibration_l16/thaidancer_cache'
BASE = ROOT / 'results/topk_block_dataset_l16_v1'
SEEDS = list(range(5))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(CACHE / 'all_blocks.csv')
    geo = data[data.rate_idx.eq(0)].sort_values('block_id')
    xyz = geo[['block_x', 'block_y', 'block_z']].to_numpy(float)
    ids = geo.block_id.to_numpy(int)
    plans = []
    for seed in SEEDS:
        direction = np.random.default_rng(seed).normal(size=3)
        direction /= np.linalg.norm(direction)
        train = ids[np.argsort(xyz @ direction, kind='stable')[:round(.1*len(ids))]]
        distance = np.max(abs(xyz[:, None] - xyz[np.isin(ids, train)][None]), axis=2)
        held = ids[distance.min(axis=1) > 1]
        guard = ids[~np.isin(ids, np.r_[train, held])]
        plans.append(dict(seed=seed, train_block_ids=train.tolist(), heldout_block_ids=held.tolist(),
                          guard_block_ids=guard.tolist(), output=str(PILOT if seed == 0 else OUT / f'seed_{seed:02d}')))
    protocol = dict(seeds=SEEDS, fraction=.1, plans=plans,
        model='Unchanged M6 two-tier ExtraTrees, 300 trees each; random_state=0 in all fits; threshold=0.5; uniform sample weights.',
        training='42070 original rows + 26 Thaidancer blocks at all 5 rates = 42200 rows. No held-out label used to fit.',
        labels='Original five sequence labels unchanged; added Thaidancer uses cached refined D1 labels.',
        metric='Exact bidirectional NN ONLY on held-out clouds, including neighbors across held-out block boundaries. Common support for all three methods in each split.',
        selection='Seeds 0..4 fixed before evaluating additional splits. Seed 0 was previously inspected pilot and is reused; seeds 1..4 are additional checks. No winner model selected.',
        uncertainty='Descriptive sample std (ddof=1) across overlapping splits of ONE content, not confidence intervals or independent test datasets.',
        limits='CPU replay, not codec runtime. No bpp or BD metrics. Content adaptation, not unseen-sequence generalization.',
        original_model_sha256=sha(BASE / 'final_model/topk_rho_l16_all5.joblib'),
        original_csv_sha256=sha(BASE / 'all_blocks.csv'), thaidancer_csv_sha256=sha(CACHE / 'all_blocks.csv'))
    path = OUT / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        path.write_text(json.dumps(protocol, indent=2)+'\n')
    frames, audit, split_rows = [], [], []
    for plan in plans:
        seed, folder = plan['seed'], Path(plan['output'])
        if not (folder / 'COMPLETE.json').exists():
            (OUT / 'STATUS.md').write_text(f'# CPU stability validation\n\nRunning seed {seed}; {len(frames)}/5 splits complete.\n')
            print('START SEED', seed, flush=True)
            subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/train_rho_thaidancer_partial.py'),
                            '--seed', str(seed), '--out', str(folder)], check=True, cwd=ROOT)
        p = json.loads((folder / 'protocol.json').read_text())
        done = json.loads((folder / 'COMPLETE.json').read_text())
        for key in ['train_block_ids', 'heldout_block_ids', 'guard_block_ids']:
            assert p[key] == plan[key]
        train, held, guard = (set(plan[k]) for k in ['train_block_ids', 'heldout_block_ids', 'guard_block_ids'])
        assert not train & held and not train & guard and not held & guard
        assert train | held | guard == set(ids)
        assert len(train) == 26 and p['total_train_rows'] == 42200
        for key in ['original_model_sha256', 'original_csv_sha256', 'thaidancer_csv_sha256']:
            assert p[key] == protocol[key]
        model_file = folder / 'topk_rho_l16_all5_plus_thaidancer10.joblib'
        assert sha(model_file) == done['model_sha256']
        prediction = pd.read_csv(folder / 'heldout_predictions.csv')
        assert set(prediction.block_id) == held
        assert len(prediction) == len(held)*5
        assert prediction.groupby('block_id').rate_idx.nunique().eq(5).all()
        scores = pd.read_csv(folder / 'heldout_exact_nn.csv')
        assert len(scores) == 15 and not scores.duplicated(['rate', 'method']).any()
        assert set(scores.rate) == set(range(5))
        for _, g in scores.groupby('rate'):
            assert g.original_points.nunique() == 1
        np.testing.assert_allclose(scores.d1_psnr_sym,
            10*np.log10(3*4095.**2/np.maximum(scores.mse_ab, scores.mse_ba)), atol=1e-9)
        frame = pd.read_csv(folder / 'comparison.csv')
        assert len(frame) == 10 and frame.blocks.eq(len(held)).all()
        frame.insert(0, 'seed', seed)
        frames.append(frame)
        split_rows.append(dict(seed=seed, train_blocks=len(train), test_blocks=len(held), guard_blocks=len(guard),
                               added_rows=130, train_rows=42200, test_rows=len(prediction)))
        audit.append(f'PASS seed {seed}: disjoint spatial split, same block across all rates, source/model hashes, 15 exact-NN scores, matched held-out supports.')
        pd.concat(frames).to_csv(OUT / 'comparison_all_splits.csv', index=False)
        print('VERIFIED SEED', seed, 'test blocks', len(held), flush=True)
    table = pd.concat(frames, ignore_index=True)
    pd.DataFrame(split_rows).to_csv(OUT / 'split_counts.csv', index=False)
    metrics = ['delta_vs_baseline_db', 'rho_mae', 'median_relative_error_percent', 'median_signed_relative_error_percent']
    rows = []
    for (rate, method), g in table.groupby(['rate', 'method']):
        item = dict(rate=int(rate), method=method, n_splits=len(g))
        for metric in metrics:
            item.update({metric+'_mean':float(g[metric].mean()), metric+'_std':float(g[metric].std(ddof=1)),
                         metric+'_min':float(g[metric].min()), metric+'_max':float(g[metric].max())})
        item['worst_quality_seed'] = int(g.loc[g.delta_vs_baseline_db.idxmin(), 'seed'])
        rows.append(item)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / 'summary_by_rate.csv', index=False)
    old = table[table.method.eq('original_model')].set_index(['seed', 'rate'])
    new = table[table.method.eq('partial_train_model')].set_index(['seed', 'rate'])
    paired = pd.DataFrame(dict(d1_gain_vs_original_db=new.d1_psnr_sym-old.d1_psnr_sym,
        rho_mae_change=new.rho_mae-old.rho_mae,
        median_relative_error_change_percent=new.median_relative_error_percent-old.median_relative_error_percent)).reset_index()
    paired.to_csv(OUT / 'paired_changes.csv', index=False)
    paired_summary = paired.groupby('rate').agg(n_splits=('seed','size'),
        d1_gain_mean_db=('d1_gain_vs_original_db','mean'), d1_gain_std_db=('d1_gain_vs_original_db','std'),
        d1_gain_min_db=('d1_gain_vs_original_db','min'), d1_gain_max_db=('d1_gain_vs_original_db','max'),
        improved_splits=('d1_gain_vs_original_db',lambda s:int((s>0).sum()))).reset_index()
    paired_summary.to_csv(OUT / 'paired_summary_by_rate.csv', index=False)
    lines = ['# Độ ổn định khi train thêm 10% Thaidancer — 5 phép chia theo vùng', '',
        'Mỗi phép train 42.070 mẫu cũ + 130 mẫu từ 26 block Thaidancer × 5 rate. Giữ nguyên mô hình, trọng số và ngưỡng.',
        'Seeds 0–4 được cố định. Seed 0 là pilot đã xem trước, seeds 1–4 là kiểm tra bổ sung. Không chọn seed tốt nhất.',
        'Tách vùng không gian, loại vùng đệm Chebyshev một block; cả năm rate của một block luôn ở cùng tập.',
        'Chất lượng: D1 đối xứng tính NN chính xác xuyên biên chỉ giữa các block test. Không cộng MSE block để ước lượng toàn cloud.', '',
        '| Seed | Block train | Block test | Block vùng đệm |', '|---|---:|---:|---:|']
    for r in split_rows:
        lines.append(f"| {r['seed']} | {r['train_blocks']} | {r['test_blocks']} | {r['guard_blocks']} |")
    lines += ['', '## Chênh D1 so với baseline trên cùng phần test', '',
        'Đơn vị dB. Trung bình ± độ lệch chuẩn mẫu qua 5 phép chia. Cột tệ nhất là ΔD1 thấp nhất của model train thêm.', '',
        '| Rate | Model cũ | Model train thêm | Tệ nhất model train thêm | Gain so với cũ | Số split cải thiện |',
        '|---|---:|---:|---:|---:|---:|']
    for rate in range(5):
        a = summary[(summary.rate==rate)&summary.method.eq('original_model')].iloc[0]
        b = summary[(summary.rate==rate)&summary.method.eq('partial_train_model')].iloc[0]
        gain = paired_summary[paired_summary.rate.eq(rate)].iloc[0]
        lines.append(f'| R{rate} | {a.delta_vs_baseline_db_mean:+.4f} ± {a.delta_vs_baseline_db_std:.4f} | '
            f'{b.delta_vs_baseline_db_mean:+.4f} ± {b.delta_vs_baseline_db_std:.4f} | {b.delta_vs_baseline_db_min:+.4f} (seed {int(b.worst_quality_seed)}) | '
            f'{gain.d1_gain_mean_db:+.4f} | {int(gain.improved_splits)}/5 |')
    lines += ['', '## Sai số tương đối tuyệt đối trung vị của rho', '',
        'Mỗi split tính trung vị trên block test, rồi báo trung bình ± std của năm trung vị; không phải trung vị gộp block.', '',
        '| Rate | Model cũ (%) | Model train thêm (%) |', '|---|---:|---:|']
    for rate in range(5):
        a = summary[(summary.rate==rate)&summary.method.eq('original_model')].iloc[0]
        b = summary[(summary.rate==rate)&summary.method.eq('partial_train_model')].iloc[0]
        lines.append(f'| R{rate} | {a.median_relative_error_percent_mean:.3f} ± {a.median_relative_error_percent_std:.3f} | '
            f'{b.median_relative_error_percent_mean:.3f} ± {b.median_relative_error_percent_std:.3f} |')
    lines += ['', '## Giới hạn diễn giải', '',
        '- Năm vùng chia chồng lấn trong cùng một sequence: std mô tả độ biến động, không phải khoảng tin cậy của năm dataset độc lập.',
        '- Kích thước tập test thay đổi theo vùng đệm; luôn so cặp model trên cùng support trong từng split.',
        '- Nhãn năm sequence cũ là lưới thô, nhãn Thaidancer bổ sung là bản làm mịn; chưa tách riêng tác dụng của độ mịn nhãn.',
        '- Thaidancer đã được phân tích từ trước: đánh giá thích nghi có nhãn, không phải generalization sang sequence mới.',
        '- Chưa có bpp, BD-Rate hoặc thời gian encode/decode thật từ phép CPU replay này.',
        '- Không thay thế model production bằng seed có kết quả tốt nhất. Giữ model gốc và toàn bộ model từng split làm đối chứng.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines)+'\n')
    assert sha(BASE / 'final_model/topk_rho_l16_all5.joblib') == protocol['original_model_sha256']
    (OUT / 'verification.txt').write_text('\n'.join(audit)+'\nPASS original frozen model unchanged.\n')
    (OUT / 'COMPLETE.json').write_text(json.dumps(dict(splits=5, comparison_rows=len(table), exact_nn_rows=75,
        seeds=SEEDS, paired_comparisons=len(paired), original_model_unchanged=True), indent=2)+'\n')
    (OUT / 'STATUS.md').write_text('# CPU stability validation\n\nComplete: 5/5 splits, 75 exact-NN scores. See RESULTS.md and summary_by_rate.csv.\n')
    print('COMPLETE STABILITY VALIDATION', OUT / 'RESULTS.md', flush=True)


if __name__ == '__main__':
    main()
