"""Consolidate existing L16 validation and codec tests without retraining."""
import csv
import html
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path('results/topk_block_dataset_l16_v1')
OUT = Path('results/rho_l16_final_summary')
NAMES = {'EPFL_vox13': 'EPFL', 'Facade_00009_vox12': 'Facade',
         'Shiva_00035_vox12': 'Shiva', 'boxer_viewdep_vox12': 'Boxer',
         'soldier_vox10_0690': 'Soldier'}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(columns, rows):
    return '\n'.join(['| ' + ' | '.join(columns) + ' |',
                      '|' + '---|' * len(columns)] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds = defaultdict(dict)
    for r in read(ROOT / 'step2_rho/rho_step2_leave_one_sequence_out.csv'):
        assert r['training_rate'] == 'all'
        group = 'M6' if r['feature_group'].startswith('M6') else 'M7'
        folds[f'{group} {r["model"]} một tầng'][r['holdout_sequence']] = dict(
            n=int(r['n_test']), mae=float(r['rho_mae']), rmse=float(r['rho_rmse']))
    predictions = read(ROOT / 'step3_rho_hurdle/predictions.csv')
    assert len(predictions) == 42070
    assert all(int(r['latent_channels']) == 16 for r in predictions)
    seqrows = defaultdict(list)
    for r in predictions:
        seqrows[r['pc_name']].append(r)
    assert set(seqrows) == set(NAMES)
    errors = []
    for seq, rows in seqrows.items():
        training_rho = defaultdict(list)
        for other, train in seqrows.items():
            if other != seq:
                for r in train:
                    training_rho[r['rate_idx']].append(float(r['rho_label']))
        medians = {rate: median(values) for rate, values in training_rho.items()}
        for model in ['Baseline rho=1', 'Baseline trung vị theo rate', 'M6 ExtraTrees hai tầng']:
            residuals = []
            for r in rows:
                truth = float(r['rho_label'])
                pred = (1. if model == 'Baseline rho=1' else
                        medians[r['rate_idx']] if model == 'Baseline trung vị theo rate' else float(r['rho_pred']))
                residuals.append(pred-truth)
            folds[model][seq] = dict(n=len(rows), mae=mean(abs(e) for e in residuals),
                                    rmse=math.sqrt(mean(e*e for e in residuals)))
    summary = []
    for model, values in folds.items():
        assert set(values) == set(NAMES)
        assert all(values[s]['n'] == len(seqrows[s]) for s in NAMES)
        summary.append(dict(model=model, macro_mae=mean(v['mae'] for v in values.values()),
                            macro_rmse=mean(v['rmse'] for v in values.values())))
        for seq, values_seq in values.items():
            errors.append(dict(model=model, sequence=seq, **values_seq))
    summary.sort(key=lambda r: r['macro_mae'])
    save('validation_summary.csv', summary)
    save('validation_by_sequence.csv', errors)
    external = read(Path('results/rho_external_l16/comparison.csv'))
    timing = defaultdict(lambda: [0., 0., 0., 0.])
    assert len(external) == 25
    for r in external:
        v = timing[r['dataset']]
        for i, col in enumerate(['baseline_encode_sec', 'model_encode_sec', 'baseline_decode_sec', 'model_decode_sec']):
            v[i] += float(r[col])
    bd = read(Path('results/rho_external_l16/bd_comparison.csv'))
    test = []
    for r in bd:
        if r['dataset'] == 'MEAN_EQUAL_SEQUENCE':
            continue
        b, m, db, dm = timing[r['dataset']]
        test.append(dict(dataset=r['dataset'], encode_saving_percent=100*(1-m/b),
                         decode_saving_percent=100*(1-dm/db), **{k:v for k,v in r.items() if k != 'dataset'}))
    save('external_codec_summary.csv', test)
    all_b, all_m = sum(v[0] for v in timing.values()), sum(v[1] for v in timing.values())
    bd_mean = bd[-1]
    headers = ['Phương án', 'MAE ↓', 'RMSE ↓']
    val_rows = [[r['model'], f"{r['macro_mae']:.4f}", f"{r['macro_rmse']:.4f}"] for r in summary]
    selected = ['Baseline trung vị theo rate', 'M6 extratrees một tầng', 'M6 ExtraTrees hai tầng']
    seq_table = [[NAMES[s]] + [f"{folds[m][s]['mae']:.4f}" for m in selected] for s in NAMES]
    test_table = [[r['dataset'], f"{r['encode_saving_percent']:.2f}%", f"{float(r['d1_bd_rate_percent']):+.2f}%",
                   f"{float(r['d1_bd_psnr_db']):+.3f}",
                   f"{float(r['d2_bd_rate_percent']):+.2f}%" if r['d2_bd_rate_percent'] else 'N/A'] for r in test]
    content = '''# Tổng kết kết quả dự đoán rho — latent 16

## Kết luận để đọc trước

Đã đánh giá các cấu hình đang có trên cùng năm lượt Leave-One-Sequence-Out và chạy codec với model hai tầng trên năm sequence mới. Đây là tổng hợp các thí nghiệm đã thực hiện, chưa phải tìm kiếm đầy đủ để chọn model tối ưu. Tập feature M1–M5 và các họ model khác chưa được so sánh đầy đủ trên latent 16.

## 1. Validation: model dự đoán rho tốt đến đâu?

Nguồn: 42.070 mẫu block–rate từ EPFL, Facade, Shiva, Boxer, Soldier; R0–R4. Mỗi lượt train trên bốn sequence và dự đoán sequence còn lại. Bảng dùng trung bình đều MAE và RMSE của năm sequence (không phải gộp block); mọi cấu hình đánh giá trên cùng tập mẫu. Baseline trung vị theo rate được tính lại CHỈ từ bốn sequence train, dùng toàn bộ nhãn cap và non-cap. Tổng hợp này không train lại hoặc chỉnh model.

''' + table(headers, val_rows) + '''

M6: 7 feature; M7: M6 bỏ score_entropy, còn 6 feature. Một tầng ExtraTrees/Ridge học rho trực tiếp. Hai tầng dùng classifier cap/non-cap và regressor log(rho) cho non-cap; vì vậy chênh lệch kết quả không chỉ phản ánh việc thêm classifier, mà còn thay đổi cách biểu diễn và tập nhãn hồi quy.

### MAE theo sequence: tránh che khuất các trường hợp khó

''' + table(['Sequence', 'Trung vị theo rate', 'M6 ExtraTrees một tầng', 'M6 ExtraTrees hai tầng'], seq_table) + '''

Hai tầng có MAE macro thấp hơn một tầng trong kết quả hiện có; cần đọc từng sequence trước khi chọn. Boxer có precision lớp cap chỉ khoảng 2,40% khi gộp rate; Soldier có nhãn gần 1 và vẫn bị dự đoán lệch. Không suy ra mức mất PSNR từ MAE rho bằng một quy đổi cố định.

## 2. Cấu hình đã đưa vào codec

Model thử nghiệm: M6, ExtraTreesClassifier 300 cây (ngưỡng cap 0,5) và ExtraTreesRegressor 300 cây dự đoán log(rho) cho non-cap. Sau khi cố định cấu hình, train trên cả năm sequence nguồn. File model: ../topk_block_dataset_l16_v1/final_model/topk_rho_l16_all5.joblib.

Direct: feature → rho → K=round(N×rho), giới hạn [1,M]. Không có kiểm tra PSNR hay fallback search trong phiên bản đang test. Decoder dùng K từ bitstream. Cấu hình này đã được test; bảng validation vừa tổng hợp không có nghĩa một quy trình chọn model đầy đủ đã được thực hiện trước test.

## 3. Test codec: so với baseline trên năm sequence mới

Model không được train trên StMichael, Bouquet, Thaidancer, CITIUSP, House. Tổng cộng 25 cấu hình: năm sequence × năm rate. Mỗi cấu hình có baseline tìm rho và proposed dùng rho dự đoán, cùng codec latent 16.

''' + table(['Sequence test', 'Giảm encode time ↑', 'BD-Rate D1 ↓', 'BD-PSNR D1 (dB) ↑', 'BD-Rate D2 ↓'], test_table) + f'''

- Tổng encode time của toàn bộ 25 cấu hình giảm **{100*(1-all_m/all_b):.2f}%**, tính bằng 1 − tổng thời gian model / tổng thời gian baseline.
- BD-Rate D1 trung bình đều theo sequence: **{float(bd_mean['d1_bd_rate_percent']):+.2f}%**; BD-PSNR D1: **{float(bd_mean['d1_bd_psnr_db']):+.3f} dB**.
- D2 tính trên bốn sequence có normal: BD-Rate trung bình **{float(bd_mean['d2_bd_rate_percent']):+.2f}%**. CITIUSP không có kết quả D2.

BD-Rate âm là tốt hơn baseline; BD-PSNR dương là tốt hơn. Cột giảm thời gian mỗi sequence dùng tổng năm rate, khác với trung bình số học của năm phần trăm tiết kiệm.

## 4. Đánh giá cuối cùng

Phương pháp dự đoán trực tiếp rho đã giảm đáng kể thời gian encode, nhưng chưa giữ hiệu quả nén đồng đều trên mọi nội dung. House cải thiện nhẹ D1; Thaidancer suy giảm rõ. Do đó, kết quả chứng minh một đánh đổi tốc độ–chất lượng của cấu hình thử nghiệm, chưa đủ kết luận đây là model tối ưu hoặc thay thế baseline mà không mất chất lượng.

Chưa thực hiện đầy đủ M1–M5 trên latent 16, nested validation để chọn feature/siêu tham số, hoặc so sánh codec giữa mọi kiến trúc. Nếu tiếp tục tuning dựa trên năm sequence external đã xem, cần tập test khác cho đánh giá độc lập của phiên bản mới.

## 5. File để kiểm tra và đưa vào báo cáo

- [Bảng validation tổng hợp](validation_summary.csv)
- [Validation từng sequence](validation_by_sequence.csv)
- [Test codec tổng hợp](external_codec_summary.csv)
- [PSNR/bpp/time từng rate](../rho_external_l16/comparison.csv)
- [Đồ thị bpp–PSNR](../rho_rd_plots_l16/index.html)
- [Cơ sở feature: bảng và hình tương quan](../topk_block_dataset_l16_v1/feature_analysis/model_rationale/index.html)
'''
    (OUT / 'SUMMARY.md').write_text(content, encoding='utf-8')
    # Small static Markdown renderer for this report (headings, tables, lists, links).
    import re
    def inline(s):
        s = html.escape(s)
        s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', s)
        return re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', s)
    blocks, in_table, in_list = [], False, False
    for line in content.splitlines():
        if line.startswith('|'):
            if not in_table:
                blocks.append('<table>'); in_table = True
            if re.fullmatch(r'[|\s:\-]+', line):
                continue
            blocks.append('<tr>' + ''.join('<td>'+inline(c.strip())+'</td>' for c in line.strip('|').split('|')) + '</tr>')
            continue
        if in_table:
            blocks.append('</table>'); in_table = False
        if not line.startswith('- ') and in_list:
            blocks.append('</ul>'); in_list = False
        if line.startswith('#'):
            level = len(line)-len(line.lstrip('#'))
            blocks.append(f'<h{level}>'+inline(line[level:].strip())+f'</h{level}>')
        elif line.startswith('- '):
            if not in_list:
                blocks.append('<ul>'); in_list = True
            blocks.append('<li>'+inline(line[2:])+'</li>')
        elif line:
            blocks.append('<p>'+inline(line)+'</p>')
    if in_list: blocks.append('</ul>')
    if in_table: blocks.append('</table>')
    (OUT / 'index.html').write_text('''<!doctype html><html lang="vi"><meta charset="utf-8">
<title>Tổng kết rho latent 16</title><style>body{font:16px/1.6 system-ui;max-width:1200px;margin:32px auto;padding:0 22px;color:#213247}h1,h2{color:#17395a}table{border-collapse:collapse;width:100%;margin:20px 0}td{padding:9px;border:1px solid #d5dfe8}tr:first-child{background:#17395a;color:white;font-weight:bold}tr:nth-child(even){background:#f0f5f8}a{color:#1262a0}</style>'''+''.join(blocks)+'</html>', encoding='utf-8')
    print(table(headers, val_rows))
    print('\n'+table(['Sequence']+selected, seq_table))
    print(f'\nSaved report and tables to {OUT}')


if __name__ == '__main__':
    main()
