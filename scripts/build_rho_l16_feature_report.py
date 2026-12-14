"""Build a descriptive feature rationale report from existing L16 results."""
import csv
import html
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path('results/topk_block_dataset_l16_v1')
SOURCE = ROOT / 'feature_analysis'
OUT = SOURCE / 'model_rationale'
M6 = ['num_points', 'rate_idx', 'score_q50', 'score_entropy', 'score_max', 'score_std', 'candidate_ratio']


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = read(SOURCE / 'rho_correlations_overall.csv')
    meanings = {r['feature']: r['feature_meaning'] for r in read(
        Path('results/topk_block_dataset_v1/analysis/feature_target_correlations.csv'))}
    # The old file supplies descriptions only, never coefficients or labels.
    table = []
    for r in records:
        p, s = float(r['pearson']), float(r['spearman'])
        table.append(dict(feature=r['feature'], meaning=meanings.get(r['feature'], r['feature']),
            pearson=p, spearman=s, abs_pearson=abs(p), abs_spearman=abs(s),
            used_in_current_model=r['feature'] in M6, n=int(r['n'])))
    with (OUT / 'feature_correlations_ranked.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    fig, ax = plt.subplots(figsize=(12, 13), layout='constrained')
    yy = np.arange(len(table))
    ax.barh(yy-.18, [r['pearson'] for r in table], height=.34, label='Pearson', color='#3578aa')
    ax.barh(yy+.18, [r['spearman'] for r in table], height=.34, label='Spearman', color='#e28b39')
    ax.set_yticks(yy, [r['feature'] + (' *' if r['used_in_current_model'] else '') for r in table])
    ax.invert_yaxis()
    ax.axvline(0, color='#555555', linewidth=.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel('Correlation with rho_label')
    ax.set_title('Feature correlations — latent 16, 42,070 block-rate samples\n'
                 'Ranked by absolute Spearman; * = used in current model')
    ax.grid(axis='x', alpha=.2)
    ax.legend(loc='lower right')
    fig.supxlabel('Descriptive pooled correlations; dependent samples. No significance claims.', fontsize=10)
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(OUT / f'feature_correlations_ranked.{ext}', dpi=200)
    plt.close(fig)

    counts = {r: [0, 0] for r in range(5)}
    for r in read(ROOT / 'all_blocks.csv'):
        rate, n, rho = int(r['rate_idx']), float(r['num_points']), float(r['rho_label'])
        counts[rate][0] += 1
        counts[rate][1] += abs(rho-10) <= .500001/n
    with (OUT / 'cap_distribution_by_rate.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['rate', 'n', 'cap_count', 'cap_percent'])
        for rate, (n, cap) in counts.items():
            writer.writerow([rate, n, cap, 100*cap/n])

    lookup = {r['feature']: r for r in table}
    header = '| Feature | Ý nghĩa | Pearson | Spearman | |Pearson| | |Spearman| | Model hiện tại |'
    # Escape absolute-value bars in Markdown column labels.
    header = '| Feature | Ý nghĩa | Pearson | Spearman | abs(Pearson) | abs(Spearman) | Model hiện tại |'
    rows = [header, '|---|---|---:|---:|---:|---:|---|']
    for r in table:
        rows.append(f"| {r['feature']} | {r['meaning']} | {r['pearson']:+.4f} | {r['spearman']:+.4f} | "
                    f"{r['abs_pearson']:.4f} | {r['abs_spearman']:.4f} | {'Có' if r['used_in_current_model'] else 'Không'} |")
    rationale = [
        ('rate_idx', 'Biểu diễn cấu hình nén; rho thay đổi giữa các rate. Spearman tổng thể −0,745; dấu âm ở cả năm sequence.'),
        ('score_q50', 'Biểu diễn vị trí trung tâm của phân bố score; Spearman tổng thể +0,824. Quan hệ dương ở cả năm sequence khi gộp rate.'),
        ('score_entropy', 'Bổ sung mô tả phân bố score; Spearman tổng thể +0,800, nhưng gần trùng với q50 (tương quan giữa hai feature khoảng +0,994). Cần ablation để xác nhận lợi ích bổ sung.'),
        ('score_std', 'Mô tả độ phân tán score; quan hệ phụ thuộc sequence và rate, ví dụ tại R1 dương ở EPFL/Facade/Shiva nhưng âm ở Boxer/Soldier.'),
        ('score_max', 'Mô tả đầu trên của phân bố score; Spearman tổng thể −0,746. Chưa có bằng chứng rằng nó đem lại lợi ích lớn khi thêm vào bộ feature.'),
        ('candidate_ratio', 'Đo mức dư thừa M/N. Spearman tổng thể chỉ +0,240 nhưng ở R3/R4 là +0,634/+0,584; không nên loại chỉ theo hệ số gộp.'),
        ('num_points', 'Cung cấp quy mô block. Spearman tổng thể yếu (−0,080), nên cần kiểm tra bằng ablation thay vì coi là feature đã được chứng minh cần thiết.'),
    ]
    cap_rows = ['| Rate | Số mẫu | Số mẫu chạm cap | Tỷ lệ |', '|---|---:|---:|---:|']
    for rate, (n, cap) in counts.items():
        cap_rows.append(f'| R{rate} | {n} | {cap} | {100*cap/n:.2f}% |')
    text = '''# Cơ sở đặc trưng và mô hình dự đoán rho — latent 16

Báo cáo mô tả lại bằng chứng hiện có. Không train lại, không chọn lại feature và không dùng năm sequence test ngoài để lựa chọn mô hình. Các bảng dùng dữ liệu latent 16; bảng cũ chỉ được đọc để lấy tên mô tả feature.

## 1. Dữ liệu và đặc trưng ứng viên

42.070 mẫu block–rate từ EPFL, Facade, Shiva, Boxer, Soldier tại R0–R4. Nhãn là rho tối ưu PSNR D1 đối xứng trên lưới thử; không phải đồng thời D1 và D2. Khảo sát 35 feature gồm hình học, thống kê confidence score, số candidate và thông tin cấu hình nén. Các thống kê score có sẵn sau giải mã nội bộ ở encoder; feature hình học có thể đòi hỏi tính toán thêm, nhưng báo cáo này chưa đo chi phí từng feature.

Pearson mô tả quan hệ tuyến tính, Spearman mô tả quan hệ đơn điệu. Trị tuyệt đối dùng để xếp hạng, không thể hiện chiều quan hệ. Dữ liệu có phụ thuộc theo sequence, vị trí block và block lặp qua các rate; không sử dụng p-value giả định độc lập để kết luận.

## 2. Bảng tổng thể cho toàn bộ feature

![Pearson và Spearman tổng thể](feature_correlations_ranked.png)

''' + '\n'.join(rows) + '''

## 3. Kiểm tra ảnh hưởng của rate và sự trùng lặp

![Tương quan từng rate](../plots/all_features_rho_by_rate.png)

Một số feature score có tương quan gộp cao nhưng yếu đi hoặc đổi dấu khi giữ rate cố định. Ngược lại, candidate_ratio có hệ số gộp thấp nhưng rõ hơn ở rate cao. Một số feature hình học cũng có hệ số theo rate lớn; bảng này không chứng minh feature hình học kém hơn.

![Tương quan giữa các feature đang dùng](../plots/m6_feature_redundancy.png)

q50 và entropy có tương quan gần +0,994, cho thấy dư thừa đáng kể. q25 cũng có tương quan với rho cao và gần trùng q50. Chưa có cơ sở để chọn tất cả feature chỉ vì chúng đứng đầu bảng xếp hạng.

## 4. Kiểm tra sự ổn định giữa sequence

![Tương quan trong từng sequence tại cùng rate](../sequence_stability/m6_by_sequence_and_rate.png)

Tại R1, score_std có hệ số +0,272/+0,386/+0,468 ở EPFL/Facade/Shiva nhưng −0,418 ở Boxer. Tại R2, candidate_ratio là −0,470 ở Shiva và +0,498 ở Boxer. Đây là dấu hiệu quan hệ feature–rho thay đổi theo nội dung, chưa phải chứng minh nguyên nhân của sai số LOSO. Soldier R4 có nhãn rho=1 cho toàn bộ 68 block nên tương quan với nhãn không xác định. Chỉ có năm sequence nguồn, vì vậy hệ số lớn không đồng nghĩa bảo đảm tổng quát hóa tốt.

## 5. Cơ sở sử dụng bộ bảy feature hiện tại

Đây là bộ khởi đầu kế thừa từ khảo sát trước, sau đó được kiểm tra lại trên L16; không phải kết quả chọn tập con tối ưu từ bảng tương quan L16.

''' + '\n'.join(f'- **{name}:** {why}' for name, why in rationale) + '''

Các feature này kết hợp thông tin rate, quy mô block, mức dư thừa candidate và phân bố score. Lập luận này giải thích thiết kế thử nghiệm; không thay thế đánh giá có/không từng feature trên validation.

## 6. Từ phân bố nhãn đến kiến trúc hai tầng

''' + '\n'.join(cap_rows) + '''

Cap được xác định bằng |rho_label−10| ≤ 0,500001/N, cùng quy tắc huấn luyện. Khối lượng xác suất tại cap là cơ sở thử cấu trúc classifier cap/non-cap và regressor log(rho) cho non-cap. Bảng tương quan đơn thuần không quyết định kiến trúc này.

Trong so sánh LOSO sẵn có của regressor một tầng, M6 ExtraTrees có MAE trung bình đều theo sequence 1,0054, so với Ridge 1,4034; M7 bỏ entropy có MAE ExtraTrees 1,0499. Các số này thuộc thí nghiệm regressor một tầng, không phải MAE của pipeline hai tầng cuối cùng. Chúng hỗ trợ hướng thử ExtraTrees, nhưng chưa chứng minh ExtraTrees tốt nhất trong mọi họ mô hình hoặc bộ feature là tối ưu. Chọn ExtraTrees cũng phù hợp với nhu cầu mô hình hóa quan hệ phi tuyến và tương tác rate–score.

Pipeline hiện tại: 7 feature → ExtraTreesClassifier (300 cây, ngưỡng 0,5) → rho=10 nếu cap; nếu non-cap → ExtraTreesRegressor (300 cây) dự đoán log(rho) → chuyển về rho → K=round(N×rho), giới hạn [1,M]. Direct inference không kiểm tra PSNR hay fallback search. Decoder nhận K từ bitstream.

## 7. Đoạn có thể dùng trong báo cáo

Trước khi xây dựng mô hình dự đoán rho, nghiên cứu khảo sát 35 đặc trưng thuộc các nhóm hình học, phân bố confidence score và cấu hình nén trên tập dữ liệu latent 16. Hệ số Pearson và Spearman được tính với nhãn rho để mô tả quan hệ tuyến tính và đơn điệu; phân tích được thực hiện tổng thể, theo rate và theo sequence. Kết quả cho thấy score_q50, score_entropy và rate_idx có liên hệ tổng thể rõ với rho, trong khi mức độ liên hệ của một số đặc trưng thay đổi theo rate và nội dung sequence. Phân tích tương quan giữa các đặc trưng cũng cho thấy sự dư thừa đáng kể giữa score_q50 và score_entropy. Phiên bản hiện tại sử dụng bộ bảy đặc trưng khởi đầu, kết hợp cấu hình nén, quy mô block, mức dư thừa candidate và thống kê score; bộ này được kế thừa từ khảo sát ban đầu và kiểm tra lại trên latent 16, chưa được khẳng định là tập con tối ưu. Từ phân bố nhãn có một nhóm mẫu chạm trần rho=10, mô hình được triển khai theo hai tầng gồm phân loại chạm cap và hồi quy log(rho) cho các mẫu không chạm cap. Việc xác nhận bộ đặc trưng và mô hình tối ưu cần được thực hiện bằng so sánh các cấu hình trong train–validation theo sequence, trước khi kiểm thử độc lập trên dữ liệu mới.

## 8. Giới hạn của bằng chứng hiện có

Tương quan không chứng minh nhân quả, lợi ích bổ sung của từng feature hoặc tối ưu chất lượng codec. Phân tích test LOSO chỉ mang tính chẩn đoán; không dùng để chọn lại feature rồi báo cáo trên chính test đó như đánh giá độc lập. Nếu cải tiến tiếp, cần chọn feature và siêu tham số bên trong train–validation theo sequence, đánh giá cả sai số rho lẫn PSNR/bpp/time. Năm sequence external đã được xem kết quả; dùng chúng để tuning sẽ khiến chúng không còn là test độc lập cho phiên bản mới.
'''
    (OUT / 'REPORT.md').write_text(text, encoding='utf-8')
    # Lightweight gallery/table view without requiring a Markdown renderer.
    cells = []
    for r in table:
        cells.append('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in [
            r['feature'], r['meaning'], f"{r['pearson']:+.4f}", f"{r['spearman']:+.4f}",
            f"{r['abs_pearson']:.4f}", f"{r['abs_spearman']:.4f}", 'Có' if r['used_in_current_model'] else 'Không']) + '</tr>')
    page = '''<!doctype html><html lang="vi"><meta charset="utf-8"><title>L16 feature rationale</title>
<style>body{font:16px system-ui;max-width:1250px;margin:35px auto;padding:0 20px;color:#203044}img{max-width:100%}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px;border:1px solid #d5dde5}th{background:#17395a;color:white}tr:nth-child(even){background:#f3f6f8}</style>
<h1>Bảng và hình tương quan — latent 16</h1><p>42.070 mẫu, 5 sequence, R0–R4. <a href="REPORT.md">Báo cáo giải thích đầy đủ</a> · <a href="feature_correlations_ranked.csv">Tải bảng CSV</a></p>
<p>Phân tích mô tả bộ feature hiện tại; chưa phải chứng minh lựa chọn tối ưu. Không train lại model.</p>
<h2>1. Xếp hạng tổng thể: Pearson và Spearman</h2><a href="feature_correlations_ranked.pdf">PDF</a><br><img src="feature_correlations_ranked.png">
<table><thead><tr>''' + ''.join(f'<th>{x}</th>' for x in ['Feature','Ý nghĩa','Pearson','Spearman','|Pearson|','|Spearman|','Model hiện tại']) + '</tr></thead><tbody>' + ''.join(cells) + '''</tbody></table>
<h2>2. Kiểm tra theo rate</h2><img src="../plots/all_features_rho_by_rate.png">
<h2>3. Trùng lặp giữa feature</h2><img src="../plots/m6_feature_redundancy.png">
<h2>4. Ổn định giữa các sequence tại cùng rate</h2><img src="../sequence_stability/m6_by_sequence_and_rate.png">
<p>Xem REPORT.md để phân biệt cơ sở thiết kế bộ feature thử nghiệm và bằng chứng còn thiếu.</p></html>'''
    (OUT / 'index.html').write_text(page, encoding='utf-8')
    print('Saved report, CSV tables, gallery, and PNG/SVG/PDF:', OUT)
    for rate, (n, cap) in counts.items():
        print(f'R{rate}: cap {cap}/{n} ({100*cap/n:.2f}%)')


if __name__ == '__main__':
    main()
