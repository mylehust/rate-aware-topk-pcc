"""Join five-rate fixed-payload oracle sensitivity and frozen-model errors."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/rho_thaidancer_rd_diagnosis_l16'

def main():
    relative=pd.read_csv(OUT/'thaidancer_relative_error_by_rate.csv')
    comparisons=[]
    for folder in ['rho_l16_oracle_sensitivity_r012','rho_l16_oracle_sensitivity']:
        path=ROOT/'results'/folder/'comparison.csv'
        if path.exists():comparisons.append(pd.read_csv(path))
    curves=pd.concat(comparisons,ignore_index=True)
    rows=[]
    for rate in range(5):
        c=curves[curves.rate.eq(rate)].set_index('method')
        if not {'baseline','oracle','oracle_105','extratrees'}.issubset(c.index):
            print('PENDING oracle variants R'+str(rate));continue
        o=float(c.loc['oracle','d1_psnr_sym']);o5=float(c.loc['oracle_105','d1_psnr_sym']);base=float(c.loc['baseline','d1_psnr_sym'])
        r=relative[relative.rate.eq(rate)].iloc[0].to_dict()
        r.update(oracle_delta_vs_baseline_db=o-base,oracle105_delta_vs_baseline_db=o5-base,
            oracle105_delta_vs_oracle_db=o5-o,average_db_change_per_one_percent_over_5percent=(o5-o)/5)
        rows.append(r)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'oracle_and_relative_error_all_rates.csv',index=False)
    complete=len(rows)==5
    lines=['# Thaidancer: kiểm chứng cơ chế theo rate','',f'Trạng thái: {len(rows)}/5 rate đủ oracle và oracle×1,05. Không train lại model.','',
        '| Rate | Cap thật / đoán cap | Lệch rho trung vị (%) | D1 model−baseline | D1 oracle−baseline | D1 oracle×1,05−baseline | D1 oracle×1,05−oracle |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| R{int(r['rate'])} | {int(r['cap_true_count'])} / {int(r['cap_pred_count'])} | {r['median_signed_relative_error_percent']:+.3f} | {r['d1_psnr_sym_delta_db']:+.4f} | {r['oracle_delta_vs_baseline_db']:+.4f} | {r['oracle105_delta_vs_baseline_db']:+.4f} | {r['oracle105_delta_vs_oracle_db']:+.4f} |")
    lines+=['', 'Đơn vị các cột D1: dB toàn cloud. Các phương án oracle chỉ thay K trên payload baseline; không tính thời gian encode.', '',
        '## Cách diễn giải','',
        '- Không có false-positive cap ở bất kỳ rate nào. R1 có một nhãn cap thật ở block 166, N=2; model trả rho=3 thay vì 10. Không nên quy mức mất PSNR toàn cloud cho trường hợp này nếu chưa thử can thiệp riêng.',
        '- Lệch rho trung vị khoảng 5–7% và không tăng dần theo rate. Tỉ lệ block dự đoán cao tăng từ khoảng 75% lên 99%; tổng điểm giữ thừa và đuôi sai số cần xét cùng độ nhạy D1.',
        '- Nhãn oracle là lưới cũ bước 0,1. Oracle kém baseline có thể do baseline thử được K giữa lưới; cần oracle mịn để tách lượng tử nhãn khỏi sai số model. Tăng 5% từ oracle thô không nhất thiết tăng 5% từ nghiệm tối ưu mịn.',
        '- Phép nhiễu dùng K_mới=clip(round(1,05×K_oracle),1,M), không chặn thêm rho=10. Riêng block cap R1 N=2 đổi K=20 thành 21; đây là phép thử độ nhạy, không phải policy encoder triển khai.',
        '- (D1_oracle105−D1_oracle)/5 là độ thay đổi trung bình dB cho mỗi phần trăm trên phép nhiễu 5%, không phải đạo hàm và không áp dụng tuyến tính cho mọi block/biên độ.',
        '- R0–R2 có thể cùng cơ chế giữ thừa nhưng khác độ nhạy và phân bố lỗi; phép nhiễu đồng loạt không tái tạo chính xác dự đoán ML từng block.', '',
        '## Ưu tiên sửa','',
        'Kịch bản lý tưởng đưa PSNR model R2–R4 về baseline, giữ bpp model: BD-Rate trên miền PSNR chung giảm từ +22,60% xuống +4,41%. Chỉ khôi phục R3–R4: còn +11,46%. Đây là mô phỏng đường RD, không phải kết quả phương pháp sửa và không định lượng chi phí runtime.', '',
        'Ưu tiên kiểm tra cục bộ/fallback cho vùng rho thấp ở R2–R4 trên validation. Không dùng rate hoặc rho đơn độc để đảm bảo chất lượng; ngưỡng phải chọn cùng chi phí và mức mất D1. Các dataset ngoài đã được quan sát là dữ liệu chẩn đoán/phát triển.']
    (OUT/'MECHANISM_BY_RATE.md').write_text('\n'.join(lines)+'\n')
    print(result.to_string(index=False));return complete

if __name__=='__main__':main()
