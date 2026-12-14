"""Five-rate, full-block diagnosis of the FROZEN ExtraTrees predictions."""
from pathlib import Path
import gzip
import pickle
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/rho_thaidancer_rd_diagnosis_l16'

def main():
    OUT.mkdir(exist_ok=True)
    source=ROOT/'results/rho_l16_followup/diagnostics/thaidancer_frozen_prediction_vs_oracle.csv'
    df=pd.read_csv(source)
    assert len(df)==1305 and not df.duplicated(['block_id','rate_idx']).any()
    assert np.isfinite(df[['rho','rho_label','k','k_label']]).all().all()
    references=pd.read_csv(ROOT/'results/rho_external_l16/baseline_reference/summary.csv')
    for r in references[references.dataset.eq('Thaidancer_viewdep_vox12')].itertuples():
        with gzip.open(r.stream_file,'rb') as f:stream=pickle.load(f)
        assert stream[0].shape==(261,1)
        mask=df.rate_idx.eq(r.rate)
        df.loc[mask,'baseline_k']=stream[0][df.loc[mask,'block_id'].astype(int),0]
    assert df.baseline_k.notna().all() and df.baseline_k.gt(0).all()
    df['baseline_rho']=df.baseline_k/df.num_points
    df['relative_error_vs_baseline_percent']=100*(df.k/df.baseline_k-1)
    df['coarse_label_vs_baseline_percent']=100*(df.k_label/df.baseline_k-1)
    df['cap_true']=abs(df.rho_label-10)<=.500001/df.num_points
    df['cap_prediction_actual']=df.branch.eq('cap')
    df['relative_rho_error_percent']=100*(df.rho/df.rho_label-1)
    df['relative_k_error_percent']=100*(df.k/df.k_label-1)
    np.testing.assert_allclose(df.relative_k_error_percent,df.relative_rho_error_percent,atol=1e-8)
    df['absolute_relative_rho_error_percent']=abs(df.relative_rho_error_percent)
    df['log_rho_error']=np.log(df.rho/df.rho_label)
    df.to_csv(OUT/'thaidancer_relative_error_by_block.csv',index=False)
    records=[]
    for rate,g in df.groupby('rate_idx'):
        truth=g.cap_true;pred=g.cap_prediction_actual
        records.append(dict(rate=int(rate),n=len(g),cap_true_count=int(truth.sum()),cap_pred_count=int(pred.sum()),
            tp=int((truth&pred).sum()),fp=int((~truth&pred).sum()),fn=int((truth&~pred).sum()),tn=int((~truth&~pred).sum()),
            median_relative_error_vs_baseline_percent=g.relative_error_vs_baseline_percent.median(),
            median_coarse_label_vs_baseline_percent=g.coarse_label_vs_baseline_percent.median(),
            total_retained_point_excess_vs_baseline_percent=100*(g.k.sum()/g.baseline_k.sum()-1),
            median_signed_relative_error_percent=g.relative_rho_error_percent.median(),
            mean_signed_relative_error_percent=g.relative_rho_error_percent.mean(),
            median_absolute_relative_error_percent=g.absolute_relative_rho_error_percent.median(),
            p90_absolute_relative_error_percent=g.absolute_relative_rho_error_percent.quantile(.9),
            overprediction_percent=100*g.relative_rho_error_percent.gt(0).mean(),
            total_retained_point_excess_vs_oracle_percent=100*(g.k.sum()/g.k_label.sum()-1),
            total_retained_points=int(g.k.sum()),total_oracle_points=int(g.k_label.sum())))
    result=pd.DataFrame(records)
    comparison=pd.read_csv(ROOT/'results/rho_external_l16/comparison.csv')
    comparison=comparison[comparison.dataset.eq('Thaidancer_viewdep_vox12')]
    result=result.merge(comparison[['rate','d1_psnr_sym_delta_db']],on='rate',validate='one_to_one')
    result.to_csv(OUT/'thaidancer_relative_error_by_rate.csv',index=False)
    df[df.cap_true|df.cap_prediction_actual].to_csv(OUT/'thaidancer_cap_cases.csv',index=False)
    lines=['# Thaidancer: classifier và sai số tương đối rho','',
        'Toàn bộ 261 block tại mỗi rate, dự đoán ExtraTrees cũ giữ nguyên. Nhãn oracle lưới 0,1; sai số tương đối vẫn bị ảnh hưởng bởi độ thô của nhãn. K/N đã làm tròn được dùng ở cả hai phía.', '',
        '| Rate | Cap thật / đoán cap | Lệch rho trung vị (%) | Sai số tương đối tuyệt đối trung vị (%) | P90 tuyệt đối (%) | Block đoán cao (%) | ΔD1 toàn cloud (dB) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in result.itertuples():lines.append(f'| R{r.rate} | {r.cap_true_count} / {r.cap_pred_count} | {r.median_signed_relative_error_percent:+.3f} | {r.median_absolute_relative_error_percent:.3f} | {r.p90_absolute_relative_error_percent:.3f} | {r.overprediction_percent:.2f} | {r.d1_psnr_sym_delta_db:+.4f} |')
    lines+=['', 'Không block nào được đưa vào nhánh cap ở bất kỳ rate nào: không có false-positive cap. R1 có một nhãn cap thật bị bỏ sót, vì vậy phát biểu R0–R2 hoàn toàn không có cap thật là chưa đúng.', '',
        'Sai số tương đối trung vị không tăng theo rate dù mức mất D1 toàn cloud tăng. Điều này không ủng hộ giả thuyết đơn giản “rate càng cao thì lệch rho càng nhiều”. Tuy nhiên, chưa thể định lượng độ nhạy dB/% ở R0–R2 nếu chưa có replay oracle và oracle×1,05; đuôi phân bố lỗi và trọng số MSE giữa block cũng có thể ảnh hưởng.', '',
        'CSV lưu thêm tổng điểm giữ thừa so với oracle. Không lấy trung bình PSNR block để suy ra PSNR toàn cloud; cũng không quy BD-Rate thành tổng đóng góp độc lập của từng rate.', '',
        '## Tiến trình oracle R0–R2','',
        'Script mới: scripts/run_rho_l16_oracle_sensitivity_r012.py. Thay K trên baseline payload, kiểm tra payload giữ nguyên, giải mã và đo lại toàn cloud D1/D2. Kết quả ở results/rho_l16_oracle_sensitivity_r012 khi chạy. Đây là chẩn đoán, không train và không đo thời gian encode.', '',
        'Nhãn coarse oracle có thể kém baseline vì baseline thử K nằm giữa các điểm lưới; không quy mọi oracle thấp hơn baseline thành lỗi codec.']
    (OUT/'RELATIVE_RHO_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(result.to_string(index=False))
    print('Cap cases:')
    print(df[df.cap_true|df.cap_prediction_actual][['rate_idx','block_id','num_points','rho_label','rho','branch']].to_string(index=False))

if __name__=='__main__':main()
