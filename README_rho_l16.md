# Dự đoán ρ bằng ExtraTrees — latent 16

## 1. Dữ liệu sử dụng

Dữ liệu point cloud đặt tại `data/ply_all/`.

| Mục đích | Dataset |
|---|---|
| Train ban đầu | EPFL, Facade, Shiva, Boxer, Soldier |
| Bổ sung cho New model | 10% block Thaidancer, chia theo vùng không gian |
| Đánh giá nội dung ngoài tập train | StMichael, Bouquet, House, CITIUSP |

Bộ train ban đầu có **42.070 mẫu**. New model thêm **26 block Thaidancer × 5 rate = 130 mẫu**, tổng **42.200 mẫu**. Kết quả toàn cloud Thaidancer là đánh giá sau thích nghi, có chứa block train.

Codec dùng checkpoint tại `models/ES12_Codec/Lats+Hyper_16_quantized/`, latent **16**, block **128**, rate **R0–R4**.

## 2. Thu dữ liệu và train

Mỗi mẫu là một block tại một rate. Nhãn ρ được tìm bằng quét và đánh giá D1 PSNR đối xứng. Bảy feature: `num_points`, `rate_idx`, `score_q50`, `score_entropy`, `score_max`, `score_std`, `candidate_ratio`.

| Công việc | File code | Đầu ra |
|---|---|---|
| Thu feature và nhãn từ PLY | [collect_topk_tree_data.py](collect_topk_tree_data.py) | CSV theo sequence, ghép thành `results/topk_block_dataset_l16_v1/all_blocks.csv` |
| Train trên năm sequence gốc | [train_rho_l16_final.py](scripts/train_rho_l16_final.py) | `results/topk_block_dataset_l16_v1/final_model/topk_rho_l16_all5.joblib` |
| Tạo cache/nhãn mịn Thaidancer | [cache_thaidancer_scalar_calibration.py](scripts/cache_thaidancer_scalar_calibration.py) | `results/rho_scalar_calibration_l16/thaidancer_cache/` |
| Train New model | [train_rho_thaidancer_partial.py](scripts/train_rho_thaidancer_partial.py) | `results/rho_thaidancer_partial_train_l16/topk_rho_l16_all5_plus_thaidancer10.joblib` |

Model gồm **ExtraTreesClassifier 300 cây** phân loại chạm cap ρ≈10 và **ExtraTreesRegressor 300 cây** dự đoán log(ρ) cho nhóm không chạm cap.

Sau khi thu đủ dữ liệu và chuẩn bị cache, chạy từ thư mục gốc repository:

```bash
python scripts/train_rho_l16_final.py
python scripts/train_rho_thaidancer_partial.py --seed 0
```

So sánh các model bằng LOSO trên **năm sequence gốc**: train bốn, giữ lại một để đánh giá, lặp năm lượt.

```bash
python scripts/eval_rho_model_families_l16.py
python scripts/eval_rho_model_families_l16.py --out results/rho_model_families_l16_svr_single --models svr_raw
python scripts/report_rho_model_families_l16.py
```

Bảng MAE/RMSE và biểu đồ lưu tại `results/rho_model_families_l16/`.

## 3. Chạy Baseline và New model

- Baseline: `src/vm.py`, tìm ρ bằng fast Top-K trong `src/topk.py`.
- New model: `src/vm_rho_model_released.py`, dùng model dự đoán ρ rồi suy ra K.
- Script chạy so sánh: [benchmark_rho_partial_model_gpu.py](scripts/benchmark_rho_partial_model_gpu.py).

```bash
python scripts/benchmark_rho_partial_model_gpu.py --repetitions 3
```

Script chạy encode/decode cho **cả hai phương án**, trên năm sequence đánh giá ở R0–R4. Kết quả lưu tại `results/rho_partial_codec_benchmark_l16/`.

## 4. Tính BD và vẽ đường RD

```bash
python scripts/report_rho_partial_model_gpu.py
python scripts/export_rho_paper_rd_points.py
```

[report_rho_partial_model_gpu.py](scripts/report_rho_partial_model_gpu.py) đọc kết quả codec, dùng hàm `bj_delta()` trong [compute_bd_d1.py](compute_bd_d1.py) để tính BD cho cả D1/D2 và vẽ Baseline cùng New model.

Các file sau được tạo trong `results/rho_partial_codec_benchmark_l16/`:

| File | Nội dung |
|---|---|
| `quality.csv` | Bpp, D1/D2 PSNR từng phương án, rate và lần chạy |
| `runs.csv` | Thời gian encode/decode từng cặp đo |
| `time_by_rate.csv`, `time_by_sequence.csv` | Thời gian tổng hợp |
| `time_by_sequence_and_repeat.csv` | Thời gian tách từng lần chạy |
| `paper_rd_points_codec_repeat0.csv` | Các điểm R0–R4 của lần đầu dùng cho curve và BD |
| `actual_bd_d1.csv`, `actual_bd_d2.csv` | BD-Rate và BD-PSNR |
| `actual_codec_rd_d1.*`, `actual_codec_rd_d2.*` | Đồ thị PNG/PDF/SVG |
| `index.html` | Trang xem bảng và hình |

Dùng **actual codec** cho kết quả cuối; không trộn với dữ liệu replay. CITIUSP hiện chưa có D2 vì thiếu pháp tuyến tham chiếu.

## 5. Lưu ý khi chạy lại

Dùng môi trường codec theo [README chính](README.md), bổ sung scikit-learn, joblib, threadpoolctl và matplotlib. Dataset/checkpoint tải riêng; CSV, model ρ và kết quả do các bước trên tạo, không cần đưa lên repo.

**Hiện nhánh Thaidancer còn đọc reference/cache lịch sử, phần vẽ còn đọc thêm dữ liệu replay. Cần bỏ các phụ thuộc này trước khi phát hành pipeline chạy từ đầu với `results/` trống.**
