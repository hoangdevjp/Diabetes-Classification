# Báo cáo M05 — Tổng hợp và So sánh Mô hình (Hưng)

> Phần báo cáo tổng hợp và bàn giao của **Hưng** cho giai đoạn **M05**, hoàn thiện đủ 5 task:
> **T29** (kiểm tra cấu trúc & nhất quán `metrics.json`), **T30** (`results/comparison_cv.csv`),
> **T31** (biểu đồ so sánh validation & thời gian huấn luyện), **T32** (phân tích ưu/nhược điểm,
> độ ổn định & đề xuất mô hình), **T33** (bàn giao sang M06 cho Hoàng).
>
> Mã nguồn tái lập: [`src/comparison.py`](../../src/comparison.py) · Kiểm thử: [`tests/test_comparison.py`](../../tests/test_comparison.py) ·
> Bảng CSV: [`results/comparison_cv.csv`](../../results/comparison_cv.csv) · Biểu đồ: `results/figures/m05_*.png`.

---

## 1. Kiểm định nhất quán dữ liệu đầu vào (T29)

Chạy kiểm định tự động `python -m src.comparison --check-only` trên toàn bộ thư mục `results/metrics/` (gồm 5 file: `gaussian_nb.json`, `knn.json`, `random_forest.json`, `linear_svm.json`, `rbf_svm.json`). Tất cả **5/5 file** đều vượt qua `validate_metrics_record()` của M03 ([`src/evaluation.py`](../../src/evaluation.py)) và các kiểm tra bổ sung của M05:

| Tiêu chí kiểm định | Kết quả xác minh | Căn cứ cấu hình |
|---|---|---|
| Dataset & Target | `uci891_binary_imbalanced`, nhãn `Diabetes_binary`, lớp dương `1` | Khớp `configs/experiment.yaml` |
| Split & Chính sách Test | `test_size = 0.2`, `stratify = true`, `random_state = 42` | `data/splits/test.csv` (45,895 dòng) **niêm phong** |
| Chiến lược Validation | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Chỉ đánh giá trên train (183,579 dòng) |
| Metric chọn & Score API | `selection_metric = average_precision`; 3 mô hình dùng `predict_proba`, 2 mô hình SVM dùng `decision_function` | Không dùng nhãn rời rạc cho ROC-AUC/AP |
| Tính đầy đủ & hợp lệ số liệu | Đủ 6 cặp `*_mean` / `*_std` hữu hạn (`ddof=0`), `baseline.average_precision_mean` khác `null`, `mean ∈ [0, 1]`, `std ≥ 0` | Nhất quán `model_name == <tên file>` |

### Quy ước tách phạm vi cho thí nghiệm phụ `rbf_svm`
Theo ghi nhận tại [`docs/decisions.md`](../decisions.md) (2026-12-08), `rbf_svm` là thí nghiệm phụ (*"thử RBF"* trong T20) chạy trên **stratified subsample 30,000 mẫu** (vì 1 fold full-train ~147k mẫu vượt 300s/fit và giới hạn RAM), đồng thời tối ưu với `class_weight="balanced"`. Trong schema `rbf_svm.json` không chứa trường số mẫu nên nếu gộp tự động theo thư mục sẽ làm sai lệch xếp hạng. Vì vậy `src/comparison.py` phân tách rõ:
- `evaluation_scope = official_full_train` (`n_train_samples = 183,579`): gồm 4 mô hình chính thức (`random_forest`, `linear_svm`, `knn`, `gaussian_nb`), xếp hạng `rank_ap` từ `1` đến `4`.
- `evaluation_scope = auxiliary_subsample_30k` (`n_train_samples = 30,000`): giữ `rbf_svm` ở dòng riêng cuối bảng với `rank_ap` để trống, không xếp hạng chung `1–4`.

---

## 2. Bảng tổng hợp kết quả Validation CV (T30)

Số liệu dưới đây khớp 100% với [`results/comparison_cv.csv`](../../results/comparison_cv.csv) (sắp xếp giảm dần theo `average_precision_mean`):

### 2.1. Bốn mô hình chính thức (5-fold CV trên `n = 183,579`)

| Hạng AP | Mô hình | Baseline AP | Tuned AP (mean ± std) | Δ AP | ROC-AUC (mean ± std) | Accuracy | Precision(1) | Recall(1) | F1(1) | Thời gian CV | Score API |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | `random_forest` | 0.3629 | **0.4307 ± 0.0056** | +0.0678 | **0.8125 ± 0.0011** | **0.8530 ± 0.0008** | 0.6122 ± 0.0199 | 0.1066 ± 0.0035 | 0.1815 ± 0.0047 | 32.99s | `predict_proba` |
| **2** | `linear_svm` | 0.4050 | **0.4055 ± 0.0058** | +0.0005 | **0.8064 ± 0.0012** | 0.8498 ± 0.0010 | 0.5817 ± 0.0305 | 0.0649 ± 0.0030 | 0.1168 ± 0.0051 | 5.80s | `decision_function` |
| **3** | `knn` | 0.2824 | **0.4050 ± 0.0041** | **+0.1226** | 0.8014 ± 0.0006 | 0.8508 ± 0.0006 | **0.6163 ± 0.0227** | 0.0658 ± 0.0006 | 0.1189 ± 0.0013 | 282.32s | `predict_proba` |
| **4** | `gaussian_nb` | 0.3450 | **0.3561 ± 0.0056** | +0.0111 | 0.7770 ± 0.0026 | 0.7783 ± 0.0034 | 0.3464 ± 0.0062 | **0.5068 ± 0.0046** | **0.4115 ± 0.0058** | **1.67s** | `predict_proba` |

### 2.2. Thí nghiệm phụ trợ (không xếp hạng chung `1–4`)

| Phạm vi | Mô hình | Baseline AP | Tuned AP (mean ± std) | Δ AP | ROC-AUC (mean ± std) | Accuracy | Precision(1) | Recall(1) | F1(1) | Thời gian CV | Score API |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `auxiliary_subsample_30k` (`n = 30,000`) | `rbf_svm` | 0.3678 | *0.4100 ± 0.0185* | +0.0422 | *0.8075 ± 0.0082* | *0.6911 ± 0.0028* | *0.3045 ± 0.0046* | *0.7945 ± 0.0181* | *0.4402 ± 0.0075* | *63.72s* | `decision_function` |

### 2.3. Cấu hình tối ưu (`best_params`) đã lưu
- **`random_forest`:** `{"model__max_depth": 16, "model__max_features": "sqrt", "model__min_samples_leaf": 20, "model__n_estimators": 300}`
- **`linear_svm`:** `{"model__C": 10, "model__class_weight": null}`
- **`knn`:** `{"model__metric": "manhattan", "model__n_neighbors": 121, "model__weights": "uniform"}`
- **`gaussian_nb`:** `{"model__var_smoothing": 0.00031622776601683794}` (`3.162e-4`)
- **`rbf_svm` (30k aux):** `{"model__C": 0.1, "model__class_weight": "balanced", "model__gamma": 0.01}`

---

## 3. Trực quan hóa và Diễn giải biểu đồ (T31)

### 3.1. Cải thiện sau tuning (Baseline AP vs Tuned AP)
![Baseline vs Tuned Average Precision](../../results/figures/m05_ap_baseline_vs_tuned.png)

- **Random Forest** đạt **AP = 0.4307** (`+0.0678` so với baseline `0.3629`), vượt mô hình đứng #2 (`linear_svm`, `0.4055`) một khoảng cách **+0.0251** (lớn hơn **4 lần** độ lệch chuẩn CV `0.0056`). Việc giới hạn `max_depth=16` và `min_samples_leaf=20` giảm overfitting cây sâu, giúp xác suất ước lượng mịn và xếp hạng chính xác hơn.
- **KNN** có bước nhảy tuning lớn nhất (`+0.1226`, từ `0.2824` lên `0.4050`) khi tăng `n_neighbors` từ mặc định `5` lên `121` với khoảng cách `manhattan`, nhưng vẫn kém Random Forest rõ rệt.
- **Linear SVM** gần như đạt trần ngay ở baseline (`0.4050 → 0.4055`, `+0.0005`), phản ánh giới hạn tuyến tính của siêu phẳng trên 21 chỉ báo sức khỏe.
- **Gaussian NB** tăng nhẹ `+0.0111` nhờ làm mượt phương sai (`var_smoothing=3.162e-4`), giữ vai trò baseline tham chiếu ở mức `0.3561`.

### 3.2. Toàn cảnh 6 metrics và nghịch lý ngưỡng mặc định
![Toàn cảnh 6 metrics validation CV](../../results/figures/m05_validation_metrics_overview.png)

- **Trên nhóm metric xếp hạng (không phụ thuộc ngưỡng — Panel A):** `random_forest` dẫn đầu tuyệt đối cả **AP (`0.4307`)** và **ROC-AUC (`0.8125`)**, theo sau là `linear_svm` (`0.4055` / `0.8064`), `knn` (`0.4050` / `0.8014`) và `gaussian_nb` (`0.3561` / `0.7770`).
- **Trên nhóm metric phụ thuộc ngưỡng mặc định `0.5` / `0.0` (Panel B):** Do lớp dương (`Diabetes_binary = 1`) chỉ chiếm **15.29%** tập train, 3 mô hình có AP cao nhất lại cho **Recall(1) rất thấp (`6.49%`–`10.66%`)** và Precision(1) tương đối cao (`58.2%`–`61.6%`), vì mô hình hiếm khi gán nhãn 1 khi ngưỡng xác suất còn giữ ở `0.5`. Ngược lại, `gaussian_nb` đạt Recall `50.68%` (F1 `0.4115`) là do xác suất của Naive Bayes bị lệch calibration (quá tự tin) chứ không phải khả năng xếp hạng tốt hơn. Tương tự, `rbf_svm` (30k) có Recall `79.45%` là hệ quả trực tiếp của `class_weight="balanced"` (tương đương dịch ngưỡng về phía nhạy hơn).
- **Hệ quả quan trọng cho M06:** Không được dựa vào Recall/F1 ở ngưỡng mặc định `0.5` để loại bỏ `random_forest` hay `linear_svm`; ngược lại, cần **tối ưu ngưỡng quyết định (`decision_threshold`) trên validation/out-of-fold của tập train** trước khi đánh giá test.

### 3.3. Chi phí tính toán và đánh đổi AP vs Thời gian CV
![Hiệu năng thời gian và đánh đổi AP](../../results/figures/m05_efficiency_vs_ap.png)

- *Lưu ý diễn giải thời gian:* Các mô hình được chạy trên **máy cá nhân khác nhau** của 4 thành viên với cấu hình `n_jobs` khác nhau, nên thời gian CV chỉ phản ánh **bậc độ lớn (order of magnitude)** chứ không so sánh từng giây tuyệt đối.
- `gaussian_nb` (`1.67s`) và `linear_svm` (`5.80s`) nhanh nhất do độ phức tạp tuyến tính theo số mẫu.
- `random_forest` (`32.99s` cho 5-fold CV với 300 cây trên 183,579 mẫu) nằm ở vùng cân bằng tốt nhất: nhanh hơn KNN gần 1 bậc độ lớn mà dẫn đầu tuyệt đối về AP.
- `knn` tốn `282.32s` vì thuật toán lazy-learning dùng tìm kiếm vét cạn (`algorithm="brute"`), chi phí thực chất dồn vào bước **suy luận/query** $O(N_{\text{train}} \cdot N_{\text{val}} \cdot d)$ — điều này cũng gây chậm đáng kể khi triển khai thực tế nếu giữ cả tập train trong artifact.

---

## 4. Phân tích ưu/nhược điểm, độ ổn định & khả năng triển khai (T32)

### 4.1. Đánh giá từng mô hình
1. **`random_forest` (Hạng #1 — AP `0.4307 ± 0.0056`, ROC-AUC `0.8125 ± 0.0011`):**
   - *Ưu điểm:* Dẫn đầu cả AP và ROC-AUC; nắm bắt tốt tương tác phi tuyến giữa `BMI`, `GenHlth`, `Age`, `HighBP`, `HighChol`; không cần chuẩn hóa thang đo; xuất `predict_proba` trực tiếp; độ ổn định CV rất cao (`std` AP `0.0056`, `std` ROC-AUC `0.0011`).
   - *Nhược điểm:* Kích thước file `.joblib` lớn hơn mô hình tuyến tính (300 cây, `max_depth=16`); ngưỡng mặc định `0.5` cho Recall thấp (`10.66%`) do mất cân bằng lớp 15.29%.
2. **`linear_svm` (Hạng #2 — AP `0.4055 ± 0.0058`, ROC-AUC `0.8064 ± 0.0012`):**
   - *Ưu điểm:* Huấn luyện và dự đoán cực nhanh (`5.80s` cho 5-fold CV), artifact nhỏ gọn (`~4 KB`), ổn định cao (`std` ROC-AUC `0.0012`).
   - *Nhược điểm:* Ranh giới tuyến tính làm AP bị chặn trần (~`0.4055`, kém RF `-0.0251`); dùng `decision_function` chưa hiệu chuẩn xác suất (`app/predictor.py` sẽ trả `probability = None` nếu không gắn thêm bước calibration).
3. **`knn` (Hạng #3 — AP `0.4050 ± 0.0041`, ROC-AUC `0.8014 ± 0.0006`):**
   - *Ưu điểm:* `std` thấp nhất trên 5 fold (`0.0041` cho AP) khi `k=121`.
   - *Nhược điểm:* Chi phí query và bộ nhớ lớn (`282.32s` 5-fold CV) vì phải lưu toàn bộ 183,579 vector train để tính khoảng cách `manhattan` khi dự đoán; độ chính xác xếp hạng vẫn thấp hơn RF.
4. **`gaussian_nb` (Hạng #4 — AP `0.3561 ± 0.0056`, ROC-AUC `0.7770 ± 0.0026`):**
   - *Ưu điểm:* Siêu nhẹ (`1.67s` 5-fold CV), phù hợp làm baseline kiểm tra pipeline/CI.
   - *Nhược điểm:* Giả định độc lập có điều kiện và phân phối chuẩn không phù hợp cho 14/21 đặc trưng nhị phân; AP thấp hơn RF tới `-0.0746`.
5. **`rbf_svm` (Thí nghiệm phụ 30k — AP `0.4100 ± 0.0185`, ROC-AUC `0.8075 ± 0.0082`):**
   - *Nhận xét:* Kernel RBF trên 30,000 mẫu đạt AP nhỉnh hơn Linear SVM (`0.4100` vs `0.4055`) nhưng vẫn **thấp hơn Random Forest trên full train (`0.4307`)**, trong khi độ lệch chuẩn cao gấp ~3 lần (`0.0185` vs `0.0056`), thời gian train/fit tăng mạnh ($O(n^2)$–$O(n^3)$) và `artifact` phình lên `~3.5 MB` do số support vectors lớn. Không có cơ sở đánh đổi hạ tầng để chọn RBF SVM thay cho Random Forest.

### 4.2. Mức độ sẵn sàng tích hợp demo Streamlit (M07 — [`app/predictor.py`](../../app/predictor.py))
- `app/predictor.py` ưu tiên đọc `artifacts/best_model.joblib` kèm file metadata tùy chọn `artifacts/best_model_metadata.json` (chứa `model_name` và `decision_threshold`).
- Với mô hình dùng `predict_proba` (`random_forest`), giao diện Streamlit hiển thị được cả **xác suất dự đoán** lẫn nhãn nhị phân theo `decision_threshold` mà Hoàng chốt ở M06. Với `linear_svm` (`decision_function`), `predictor.py` vẫn chạy được theo ngưỡng margin `0.0` (hoặc ngưỡng tùy chỉnh) nhưng `probability` là `None`.

---

## 5. Đề xuất mô hình cho M06 (T32)

1. **Ứng viên chính (#1): `random_forest`**
   - Tham số đề xuất khóa: `n_estimators=300`, `max_depth=16`, `min_samples_leaf=20`, `max_features="sqrt"`, `random_state=42`.
   - Lý do: Dẫn đầu vượt trội ở cả metric chính **AP (`0.4307`)** lẫn **ROC-AUC (`0.8125`)**, ổn định cao giữa 5 fold, thời gian chạy hợp lý (`32.99s`), tương thích tự nhiên (`predict_proba`) với demo Streamlit M07.
2. **Ứng viên dự phòng / đối chứng (#2): `linear_svm`**
   - Tham số: `C=10`, `class_weight=None`, `max_iter=5000`, `dual="auto"`, `random_state=42`.
   - Lý do: Mô hình tuyến tính nhanh (`5.80s`), gọn nhẹ, hữu ích làm đối chứng tuyến tính trong phân tích M06 nếu cần so sánh với mô hình cây phi tuyến.
3. **Khuyến nghị kỹ thuật bắt buộc tại T34 (trước khi mở test ở M06):**
   - **Không dùng ngưỡng mặc định `0.5`** nếu bài toán cần phát hiện sớm nguy cơ tiểu đường (vì Recall mặc định của RF chỉ là `10.66%`).
   - Hoàng cần **tối ưu và khóa `decision_threshold` hoàn toàn trên out-of-fold validation scores của tập train** (ví dụ: tối ưu F1 hoặc chọn ngưỡng đạt mức Recall sàng lọc mục tiêu trên đường cong Precision–Recall OOF), ghi quyết định vào `docs/decisions.md`, **sau đó** mới được phép gọi `load_test_data(confirm_final_evaluation=True)` một lần duy nhất ở T35.

---

## 6. Phiếu bàn giao M05 → M06 cho Hoàng (T33)

### 6.1. Danh mục sản phẩm bàn giao

| Thành phần | Đường dẫn | Trạng thái | Ghi chú sử dụng cho M06 / M07 |
|---|---|---|---|
| Script kiểm định & tổng hợp | [`src/comparison.py`](../../src/comparison.py) | Hoàn thiện | Chạy `python -m src.comparison` để tái lập CSV & biểu đồ |
| Kiểm thử đơn vị M05 | [`tests/test_comparison.py`](../../tests/test_comparison.py) | Hoàn thiện | Chạy trong `python -m unittest discover -s tests -v` |
| Bảng kết quả CV | [`results/comparison_cv.csv`](../../results/comparison_cv.csv) | Hoàn thiện | 4 dòng chính thức (`rank_ap = 1..4`) + 1 dòng phụ `rbf_svm` |
| Biểu đồ Baseline vs Tuned AP | [`results/figures/m05_ap_baseline_vs_tuned.png`](../../results/figures/m05_ap_baseline_vs_tuned.png) | Hoàn thiện | Dùng cho M06 và slide T43 (M07) |
| Biểu đồ 6 metrics CV | [`results/figures/m05_validation_metrics_overview.png`](../../results/figures/m05_validation_metrics_overview.png) | Hoàn thiện | Làm rõ tách biệt ranking vs ngưỡng mặc định |
| Biểu đồ Thời gian & Đánh đổi AP | [`results/figures/m05_efficiency_vs_ap.png`](../../results/figures/m05_efficiency_vs_ap.png) | Hoàn thiện | Làm rõ đánh đổi tính toán giữa các mô hình |
| Báo cáo phân tích & đề xuất | [`docs/report/model_comparison_m05.md`](../../docs/report/model_comparison_m05.md) | Hoàn thiện | Tài liệu này |
| Nhật ký quyết định cổng G5 | [`docs/decisions.md`](../decisions.md) | Đã cập nhật | Chốt khuyến nghị M05 trên validation |

### 6.2. Lưu ý thực hành cho Hoàng khi bắt đầu M06
1. **Tái tạo file `.joblib` local:** Do `.gitignore` loại trừ `artifacts/*.joblib` khỏi Git, trên máy clone sạch cần chạy lệnh tái tạo pipeline đã fit trên toàn bộ train (không chạm test) trước khi đánh giá/xuất `artifacts/best_model.joblib`:
   ```powershell
   python -m src.models.random_forest --mode export
   # (tùy chọn nếu đánh giá thêm đối chứng tuyến tính)
   python -m src.models.svm --mode linear
   ```
2. **Tích hợp với Streamlit M07:** Khi lưu `artifacts/best_model.joblib` sau T37, khuyến nghị xuất kèm `artifacts/best_model_metadata.json` có ít nhất hai khóa `"model_name"` và `"decision_threshold"` để [`app/predictor.py`](../../app/predictor.py) tự động nạp đúng ngưỡng đã khóa ở M06.

### 6.3. Checklist đóng cổng G5
- [x] **T29:** Kiểm tra cấu trúc và tính nhất quán của toàn bộ file `results/metrics/*.json` (5/5 đạt).
- [x] **T30:** Tổng hợp `results/comparison_cv.csv` đầy đủ 6 metrics (`mean ± std`), `baseline_ap_mean`, `delta_ap`, `training_time_seconds`, tách rõ `official_full_train` (`1..4`) và `auxiliary_subsample_30k`.
- [x] **T31:** Tạo đủ 3 biểu đồ so sánh kết quả validation và thời gian huấn luyện tại `results/figures/m05_*.png`.
- [x] **T32:** Phân tích ưu/nhược điểm, độ ổn định CV và đề xuất ứng viên (`random_forest` #1, `linear_svm` #2) kèm khuyến nghị threshold tuning trên validation.
- [x] **T33:** Hoàn thiện phiếu bàn giao cho Hoàng; xác nhận tập test (`data/splits/test.csv`) chưa bị mở trong suốt M05.
