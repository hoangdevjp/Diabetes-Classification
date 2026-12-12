# Báo cáo M04 — Gaussian Naive Bayes (Phú)

> Phần báo cáo của Phú cho module M04, gồm các task **T13** (nghiên cứu nguyên lý),
> **T17** (baseline), **T21** (tuning `var_smoothing`), **T25** (xuất bàn giao).
> Minh chứng đầy đủ: `notebooks/01_naive_bayes.ipynb`, `results/metrics/gaussian_nb.json`,
> `results/figures/`, `artifacts/gaussian_nb.joblib`.

## 1. Nguyên lý phương pháp (T13)

Gaussian Naive Bayes là bộ phân loại xác suất dựa trên định lý Bayes với hai giả định:

1. **Giả định "naive" — độc lập có điều kiện:** các đặc trưng độc lập đôi một khi đã biết lớp,
   nên $P(x \mid y) = \prod_i P(x_i \mid y)$. Giả định này không đúng tuyệt đối trên dữ liệu
   sức khỏe (ví dụ `BMI` tương quan `DiffWalk`), nhưng cho phép ước lượng từng phân phối
   một chiều — huấn luyện cực nhanh ($O(n \cdot d)$, một lượt duyệt).
2. **Giả định Gaussian:** mỗi đặc trưng trong từng lớp tuân theo phân phối chuẩn
   $\mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$. Mô hình học bằng cách ước lượng prior $P(y)$,
   trung bình và phương sai của 21 đặc trưng trong từng lớp.

**Hyperparameter duy nhất `var_smoothing`:** tỉ lệ của phương sai lớn nhất toàn đặc trưng,
cộng vào phương sai từng (đặc trưng, lớp) để tránh suy biến — bản chất là regularization.
Giá trị nhỏ làm mật độ nhọn (khớp sát train), giá trị lớn làm mượt mật độ (giảm variance).

**Mức độ phù hợp với dữ liệu:** 14/21 đặc trưng là nhị phân (phân phối thật là Bernoulli),
5 đặc trưng thứ bậc rời rạc, chỉ `BMI`/`MentHlth`/`PhysHlth` gần liên tục. Giả định Gaussian
vì vậy chỉ là xấp xỉ thô — xác suất đầu ra thường quá tự tin (lệch calibration), nhưng
**thứ hạng** của điểm số vẫn có ý nghĩa nên AP/ROC-AUC dùng được cho so sánh mô hình.
Đây là lý do GaussianNB đóng vai trò baseline nhanh trong nhóm 4 thuật toán.

## 2. Thiết lập thí nghiệm

| Yếu tố | Giá trị | Nguồn |
|---|---|---|
| Dữ liệu | `data/processed/diabetes_clean.csv` — 229,474 × 22, không missing | M02 |
| Split | train 183,579 / test 45,895, phân tầng, seed 42 — một lần duy nhất tại `data/splits/train.csv` | M03 chính thức của Hiển (`src/data_split.py`) |
| CV | `StratifiedKFold(5, shuffle, seed 42)` **chỉ trên train** | Contract M03 |
| Pipeline | `Pipeline[("preprocessor", ColumnTransformer), ("model", GaussianNB)]` — median imputation fit trong từng fold | Chống rò rỉ dữ liệu |
| Scaling | Không dùng — `gaussian_nb` thuộc nhóm scale-off trong `MODEL_SCALING_DEFAULTS` | Contract M03 |
| Metric chính | Average Precision; đủ bộ 6 metric, ROC-AUC/AP trên `predict_proba`, `std` theo `ddof=0` | Contract M03 (`evaluate_cv`) |
| Test | **Niêm phong ở tầng hạ tầng** — `load_test_data()` raise nếu thiếu `confirm_final_evaluation=True`; module chỉ đọc `load_train_data()` | M03 chính thức |

## 3. Kết quả

### 3.1. Baseline vs tuned (5-fold CV trên train)

| Metric | Baseline (var_smoothing=1e-9) | Tuned (var_smoothing=3.162e-4) | Δ mean |
|---|---|---|---|
| **average_precision** | 0.3450 ± 0.0051 | **0.3561 ± 0.0056** | **+0.0111** |
| roc_auc | 0.7668 ± 0.0027 | **0.7770 ± 0.0026** | +0.0102 |
| accuracy | 0.7555 ± 0.0029 | 0.7783 ± 0.0034 | +0.0228 |
| precision(1) | 0.3279 ± 0.0043 | 0.3464 ± 0.0062 | +0.0186 |
| recall(1) | 0.5699 ± 0.0050 | 0.5068 ± 0.0046 | −0.0631 |
| f1(1) | 0.4163 ± 0.0046 | 0.4115 ± 0.0058 | −0.0047 |

- `best_params`: `{"model__var_smoothing": 3.162e-04}` — giữ tiền tố `model__` theo quy ước
  chung của nhóm (khớp tên bước pipeline M03); lớn hơn 5 bậc so với mặc định sklearn,
  cho thấy dữ liệu hưởng lợi rõ từ làm mượt mật độ (nhiều đặc trưng nhị phân có phương sai
  lớp rất nhỏ, mật độ quá nhọn nếu không smoothing).
- AP out-of-fold trên toàn train khớp với CV mean ⇒ ổn định giữa các fold (std ~0.005).
- Thời gian fit toàn bộ train: **< 1 giây** — baseline rẻ nhất nhóm, phù hợp tái lập trong CI.
- `metrics.json` vượt qua `validate_metrics_record` của M03 (kiểm tra schema, khớp config
  split/CV/metric chính trong `experiment.yaml`) trước khi ghi file.

### 3.2. Diễn giải

- **Khả năng xếp hạng cải thiện thật:** AP và ROC-AUC cùng tăng sau tuning — không phải
  hiệu ứng dịch ngưỡng. Đường tuning (hình `gaussian_nb_var_smoothing.png`) cho thấy AP
  tăng dần theo log(var_smoothing) rồi chững lại/suy giảm ở vùng smoothing quá mạnh.
- **Recall giảm / precision tăng ở ngưỡng 0.5** là trade-off của ngưỡng mặc định, không phản ánh
  chất lượng xếp hạng. Nếu mục tiêu cuối là sàng lọc (ưu tiên recall), việc tinh chỉnh ngưỡng
  thuộc quyết định M06 trên validation theo `threshold_policy`, không thực hiện ở M04.
- **Giới hạn:** giả định Gaussian sai trên 14 đặc trưng nhị phân và xác suất lệch calibration.
  ROC-AUC ~0.78 đạt được chủ yếu nhờ hướng dịch chuyển trung bình từng đặc trưng theo lớp;
  các mô hình không giả định phân phối (KNN/RF/SVM) được kỳ vọng vượt baseline này ở M05.

## 4. Kiểm thử

Bộ kiểm thử `pytest` (16 test pass, bỏ qua `test_streamlit_predictor.py` — xem lưu ý môi trường bên dưới):

| File | Chủ sở hữu | Nội dung kiểm chứng |
|---|---|---|
| `tests/test_naive_bayes.py` | **Phú (M04)** | cấu trúc pipeline `("preprocessor", "model")` theo contract; **không có StandardScaler** cho gaussian_nb; lưới var_smoothing logarit bao phủ mặc định; GridSearchCV chọn tham số trong lưới với tiền tố `model__`; output schema của `run_tuning`; `predict_proba` hợp lệ; pipeline học được tín hiệu trên dữ liệu giả; **roundtrip artifact** |
| `tests/test_preprocessing.py` | Hiển (M03) | split/save/load, chặn test, CV, preprocessor, evaluate_cv, validate metrics record |

Test dùng dữ liệu tổng hợp nhỏ, không đụng dữ liệu train/test thật nên không vi phạm
chính sách niêm phong. Tái chạy: `python -m pytest tests/ -v`.

> **Lưu ý môi trường local:** `tests/test_streamlit_predictor.py` (M07/Đức Anh) lỗi import trên máy
> local do streamlit 1.58.0 đang cài lệch với pin `streamlit==1.51.0` trong requirements — vấn đề
> môi trường, không liên quan M04; CI cài đúng pin sẽ không bị.

## 5. Sản phẩm bàn giao cho M05 (Hưng)

| Sản phẩm | Đường dẫn |
|---|---|
| Notebook thí nghiệm (đã thực thi, kèm output) | `notebooks/01_naive_bayes.ipynb` |
| Fitted pipeline (imputer + GaussianNB) | `artifacts/gaussian_nb.joblib` |
| Kết quả CV theo schema thống nhất | `results/metrics/gaussian_nb.json` |
| Đường tuning var_smoothing | `results/figures/gaussian_nb_var_smoothing.png` |
| Đường cong PR out-of-fold | `results/figures/gaussian_nb_pr_curve.png` |
| Module tái sử dụng | `src/models/naive_bayes.py` (`run_baseline`, `run_tuning`, `train_and_export` — cùng mẫu với `random_forest.py`) |

Tái lập toàn bộ: `python -m src.models.naive_bayes --mode full`
(yêu cầu `python -m src.data_split` đã chạy để có `data/splits/train.csv`; module chỉ đọc train).
