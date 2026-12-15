# Dự đoán nguy cơ bệnh tiểu đường từ chỉ báo sức khỏe

Đồ án môn **Nhập môn Học máy và Khai phá dữ liệu (IT3190 — Nhóm 17)** về bài toán phân loại nhị phân nguy cơ tiểu đường từ các chỉ báo sức khỏe. Quy trình thực nghiệm bao gồm khảo sát và làm sạch dữ liệu, chia tập phân tầng, xây dựng pipeline tiền xử lý chống rò rỉ dữ liệu, huấn luyện và tối ưu 4 mô hình phân loại bằng kiểm định chéo, đánh giá một lần trên tập kiểm tra giữ riêng, và xây dựng ứng dụng minh họa bằng Streamlit.

> Hướng dẫn cài đặt và chạy chi tiết dạng văn bản thuần (theo yêu cầu nộp bài môn học) có tại [readme.txt](readme.txt).

---

## 1. Dữ liệu và Thiết lập Thí nghiệm

- **Bộ dữ liệu:** [CDC Diabetes Health Indicators (UCI #891, BRFSS 2015)](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators), biến thể nhị phân mất cân bằng (`253,680 × 23` gốc → `229,474 × 22` sau làm sạch; 21 đặc trưng đầu vào, tỷ lệ lớp dương `15.29%`). Xem chi tiết tại [docs/data_dictionary.md](docs/data_dictionary.md).
- **Ý nghĩa nhãn (`Diabetes_binary`):** `0` = không tiểu đường; `1` = tiền tiểu đường hoặc tiểu đường.
- **Chia dữ liệu & kiểm định chéo:** Chia `train/test` theo tỷ lệ `80/20` có phân tầng (`random_state=42`, `183,579` mẫu huấn luyện / `45,895` mẫu kiểm tra). Tập kiểm tra được niêm phong cho lần đánh giá cuối cùng duy nhất.
- **Chống rò rỉ dữ liệu (Data Leakage):** Mọi bước tiền xử lý có học tham số (`SimpleImputer`, `StandardScaler`) được bọc trong `sklearn.pipeline.Pipeline` và chỉ `fit` trong từng fold của `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Chỉ số đánh giá:** `Accuracy`, `Precision(1)`, `Recall(1)`, `F1(1)`, `ROC-AUC`, và **`Average Precision` (AP — chỉ số chính cho dữ liệu mất cân bằng)**; kết quả kiểm tra cuối bổ sung `Specificity`, `Macro-F1` và khoảng tin cậy Bootstrap 95%.

---

## 2. Kết quả Chính

### 2.1. So sánh 4 mô hình chính thức (5-fold Stratified CV trên `183,579` mẫu huấn luyện)

| Hạng (AP) | Mô hình | Baseline AP | Tuned AP (mean ± std) | ROC-AUC (mean ± std) | Thời gian 5-fold CV | Score API |
|---:|---|---:|---:|---:|---:|---|
| **1** | **Random Forest** | 0.3629 | **0.4307 ± 0.0056** | **0.8125 ± 0.0011** | 32.99s | `predict_proba` |
| 2 | Linear SVM (`LinearSVC`) | 0.4050 | 0.4055 ± 0.0058 | 0.8064 ± 0.0012 | 5.80s | `decision_function` |
| 3 | K-Nearest Neighbors (`KNN`) | 0.2824 | 0.4050 ± 0.0041 | 0.8014 ± 0.0006 | 282.32s | `predict_proba` |
| 4 | Gaussian Naive Bayes | 0.3450 | 0.3561 ± 0.0056 | 0.7770 ± 0.0026 | 1.67s | `predict_proba` |

*(Thí nghiệm phụ `RBF SVM` chạy trên tập con phân tầng `30,000` mẫu đạt AP `0.4100 ± 0.0185`, ROC-AUC `0.8075 ± 0.0082`, được tách riêng khỏi bảng xếp hạng `1–4` tại [results/comparison_cv.csv](results/comparison_cv.csv).)*

### 2.2. Đánh giá cuối trên tập kiểm tra giữ riêng (`45,895` mẫu)

- **Mô hình được chọn:** `Random Forest` (`n_estimators=300`, `max_depth=16`, `min_samples_leaf=20`, `max_features="sqrt"`, `random_state=42`).
- **Ngưỡng quyết định đã khóa trên dự đoán ngoài fold (OOF validation):** `0.232985` (tối đa hóa `F1` lớp 1 trên tập huấn luyện).
- **Kết quả kiểm tra cuối** ([metrics.json](results/final/test/metrics.json) & [supplementary_metrics.json](results/final/test/supplementary_metrics.json)):
  - **Average Precision:** `0.4436` (95% CI: `[0.4321, 0.4566]`)
  - **ROC-AUC:** `0.8169`
  - **Recall(1):** `62.39%` · **Precision(1):** `37.91%` · **F1(1):** `0.4716`
  - **Specificity (Recall lớp 0):** `81.55%` · **Macro-F1:** `0.6688` · **Accuracy:** `78.62%`

---

## 3. Công nghệ & Cấu trúc Dự án

**Ngăn xếp công nghệ:** Python `3.11`, `NumPy`, `pandas`, `SciPy`, `scikit-learn`, `Joblib`, `Matplotlib`, `Seaborn`, `PyYAML`, `JupyterLab`, `Streamlit`.

| Thư mục | Nội dung |
|---|---|
| `configs/` | Cấu hình thí nghiệm tập trung (`experiment.yaml`) |
| `scripts/` | Tải dữ liệu kèm kiểm tra SHA-256 và kiểm tra môi trường |
| `data/` | Dữ liệu thô, dữ liệu đã làm sạch và tập `train`/`test` (tạo cục bộ) |
| `src/` | Mã nguồn làm sạch, chia tập, tiền xử lý, huấn luyện, so sánh và đánh giá cuối |
| `notebooks/` | Notebook kiểm tra môi trường, EDA và thực nghiệm 4 mô hình |
| `results/` | Kết quả CV (`metrics/`, `comparison_cv.csv`), biểu đồ (`figures/`) và kết quả kiểm tra cuối (`final/`) |
| `artifacts/` | Pipeline đã huấn luyện (`best_model.joblib`, `best_model_metadata.json`) |
| `app/` | Ứng dụng web demo dự đoán bằng Streamlit (`predictor.py`, `streamlit_app.py`) |
| `tests/` | 8 bộ kiểm thử đơn vị bằng thư viện chuẩn `unittest` (chạy tự động qua GitHub Actions CI) |
| `docs/` | Từ điển dữ liệu, nhật ký quyết định và tài liệu phân tích |

---

## 4. Cài đặt Môi trường

Chạy các lệnh sau từ thư mục gốc dự án (khuyến nghị Python `3.11.x`):

```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Kiểm tra môi trường và cấu trúc notebook
python scripts/check_environment.py
```

*(Trên Linux/macOS, thay lệnh kích hoạt môi trường bằng `source .venv/bin/activate`.)*

---

## 5. Chạy Ứng dụng Demo (Streamlit)

Ứng dụng tự động nạp `artifacts/best_model.joblib` kèm `artifacts/best_model_metadata.json`, đối chiếu SHA-256 với [results/final/model_lock.json](results/final/model_lock.json), và áp dụng ngưỡng phân loại đã khóa cho cả 3 hồ sơ mẫu lẫn dữ liệu người dùng tự nhập:

```powershell
python -m streamlit run app/streamlit_app.py
```

### Tái tạo dữ liệu và mô hình trên máy mới

Do tệp dữ liệu lớn và mô hình nhị phân không lưu trên Git, trên máy mới có thể tái tạo toàn bộ quy trình từ nguồn UCI #891 bằng các lệnh sau:

```powershell
python scripts/download_data.py    # Tải dữ liệu gốc & kiểm tra SHA-256
python -m src.cleaning             # Làm sạch dữ liệu -> data/processed/diabetes_clean.csv
python -m src.data_split           # Chia 80/20 phân tầng -> data/splits/
python -m src.final_model fit      # Huấn luyện lại pipeline Random Forest cuối cùng
```

### Xem lại kết quả so sánh và đánh giá đã lưu

```powershell
python -m src.comparison --check-only            # Kiểm định nhất quán 5 file metrics CV
python -m src.final_evaluation                   # Đọc lại kết quả kiểm tra cuối đã lưu
python -m src.final_evaluation --supplementary   # Xem thêm Macro-F1, Specificity & Bootstrap 95% CI
```

---

## 6. Kiểm thử Tự động

```powershell
python -m compileall -q src app scripts tests
python -m unittest discover -s tests -v
```

---

## 7. Nguồn Kế thừa & Lưu ý Sử dụng

- **Dữ liệu:** CDC Diabetes Health Indicators (BRFSS 2015), UCI Machine Learning Repository #891 (DOI: `10.24432/C53919`).
- **Thư viện mã nguồn mở:** `scikit-learn`, `pandas`, `NumPy`, `SciPy`, `Matplotlib`, `Seaborn`, `Joblib`, `PyYAML`, `JupyterLab`, `Streamlit`.
- **Giới hạn sử dụng:** Dự án phục vụ mục đích học tập và nghiên cứu học máy, **không thay thế tư vấn, xét nghiệm hay chẩn đoán y khoa**.
