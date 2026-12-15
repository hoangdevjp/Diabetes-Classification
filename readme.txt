================================================================================
HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY CHƯƠNG TRÌNH (IT3190 - NHẬP MÔN HỌC MÁY & KPDL)
Dự án: Dự đoán nguy cơ tiểu đường từ chỉ báo sức khỏe (Nhóm 17)
================================================================================

1. TỔNG QUAN DỰ ÁN
------------------
- Bài toán: Phân loại nhị phân nguy cơ tiểu đường (0 = không tiểu đường;
  1 = tiền tiểu đường hoặc tiểu đường) dựa trên 21 chỉ báo sức khỏe.
- Bộ dữ liệu: CDC Diabetes Health Indicators (UCI #891, BRFSS 2015, biến thể
  nhị phân mất cân bằng): 253,680 dòng gốc -> 229,474 dòng sau làm sạch
  (15.29% lớp dương).
- Các mô hình so sánh (5-fold StratifiedKFold trên tập huấn luyện 80% = 183,579 mẫu):
  1) Random Forest (mô hình được chọn, AP = 0.4307, ROC-AUC = 0.8125)
  2) Linear SVM (AP = 0.4055, ROC-AUC = 0.8064) + thí nghiệm phụ RBF SVM (30,000 mẫu)
  3) K-Nearest Neighbors - KNN (AP = 0.4050, ROC-AUC = 0.8014)
  4) Gaussian Naive Bayes (AP = 0.3561, ROC-AUC = 0.7770)
- Đánh giá cuối trên tập kiểm tra giữ riêng 20% (45,895 mẫu, ngưỡng khóa từ
  dự đoán ngoài fold OOF decision_threshold = 0.232985):
  AP = 0.4436 (95% CI: [0.4321, 0.4566]) | ROC-AUC = 0.8169 |
  Recall(1) = 0.6239 | Precision(1) = 0.3791 | F1(1) = 0.4716 |
  Specificity = 0.8155 | Macro-F1 = 0.6688 | Accuracy = 0.7862.

2. YÊU CẦU MÔI TRƯỜNG & GÓI PHẦN MỀM
------------------------------------
- Hệ điều hành: Windows / Linux / macOS.
- Python: phiên bản 3.11.x (tham chiếu: Python 3.11.9).
- Các thư viện chính (đã cố định phiên bản trong requirements.txt):
    numpy==2.2.6, pandas==2.3.3, scipy==1.16.3, scikit-learn==1.7.2,
    joblib==1.5.2, matplotlib==3.10.7, seaborn==0.13.2, PyYAML==6.0.3,
    jupyterlab==4.4.10, ipykernel==7.1.0, nbformat==5.10.4, streamlit==1.51.0

3. CÀI ĐẶT MÔI TRƯỜNG
---------------------
Mở terminal tại thư mục gốc dự án (thư mục chứa file readme.txt này):

  [Windows PowerShell]
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

  [Linux / macOS]
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Kiểm tra môi trường và cấu trúc notebook:
    python scripts/check_environment.py

4. TẢI DỮ LIỆU, LÀM SẠCH, CHIA TẬP & TÁI TẠO MÔ HÌNH CUỐI CÙNG
---------------------------------------------------------------
(Bỏ qua bước này nếu bản nộp đã kèm sẵn artifacts/best_model.joblib và
artifacts/best_model_metadata.json khớp với results/final/model_lock.json.)

    python scripts/download_data.py    # Tải UCI #891 + kiểm tra SHA-256
    python -m src.cleaning             # Tạo data/processed/diabetes_clean.csv
    python -m src.data_split           # Chia 80/20 phân tầng (seed=42)
    python -m src.final_model fit      # Huấn luyện lại pipeline Random Forest cuối cùng

Xem lại bảng so sánh kiểm định chéo (5-fold CV):
    python -m src.comparison --check-only

Xem lại kết quả đánh giá cuối đã lưu (không mở lại test.csv):
    python -m src.final_evaluation
    python -m src.final_evaluation --supplementary   # Macro-F1, Specificity, Bootstrap 95% CI

5. KHỞI CHẠY ỨNG DỤNG DEMO STREAMLIT
------------------------------------
    python -m streamlit run app/streamlit_app.py

Mở trình duyệt tại địa chỉ hiển thị (mặc định http://localhost:8501).
Người dùng có thể chọn nhanh 3 hồ sơ mẫu ở thanh bên trái hoặc nhập trực tiếp
21 chỉ báo sức khỏe để xem xác suất ước lượng và phân loại theo ngưỡng đã khóa.

6. CHẠY BỘ KIỂM THỬ TỰ ĐỘNG (UNIT TESTS)
----------------------------------------
    python -m compileall -q src app scripts tests
    python -m unittest discover -s tests -v

7. CẤU TRÚC MÃ NGUỒN CHÍNH
--------------------------
- configs/experiment.yaml      : Cấu hình chung (dataset, SHA-256, split, CV, metrics)
- scripts/download_data.py     : Tải dữ liệu gốc từ UCI #891 và kiểm định checksum
- scripts/check_environment.py : Kiểm tra phiên bản Python, thư viện, schema notebook
- src/cleaning.py              : Làm sạch dữ liệu xác định (quy tắc R1-R5)
- src/data_split.py            : Kiểm tra schema, chia train/test 80/20 và niêm phong test
- src/preprocessing.py         : Pipeline tiền xử lý chống data leakage trong từng fold
- src/evaluation.py            : Đánh giá 5-fold CV, schema metrics.json, Macro/Bootstrap CI
- src/models/                  : _common.py, naive_bayes.py, knn.py, random_forest.py, svm.py
- src/comparison.py            : Kiểm định nhất quán CV, xuất results/comparison_cv.csv
- src/comparison_plots.py      : Sinh 3 biểu đồ so sánh mô hình trên tập validation
- src/final_model.py           : Khóa ngưỡng OOF trên tập huấn luyện và lưu best_model.joblib
- src/final_evaluation.py      : Đánh giá một lần trên test, phân tích FP/FN, chỉ số mở rộng
- app/predictor.py             : Kiểm tra input 21 đặc trưng, xác thực artifact và dự đoán
- app/streamlit_app.py         : Giao diện web demo Streamlit
- notebooks/                   : 00_environment_check, 00_eda, 01_naive_bayes, 02_knn,
                                 03_random_forest, 04_svm
- results/                     : metrics/*.json, comparison_cv.csv, figures/*.png, final/*
- tests/                       : 8 bộ unit test bằng thư viện chuẩn unittest

8. NGUỒN KẾ THỪA & LƯU Ý SỬ DỤNG
--------------------------------
- Dữ liệu: CDC Diabetes Health Indicators (BRFSS 2015), UCI Machine Learning
  Repository #891 (DOI: 10.24432/C53919).
- Thư viện mã nguồn mở: scikit-learn, pandas, NumPy, SciPy, Matplotlib, Seaborn,
  Joblib, PyYAML, JupyterLab, Streamlit.
- Lưu ý: Ứng dụng chỉ phục vụ mục đích học tập và minh họa nghiên cứu học máy,
  KHÔNG thay thế tư vấn, xét nghiệm hay chẩn đoán y khoa.
================================================================================
