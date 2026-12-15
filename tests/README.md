# Kiểm thử theo module

Dự án sử dụng thư viện chuẩn `unittest` (không cần cài thêm gói ngoài) kết hợp script kiểm tra môi trường `scripts/check_environment.py`, chạy tự động trên GitHub Actions CI (`.github/workflows/ci.yml`).

## Danh mục bộ kiểm thử

| File | Module | Phạm vi kiểm chứng |
|---|---|---|
| `tests/test_download_data.py` | M02 | Kiểm SHA-256 trên file tạm trước khi thay thế file raw (bảo toàn file cũ khi `--force` gặp lỗi checksum) |
| `tests/test_cleaning.py` | M02 | Quy tắc làm sạch R1–R5, chặn cột thiếu/thừa, chặn số thực phi nguyên, bảo toàn missing feature cho M03, xác nhận kích thước & hash dữ liệu thật |
| `tests/test_preprocessing.py` | M03 | Schema 21 đặc trưng, split 80/20 phân tầng, niêm phong `load_test_data()`, chống leakage trong CV fold, schema `metrics.json` |
| `tests/test_naive_bayes.py` | M04 | Pipeline GaussianNB (tắt scaling), lưới logarit `var_smoothing`, `GridSearchCV`, roundtrip `.joblib` |
| `tests/test_models.py` | M03–M04 | Pipeline & roundtrip cho KNN (gồm trọng số làm mượt L7), Random Forest, Linear/RBF SVM, helper `_common.py`, tùy chọn `MinMaxScaler` / `scale_binary=False` |
| `tests/test_comparison.py` | M05 | Audit 5 file `results/metrics/*.json`, tách phạm vi `rbf_svm`, xuất `comparison_cv.csv` và 3 biểu đồ `m05_*.png` |
| `tests/test_final_evaluation.py` | M06 | Chọn ngưỡng `choose_threshold()`, tái sử dụng cache điểm test khi xuất lỗi, kiểm định hash artifact M06, chỉ số mở rộng L6 & Bootstrap CI |
| `tests/test_streamlit_predictor.py` | M07 | Kiểm tra input 21 đặc trưng, ưu tiên nạp artifact M06/M04, dự đoán `predict_proba` & `decision_function`, kiểm thử đầu-cuối giao diện Streamlit (`AppTest`) |

## Lệnh chạy kiểm thử

```powershell
python -m compileall -q src app scripts tests
python scripts/check_environment.py
python -m unittest discover -s tests -v
```
