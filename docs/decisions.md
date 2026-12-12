# Nhật ký quyết định

| Ngày | Nội dung | Căn cứ / trạng thái |
|---|---|---|
| 2026-11-17 | Khởi tạo khung M01; môi trường tham chiếu Python 3.11; dữ liệu và model ở local | Triển khai kỹ thuật theo yêu cầu của Hoàng; chưa xác nhận G1 trên GitHub |
| 2026-11-17 | Giữ split 80/20, seed 42, CV 5 fold, metric chính AP | Theo Project Convention trong bản phân công |
| 2026-11-17 | Môi trường Windows/Python 3.11.9 đã vượt qua pip check, kiểm tra cú pháp, script môi trường và thực thi notebook M01 | Ghi dependency đầy đủ trong requirements-lock.txt; chưa xác minh CI trên GitHub hoặc máy thành viên |
| 2026-12-12 | Triển khai hạ tầng M03 theo đúng contract roadmap mục 7.2 (data_split, preprocessing, evaluation) để MỞ KHÓA M04; index train/test lưu tại `data/splits/` cho cả nhóm dùng chung. Hiển (chủ trì M03) cần review/điều chỉnh trước khi chốt G3 | Phú thực hiện khi làm M04 do M03 chưa có trên repo; cài đặt tuân thủ nguyên văn Project Convention (80/20, seed 42, StratifiedKFold 5, AP là metric chính) |
| 2026-12-12 | M04 GaussianNB (Phú): baseline + tuning `var_smoothing` trên lưới logarit 1e-12..1e0 bằng GridSearchCV theo AP; best = 3.162e-4; chỉ dùng train, test niêm phong | Kết quả CV: AP 0.3450 → 0.3561, ROC-AUC 0.7668 → 0.7770; chi tiết `results/metrics/gaussian_nb.json`, `docs/report/naive_bayes_report.md` |
| 2026-12-12 | Ngưỡng quyết định giữ mặc định 0.5 ở M04; việc tinh chỉnh ngưỡng (nếu ưu tiên recall) để cho M06 theo `threshold_policy` | Theo Project Convention: không tối ưu ngưỡng trên test; recall/precision trade-off đã ghi nhận trong báo cáo NB |

Quyền GitHub chỉ được coi là đã thiết lập sau khi Hoàng áp dụng và kiểm thử theo `docs/github_setup.md`. M02 ghi tại đây quyết định dataset/nhãn/đặc trưng; M03 ghi schema/API và split; M06 ghi model/params/threshold đã khóa **trước** khi mở test. Nếu thay đổi quy ước, ghi người xác nhận, lý do và ảnh hưởng tới kết quả cũ.
