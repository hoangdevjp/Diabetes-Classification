# Quy ước dữ liệu

**Chủ trì M02: Phú.** Nguồn, SHA-256 và schema chính thức nằm trong `configs/experiment.yaml` và `docs/data_dictionary.md`. Nhóm đã chốt biến thể **CDC Diabetes Health Indicators (UCI #891, binary imbalanced)**: raw `253,680 × 23` → clean `229,474 × 22` (bỏ cột `ID` và 24,206 dòng trùng tuyệt đối; nhãn `1` gộp tiền tiểu đường và tiểu đường).

- `raw/diabetes.csv`: dữ liệu gốc đã được nhóm xác nhận, giữ nguyên để đối chiếu.
- `processed/`: đầu ra làm sạch tái lập bởi code của Phú.
- `splits/`: split/chỉ mục do Hiển tạo, cùng seed 42 và phân tầng 80/20.

Các thư mục này bị `.gitignore` loại trừ. Không lưu dữ liệu dưới vị trí khác để đưa nhầm lên Git. Ghi nguồn, ngày tải, giấy phép, biến thể, tên file gốc, số dòng/cột, ý nghĩa nhãn và SHA-256 vào `docs/data_dictionary.md`.

Lấy dữ liệu sau khi clone (vì raw/processed bị gitignore):

```powershell
python scripts/download_data.py   # tải raw từ UCI + tự kiểm SHA-256
python -m src.cleaning            # tái tạo data/processed/diabetes_clean.csv
```

Tính checksum thủ công trên PowerShell nếu cần đối chiếu:

```powershell
Get-FileHash -Algorithm SHA256 data/raw/diabetes.csv
```

Quy tắc cleaning độc lập với phép fit có thể thực hiện trước split. Các bước học tham số như imputation/scaling/encoding phải đặt trong pipeline của M03 và fit trên training fold. Test chỉ mở ở M06.
