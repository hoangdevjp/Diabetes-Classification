"""M02 / Phú: làm sạch dữ liệu thô CDC Diabetes Health Indicators.

Phạm vi: chỉ các quy tắc xác định, độc lập với tham số học, nên có thể chạy
trước khi chia train/test 80/20 phân tầng. Các bước học tham số (imputation,
scaling, encoding) thuộc M03 preprocessing trong pipeline của từng training
fold — cố ý KHÔNG cài đặt ở đây.

Các quy tắc (kết quả khảo sát ghi trong docs/data_dictionary.md):
    R1. Bỏ cột ``ID``: index nhân tạo do mirror UCI thêm vào, không phải
        đặc trưng của file gốc trên Kaggle.
    R2. Bỏ các dòng trùng tuyệt đối theo feature+label (24,206 dòng, ~9.5%).
    R3. Bỏ dòng vi phạm miền giá trị hợp lệ đã tài liệu (bản v1: 0 dòng).
    R4. Ép kiểu int64; ép ô không phải số thành NaN để lộ ra lỗi.
    R5. Báo cáo dữ liệu thiếu nhưng không imputation (bản v1: 0 ô thiếu).

Cách chạy:
    python -m src.cleaning
        đọc data/raw/diabetes.csv -> ghi data/processed/diabetes_clean.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_split import ROOT, load_config

RAW_PATH = ROOT / "data" / "raw" / "diabetes.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "diabetes_clean.csv"

TARGET = "Diabetes_binary"
DROP_COLUMNS = ["ID"]  # R1: cột index do UCI thêm.

# R3: miền giá trị hợp lệ quan sát trên file raw, khớp codebook BRFSS
# (cờ nhị phân, mã ordinal bắt đầu từ 1, số ngày 0-30, BMI nguyên).
BINARY_COLUMNS = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
]
RANGED_COLUMNS = {
    "BMI": (12, 98),          # khoảng hợp lệ lâm sàng; giữ giá trị cực trị
    "GenHlth": (1, 5),        # 1=excellent .. 5=poor
    "MentHlth": (0, 30),      # số ngày trong 30 ngày gần nhất
    "PhysHlth": (0, 30),      # số ngày trong 30 ngày gần nhất
    "Age": (1, 13),           # 13 khoảng tuổi, 1=18-24 .. 13=80+
    "Education": (1, 6),      # bậc học vấn thứ tự
    "Income": (1, 8),         # khoảng thu nhập thứ tự
}

EXPECTED_COLUMNS = ["ID", TARGET] + BINARY_COLUMNS + list(RANGED_COLUMNS)


def _is_whole_number(series: pd.Series) -> pd.Series:
    """Return True where values are finite integers (no fractional truncation)."""
    arr = series.to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(np.isfinite(arr) & (np.floor(arr) == arr), index=series.index)


def _resolve_paths(config: dict[str, Any] | None = None) -> tuple[Path, Path]:
    """Resolve raw and clean CSV paths anchored to repository ROOT."""
    if config is None:
        config = load_config()
    raw_path = ROOT / config["dataset"]["path"]
    clean_path = ROOT / config["paths"]["processed"] / "diabetes_clean.csv"
    return raw_path, clean_path


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Áp dụng các quy tắc làm sạch dữ liệu thô. Trả về (df_sạch, báo cáo)."""
    report: dict[str, Any] = {"input_rows": int(len(df)), "steps": []}

    expected_set = set(EXPECTED_COLUMNS)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    unexpected_cols = [c for c in df.columns if c not in expected_set]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")
    if unexpected_cols:
        raise ValueError(f"Unexpected columns in raw data: {unexpected_cols}")

    # R1: bỏ các cột định danh trước khi kiểm tra missing/ép kiểu để ID không làm nhiễu.
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns]).copy()
    report["steps"].append({"rule": "R1_drop_id", "dropped": list(DROP_COLUMNS)})

    # R4 (bước 1): ép mọi cột đặc trưng & nhãn sang số; chuỗi không hợp lệ thành NaN.
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # R5: chỉ đếm missing và dropna trên cột nhãn; không imputation ở M02 (nhường M03).
    n_missing = int(df.isna().sum().sum())
    target_missing = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET])
    report["steps"].append(
        {
            "rule": "R5_missing_report",
            "missing_cells": n_missing,
            "target_rows_dropped": target_missing,
        }
    )

    # R3: bỏ các dòng vi phạm miền giá trị hợp lệ hoặc không phải số nguyên.
    # Cho phép NaN ở cột đặc trưng đi qua R3 để M03 SimpleImputer xử lý trong từng fold.
    before = len(df)
    valid = _is_whole_number(df[TARGET]) & df[TARGET].isin([0, 1])
    for col in BINARY_COLUMNS:
        series = df[col]
        valid &= series.isna() | (_is_whole_number(series) & series.isin([0, 1]))
    for col, (lo, hi) in RANGED_COLUMNS.items():
        series = df[col]
        valid &= series.isna() | (_is_whole_number(series) & series.between(lo, hi))
    df = df.loc[valid]
    report["steps"].append(
        {"rule": "R3_range_check", "rows_dropped": int(before - len(df))}
    )

    # R2: bỏ duplicate tuyệt đối (feature + target), giữ bản ghi đầu tiên.
    before = len(df)
    df = df.drop_duplicates()
    report["steps"].append(
        {"rule": "R2_deduplicate", "rows_dropped": int(before - len(df))}
    )

    # R4 (bước 2): ép int64 nếu không còn missing (bộ UCI #891 gốc = 0 missing),
    # hoặc giữ nullable Int64 cho các cột đặc trưng còn NaN để truyền an toàn vào M03.
    df = df.reset_index(drop=True)
    if df.isna().any().any():
        for col in df.columns:
            dtype = "int64" if col == TARGET or not df[col].isna().any() else "Int64"
            df[col] = df[col].astype(dtype)
    else:
        df = df.astype("int64")

    report["output_rows"] = int(len(df))
    report["label_counts"] = {
        str(int(k)): int(v) for k, v in df[TARGET].value_counts().sort_index().items()
    }
    return df, report


def main() -> int:
    raw_path, clean_path = _resolve_paths()
    raw = pd.read_csv(raw_path)
    clean_df, report = clean(raw)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, index=False)
    report["input_path"] = str(raw_path)
    report["output_path"] = str(clean_path)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
