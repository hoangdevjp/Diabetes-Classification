"""M03: chia dữ liệu train/test phân tầng 80/20, seed 42 — một split duy nhất cho cả nhóm.

Quy ước (Project Convention, mục 5 roadmap):
    - test_size = 0.2, stratify theo nhãn y, random_state = 42.
    - Tập test niêm phong đến M06; M04 chỉ dùng train với StratifiedKFold 5 fold.
    - Chỉ số (index) của hai tập được lưu tại ``data/splits/`` để mọi thành viên
      tái sử dụng đúng cùng một split thay vì tự chia lại.

Cách dùng:
    from src.data_split import get_train_test
    X_train, X_test, y_train, y_test = get_train_test()

Lưu ý: ``diabetes_clean.csv`` có RangeIndex liên tục (đã reset ở M02), nên giá
trị index là định danh ổn định của từng dòng trong file sạch.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

CONFIG_PATH = Path("configs/experiment.yaml")
SPLITS_DIR = Path("data/splits")


def load_config(config_path: str | Path = CONFIG_PATH) -> dict:
    """Đọc cấu hình thí nghiệm chung từ file YAML."""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_clean_data(config: dict) -> pd.DataFrame:
    """Đọc dữ liệu sạch đầu ra của M02 và kiểm tra schema tối thiểu."""
    path = Path(config["paths"]["processed"]) / "diabetes_clean.csv"
    df = pd.read_csv(path)
    target = config["dataset"]["target_column"]
    if target not in df.columns:
        raise ValueError(f"Thiếu cột nhãn '{target}' trong {path}")
    missing = [c for c in config["dataset"]["feature_columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột đặc trưng trong {path}: {missing}")
    return df


def split_train_test(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia dataframe thành train/test có phân tầng theo cột nhãn.

    Trả về (train_df, test_df) giữ nguyên index gốc để truy xuất bản ghi.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target],
        random_state=random_state,
    )
    return train_df, test_df


def save_split_indices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    splits_dir: str | Path = SPLITS_DIR,
) -> None:
    """Lưu index của train/test ra CSV để các thành viên dùng chung một split."""
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    pd.Series(train_df.index, name="index").to_csv(
        splits_dir / "train_indices.csv", index=False
    )
    pd.Series(test_df.index, name="index").to_csv(
        splits_dir / "test_indices.csv", index=False
    )


def load_split_indices(splits_dir: str | Path = SPLITS_DIR) -> tuple[pd.Index, pd.Index] | None:
    """Đọc lại index train/test đã lưu; trả về None nếu chưa tồn tại."""
    splits_dir = Path(splits_dir)
    train_path = splits_dir / "train_indices.csv"
    test_path = splits_dir / "test_indices.csv"
    if not train_path.exists() or not test_path.exists():
        return None
    train_idx = pd.Index(pd.read_csv(train_path)["index"])
    test_idx = pd.Index(pd.read_csv(test_path)["index"])
    return train_idx, test_idx


def get_train_test(
    config_path: str | Path = CONFIG_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """API chính của M03: trả về X_train, X_test, y_train, y_test.

    - Lần đầu: chia split phân tầng theo cấu hình và lưu index vào ``data/splits/``.
    - Các lần sau: tái sử dụng đúng index đã lưu để toàn nhóm nhất quán.
    - Tập test chỉ được mở ở M06; mọi tuning ở M04 chỉ dùng phần train.
    """
    config = load_config(config_path)
    target = config["dataset"]["target_column"]
    features = config["dataset"]["feature_columns"]
    df = load_clean_data(config)

    saved = load_split_indices()
    if saved is not None:
        train_idx, test_idx = saved
        train_df, test_df = df.loc[train_idx], df.loc[test_idx]
    else:
        train_df, test_df = split_train_test(
            df,
            target=target,
            test_size=float(config["split"]["test_size"]),
            random_state=int(config["split"]["random_state"]),
        )
        save_split_indices(train_df, test_df)

    X_train = train_df[features]
    X_test = test_df[features]
    y_train = train_df[target]
    y_test = test_df[target]
    return X_train, X_test, y_train, y_test

