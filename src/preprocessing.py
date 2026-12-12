"""M03: API preprocessing chung trước khi huấn luyện mô hình.

Nguyên tắc chống rò rỉ dữ liệu (roadmap mục 7.2):
    - Mọi bước có ``fit`` (imputation, scaling) phải nằm TRONG sklearn Pipeline
      và chỉ học tham số trên training fold của từng vòng cross-validation.
    - Không fit trên test hay validation fold.

Quyết định cho bộ dữ liệu này (21 đặc trưng numeric: nhị phân/ordinal/BMI):
    - Encoding: không cần — mọi cột đã là mã số nguyên từ M02.
    - Imputation: ``SimpleImputer(strategy="median")`` đặt trong pipeline như
      lớp phòng thủ (dữ liệu sạch hiện có 0 ô thiếu, xem data_dictionary).
    - Scaling: tùy mô hình — KNN/SVM bật ``scale=True``; GaussianNB/RF không cần.

Cách dùng:
    from src.preprocessing import get_cv, build_pipeline
    pipe = build_pipeline(GaussianNB(), scale=False)
    cv = get_cv()
"""

from __future__ import annotations

from pathlib import Path

import yaml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CONFIG_PATH = Path("configs/experiment.yaml")


def get_cv(config_path: str | Path = CONFIG_PATH) -> StratifiedKFold:
    """Trả về StratifiedKFold 5 fold (shuffle, seed 42) dùng chung cho mọi mô hình.

    CV này chỉ áp dụng trên tập train 80%; tuyệt đối không chạy trên test.
    """
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["cv"]
    if cfg["strategy"] != "StratifiedKFold":
        raise ValueError(f"Chiến lược CV không hỗ trợ: {cfg['strategy']}")
    return StratifiedKFold(
        n_splits=int(cfg["n_splits"]),
        shuffle=bool(cfg["shuffle"]),
        random_state=int(cfg["random_state"]),
    )


def build_preprocessor(scale: bool = False) -> list[tuple[str, object]]:
    """Trả về danh sách các bước tiền xử lý (chưa gồm estimator).

    ``scale=True`` thêm StandardScaler — bắt buộc với mô hình nhạy thang đo
    (KNN, SVM); không cần cho GaussianNB/RandomForest.
    """
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return steps


def build_pipeline(estimator: object, scale: bool = False) -> Pipeline:
    """Dựng sklearn Pipeline hoàn chỉnh: tiền xử lý + estimator.

    Estimator luôn đặt tên bước là ``model`` để tham chiếu hyperparameter
    thống nhất theo kiểu ``model__<tên tham số>`` trong GridSearchCV.
    """
    steps = build_preprocessor(scale=scale)
    steps.append(("model", estimator))
    return Pipeline(steps)

