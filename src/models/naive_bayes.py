"""M04 / Phú: Gaussian Naive Bayes — baseline, tuning ``var_smoothing``, bàn giao artifact.

Quy trình (đúng thứ tự roadmap mục 8):
    1. Baseline ``GaussianNB()`` trong pipeline chung, chấm điểm bằng 5-fold CV
       trên train 80% với đủ 6 metric.
    2. GridSearchCV trên lưới logarit của ``var_smoothing``, metric chọn là
       average_precision (AP) — metric chính của cả nhóm.
    3. Chấm lại cấu hình tốt nhất bằng CV độc lập (cùng fold) để báo cáo
       mean/std không lệch về phía grid search.
    4. Fit pipeline tốt nhất trên TOÀN BỘ train, lưu ``artifacts/gaussian_nb.joblib``
       và ``results/metrics/gaussian_nb.json``.

Tuyệt đối không đụng vào tập test — test niêm phong đến M06 (Hoàng).

Chạy độc lập:
    python -m src.models.naive_bayes
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB

from src.data_split import get_train_test
from src.evaluation import build_metrics_payload, cross_validate_metrics, save_metrics
from src.preprocessing import build_pipeline, get_cv

MODEL_NAME = "gaussian_nb"
PIPELINE_PATH = Path("artifacts/gaussian_nb.joblib")
METRICS_PATH = Path("results/metrics/gaussian_nb.json")

# Lưới logarit quanh giá trị mặc định 1e-9 của sklearn.
# var_smoothing = tỉ lệ của phương sai lớn nhất toàn bộ đặc trưng, cộng vào
# phương sai từng lớp để tránh suy biến; quét 10^-12 .. 10^0 đủ bao phủ vùng
# "không smoothing" tới "smoothing mạnh".
VAR_SMOOTHING_GRID = np.logspace(-12, 0, 25)


def build_baseline_pipeline() -> object:
    """Pipeline baseline: preprocessing chung (không scale) + GaussianNB mặc định.

    GaussianNB tự mô hình hóa phân phối từng đặc trưng theo lớp nên không
    nhạy thang đo — không cần StandardScaler (roadmap mục 7.2).
    """
    return build_pipeline(GaussianNB(), scale=False)


def build_search(cv) -> GridSearchCV:
    """Dựng GridSearchCV cho var_smoothing, chọn theo average_precision."""
    param_grid = {"model__var_smoothing": VAR_SMOOTHING_GRID}
    return GridSearchCV(
        estimator=build_baseline_pipeline(),
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )


def train_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict:
    """Chạy toàn bộ thí nghiệm M04 cho GaussianNB trên tập train.

    Trả về dict chứa baseline_cv, kết quả search, tuned_cv và fitted pipeline —
    dùng chung cho cả CLI lẫn notebook để không trùng lặp logic.
    """
    cv = get_cv()

    # Bước 1: baseline mặc định (var_smoothing=1e-9).
    baseline_pipe = build_baseline_pipeline()
    baseline_cv = cross_validate_metrics(baseline_pipe, X_train, y_train, cv)

    # Bước 2: tuning var_smoothing bằng GridSearchCV trên train folds.
    search = build_search(cv)
    search.fit(X_train, y_train)
    best_params = {
        # bỏ tiền tố "model__" cho payload gọn, đúng schema bàn giao
        k.replace("model__", ""): float(v) for k, v in search.best_params_.items()
    }

    # Bước 3: chấm lại cấu hình tốt nhất bằng CV độc lập để báo cáo trung thực.
    tuned_pipe = build_baseline_pipeline()
    tuned_pipe.set_params(**search.best_params_)
    tuned_cv = cross_validate_metrics(tuned_pipe, X_train, y_train, cv)

    # Bước 4: fit cuối trên toàn bộ train và đo thời gian.
    t0 = time.perf_counter()
    tuned_pipe.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    return {
        "baseline_cv": baseline_cv,
        "search": search,
        "best_params": best_params,
        "tuned_cv": tuned_cv,
        "pipeline": tuned_pipe,
        "train_seconds": train_seconds,
    }


def export_artifacts(result: dict) -> tuple[Path, Path]:
    """Lưu fitted pipeline (.joblib) và metrics.json đúng schema bàn giao."""
    PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["pipeline"], PIPELINE_PATH)

    payload = build_metrics_payload(
        model_name=MODEL_NAME,
        baseline_cv=result["baseline_cv"],
        best_params=result["best_params"],
        tuned_cv=result["tuned_cv"],
        training_time_seconds=result["train_seconds"],
        pipeline_path=PIPELINE_PATH.as_posix(),
    )
    save_metrics(payload, METRICS_PATH)
    return PIPELINE_PATH, METRICS_PATH


def main() -> int:
    X_train, _X_test, y_train, _y_test = get_train_test()
    print(f"Train: {X_train.shape}, tỉ lệ lớp 1: {y_train.mean():.4f}")
    print("(Test giữ nguyên niêm phong, không dùng ở M04.)")

    result = train_and_evaluate(X_train, y_train)
    pipe_path, metrics_path = export_artifacts(result)

    print(f"Baseline AP (CV mean): {result['baseline_cv']['average_precision_mean']:.4f}")
    print(f"Best params: {result['best_params']}")
    print(f"Tuned AP (CV mean):    {result['tuned_cv']['average_precision_mean']:.4f}")
    print(f"Đã lưu: {pipe_path} và {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

