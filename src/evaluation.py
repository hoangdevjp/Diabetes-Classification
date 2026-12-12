"""M03: định nghĩa metric dùng chung và schema metrics.json thống nhất.

Bộ chỉ số (positive label = 1, theo Project Convention):
    accuracy, precision, recall, f1 — tính trên nhãn dự đoán 0/1 (ngưỡng 0.5);
    roc_auc, average_precision — tính trên điểm liên tục (predict_proba /
    decision_function), KHÔNG dùng nhãn đã ngưỡng hóa.
Metric chính để chọn hyperparameter: average_precision (dữ liệu mất cân bằng).

Schema ``metrics.json`` bàn giao M04 -> M05 (roadmap mục 7.3): xem
``build_metrics_payload``. Tập test chỉ đánh giá một lần ở M06 — module này
không cung cấp hàm chấm điểm test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

# Tên metric -> scorer sklearn. precision/recall/f1 mặc định pos_label=1.
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}

METRIC_NAMES = list(SCORING)


def cross_validate_metrics(
    pipeline: Pipeline,
    X,
    y,
    cv,
    n_jobs: int = -1,
) -> dict:
    """Chạy cross-validation và trả về mean/std của 6 metric trên các fold.

    Chỉ gọi trên tập TRAIN. Trả về dict dạng ``{metric_mean, metric_std}``;
    mỗi giá trị là float (đã chuyển từ numpy để ghi được JSON).
    """
    results = cross_validate(
        pipeline, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs, return_train_score=False
    )
    out = {}
    for name in SCORING:
        scores = results[f"test_{name}"]
        out[f"{name}_mean"] = float(np.mean(scores))
        out[f"{name}_std"] = float(np.std(scores))
    out["fold_scores"] = {
        name: [float(v) for v in results[f"test_{name}"]] for name in SCORING
    }
    return out


def build_metrics_payload(
    model_name: str,
    baseline_cv: dict,
    best_params: dict,
    tuned_cv: dict,
    training_time_seconds: float,
    pipeline_path: str,
    dataset_version: str = "uci891_binary_imbalanced",
) -> dict:
    """Lắp payload metrics.json đúng schema thống nhất (roadmap mục 7.3).

    ``baseline_cv``/``tuned_cv`` là output của ``cross_validate_metrics``
    (khóa ``fold_scores`` được lược bỏ khỏi phần validation_cv chính, giữ ở
    khóa riêng để truy vết độ ổn định từng fold).
    """
    validation_cv = {
        k: v for k, v in tuned_cv.items() if k.endswith(("_mean", "_std"))
    }
    baseline_metrics = {
        k: v for k, v in baseline_cv.items() if k.endswith(("_mean", "_std"))
    }
    return {
        "model_name": model_name,
        "dataset_version": dataset_version,
        "target_column": "Diabetes_binary",
        "positive_label": 1,
        "train_test_split": {"test_size": 0.2, "stratify": True, "random_state": 42},
        "cv": {
            "strategy": "StratifiedKFold",
            "folds": 5,
            "shuffle": True,
            "random_state": 42,
        },
        "selection_metric": "average_precision",
        "baseline": baseline_metrics,
        "best_params": best_params,
        "validation_cv": validation_cv,
        "fold_scores": tuned_cv.get("fold_scores", {}),
        "training_time_seconds": float(training_time_seconds),
        "pipeline_path": pipeline_path,
    }


def save_metrics(payload: dict, path: str | Path) -> Path:
    """Ghi payload ra file JSON UTF-8, tạo thư mục cha nếu thiếu."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path

