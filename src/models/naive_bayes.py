"""M04 / Phú: Gaussian Naive Bayes — baseline, tuning ``var_smoothing``, bàn giao artifact.

Quy trình theo roadmap mục 8 trên hạ tầng M03 chính thức (contract của Hiển):
    1. Baseline ``GaussianNB()`` trong pipeline chung, chấm bằng 5-fold
       StratifiedKFold trên train 80% với đủ 6 metric.
    2. GridSearchCV trên lưới logarit của ``model__var_smoothing``, metric chọn
       là average_precision (AP) — metric chính của cả nhóm.
    3. Chấm lại cấu hình tốt nhất bằng CV cùng fold để báo cáo mean/std không
       lệch về phía grid search.
    4. Fit pipeline tốt nhất trên TOÀN BỘ train, xuất
       ``artifacts/gaussian_nb.joblib`` và ``results/metrics/gaussian_nb.json``.

Tập test được niêm phong bởi chính hạ tầng M03 (``load_test_data`` chặn truy cập
nếu thiếu ``confirm_final_evaluation=True``) — module này chỉ đọc train qua
``load_train_data``.

Chạy độc lập:
    python -m src.models.naive_bayes --mode full
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src.data_split import ROOT, load_config, load_train_data
from src.evaluation import (
    build_metrics_record,
    evaluate_cv,
    get_continuous_scores,
    save_metrics_json,
)
from src.preprocessing import build_pipeline, get_cv_splitter

MODEL_NAME = "gaussian_nb"

# Lưới logarit quanh giá trị mặc định 1e-9 của sklearn.
# var_smoothing = tỉ lệ của phương sai lớn nhất toàn bộ đặc trưng, cộng vào
# phương sai từng lớp để tránh suy biến; quét 1e-12 .. 1e0 (25 điểm) bao phủ
# từ "gần như không smoothing" tới "smoothing mạnh" (100% phương sai lớn nhất).
VAR_SMOOTHING_GRID: list[float] = np.logspace(-12, 0, 25).tolist()

# Không gian tuning T21 với tiền tố model__ theo contract pipeline của M03.
PARAM_GRID: dict[str, list[float]] = {"model__var_smoothing": VAR_SMOOTHING_GRID}


def build_baseline_pipeline(X_train: pd.DataFrame) -> Pipeline:
    """Pipeline baseline: preprocessing chung của M03 + ``GaussianNB()`` mặc định.

    ``model_type="gaussian_nb"`` → StandardScaler tắt theo contract (GaussianNB
    tự mô hình hóa phân phối từng đặc trưng theo lớp nên không nhạy thang đo).
    """
    return build_pipeline(GaussianNB(), X_train, model_type=MODEL_NAME)


def build_tuned_pipeline(
    X_train: pd.DataFrame,
    best_params: dict[str, Any],
) -> Pipeline:
    """Pipeline với tham số đã chọn; ``best_params`` giữ tiền tố ``model__``."""
    pipeline = build_baseline_pipeline(X_train)
    pipeline.set_params(**best_params)
    return pipeline


def run_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    config: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Đánh giá baseline GaussianNB mặc định bằng 5-fold StratifiedKFold trên train."""
    if config is None:
        config = load_config()
    pipeline = build_baseline_pipeline(X_train)
    result = evaluate_cv(pipeline, X_train, y_train, config=config, n_jobs=n_jobs)
    return {
        "pipeline": pipeline,
        "validation_cv": result["validation_cv"],
        "training_time_seconds": result["training_time_seconds"],
    }


def run_tuning(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    config: dict[str, Any] | None = None,
    param_grid: dict[str, list[float]] | None = None,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Tuning ``var_smoothing`` bằng GridSearchCV 5-fold, chọn theo AP (T21).

    ``refit=False`` vì pipeline cuối sẽ được dựng lại và fit riêng ở
    ``train_and_export`` — tránh fit thừa và giữ quy trình giống các model khác.
    """
    if config is None:
        config = load_config()
    primary_metric = config["training"]["primary_metric"]
    cv = get_cv_splitter(config)

    search = GridSearchCV(
        estimator=build_baseline_pipeline(X_train),
        param_grid=param_grid or PARAM_GRID,
        scoring=primary_metric,
        cv=cv,
        n_jobs=n_jobs,
        refit=False,
        return_train_score=False,
    )

    start_time = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start_time

    results_df = (
        pd.DataFrame(search.cv_results_)
        .loc[
            :,
            [
                "rank_test_score",
                "mean_test_score",
                "std_test_score",
                "mean_fit_time",
                "param_model__var_smoothing",
            ],
        ]
        .sort_values("param_model__var_smoothing")
        .reset_index(drop=True)
    )

    return {
        "best_params": dict(search.best_params_),
        "best_score": float(search.best_score_),
        "search_time_seconds": float(elapsed),
        "cv_results_df": results_df,
    }


def train_and_export(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    best_params: dict[str, Any],
    baseline_ap_mean: float | None = None,
    config: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Chấm CV cho cấu hình tốt nhất, fit pipeline cuối trên train và xuất bàn giao."""
    if config is None:
        config = load_config()
    params = dict(best_params)

    if baseline_ap_mean is None:
        baseline = run_baseline(X_train, y_train, config=config, n_jobs=n_jobs)
        baseline_ap_mean = float(baseline["validation_cv"]["average_precision_mean"])

    tuned_pipeline = build_tuned_pipeline(X_train, params)
    cv_result = evaluate_cv(tuned_pipeline, X_train, y_train, config=config, n_jobs=n_jobs)

    # Fit pipeline cuối một lần trên 100% train (không bao giờ chạm test niêm phong).
    fit_start = time.perf_counter()
    tuned_pipeline.fit(X_train, y_train)
    final_fit_seconds = time.perf_counter() - fit_start

    _, score_method = get_continuous_scores(tuned_pipeline, X_train.iloc[:5])

    artifact_rel_path = f"{config['paths']['artifacts']}/{MODEL_NAME}.joblib"
    artifact_path = ROOT / artifact_rel_path
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tuned_pipeline, artifact_path, compress=3)

    metrics_path = ROOT / config["paths"]["metrics"] / f"{MODEL_NAME}.json"
    record = build_metrics_record(
        model_name=MODEL_NAME,
        validation_cv=cv_result["validation_cv"],
        best_params=params,
        training_time_seconds=cv_result["training_time_seconds"],
        baseline_ap_mean=baseline_ap_mean,
        pipeline_path=artifact_rel_path,
        score_method=score_method,
        config=config,
    )
    save_metrics_json(record, metrics_path, config=config)

    return {
        "pipeline": tuned_pipeline,
        "record": record,
        "validation_cv": cv_result["validation_cv"],
        "cv_time_seconds": cv_result["training_time_seconds"],
        "final_fit_seconds": float(final_fit_seconds),
        "artifact_path": artifact_path,
        "metrics_path": metrics_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gaussian Naive Bayes M04 experiments.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "tune", "export", "full"],
        default="full",
        help="Chạy baseline, tuning, xuất bàn giao hoặc toàn bộ quy trình.",
    )
    args = parser.parse_args()

    cfg = load_config()
    X_tr, y_tr = load_train_data(config=cfg)
    print(f"Train: {X_tr.shape[0]:,} dong x {X_tr.shape[1]} dac trung, "
          f"ti le lop 1: {y_tr.mean():.4f}")
    print("(Test niem phong boi ha tang M03 — module chi doc train.)")

    if args.mode == "baseline":
        baseline = run_baseline(X_tr, y_tr, config=cfg)
        print(f"Baseline CV time: {baseline['training_time_seconds']:.2f}s")
        for metric, value in baseline["validation_cv"].items():
            print(f"  {metric:24s}: {value:.4f}")
    elif args.mode == "tune":
        tuning = run_tuning(X_tr, y_tr, config=cfg)
        print(f"Tuning time (25 diem x 5 fold): {tuning['search_time_seconds']:.2f}s")
        print(f"Best AP (5-fold CV): {tuning['best_score']:.4f}")
        print(f"Best params: {tuning['best_params']}")
    elif args.mode in {"export", "full"}:
        baseline = run_baseline(X_tr, y_tr, config=cfg)
        tuning = run_tuning(X_tr, y_tr, config=cfg)
        out = train_and_export(
            X_tr,
            y_tr,
            best_params=tuning["best_params"],
            baseline_ap_mean=float(baseline["validation_cv"]["average_precision_mean"]),
            config=cfg,
        )
        print(f"Baseline AP (CV mean): {baseline['validation_cv']['average_precision_mean']:.4f}")
        print(f"Best params          : {tuning['best_params']}")
        print(f"Tuned AP (CV mean)   : {out['validation_cv']['average_precision_mean']:.4f}")
        print(f"Final fit time       : {out['final_fit_seconds']:.2f}s")
        print(f"Saved pipeline       : {out['artifact_path']}")
        print(f"Saved metrics JSON   : {out['metrics_path']}")
        print(json.dumps(out["record"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

