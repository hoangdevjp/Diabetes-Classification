"""M04 / Hien: KNN baseline, CV tuning and fitted-pipeline export."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.data_split import ROOT, load_config, load_train_data
from src.evaluation import (
    build_metrics_record,
    evaluate_cv,
    get_continuous_scores,
    save_metrics_json,
)
from src.preprocessing import build_pipeline, get_cv_splitter

MODEL_NAME = "knn"

# Search space for T22: 3 required KNN hyperparameters with `model__` prefix
# matching the M03 pipeline step name ("model").
PARAM_GRID: dict[str, list[Any]] = {
    "model__n_neighbors": [15, 31, 51, 81, 121],
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan"],
}

# Best configuration discovered by GridSearchCV on 5-fold CV (20 candidates x 5 folds).
BEST_PARAMS: dict[str, Any] = {
    "model__metric": "manhattan",
    "model__n_neighbors": 121,
    "model__weights": "uniform",
}


def build_baseline_pipeline(
    X_train: pd.DataFrame,
    *,
    n_jobs: int = -1,
) -> Pipeline:
    """Build the default KNeighborsClassifier wrapped in the shared M03 pipeline."""
    # Use exact brute-force search with multi-threading (n_jobs=-1) because 21-D
    # tree structures degrade at n=183k and ignore n_jobs during queries.
    estimator = KNeighborsClassifier(
        algorithm="brute",
        n_jobs=n_jobs,
    )
    return build_pipeline(estimator, X_train, model_type=MODEL_NAME)


def build_tuned_pipeline(
    X_train: pd.DataFrame,
    best_params: dict[str, Any] | None = None,
    *,
    n_jobs: int = -1,
) -> Pipeline:
    """Build the tuned KNN pipeline by applying best_params onto the M03 pipeline."""
    pipeline = build_baseline_pipeline(X_train, n_jobs=n_jobs)
    params = best_params if best_params is not None else BEST_PARAMS
    pipeline.set_params(**params)
    return pipeline


def run_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    config: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Evaluate the default KNN baseline with 5-fold StratifiedKFold CV."""
    if config is None:
        config = load_config()
    pipeline = build_baseline_pipeline(X_train, n_jobs=n_jobs)
    # Parallelism lives inside KNeighborsClassifier (n_jobs=-1), so outer CV uses n_jobs=1.
    result = evaluate_cv(pipeline, X_train, y_train, config=config, n_jobs=1)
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
    param_grid: dict[str, list[Any]] | None = None,
    n_jobs: int = -1,
    save_cv_results: bool = True,
) -> dict[str, Any]:
    """Tune n_neighbors, weights, and metric via 5-fold StratifiedKFold GridSearchCV."""
    if config is None:
        config = load_config()
    primary_metric = config["training"]["primary_metric"]
    cv = get_cv_splitter(config)

    base_pipeline = build_baseline_pipeline(X_train, n_jobs=n_jobs)
    search_space = param_grid or PARAM_GRID

    search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=search_space,
        scoring=primary_metric,
        cv=cv,
        n_jobs=1,
        refit=False,
        return_train_score=False,
        verbose=1,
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
                "mean_score_time",
                "param_model__n_neighbors",
                "param_model__weights",
                "param_model__metric",
            ],
        ]
        .sort_values("rank_test_score")
        .reset_index(drop=True)
    )

    if save_cv_results:
        cv_csv_path = ROOT / config["paths"]["artifacts"] / "knn_cv_results.csv"
        cv_csv_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(cv_csv_path, index=False)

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
    best_params: dict[str, Any] | None = None,
    baseline_ap_mean: float | None = None,
    config: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Evaluate tuned KNN on 5-fold CV, fit final pipeline on X_train, and export artifacts."""
    if config is None:
        config = load_config()
    params = dict(best_params if best_params is not None else BEST_PARAMS)

    if baseline_ap_mean is None:
        baseline = run_baseline(X_train, y_train, config=config, n_jobs=n_jobs)
        baseline_ap_mean = float(baseline["validation_cv"]["average_precision_mean"])

    tuned_pipeline = build_tuned_pipeline(X_train, best_params=params, n_jobs=n_jobs)
    cv_result = evaluate_cv(tuned_pipeline, X_train, y_train, config=config, n_jobs=1)

    # Fit the final pipeline once on 100% of X_train (never touching sealed test set).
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
    parser = argparse.ArgumentParser(description="KNN M04 experiments.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "tune", "export", "full"],
        default="export",
        help="Run baseline, hyperparameter tuning, final export, or full pipeline.",
    )
    args = parser.parse_args()

    cfg = load_config()
    X_tr, y_tr = load_train_data(config=cfg)

    if args.mode == "baseline":
        baseline = run_baseline(X_tr, y_tr, config=cfg)
        print(f"Baseline training time (5-fold CV): {baseline['training_time_seconds']:.2f}s")
        for metric, value in baseline["validation_cv"].items():
            print(f"  {metric:24s}: {value:.4f}")
    elif args.mode == "tune":
        tuning = run_tuning(X_tr, y_tr, config=cfg)
        n_cand = len(tuning["cv_results_df"])
        print(f"Tuning time ({n_cand} candidates x 5 folds): {tuning['search_time_seconds']:.2f}s")
        print(f"Best AP (5-fold CV): {tuning['best_score']:.4f}")
        print(f"Best params: {tuning['best_params']}")
        print("\nTop 10 candidates:")
        print(tuning["cv_results_df"].head(10).to_string(index=False))
    elif args.mode == "export":
        out = train_and_export(X_tr, y_tr, config=cfg)
        print(f"Tuned 5-fold CV time : {out['cv_time_seconds']:.2f}s")
        print(f"Final fit time       : {out['final_fit_seconds']:.2f}s")
        print(f"Saved pipeline       : {out['artifact_path']}")
        print(f"Saved metrics JSON   : {out['metrics_path']}")
        print("\nMetrics record:")
        print(json.dumps(out["record"], indent=2, ensure_ascii=False))
    elif args.mode == "full":
        baseline = run_baseline(X_tr, y_tr, config=cfg)
        print(f"Baseline AP (5-fold CV): {baseline['validation_cv']['average_precision_mean']:.4f} ({baseline['training_time_seconds']:.2f}s)")
        tuning = run_tuning(X_tr, y_tr, config=cfg)
        print(f"Tuning time: {tuning['search_time_seconds']:.2f}s | Best AP: {tuning['best_score']:.4f}")
        print(f"Best params: {tuning['best_params']}")
        print(tuning["cv_results_df"].head(10).to_string(index=False))
        out = train_and_export(
            X_tr,
            y_tr,
            best_params=tuning["best_params"],
            baseline_ap_mean=baseline["validation_cv"]["average_precision_mean"],
            config=cfg,
        )
        print(f"Saved pipeline       : {out['artifact_path']}")
        print(f"Saved metrics JSON   : {out['metrics_path']}")
        print(json.dumps(out["record"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
