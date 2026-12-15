"""Shared helper utilities for M04 model training, evaluation, and artifact export.

Centralizes the common CV-evaluate -> full-train-fit -> joblib-dump -> metrics.json
workflow so all four M04 model modules obey the exact same M03/M05 contract without
duplicating serialization and schema-validation boilerplate.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_split import ROOT, load_config
from src.evaluation import (
    build_metrics_record,
    evaluate_cv,
    get_continuous_scores,
    save_metrics_json,
)

DEFAULT_METRICS_ORDER: tuple[str, ...] = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
)


def _relative_or_posix(path: Path, root: Path = ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_baseline_vs_tuned_table(
    baseline_cv: dict[str, float],
    tuned_cv: dict[str, float],
    *,
    metrics_order: tuple[str, ...] = DEFAULT_METRICS_ORDER,
) -> pd.DataFrame:
    """Build a standardized baseline-vs-tuned CV comparison table for M04 reports/notebooks."""
    rows = []
    for metric in metrics_order:
        base_mean = float(baseline_cv[f"{metric}_mean"])
        tuned_mean = float(tuned_cv[f"{metric}_mean"])
        tuned_std = float(tuned_cv[f"{metric}_std"])
        rows.append(
            {
                "Metric": metric,
                "Baseline Mean": base_mean,
                "Tuned Mean": tuned_mean,
                "Tuned Std": tuned_std,
                "Delta": tuned_mean - base_mean,
            }
        )
    return pd.DataFrame(rows)


def evaluate_and_export_pipeline(
    model_name: str,
    tuned_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    best_params: dict[str, Any],
    baseline_ap_mean: float,
    config: dict[str, Any] | None = None,
    cv_n_jobs: int = 1,
    artifacts_dir: Path | None = None,
    metrics_dir: Path | None = None,
    compress: int = 3,
) -> dict[str, Any]:
    """Run 5-fold CV on tuned_pipeline, fit on 100% of X_train, and persist artifact + JSON."""
    if config is None:
        config = load_config()

    cv_result = evaluate_cv(
        tuned_pipeline, X_train, y_train, config=config, n_jobs=cv_n_jobs
    )

    # Fit the final pipeline once on 100% of X_train (never touching sealed test set).
    fit_start = time.perf_counter()
    tuned_pipeline.fit(X_train, y_train)
    final_fit_seconds = time.perf_counter() - fit_start

    _, score_method = get_continuous_scores(tuned_pipeline, X_train.iloc[:5])

    target_artifacts_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else ROOT / config["paths"]["artifacts"]
    )
    target_metrics_dir = (
        Path(metrics_dir)
        if metrics_dir is not None
        else ROOT / config["paths"]["metrics"]
    )

    artifact_path = target_artifacts_dir / f"{model_name}.joblib"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tuned_pipeline, artifact_path, compress=compress)

    metrics_path = target_metrics_dir / f"{model_name}.json"
    record = build_metrics_record(
        model_name=model_name,
        validation_cv=cv_result["validation_cv"],
        best_params=dict(best_params),
        training_time_seconds=cv_result["training_time_seconds"],
        baseline_ap_mean=float(baseline_ap_mean),
        pipeline_path=_relative_or_posix(artifact_path),
        score_method=score_method,
        n_train_samples=len(X_train),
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
