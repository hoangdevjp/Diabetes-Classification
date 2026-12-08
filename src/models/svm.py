"""M04 / Hung: Linear/RBF SVM experiments, CV tuning and pipeline export.

Decisions:
  - Linear SVM  : LinearSVC  (decision_function, faster on 183k rows)
  - RBF SVM     : SVC(kernel='rbf', probability=False)  (decision_function)
  - class_weight: 'balanced' as baseline (positive_rate ~15.3%)
  - GridSearchCV: AP as scoring; 10 points Linear, 9 points RBF
  - Artifacts   : artifacts/linear_svm.joblib, artifacts/rbf_svm.joblib
  - Metrics     : results/metrics/linear_svm.json, results/metrics/rbf_svm.json
  - Pipeline key: ("preprocessor", "model")  — grid prefix: model__<param>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC

from src.data_split import load_config, load_train_data
from src.evaluation import (
    SCORING_METRICS,
    build_metrics_record,
    evaluate_cv,
    get_continuous_scores,
    save_metrics_json,
    validate_metrics_record,
)
from src.preprocessing import build_pipeline, get_cv_splitter

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

LINEAR_SVM_DEFAULTS: dict[str, Any] = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 5000,
    "random_state": 42,
    "dual": "auto",   # sklearn >= 1.3: auto selects dual/primal based on n_samples vs n_features
}

RBF_SVM_DEFAULTS: dict[str, Any] = {
    "C": 1.0,
    "gamma": "scale",
    "class_weight": "balanced",
    "cache_size": 200.0,
    "random_state": 42,
}

# GridSearch spaces — tuning on train folds only via GridSearchCV
LINEAR_PARAM_GRID: dict[str, list[Any]] = {
    "model__C": [0.001, 0.01, 0.1, 1, 10],
    "model__class_weight": ["balanced", None],
}

RBF_PARAM_GRID: dict[str, list[Any]] = {
    "model__C": [0.1, 1, 10],
    "model__gamma": ["scale", "auto", 0.01],
    "model__class_weight": ["balanced", None],
}


# ---------------------------------------------------------------------------
# Pipeline builders
# ---------------------------------------------------------------------------


def build_linear_svm_pipeline(
    X: pd.DataFrame,
    *,
    C: float = LINEAR_SVM_DEFAULTS["C"],
    class_weight: Any = LINEAR_SVM_DEFAULTS["class_weight"],
    max_iter: int = LINEAR_SVM_DEFAULTS["max_iter"],
    random_state: int = LINEAR_SVM_DEFAULTS["random_state"],
    dual: Any = LINEAR_SVM_DEFAULTS["dual"],
) -> Pipeline:
    """Return an unfitted sklearn Pipeline: StandardScaler → LinearSVC.

    model_type='linear_svm' ensures StandardScaler is applied (required for SVM).
    Pipeline step names: ('preprocessor', 'model') — grid prefix: model__<param>.
    """
    estimator = LinearSVC(
        C=C,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=random_state,
        dual=dual,
    )
    return build_pipeline(estimator, X, model_type="linear_svm")


def make_stratified_subsample(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_samples: int = 30000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return a stratified subsample of (X, y) for fast kernel hyperparameter tuning."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")
    if n_samples >= len(X):
        return X.copy(), y.copy()
    X_sub, _, y_sub, _ = train_test_split(
        X,
        y,
        train_size=n_samples,
        stratify=y,
        random_state=random_state,
    )
    return X_sub, y_sub


def build_rbf_svm_pipeline(
    X: pd.DataFrame,
    *,
    C: float = RBF_SVM_DEFAULTS["C"],
    gamma: Any = RBF_SVM_DEFAULTS["gamma"],
    class_weight: Any = RBF_SVM_DEFAULTS["class_weight"],
    cache_size: float = RBF_SVM_DEFAULTS["cache_size"],
    random_state: int = RBF_SVM_DEFAULTS["random_state"],
) -> Pipeline:
    """Return an unfitted sklearn Pipeline: StandardScaler → SVC(kernel='rbf').

    probability=False for speed (uses decision_function, consistent with LinearSVC).
    model_type='rbf_svm' ensures StandardScaler is applied.
    """
    estimator = SVC(
        kernel="rbf",
        C=C,
        gamma=gamma,
        class_weight=class_weight,
        cache_size=cache_size,
        random_state=random_state,
        probability=False,
    )
    return build_pipeline(estimator, X, model_type="rbf_svm")


# ---------------------------------------------------------------------------
# Baseline CV (before tuning)
# ---------------------------------------------------------------------------


def run_baseline_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    config: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run 5-fold StratifiedKFold CV on the baseline pipeline and return summary dict.

    Returns the dict produced by evaluate_cv():
        {"validation_cv": {metric_mean, metric_std, ...}, "training_time_seconds": float}
    """
    if config is None:
        config = load_config()
    return evaluate_cv(pipeline, X_train, y_train, config=config, n_jobs=n_jobs)


def evaluate_cv_with_oof(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    config: dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run 5-fold CV, aggregate mean/std (ddof=0) metrics, and collect OOF scores."""
    if config is None:
        config = load_config()
    cv = get_cv_splitter(config)

    start_time = time.perf_counter()
    cv_out = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING_METRICS,
        return_train_score=False,
        return_estimator=True,
        n_jobs=n_jobs,
    )
    elapsed = time.perf_counter() - start_time

    summary: dict[str, float] = {}
    for metric_name in SCORING_METRICS:
        scores = np.asarray(cv_out[f"test_{metric_name}"], dtype=float)
        summary[f"{metric_name}_mean"] = float(np.mean(scores))
        summary[f"{metric_name}_std"] = float(np.std(scores, ddof=0))

    oof_scores = np.empty(len(X_train), dtype=float)
    score_method = "decision_function"
    for (_, val_idx), est in zip(cv.split(X_train, y_train), cv_out["estimator"]):
        fold_scores, score_method = get_continuous_scores(est, X_train.iloc[val_idx])
        oof_scores[val_idx] = fold_scores

    return {
        "validation_cv": summary,
        "training_time_seconds": float(elapsed),
        "oof_scores": oof_scores,
        "score_method": score_method,
    }


def build_comparison_table(
    baseline_cv: dict[str, float],
    tuned_cv: dict[str, float],
    *,
    metrics_order: tuple[str, ...] = (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    ),
) -> pd.DataFrame:
    """Build a baseline-vs-tuned CV comparison table matching the shared M04 format."""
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


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------


def run_grid_search(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict[str, list[Any]],
    *,
    config: dict[str, Any] | None = None,
    n_jobs: int = -1,
    verbose: int = 1,
) -> GridSearchCV:
    """Run GridSearchCV with 5-fold StratifiedKFold and scoring='average_precision'.

    Returns a *fitted* GridSearchCV object (best_estimator_ accessible via .best_estimator_).
    All fitting happens strictly on X_train; no test data is involved.
    """
    from src.preprocessing import get_cv_splitter  # avoid circular at module level

    if config is None:
        config = load_config()
    cv = get_cv_splitter(config)
    gs = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        refit=True,
        n_jobs=n_jobs,
        verbose=verbose,
        return_train_score=False,
    )
    start = time.perf_counter()
    gs.fit(X_train, y_train)
    gs.search_time_seconds_ = time.perf_counter() - start  # type: ignore[attr-defined]
    return gs


# ---------------------------------------------------------------------------
# Save and load helpers
# ---------------------------------------------------------------------------


def save_pipeline(pipeline: Pipeline, path: str | Path) -> Path:
    """Persist a fitted pipeline to disk using joblib and return the saved path."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, dest)
    return dest


def load_pipeline(path: str | Path) -> Pipeline:
    """Load a previously saved pipeline from disk."""
    return joblib.load(Path(path))


# ---------------------------------------------------------------------------
# High-level experiment runner (optional — used by notebook)
# ---------------------------------------------------------------------------


def run_svm_experiment(
    model_name: str,
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    tuning_X: pd.DataFrame | None = None,
    tuning_y: pd.Series | None = None,
    config: dict[str, Any] | None = None,
    artifacts_dir: Path | None = None,
    metrics_dir: Path | None = None,
    n_jobs: int = -1,
    verbose: int = 1,
) -> dict[str, Any]:
    """End-to-end experiment: baseline CV → GridSearch → full-train CV & save artifacts.

    When tuning_X/tuning_y are provided (e.g., stratified subsample for RBF SVM),
    GridSearchCV runs on that subset while baseline CV, final 5-fold CV, and final
    pipeline refit still run on full X_train/y_train.
    """
    if config is None:
        config = load_config()
    if (tuning_X is None) != (tuning_y is None):
        raise ValueError("tuning_X and tuning_y must either both be provided or both be None.")

    # Resolve output paths from config
    _root = Path(__file__).resolve().parents[2]
    if artifacts_dir is None:
        artifacts_dir = _root / config["paths"]["artifacts"]
    if metrics_dir is None:
        metrics_dir = _root / config["paths"]["metrics"]

    artifact_path = artifacts_dir / f"{model_name}.joblib"
    metrics_path = metrics_dir / f"{model_name}.json"

    # --- Step 1: Baseline CV ---
    print(f"\n{'='*60}")
    print(f"[{model_name}] Step 1/3 — Baseline 5-fold CV")
    print("="*60)
    baseline_cv = run_baseline_cv(pipeline, X_train, y_train, config=config, n_jobs=n_jobs)
    baseline_ap = baseline_cv["validation_cv"]["average_precision_mean"]
    print(f"  Baseline AP (mean): {baseline_ap:.4f}")

    # --- Step 2: GridSearchCV tuning ---
    grid_X = X_train if tuning_X is None else tuning_X
    grid_y = y_train if tuning_y is None else tuning_y
    print(f"\n[{model_name}] Step 2/3 — GridSearchCV hyperparameter tuning (n={len(grid_X):,})")
    print(f"  Grid: {param_grid}")
    gs = run_grid_search(
        pipeline, grid_X, grid_y, param_grid,
        config=config, n_jobs=n_jobs, verbose=verbose,
    )
    best_ap = gs.best_score_
    best_params = gs.best_params_
    search_time = gs.search_time_seconds_
    print(f"  Best AP (CV): {best_ap:.4f}")
    print(f"  Best params: {best_params}")
    print(f"  Search time: {search_time:.1f}s")

    # Refit best estimator on full X_train if tuning ran on a subsample
    if tuning_X is not None:
        best_pipeline = clone(gs.best_estimator_)
        best_pipeline.fit(X_train, y_train)
    else:
        best_pipeline = gs.best_estimator_

    # --- Step 3: Evaluate best pipeline with full 6-metric CV ---
    print(f"\n[{model_name}] Step 3/3 — Evaluate best pipeline (full metrics CV)")
    best_pipeline_cv = run_baseline_cv(
        best_pipeline, X_train, y_train, config=config, n_jobs=n_jobs
    )
    val_cv = best_pipeline_cv["validation_cv"]
    training_time = best_pipeline_cv["training_time_seconds"]

    # Save fitted best pipeline
    save_pipeline(best_pipeline, artifact_path)
    print(f"  Pipeline saved → {artifact_path}")

    # Build and save metrics record
    inner_model = best_pipeline.named_steps["model"]
    score_method = (
        "predict_proba" if hasattr(inner_model, "predict_proba")
        and callable(inner_model.predict_proba)
        else "decision_function"
    )

    try:
        rel_pipeline_path = artifact_path.resolve().relative_to(_root.resolve()).as_posix()
    except ValueError:
        rel_pipeline_path = artifact_path.as_posix()

    metrics_record = build_metrics_record(
        model_name=model_name,
        validation_cv=val_cv,
        best_params=best_params,
        training_time_seconds=training_time,
        baseline_ap_mean=baseline_ap,
        pipeline_path=rel_pipeline_path,
        score_method=score_method,
        config=config,
    )
    saved_metrics = save_metrics_json(metrics_record, metrics_path, config=config)
    print(f"  Metrics saved → {saved_metrics}")

    return {
        "baseline_cv": baseline_cv,
        "gs": gs,
        "best_pipeline": best_pipeline,
        "metrics_record": metrics_record,
        "artifact_path": artifact_path,
        "metrics_path": metrics_path,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for M04 Linear/RBF SVM experiments and artifact validation."""
    parser = argparse.ArgumentParser(description="M04 Linear & RBF SVM experiments.")
    parser.add_argument(
        "--mode",
        choices=["linear", "rbf", "full", "validate"],
        default="full",
        help="Run linear SVM, RBF SVM, both, or validate saved artifacts/metrics.",
    )
    parser.add_argument(
        "--rbf-tune-samples",
        type=int,
        default=30000,
        help="Stratified subsample size for auxiliary RBF SVM experiment (default: 30000).",
    )
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel jobs for CV/GridSearch.")
    args = parser.parse_args(argv)

    config = load_config()
    X_train, y_train = load_train_data(config=config)

    if args.mode in {"linear", "full"}:
        run_svm_experiment(
            model_name="linear_svm",
            pipeline=build_linear_svm_pipeline(X_train),
            param_grid=LINEAR_PARAM_GRID,
            X_train=X_train,
            y_train=y_train,
            config=config,
            n_jobs=args.n_jobs,
        )

    if args.mode in {"rbf", "full"}:
        rbf_jobs = 5 if args.n_jobs == -1 else args.n_jobs
        X_rbf, y_rbf = make_stratified_subsample(
            X_train,
            y_train,
            n_samples=args.rbf_tune_samples,
            random_state=config["split"]["random_state"],
        )
        run_svm_experiment(
            model_name="rbf_svm",
            pipeline=build_rbf_svm_pipeline(X_rbf, cache_size=400.0),
            param_grid=RBF_PARAM_GRID,
            X_train=X_rbf,
            y_train=y_rbf,
            config=config,
            n_jobs=rbf_jobs,
        )

    if args.mode == "validate":
        metrics_dir = ROOT / config["paths"]["metrics"]
        artifacts_dir = ROOT / config["paths"]["artifacts"]
        sample = X_train.iloc[:5]
        for model_name in ("linear_svm", "rbf_svm"):
            metrics_path = metrics_dir / f"{model_name}.json"
            artifact_path = artifacts_dir / f"{model_name}.joblib"
            record = json.loads(metrics_path.read_text(encoding="utf-8"))
            validate_metrics_record(record, config=config)
            pipe = load_pipeline(artifact_path)
            preds = pipe.predict(sample)
            scores = pipe.decision_function(sample)
            print(f"[OK] {model_name}: pred={preds.tolist()}, score_shape={scores.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

