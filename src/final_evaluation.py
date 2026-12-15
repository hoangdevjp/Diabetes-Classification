"""T35/T36. Score the locked pipeline once, then derive figures and error summaries."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix,
)

from src.data_split import hash_split_indices, load_test_data, sha256_file
from src.evaluation import (
    bootstrap_metric_cis,
    compute_classification_metrics,
    compute_extended_metrics,
    get_continuous_scores,
)
from src.final_model import ARTIFACTS, FINAL, LOCK, METADATA, MODEL, exclusive_run, read_json, write_json

TEST_RESULTS = FINAL / "test"
SCORES = ARTIFACTS / ".m06_test_scores.npz"
SUPPLEMENTARY = TEST_RESULTS / "supplementary_metrics.json"


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def snapshot_scores(decision, lock_sha):
    """Keep local scores for interrupted exports; a retry need not open the test CSV again."""
    if SCORES.exists():
        with np.load(SCORES, allow_pickle=False) as saved:
            if saved["lock_sha256"].item() != lock_sha:
                raise ValueError("Cached test predictions belong to a different decision.")
            return {key: saved[key] for key in saved.files}

    meta = read_json(METADATA)
    if (meta["lock_sha256"] != lock_sha or meta["model_sha256"] != sha256_file(MODEL)
            or meta["decision_threshold"] != decision["decision_threshold"]):
        raise ValueError("Fitted artifact does not match the validation decision. Run the fit stage.")
    pipeline = joblib.load(MODEL)
    X, y = load_test_data(confirm_final_evaluation=True)
    if (len(y) != decision["n_test"] or hash_split_indices(X.index) != decision["test_indices_sha256"]
            or list(X.columns) != decision["feature_columns"]):
        raise ValueError("Held-out split does not match the validation decision.")
    scores, method = get_continuous_scores(pipeline, X)
    if method != "predict_proba" or not np.isfinite(scores).all():
        raise ValueError("Expected finite Random Forest probabilities.")
    snapshot = dict(y=y.to_numpy(), score=scores, bmi=X["BMI"].to_numpy(),
                    high_bp=X["HighBP"].to_numpy(), age=X["Age"].to_numpy(),
                    lock_sha256=lock_sha, model_sha256=meta["model_sha256"])
    with TemporaryDirectory(dir=ARTIFACTS) as tmp:
        staged = Path(tmp) / SCORES.name
        np.savez_compressed(staged, **snapshot)
        staged.replace(SCORES)
    return snapshot


def export_test_results(data, decision, output):
    y, scores = data["y"], data["score"]
    threshold = decision["decision_threshold"]
    predicted = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = map(int, matrix.ravel())
    metrics = compute_classification_metrics(y, predicted, scores)
    write_json(output / "metrics.json", {
        "model_name": decision["model_name"], "decision_threshold": threshold,
        "lock_sha256": str(data["lock_sha256"]), "model_sha256": str(data["model_sha256"]),
        "n_test": len(y), "metrics": metrics, "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "false_positive_rate": _safe_rate(fp, tn + fp), "false_negative_rate": _safe_rate(fn, tp + fn),
    })
    # Compare mistakes with correctly classified records of the same true class.
    groups = []
    for name, truth, label in [("FP", 0, 1), ("TN", 0, 0), ("FN", 1, 0), ("TP", 1, 1)]:
        rows = (y == truth) & (predicted == label)
        summary = {"group": name, "true_label": truth, "predicted_label": label, "n": int(rows.sum())}
        if rows.any():
            summary.update(median_score=float(np.median(scores[rows])),
                           median_bmi=float(np.median(data["bmi"][rows])),
                           high_bp_rate=float(data["high_bp"][rows].mean()),
                           age_55_plus_rate=float((data["age"][rows] >= 8).mean()))
        groups.append(summary)
    pd.DataFrame(groups).to_csv(output / "error_analysis.csv", index=False)

    fig = Figure(figsize=(13, 4), layout="constrained")
    cm_ax, roc_ax, pr_ax = fig.subplots(1, 3)
    ConfusionMatrixDisplay(
        matrix, display_labels=["No Diabetes (0)", "Diabetes (1)"]
    ).plot(ax=cm_ax, colorbar=False, cmap="Blues", values_format="d")
    cm_ax.set_title(f"Test confusion matrix · cutoff {threshold:.4f}")
    RocCurveDisplay.from_predictions(y, scores, ax=roc_ax, name="Random Forest", plot_chance_level=True)
    roc_ax.set_title("Test ROC")
    PrecisionRecallDisplay.from_predictions(y, scores, ax=pr_ax, name="Random Forest", plot_chance_level=True)
    pr_ax.set_title("Test precision–recall")
    fig.savefig(output / "test_figures.png", dpi=160)


def export_supplementary_metrics(
    *, n_resamples: int = 1000, random_state: int = 42, recompute: bool = False
) -> dict:
    """Read committed supplementary M06 metrics, or recompute them from local cached test scores.

    Never opens data/splits/test.csv and never modifies results/final/test/metrics.json.
    """
    decision = read_json(LOCK)
    lock_sha = sha256_file(LOCK)

    if not recompute and SUPPLEMENTARY.exists():
        saved_supp = read_json(SUPPLEMENTARY)
        if saved_supp.get("lock_sha256") != lock_sha:
            raise ValueError("The existing supplementary metrics belong to a different decision.")
        return saved_supp

    if not SCORES.exists():
        raise FileNotFoundError(
            f"Cached test scores not found: {SCORES}. "
            "This local cache is generated only during the initial M06 test run (artifacts/ is gitignored). "
            "Run `python -m src.final_evaluation --supplementary` without `--recompute` to read the committed JSON."
        )
    with np.load(SCORES, allow_pickle=False) as saved:
        if saved["lock_sha256"].item() != lock_sha:
            raise ValueError("Cached test predictions belong to a different decision.")
        y = saved["y"]
        scores = saved["score"]
        model_sha = str(saved["model_sha256"].item())

    threshold = float(decision["decision_threshold"])
    predicted = (scores >= threshold).astype(int)
    extended = compute_extended_metrics(y, predicted, scores)
    bootstrap_95 = bootstrap_metric_cis(
        y, scores, threshold, n_resamples=n_resamples, confidence=0.95, random_state=random_state
    )

    complexity: dict = {}
    top_features: list[dict] = []
    if MODEL.exists():
        if sha256_file(MODEL) != model_sha:
            raise ValueError(
                "Fitted artifact SHA-256 does not match cached test scores. "
                "Run `python -m src.final_model fit` to restore the locked model."
            )
        complexity["artifact_size_bytes"] = int(MODEL.stat().st_size)
        complexity["artifact_size_mb"] = round(MODEL.stat().st_size / (1024 * 1024), 2)
        pipeline = joblib.load(MODEL)
        est = pipeline.named_steps.get("model")
        if hasattr(est, "estimators_"):
            complexity["n_estimators"] = int(len(est.estimators_))
            complexity["total_nodes"] = int(sum(t.tree_.node_count for t in est.estimators_))
            complexity["total_leaves"] = int(sum(t.tree_.n_leaves for t in est.estimators_))
            complexity["max_tree_depth_observed"] = int(max(t.tree_.max_depth for t in est.estimators_))
        if hasattr(est, "feature_importances_"):
            feat_names = list(decision["feature_columns"])
            importances = np.asarray(est.feature_importances_, dtype=float)
            order = np.argsort(importances)[::-1]
            top_features = [
                {"feature": feat_names[i], "mdi_importance": float(importances[i])}
                for i in order[:10]
            ]

    payload = {
        "model_name": decision["model_name"],
        "decision_threshold": threshold,
        "lock_sha256": lock_sha,
        "model_sha256": model_sha,
        "n_test": int(len(y)),
        "bootstrap_resamples": int(n_resamples),
        "extended_metrics": extended,
        "bootstrap_95_ci": bootstrap_95,
        "model_complexity": complexity,
        "top_10_mdi_feature_importances": top_features,
    }
    write_json(SUPPLEMENTARY, payload)
    return payload


def evaluate():
    decision = read_json(LOCK)
    lock_sha = sha256_file(LOCK)
    if TEST_RESULTS.exists():
        metrics = read_json(TEST_RESULTS / "metrics.json")
        if metrics["lock_sha256"] != lock_sha:
            raise ValueError("The existing held-out evaluation belongs to a different decision.")
        print(json.dumps(metrics, indent=2))
        return
    data = snapshot_scores(decision, lock_sha)
    with TemporaryDirectory(dir=FINAL) as tmp:
        staged = Path(tmp) / "test"
        staged.mkdir()
        export_test_results(data, decision, staged)
        staged.rename(TEST_RESULTS)
    print((TEST_RESULTS / "metrics.json").read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--supplementary",
        action="store_true",
        help="Display committed IT3190 L6 extended metrics & bootstrap CIs (use --recompute to rebuild from cache).",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Force recomputation of supplementary metrics from local .m06_test_scores.npz cache.",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    args = parser.parse_args(argv)
    with exclusive_run():
        if args.supplementary:
            payload = export_supplementary_metrics(
                n_resamples=args.bootstrap_resamples, recompute=args.recompute
            )
            print(json.dumps(payload, indent=2))
        else:
            evaluate()


if __name__ == "__main__":
    main()
