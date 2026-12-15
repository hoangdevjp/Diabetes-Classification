"""T34/T37. Lock the operating point on train, then fit the pipeline for handoff."""

import argparse
import json
import sqlite3
from contextlib import contextmanager, closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve

from src.data_split import ROOT, compute_dataframe_hash, hash_split_indices, load_config, load_train_data, sha256_file
from src.evaluation import compute_classification_metrics, get_continuous_scores, validate_metrics_record
from src.models.random_forest import MODEL_NAME, build_tuned_pipeline
from src.preprocessing import get_cv_splitter

FINAL = ROOT / "results" / "final"
LOCK = FINAL / "model_lock.json"
ARTIFACTS = ROOT / "artifacts"
MODEL = ARTIFACTS / "best_model.joblib"
METADATA = ARTIFACTS / "best_model_metadata.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")
        staged.replace(path)


@contextmanager
def exclusive_run():
    """Serialize fit/lock/evaluate processes. SQLite releases the lock even after a crash."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ARTIFACTS / ".m06-run.sqlite", timeout=1)) as guard:
        guard.execute("BEGIN IMMEDIATE")
        yield


def choose_threshold(y, scores):
    """Maximize positive-class F1. On a tie prefer the lowest cutoff (highest recall)."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=np.finfo(float).eps))
    return float(thresholds[best[0]])


def train_hash(X, y):
    return compute_dataframe_hash(X.assign(**{y.name: y}))


def lock_model(config):
    if LOCK.exists():
        print(f"Using existing validation decision: {LOCK}")
        return
    record = read_json(ROOT / config["paths"]["metrics"] / f"{MODEL_NAME}.json")
    validate_metrics_record(record, config)
    ranking = pd.read_csv(ROOT / "results/comparison_cv.csv")
    winner = ranking.loc[(ranking["evaluation_scope"] == "official_full_train") & (ranking["rank_ap"] == 1)]
    if winner["model_name"].tolist() != [MODEL_NAME] or record["dataset_version"] != config["dataset"]["version"]:
        raise ValueError("The M05 ranking or dataset no longer matches the selected Random Forest.")
    X, y = load_train_data(config=config)
    split = read_json(ROOT / config["paths"]["splits"] / "split_metadata.json")
    if (len(X) != int(winner.iloc[0]["n_train_samples"]) or split["split_config"] != config["split"]
            or hash_split_indices(X.index) != split["train_indices_sha256"]):
        raise ValueError("Training split does not match M05.")
    seed = config["split"]["random_state"]
    params = record["best_params"]
    scores = np.empty(len(y), dtype=float)
    for fold, (train, valid) in enumerate(get_cv_splitter(config).split(X, y), 1):
        pipeline = build_tuned_pipeline(X.iloc[train], params, random_state=seed)
        pipeline.fit(X.iloc[train], y.iloc[train])
        # Deterministic probability accumulation, including exactly at the chosen cutoff.
        pipeline.set_params(model__n_jobs=1)
        scores[valid], _ = get_continuous_scores(pipeline, X.iloc[valid])
        print(f"OOF fold {fold} complete", flush=True)
    threshold = choose_threshold(y, scores)
    write_json(LOCK, {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": MODEL_NAME, "best_params": params, "random_state": seed,
        "selection_metric": "average_precision", "m05_cv_ap": record["validation_cv"]["average_precision_mean"],
        "threshold_rule": "maximum pooled out-of-fold positive-class F1; lowest threshold on ties",
        "decision_threshold": threshold, "positive_label": 1, "comparison": ">=",
        "cv": config["cv"], "dataset_version": config["dataset"]["version"],
        "raw_sha256": config["dataset"]["sha256"], "split": config["split"],
        "train_sha256": train_hash(X, y), "test_indices_sha256": split["test_indices_sha256"],
        "n_train": len(X), "n_test": split["n_test"], "feature_columns": list(X.columns),
        "sklearn_version": sklearn.__version__,
        "oof_default": compute_classification_metrics(y, scores >= 0.5, scores),
        "oof_locked": compute_classification_metrics(y, scores >= threshold, scores),
    })
    print(f"Locked threshold {threshold:.12g} in {LOCK}")


def fit_model(config):
    decision = read_json(LOCK)
    lock_sha = sha256_file(LOCK)
    if METADATA.exists() and MODEL.exists():
        try:
            meta = read_json(METADATA)
        except (ValueError, OSError):
            meta = {}
        if (isinstance(meta, dict) and meta.get("lock_sha256") == lock_sha
                and meta.get("decision_threshold") == decision["decision_threshold"]
                and meta.get("model_name") == decision["model_name"]
                and meta.get("model_sha256") == sha256_file(MODEL)):
            print(f"Verified existing fitted pipeline: {MODEL}")
            return
    X, y = load_train_data(config=config)
    if train_hash(X, y) != decision["train_sha256"] or sklearn.__version__ != decision["sklearn_version"]:
        raise ValueError("Training data or scikit-learn version differs from the locked experiment.")
    pipeline = build_tuned_pipeline(X, decision["best_params"], random_state=decision["random_state"])
    pipeline.fit(X, y)
    pipeline.set_params(model__n_jobs=1)
    with TemporaryDirectory(dir=ARTIFACTS) as tmp:
        staged = Path(tmp) / MODEL.name
        joblib.dump(pipeline, staged, compress=3)
        meta = {key: decision[key] for key in (
            "model_name", "decision_threshold", "feature_columns", "positive_label", "sklearn_version"
        )}
        meta.update(model_sha256=sha256_file(staged), lock_sha256=lock_sha)
        staged.replace(MODEL)
        write_json(METADATA, meta)
    print(f"Saved fitted pipeline and operating threshold to {ARTIFACTS}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "fit"])
    args = parser.parse_args()
    with exclusive_run():
        (lock_model if args.stage == "lock" else fit_model)(load_config())


if __name__ == "__main__":
    main()
