"""Synthetic unit tests for M04 KNN, Random Forest, SVM, shared helpers, and scaling options."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.data_split import load_config
from src.evaluation import get_continuous_scores, validate_metrics_record
from src.models._common import build_baseline_vs_tuned_table, evaluate_and_export_pipeline
from src.models.knn import (
    BEST_PARAMS as KNN_BEST_PARAMS,
    build_baseline_pipeline as build_knn_baseline,
    build_tuned_pipeline as build_knn_tuned,
    make_gaussian_distance_weights,
    make_inverse_distance_weights,
)
from src.models.random_forest import (
    BEST_PARAMS as RF_BEST_PARAMS,
    build_baseline_pipeline as build_rf_baseline,
    build_tuned_pipeline as build_rf_tuned,
)
from src.models.svm import (
    build_comparison_table,
    build_linear_svm_pipeline,
    build_rbf_svm_pipeline,
    evaluate_cv_with_oof,
    load_pipeline as load_svm_pipeline,
    make_stratified_subsample,
    run_grid_search,
    save_pipeline as save_svm_pipeline,
)
from src.preprocessing import (
    BINARY_FEATURE_COLUMNS,
    CONTINUOUS_FEATURE_COLUMNS,
    ORDINAL_FEATURE_COLUMNS,
    build_preprocessor,
)


def _make_synthetic_xy(n_rows: int = 120, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    config = load_config()
    rng = np.random.default_rng(seed)
    cols = config["dataset"]["feature_columns"]
    data: dict[str, np.ndarray] = {}
    for col in cols:
        if col == "BMI":
            data[col] = rng.integers(16, 48, size=n_rows)
        elif col in {"MentHlth", "PhysHlth"}:
            data[col] = rng.integers(0, 31, size=n_rows)
        elif col == "GenHlth":
            data[col] = rng.integers(1, 6, size=n_rows)
        elif col == "Age":
            data[col] = rng.integers(1, 14, size=n_rows)
        elif col == "Education":
            data[col] = rng.integers(1, 7, size=n_rows)
        elif col == "Income":
            data[col] = rng.integers(1, 9, size=n_rows)
        else:
            data[col] = rng.integers(0, 2, size=n_rows)
    X = pd.DataFrame(data, columns=cols)
    logits = 0.08 * (X["BMI"] - 28) + 1.1 * X["HighBP"] + 0.5 * X["GenHlth"] - 2.3
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = pd.Series((rng.random(n_rows) < probs).astype("int64"), name="Diabetes_binary")
    y.iloc[:25] = 1
    y.iloc[25:50] = 0
    return X, y


class TestPreprocessingOptions(unittest.TestCase):
    def setUp(self) -> None:
        self.X, self.y = _make_synthetic_xy(60)

    def test_feature_group_constants_partition_all_21_columns(self) -> None:
        config = load_config()
        all_groups = list(BINARY_FEATURE_COLUMNS) + list(ORDINAL_FEATURE_COLUMNS) + list(CONTINUOUS_FEATURE_COLUMNS)
        self.assertEqual(len(all_groups), 21)
        self.assertEqual(set(all_groups), set(config["dataset"]["feature_columns"]))

    def test_minmax_and_unscaled_binary_options(self) -> None:
        ct = build_preprocessor(self.X, model_type="knn", scaler="minmax", scale_binary=False)
        names = [name for name, _, _ in ct.transformers]
        self.assertEqual(names, ["num", "bin"])
        transformers = {name: (tr, cols) for name, tr, cols in ct.transformers}
        self.assertIsInstance(dict(transformers["num"][0].steps)["scaler"], MinMaxScaler)
        self.assertEqual(set(transformers["bin"][1]), set(BINARY_FEATURE_COLUMNS))
        out = ct.fit_transform(self.X)
        self.assertEqual(out.shape, self.X.shape)
        self.assertTrue(np.all(out >= -1e-12) and np.all(out <= 1.0 + 1e-12))

        with self.assertRaises(ValueError):
            build_preprocessor(self.X, model_type="knn", scaler="unknown_scaler")


class TestModelModules(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.X, self.y = _make_synthetic_xy(120)

    def test_knn_pipeline_and_smoothed_weight_kernels(self) -> None:
        pipe = build_knn_tuned(self.X, {"model__n_neighbors": 5, "model__metric": "manhattan"}, n_jobs=1)
        self.assertEqual([s[0] for s in pipe.steps], ["preprocessor", "model"])
        num_steps = dict(pipe.named_steps["preprocessor"].transformers[0][1].steps)
        self.assertIsInstance(num_steps["scaler"], StandardScaler)
        pipe.fit(self.X, self.y)
        scores, method = get_continuous_scores(pipe, self.X.iloc[:5])
        self.assertEqual(method, "predict_proba")
        self.assertEqual(scores.shape, (5,))
        self.assertEqual(KNN_BEST_PARAMS["model__n_neighbors"], 121)

        inv_w = make_inverse_distance_weights(alpha=0.5)
        gau_w = make_gaussian_distance_weights(sigma=2.0)
        d = np.array([[0.0, 1.0, 2.0]])
        self.assertTrue(np.all(np.isfinite(inv_w(d))))
        self.assertAlmostEqual(float(inv_w(d)[0, 0]), 2.0)
        self.assertAlmostEqual(float(gau_w(d)[0, 0]), 1.0)

        with self.assertRaises(ValueError):
            make_inverse_distance_weights(alpha=0.0)
        with self.assertRaises(ValueError):
            make_gaussian_distance_weights(sigma=-1.0)

    def test_random_forest_pipeline_and_shared_export_helper(self) -> None:
        pipe = build_rf_baseline(self.X, random_state=42, n_jobs=1)
        num_steps = dict(pipe.named_steps["preprocessor"].transformers[0][1].steps)
        self.assertNotIn("scaler", num_steps)

        tuned = build_rf_tuned(
            self.X,
            {"model__n_estimators": 10, "model__max_depth": 4, "model__min_samples_leaf": 2, "model__max_features": "sqrt"},
            random_state=42,
            n_jobs=1,
        )
        self.assertEqual(RF_BEST_PARAMS["model__n_estimators"], 300)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out = evaluate_and_export_pipeline(
                "random_forest",
                tuned,
                self.X,
                self.y,
                best_params={"model__n_estimators": 10},
                baseline_ap_mean=0.35,
                config=self.config,
                cv_n_jobs=1,
                artifacts_dir=tmp_dir / "artifacts",
                metrics_dir=tmp_dir / "metrics",
            )
            self.assertTrue(out["artifact_path"].is_file())
            self.assertTrue(out["metrics_path"].is_file())
            saved = json.loads(out["metrics_path"].read_text(encoding="utf-8"))
            validate_metrics_record(saved, config=self.config)

            reloaded = joblib.load(out["artifact_path"])
            np.testing.assert_allclose(
                out["pipeline"].predict_proba(self.X.iloc[:5]),
                reloaded.predict_proba(self.X.iloc[:5]),
            )

    def test_svm_linear_rbf_subsample_oof_and_roundtrip(self) -> None:
        X_sub, y_sub = make_stratified_subsample(self.X, self.y, n_samples=60, random_state=42)
        self.assertEqual(len(X_sub), 60)
        self.assertAlmostEqual(float(y_sub.mean()), float(self.y.mean()), delta=0.05)

        lin_pipe = build_linear_svm_pipeline(self.X, max_iter=2000)
        rbf_pipe = build_rbf_svm_pipeline(self.X)
        for pipe in (lin_pipe, rbf_pipe):
            num_steps = dict(pipe.named_steps["preprocessor"].transformers[0][1].steps)
            self.assertIsInstance(num_steps["scaler"], StandardScaler)

        gs = run_grid_search(
            lin_pipe,
            self.X,
            self.y,
            {"model__C": [0.1, 1.0]},
            config=self.config,
            n_jobs=1,
            verbose=0,
        )
        self.assertIn("model__C", gs.best_params_)

        oof = evaluate_cv_with_oof(gs.best_estimator_, self.X, self.y, config=self.config, n_jobs=1)
        self.assertEqual(oof["oof_scores"].shape, (len(self.X),))
        self.assertEqual(oof["score_method"], "decision_function")

        comp = build_comparison_table(oof["validation_cv"], oof["validation_cv"])
        comp2 = build_baseline_vs_tuned_table(oof["validation_cv"], oof["validation_cv"])
        pd.testing.assert_frame_equal(comp, comp2)

        with tempfile.TemporaryDirectory() as tmp:
            p = save_svm_pipeline(gs.best_estimator_, Path(tmp) / "linear_svm.joblib")
            loaded = load_svm_pipeline(p)
            np.testing.assert_allclose(
                gs.best_estimator_.decision_function(self.X.iloc[:5]),
                loaded.decision_function(self.X.iloc[:5]),
            )


if __name__ == "__main__":
    unittest.main()
