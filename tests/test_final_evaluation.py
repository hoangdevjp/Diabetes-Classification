"""Regression checks for the frozen threshold, final-test reuse, and app handoff."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from app.predictor import load_pipeline, resolve_model_artifact
from src import final_evaluation as final
from src.data_split import hash_split_indices, sha256_file
from src.evaluation import bootstrap_metric_cis, compute_extended_metrics
from src.final_model import choose_threshold, write_json


class TestFinalEvaluation(unittest.TestCase):
    def test_threshold_prefers_recall_on_equal_f1_and_includes_boundary(self):
        y = np.array([1, 0, 0, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(choose_threshold(y, scores), 0.1)
        self.assertEqual(choose_threshold([0, 1, 1, 0], [0.1, 0.3, 0.3, 0.1]), 0.3)

    def test_cached_test_scores_survive_an_interrupted_figure_export(self):
        X = pd.DataFrame({"BMI": [23, 31, 29, 37], "HighBP": [0, 1, 1, 0], "Age": [3, 9, 6, 11]})
        y = pd.Series([0, 0, 1, 1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock, model, meta = root / "lock.json", root / "best_model.joblib", root / "best_model_metadata.json"
            threshold = 0.37
            write_json(lock, {"model_name": "random_forest", "decision_threshold": threshold,
                              "n_test": len(X), "test_indices_sha256": hash_split_indices(X.index),
                              "feature_columns": list(X.columns)})
            joblib.dump(Pipeline([("model", DummyClassifier(strategy="prior"))]).fit(X, y), model)
            write_json(meta, {"lock_sha256": sha256_file(lock), "model_sha256": sha256_file(model),
                              "decision_threshold": threshold})
            with (patch.multiple(final, FINAL=root, ARTIFACTS=root, LOCK=lock, METADATA=meta, MODEL=model,
                                 TEST_RESULTS=root / "test", SCORES=root / "scores.npz"),
                  patch.object(final, "load_test_data", return_value=(X, y)) as load):
                with patch.object(final, "export_test_results", side_effect=OSError("interrupted")):
                    with self.assertRaises(OSError):
                        final.evaluate()
                final.evaluate()
                final.evaluate()
                load.assert_called_once_with(confirm_final_evaluation=True)
            result = json.loads((root / "test/metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(result["confusion_matrix"].values()), len(X))
            self.assertEqual(result["decision_threshold"], threshold)
            self.assertTrue((root / "test/test_figures.png").is_file())

    def test_final_model_rejects_missing_threshold_and_mismatched_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "best_model.joblib"
            path.write_bytes(b"wrong artifact")
            with self.assertRaises(ValueError):
                resolve_model_artifact(root)
            with self.assertRaises(ValueError):
                load_pipeline(path, "wrong digest")

    def test_extended_metrics_and_bootstrap_cis(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])
        preds = (scores >= 0.5).astype(int)
        ext = compute_extended_metrics(y, preds, scores)
        self.assertAlmostEqual(ext["specificity"], 0.75)
        self.assertAlmostEqual(ext["recall"], 0.75)
        self.assertAlmostEqual(ext["macro_f1"], 0.75)

        cis = bootstrap_metric_cis(y, scores, 0.5, n_resamples=100, random_state=42)
        for key in ("average_precision", "roc_auc", "f1", "macro_f1", "specificity"):
            self.assertIn(key, cis)
            self.assertLessEqual(cis[key]["ci_low"], cis[key]["ci_high"])
            self.assertTrue(np.isfinite(cis[key]["point"]))

    def test_safe_rate_and_supplementary_metrics_use_cached_scores_only(self):
        self.assertEqual(final._safe_rate(0, 0), 0.0)
        self.assertAlmostEqual(final._safe_rate(1, 4), 0.25)

        X = pd.DataFrame({"BMI": [23, 31, 29, 37, 25, 34], "HighBP": [0, 1, 1, 0, 0, 1], "Age": [3, 9, 6, 11, 4, 10]})
        y = pd.Series([0, 0, 1, 1, 0, 1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = root / "lock.json"
            model = root / "best_model.joblib"
            scores_npz = root / "scores.npz"
            supp = root / "supplementary.json"
            threshold = 0.4
            write_json(lock, {"model_name": "random_forest", "decision_threshold": threshold,
                              "feature_columns": list(X.columns)})
            joblib.dump(Pipeline([("model", DummyClassifier(strategy="prior"))]).fit(X, y), model)
            np.savez_compressed(
                scores_npz,
                y=y.to_numpy(),
                score=np.array([0.1, 0.3, 0.6, 0.8, 0.2, 0.9]),
                lock_sha256=sha256_file(lock),
                model_sha256=sha256_file(model),
            )
            with (patch.multiple(final, LOCK=lock, MODEL=model, SCORES=scores_npz, SUPPLEMENTARY=supp),
                  patch.object(final, "load_test_data", side_effect=AssertionError("Must not touch test.csv"))):
                payload = final.export_supplementary_metrics(n_resamples=50, random_state=42)
            self.assertTrue(supp.is_file())
            self.assertIn("macro_f1", payload["extended_metrics"])
            self.assertIn("average_precision", payload["bootstrap_95_ci"])
            self.assertGreater(payload["model_complexity"]["artifact_size_bytes"], 0)

            # On a clean clone without .m06_test_scores.npz, default call replays committed JSON.
            scores_npz.unlink()
            with patch.multiple(final, LOCK=lock, MODEL=model, SCORES=scores_npz, SUPPLEMENTARY=supp):
                replayed = final.export_supplementary_metrics()
                self.assertEqual(replayed["lock_sha256"], payload["lock_sha256"])
                with self.assertRaises(FileNotFoundError):
                    final.export_supplementary_metrics(recompute=True)

            # Recompute must verify best_model.joblib SHA-256 before loading model complexity/importances.
            np.savez_compressed(
                scores_npz,
                y=y.to_numpy(),
                score=np.array([0.1, 0.3, 0.6, 0.8, 0.2, 0.9]),
                lock_sha256=sha256_file(lock),
                model_sha256="wrong_model_digest",
            )
            with patch.multiple(final, LOCK=lock, MODEL=model, SCORES=scores_npz, SUPPLEMENTARY=supp):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    final.export_supplementary_metrics(n_resamples=20, recompute=True)
