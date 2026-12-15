"""Unit tests for M07 Streamlit input validation, artifact resolution, and prediction flow."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from streamlit.testing.v1 import AppTest

from app.predictor import (
    SAMPLE_PROFILES,
    get_expected_features,
    load_pipeline,
    predict_record,
    resolve_model_artifact,
    validate_and_build_input_df,
)
from src.data_split import ROOT, load_config, sha256_file
from src.preprocessing import build_pipeline


def _make_synthetic_training_data(n_rows: int = 80, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    config = load_config()
    rng = np.random.default_rng(seed)
    cols = config["dataset"]["feature_columns"]
    rows: dict[str, np.ndarray] = {}
    for col in cols:
        if col == "BMI":
            rows[col] = rng.integers(18, 45, size=n_rows)
        elif col in {"MentHlth", "PhysHlth"}:
            rows[col] = rng.integers(0, 31, size=n_rows)
        elif col == "GenHlth":
            rows[col] = rng.integers(1, 6, size=n_rows)
        elif col == "Age":
            rows[col] = rng.integers(1, 14, size=n_rows)
        elif col == "Education":
            rows[col] = rng.integers(1, 7, size=n_rows)
        elif col == "Income":
            rows[col] = rng.integers(1, 9, size=n_rows)
        else:
            rows[col] = rng.integers(0, 2, size=n_rows)
    X = pd.DataFrame(rows, columns=cols).astype("int64")
    y = pd.Series(
        ((X["HighBP"] == 1) & (X["BMI"] >= 30)).astype("int64"),
        name=config["dataset"]["target_column"],
    )
    y.iloc[:15] = 1
    y.iloc[15:30] = 0
    return X, y


class TestStreamlitPredictor(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.expected_cols = get_expected_features(self.config)
        self.low_profile = dict(SAMPLE_PROFILES["Hồ sơ mẫu: Nguy cơ thấp"])
        self.high_profile = dict(SAMPLE_PROFILES["Hồ sơ mẫu: Nguy cơ cao"])

    def test_validate_and_build_input_df_canonical_order_and_dtypes(self) -> None:
        reversed_input = {k: self.low_profile[k] for k in reversed(list(self.low_profile))}
        df = validate_and_build_input_df(reversed_input, self.config)
        self.assertEqual(df.shape, (1, 21))
        self.assertEqual(list(df.columns), self.expected_cols)
        self.assertTrue(all(dtype == "int64" for dtype in df.dtypes))

    def test_validate_and_build_input_df_rejects_invalid_inputs(self) -> None:
        missing = dict(self.low_profile)
        missing.pop("BMI")
        with self.assertRaises(ValueError):
            validate_and_build_input_df(missing, self.config)

        extra = dict(self.low_profile, ID=1)
        with self.assertRaises(ValueError):
            validate_and_build_input_df(extra, self.config)

        bad_range = dict(self.low_profile, BMI=120)
        with self.assertRaises(ValueError):
            validate_and_build_input_df(bad_range, self.config)

        bad_binary = dict(self.low_profile, HighBP=2)
        with self.assertRaises(ValueError):
            validate_and_build_input_df(bad_binary, self.config)

        bad_float = dict(self.low_profile, BMI=24.5)
        with self.assertRaises(ValueError):
            validate_and_build_input_df(bad_float, self.config)

    def test_resolve_model_artifact_priority_and_empty_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Empty directory -> graceful None
            empty_res = resolve_model_artifact(tmp_dir, self.config)
            self.assertIsNone(empty_res["path"])
            self.assertFalse(empty_res["is_final_model"])

            # 2. Preview M04 model present -> fallback selected
            rf_path = tmp_dir / "random_forest.joblib"
            rf_path.write_bytes(b"placeholder")
            preview_res = resolve_model_artifact(tmp_dir, self.config)
            self.assertEqual(preview_res["path"], rf_path)
            self.assertFalse(preview_res["is_final_model"])

            # 3. Legacy/unverified metadata missing lock_sha256 (e.g. forged threshold 0.99)
            # must NEVER be marked as official M06 (Phương án A: downgrade to preview).
            best_path = tmp_dir / "best_model.joblib"
            best_path.write_bytes(b"placeholder")
            (tmp_dir / "best_model_metadata.json").write_text(
                json.dumps({"model_name": "random_forest", "decision_threshold": 0.99}),
                encoding="utf-8",
            )
            unverified_res = resolve_model_artifact(tmp_dir, self.config)
            self.assertEqual(unverified_res["path"], best_path)
            self.assertFalse(unverified_res["is_final_model"])
            self.assertAlmostEqual(unverified_res["default_threshold"], 0.99)

            # 4. Complete metadata matching model_lock.json AND best_model.joblib SHA-256 -> official M06
            lock_path = ROOT / "results" / "final" / "model_lock.json"
            decision = json.loads(lock_path.read_text(encoding="utf-8"))
            valid_meta = {
                "model_name": decision["model_name"],
                "decision_threshold": decision["decision_threshold"],
                "lock_sha256": sha256_file(lock_path),
                "model_sha256": sha256_file(best_path),
            }
            (tmp_dir / "best_model_metadata.json").write_text(
                json.dumps(valid_meta), encoding="utf-8"
            )
            best_res = resolve_model_artifact(tmp_dir, self.config)
            self.assertEqual(best_res["path"], best_path)
            self.assertTrue(best_res["is_final_model"])
            self.assertEqual(best_res["label"], decision["model_name"])
            self.assertAlmostEqual(best_res["default_threshold"], decision["decision_threshold"])

            # 5. Tampered model bytes with existing lock metadata -> rejected
            best_path.write_bytes(b"tampered_bytes")
            with self.assertRaises(ValueError):
                resolve_model_artifact(tmp_dir, self.config)

    def test_predict_record_supports_both_predict_proba_and_decision_function(self) -> None:
        X, y = _make_synthetic_training_data()
        low_df = validate_and_build_input_df(self.low_profile, self.config)
        high_df = validate_and_build_input_df(self.high_profile, self.config)

        # Case 1: Random Forest (predict_proba)
        rf_pipe = build_pipeline(
            RandomForestClassifier(n_estimators=20, random_state=42),
            X,
            model_type="random_forest",
        ).fit(X, y)
        rf_out = predict_record(rf_pipe, high_df, threshold=0.35)
        self.assertEqual(rf_out["score_method"], "predict_proba")
        self.assertIsNotNone(rf_out["probability"])
        self.assertTrue(0.0 <= rf_out["probability"] <= 1.0)
        self.assertIn(rf_out["predicted_label"], (0, 1))
        self.assertAlmostEqual(rf_out["threshold"], 0.35)
        self.assertGreater(len(rf_out["risk_factors"]), 0)

        # Case 2: LinearSVC (decision_function — risk D05 guard)
        svm_pipe = build_pipeline(
            LinearSVC(random_state=42, dual="auto", max_iter=2000),
            X,
            model_type="linear_svm",
        ).fit(X, y)
        svm_out = predict_record(svm_pipe, low_df)
        self.assertEqual(svm_out["score_method"], "decision_function")
        self.assertIsNone(svm_out["probability"])
        self.assertAlmostEqual(svm_out["threshold"], 0.0)
        self.assertIn(svm_out["predicted_label"], (0, 1))

    def test_streamlit_app_end_to_end_form_submission(self) -> None:
        X, y = _make_synthetic_training_data()
        rf_pipe = build_pipeline(
            RandomForestClassifier(n_estimators=15, random_state=42),
            X,
            model_type="random_forest",
        ).fit(X, y)

        with tempfile.TemporaryDirectory() as tmp:
            best_path = Path(tmp) / "best_model.joblib"
            joblib.dump(rf_pipe, best_path)
            loaded = load_pipeline(best_path)
            self.assertTrue(hasattr(loaded, "predict_proba"))

            mock_info = {
                "path": best_path,
                "is_final_model": True,
                "label": "random_forest (test)",
                "default_threshold": 0.40,
            }
            with patch("app.predictor.resolve_model_artifact", return_value=mock_info):
                at = AppTest.from_file("app/streamlit_app.py")
                at.run(timeout=15)
                self.assertEqual(len(at.exception), 0)
                self.assertEqual(len(at.slider), 0)

                # Submit the prediction form ("Chạy dự đoán nguy cơ") and verify 3 metrics render
                submit_btn = next(b for b in at.button if b.label == "Chạy dự đoán nguy cơ")
                submit_btn.click().run(timeout=15)
                self.assertEqual(len(at.exception), 0)
                self.assertEqual(len(at.metric), 3)
                metrics = {metric.label: metric.value for metric in at.metric}
                expected = predict_record(loaded, validate_and_build_input_df(self.low_profile), threshold=0.40)
                self.assertEqual(metrics["Ngưỡng quyết định đang dùng"], "40.00%")
                self.assertEqual(metrics["Nhãn dự đoán"], str(expected["predicted_label"]))

            # Also verify clean recovery UI when no .joblib exists (fresh CI clone)
            empty_info = {
                "path": None,
                "is_final_model": False,
                "label": None,
                "default_threshold": None,
            }
            with patch("app.predictor.resolve_model_artifact", return_value=empty_info):
                at_empty = AppTest.from_file("app/streamlit_app.py")
                at_empty.run(timeout=15)
                self.assertEqual(len(at_empty.exception), 0)
                self.assertEqual(len(at_empty.error), 1)


if __name__ == "__main__":
    unittest.main()
