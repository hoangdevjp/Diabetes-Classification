"""Kiểm thử cho M04 / Phú — module Gaussian Naive Bayes.

Kiểm chứng các tài sản quan trọng trước khi bàn giao cho M05/M06:
    - pipeline đúng cấu trúc và predict_proba hợp lệ;
    - lưới var_smoothing là logarit, chứa vùng quanh mặc định sklearn 1e-9;
    - GridSearchCV chọn đúng tham số trên dữ liệu giả có tín hiệu;
    - artifact lưu ra file rồi load lại cho dự đoán y hệt (roundtrip).

Các test dùng dữ liệu tổng hợp nhỏ — không đụng tới train/test thật,
nên không vi phạm chính sách niêm phong test.

Test viết thuần unittest (không phụ thuộc pytest) để chạy được bằng
`python -m unittest discover -s tests` trên CI như các test khác của nhóm.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.models.naive_bayes import (
    PARAM_GRID,
    VAR_SMOOTHING_GRID,
    build_baseline_pipeline,
    build_tuned_pipeline,
    run_tuning,
)


def make_toy_data() -> tuple[pd.DataFrame, pd.Series]:
    """Dữ liệu tổng hợp 2 lớp tách biệt vừa đủ: lớp 1 lệch về phía BMI/Age cao."""
    rng = np.random.RandomState(7)
    n0, n1 = 300, 200
    cols = ["BMI", "Age", "HighBP"]
    X0 = rng.normal([24, 4, 0], [3, 1.5, 0.4], (n0, 3))
    X1 = rng.normal([30, 8, 1], [3, 1.5, 0.4], (n1, 3))
    X = pd.DataFrame(np.vstack([X0, X1]), columns=cols)
    y = pd.Series([0] * n0 + [1] * n1, name="Diabetes_binary")
    return X, y


class TestNaiveBayesPipeline(unittest.TestCase):
    """Cấu trúc pipeline và contract scaling của M03."""

    def setUp(self) -> None:
        self.X, self.y = make_toy_data()

    def test_baseline_pipeline_structure(self) -> None:
        """Pipeline theo contract M03: ("preprocessor", "model"), model là GaussianNB mặc định."""
        pipe = build_baseline_pipeline(self.X)
        self.assertEqual([name for name, _ in pipe.steps], ["preprocessor", "model"])
        self.assertIsInstance(pipe.named_steps["preprocessor"], ColumnTransformer)
        # GaussianNB là mặc định của sklearn: var_smoothing = 1e-9
        self.assertAlmostEqual(pipe.named_steps["model"].var_smoothing, 1e-9, places=15)

    def test_no_scaler_for_gaussian_nb(self) -> None:
        """Contract M03: gaussian_nb thuộc nhóm KHÔNG scale — không được có StandardScaler."""
        pipe = build_baseline_pipeline(self.X)
        preprocessor = pipe.named_steps["preprocessor"]
        for _name, transformer, _cols in preprocessor.transformers:
            inner_steps = getattr(transformer, "steps", [])
            self.assertFalse(
                any(isinstance(step, StandardScaler) for _n, step in inner_steps),
                "gaussian_nb không được chứa StandardScaler",
            )

    def test_pipeline_fit_predict_proba_valid(self) -> None:
        pipe = build_baseline_pipeline(self.X)
        pipe.fit(self.X, self.y)
        proba = pipe.predict_proba(self.X.iloc[:10])
        self.assertEqual(proba.shape, (10, 2))
        self.assertTrue(np.all(proba >= 0) and np.all(proba <= 1))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-8)

    def test_tuned_pipeline_learns_signal(self) -> None:
        """Trên dữ liệu có tín hiệu rõ, pipeline đã fit phải tách hai lớp khá tốt."""
        pipe = build_tuned_pipeline(self.X, {"model__var_smoothing": 1e-4})
        pipe.fit(self.X, self.y)
        acc = pipe.score(self.X, self.y)
        self.assertGreater(acc, 0.85)

    def test_artifact_roundtrip(self) -> None:
        """Lưu fitted pipeline ra joblib rồi load lại: dự đoán phải y hệt."""
        pipe = build_baseline_pipeline(self.X)
        pipe.fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "gaussian_nb.joblib"
            joblib.dump(pipe, path)
            loaded = joblib.load(path)

        sample = self.X.iloc[:20]
        np.testing.assert_array_equal(pipe.predict(sample), loaded.predict(sample))
        np.testing.assert_allclose(
            pipe.predict_proba(sample), loaded.predict_proba(sample), atol=1e-12
        )
        # schema đầu vào giữ nguyên: predict nhận DataFrame đúng các cột feature
        self.assertEqual(list(loaded.feature_names_in_), list(self.X.columns))


class TestNaiveBayesTuning(unittest.TestCase):
    """Lưới tham số và hành vi tuning var_smoothing."""

    def setUp(self) -> None:
        self.X, self.y = make_toy_data()

    def test_var_smoothing_grid_is_logspace_covering_default(self) -> None:
        grid = np.asarray(VAR_SMOOTHING_GRID)
        self.assertTrue((grid[:-1] < grid[1:]).all(), "lưới phải tăng dần")
        ratios = grid[1:] / grid[:-1]
        self.assertTrue(np.allclose(ratios, ratios[0]), "lưới phải cách đều theo logarit")
        self.assertLessEqual(grid.min(), 1e-9, "lưới phải bao phủ mặc định sklearn")
        self.assertGreaterEqual(grid.max(), 1e-9, "lưới phải bao phủ mặc định sklearn")
        self.assertGreaterEqual(grid.min(), 1e-12)
        self.assertLessEqual(grid.max(), 1.0)
        # contract tuning dùng tiền tố model__ khớp tên bước pipeline của M03
        self.assertEqual(list(PARAM_GRID), ["model__var_smoothing"])

    def test_grid_search_selects_var_smoothing(self) -> None:
        """Search trên pipeline chung phải trả tham số trong lưới, giữ tiền tố model__."""
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        search = GridSearchCV(
            estimator=build_baseline_pipeline(self.X),
            param_grid=PARAM_GRID,
            scoring="average_precision",
            cv=cv,
            refit=False,
        )
        search.fit(self.X, self.y)
        best = search.best_params_["model__var_smoothing"]
        self.assertIn(best, set(np.asarray(VAR_SMOOTHING_GRID).tolist()))
        self.assertGreaterEqual(search.best_score_, 0.0)
        self.assertLessEqual(search.best_score_, 1.0)

    def test_run_tuning_output_schema(self) -> None:
        """run_tuning của module trả đủ best_params / best_score / bảng cv_results."""
        out = run_tuning(self.X, self.y, n_jobs=1)
        self.assertIn("model__var_smoothing", out["best_params"])
        self.assertGreaterEqual(out["best_score"], 0.0)
        self.assertLessEqual(out["best_score"], 1.0)
        df = out["cv_results_df"]
        self.assertEqual(len(df), len(VAR_SMOOTHING_GRID))
        self.assertIn("param_model__var_smoothing", df.columns)


if __name__ == "__main__":
    unittest.main()
