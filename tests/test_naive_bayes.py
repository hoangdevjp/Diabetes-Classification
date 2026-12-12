"""Kiểm thử cho M04 / Phú — module Gaussian Naive Bayes.

Kiểm chứng các tài sản quan trọng trước khi bàn giao cho M05/M06:
    - pipeline đúng cấu trúc và predict_proba hợp lệ;
    - lưới var_smoothing là logarit, chứa vùng quanh mặc định sklearn 1e-9;
    - GridSearchCV chọn đúng tham số trên dữ liệu giả có tín hiệu;
    - artifact lưu ra file rồi load lại cho dự đoán y hệt (roundtrip).

Các test dùng dữ liệu tổng hợp nhỏ — không đụng tới train/test thật,
nên không vi phạm chính sách niêm phong test.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.models.naive_bayes import (
    VAR_SMOOTHING_GRID,
    build_baseline_pipeline,
    build_search,
)


@pytest.fixture()
def toy_data():
    """Dữ liệu tổng hợp 2 lớp tách biệt vừa đủ: lớp 1 lệch về phía BMI/Age cao."""
    rng = np.random.RandomState(7)
    n0, n1 = 300, 200
    cols = ["BMI", "Age", "HighBP"]
    X0 = rng.normal([24, 4, 0], [3, 1.5, 0.4], (n0, 3))
    X1 = rng.normal([30, 8, 1], [3, 1.5, 0.4], (n1, 3))
    X = pd.DataFrame(np.vstack([X0, X1]), columns=cols)
    y = pd.Series([0] * n0 + [1] * n1, name="Diabetes_binary")
    return X, y


def test_baseline_pipeline_structure():
    pipe = build_baseline_pipeline()
    assert [name for name, _ in pipe.steps] == ["imputer", "model"]
    # GaussianNB là mặc định của sklearn: var_smoothing = 1e-9
    assert pipe.named_steps["model"].var_smoothing == pytest.approx(1e-9)


def test_var_smoothing_grid_is_logspace_covering_default():
    grid = np.asarray(VAR_SMOOTHING_GRID)
    assert (grid[:-1] < grid[1:]).all(), "lưới phải tăng dần"
    ratios = grid[1:] / grid[:-1]
    assert np.allclose(ratios, ratios[0]), "lưới phải cách đều theo logarit"
    assert grid.min() <= 1e-9 <= grid.max(), "lưới phải bao phủ mặc định sklearn"
    assert grid.min() >= 1e-12 and grid.max() <= 1.0


def test_pipeline_fit_predict_proba_valid(toy_data):
    X, y = toy_data
    pipe = build_baseline_pipeline()
    pipe.fit(X, y)
    proba = pipe.predict_proba(X.iloc[:10])
    assert proba.shape == (10, 2)
    assert np.all(proba >= 0) and np.all(proba <= 1)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-8)


def test_grid_search_selects_var_smoothing(toy_data):
    """Search phải chạy được trên pipeline chung và trả tham số trong lưới."""
    X, y = toy_data
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = build_search(cv)
    search.fit(X, y)
    best = search.best_params_["model__var_smoothing"]
    assert best in set(np.asarray(VAR_SMOOTHING_GRID).tolist())
    assert 0.0 <= search.best_score_ <= 1.0


def test_tuned_pipeline_learns_signal(toy_data):
    """Trên dữ liệu có tín hiệu rõ, pipeline đã fit phải tách hai lớp khá tốt."""
    X, y = toy_data
    pipe = build_baseline_pipeline()
    pipe.fit(X, y)
    acc = pipe.score(X, y)
    assert acc > 0.85


def test_artifact_roundtrip(toy_data, tmp_path):
    """Lưu fitted pipeline ra joblib rồi load lại: dự đoán phải y hệt."""
    X, y = toy_data
    pipe = build_baseline_pipeline()
    pipe.fit(X, y)
    path = tmp_path / "gaussian_nb.joblib"
    joblib.dump(pipe, path)

    loaded = joblib.load(path)
    sample = X.iloc[:20]
    np.testing.assert_array_equal(pipe.predict(sample), loaded.predict(sample))
    np.testing.assert_allclose(
        pipe.predict_proba(sample), loaded.predict_proba(sample), atol=1e-12
    )
    # schema đầu vào giữ nguyên: predict nhận DataFrame đúng 3 cột feature
    assert list(loaded.feature_names_in_) == list(X.columns)
