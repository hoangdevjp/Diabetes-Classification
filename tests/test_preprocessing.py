"""Kiểm thử cho M03 preprocessing/evaluation: cấu trúc pipeline chống rò rỉ,
CV chung đúng cấu hình và bộ metric thống nhất."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from src.evaluation import METRIC_NAMES, SCORING, cross_validate_metrics
from src.preprocessing import build_pipeline, get_cv


def test_cv_config():
    """CV chung phải là StratifiedKFold 5 fold, shuffle, seed 42."""
    cv = get_cv()
    assert cv.n_splits == 5
    assert cv.shuffle is True
    assert cv.random_state == 42


def test_scoring_covers_six_metrics():
    assert set(SCORING) == {
        "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision",
    }
    assert METRIC_NAMES[0] == "accuracy" or "accuracy" in METRIC_NAMES


def test_pipeline_structure_no_scale():
    """Pipeline không scale (dùng cho NB/RF) gồm imputer + model, estimator cuối."""
    pipe = build_pipeline(GaussianNB(), scale=False)
    assert [name for name, _ in pipe.steps] == ["imputer", "model"]
    assert isinstance(pipe.named_steps["model"], GaussianNB)


def test_pipeline_structure_with_scale():
    pipe = build_pipeline(GaussianNB(), scale=True)
    assert [name for name, _ in pipe.steps] == ["imputer", "scaler", "model"]


def test_preprocessing_fits_inside_pipeline():
    """Tham số imputer chỉ xuất hiện sau khi pipeline.fit — không fit sẵn bên ngoài."""
    rng = np.random.RandomState(0)
    X = rng.rand(200, 3)
    y = np.array([0] * 100 + [1] * 100)
    pipe = build_pipeline(GaussianNB(), scale=False)
    assert not hasattr(pipe.named_steps["imputer"], "statistics_")
    pipe.fit(X, y)
    # sau fit, imputer đã học thống kê từ đúng dữ liệu train truyền vào
    assert hasattr(pipe.named_steps["imputer"], "statistics_")


def test_cross_validate_metrics_output_schema():
    """cross_validate_metrics trả đủ 6 cặp mean/std trong [0, 1]."""
    rng = np.random.RandomState(42)
    n0, n1 = 100, 60
    X = np.vstack([rng.normal(0, 1, (n0, 4)), rng.normal(1, 1, (n1, 4))])
    y = np.array([0] * n0 + [1] * n1)
    pipe = build_pipeline(GaussianNB(), scale=False)
    out = cross_validate_metrics(pipe, X, y, cv=get_cv(), n_jobs=1)
    for name in SCORING:
        assert f"{name}_mean" in out
        assert f"{name}_std" in out
        assert 0.0 <= out[f"{name}_mean"] <= 1.0
        assert len(out["fold_scores"][name]) == 5
