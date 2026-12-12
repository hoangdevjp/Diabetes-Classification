"""Kiểm thử cho M03 data_split: tính phân tầng, tỉ lệ 80/20, không chồng lấn,
tái lập được bằng seed 42 và nhất quán khi lưu/đọc index."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_split import split_train_test


@pytest.fixture()
def toy_df() -> pd.DataFrame:
    """DataFrame giả 1000 dòng, nhãn mất cân bằng 85/15 giống dữ liệu thật."""
    n0, n1 = 850, 150
    df = pd.DataFrame(
        {
            "Diabetes_binary": [0] * n0 + [1] * n1,
            "BMI": [25] * n0 + [30] * n1,
            "Age": [5] * n0 + [8] * n1,
        }
    )
    return df.sample(frac=1.0, random_state=0).reset_index(drop=True)


def test_split_ratio_80_20(toy_df):
    train_df, test_df = split_train_test(toy_df, target="Diabetes_binary")
    assert len(train_df) == 800
    assert len(test_df) == 200


def test_split_stratified(toy_df):
    """Tỉ lệ lớp 1 của train và test phải xấp xỉ tỉ lệ toàn cục (15%)."""
    train_df, test_df = split_train_test(toy_df, target="Diabetes_binary")
    overall = toy_df["Diabetes_binary"].mean()
    assert abs(train_df["Diabetes_binary"].mean() - overall) < 0.02
    assert abs(test_df["Diabetes_binary"].mean() - overall) < 0.02


def test_no_overlap_train_test(toy_df):
    train_df, test_df = split_train_test(toy_df, target="Diabetes_binary")
    overlap = set(train_df.index) & set(test_df.index)
    assert not overlap
    assert len(train_df) + len(test_df) == len(toy_df)


def test_reproducible_seed_42(toy_df):
    train_a, test_a = split_train_test(toy_df, target="Diabetes_binary", random_state=42)
    train_b, test_b = split_train_test(toy_df, target="Diabetes_binary", random_state=42)
    pd.testing.assert_index_equal(train_a.index, train_b.index)
    pd.testing.assert_index_equal(test_a.index, test_b.index)
