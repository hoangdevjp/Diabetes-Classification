"""Unit and integration tests for M02 data cleaning rules (R1-R5)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.cleaning import (
    BINARY_COLUMNS,
    CLEAN_PATH,
    EXPECTED_COLUMNS,
    RANGED_COLUMNS,
    RAW_PATH,
    TARGET,
    clean,
)
from src.data_split import sha256_file
from src.preprocessing import build_preprocessor


def _make_valid_raw_df(n_rows: int = 8) -> pd.DataFrame:
    """Create a minimal synthetic raw DataFrame matching UCI #891 schema (incl. ID)."""
    rows = []
    for i in range(n_rows):
        row = {"ID": i, TARGET: i % 2}
        for col in BINARY_COLUMNS:
            row[col] = (i + len(col)) % 2
        row["BMI"] = 22 + i
        row["GenHlth"] = (i % 5) + 1
        row["MentHlth"] = i * 2
        row["PhysHlth"] = i * 3
        row["Age"] = (i % 13) + 1
        row["Education"] = (i % 6) + 1
        row["Income"] = (i % 8) + 1
        rows.append(row)
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


class TestCleaningRules(unittest.TestCase):
    def test_clean_drops_id_deduplicates_and_casts_int64(self) -> None:
        raw = _make_valid_raw_df(6)
        # Add exact feature+target duplicate with a distinct ID.
        dup = raw.iloc[[0]].copy()
        dup["ID"] = 999
        raw_with_dup = pd.concat([raw, dup], ignore_index=True)

        cleaned, report = clean(raw_with_dup)
        self.assertNotIn("ID", cleaned.columns)
        self.assertEqual(len(cleaned), 6)
        self.assertEqual(report["input_rows"], 7)
        self.assertEqual(report["output_rows"], 6)
        self.assertTrue(all(dtype == "int64" for dtype in cleaned.dtypes))
        self.assertEqual(list(cleaned.index), list(range(6)))

        steps = {step["rule"]: step for step in report["steps"]}
        self.assertEqual(steps["R1_drop_id"]["dropped"], ["ID"])
        self.assertEqual(steps["R2_deduplicate"]["rows_dropped"], 1)
        self.assertEqual(steps["R3_range_check"]["rows_dropped"], 0)
        self.assertEqual(steps["R5_missing_report"]["missing_cells"], 0)

    def test_clean_rejects_missing_or_unexpected_columns(self) -> None:
        raw = _make_valid_raw_df(4)
        with self.assertRaisesRegex(ValueError, "Missing expected columns"):
            clean(raw.drop(columns=["BMI"]))

        extra = raw.copy()
        extra["UnexpectedCol"] = 0
        with self.assertRaisesRegex(ValueError, "Unexpected columns"):
            clean(extra)

    def test_clean_rejects_out_of_range_and_non_integer_floats(self) -> None:
        raw = _make_valid_raw_df(6).astype(object)
        # Row 0: valid
        # Row 1: out-of-range BMI
        raw.loc[1, "BMI"] = 120
        # Row 2: non-integer float in ranged column (must NOT silently truncate!)
        raw.loc[2, "BMI"] = 25.9
        # Row 3: invalid binary code
        raw.loc[3, "HighBP"] = 2
        # Row 4: non-integer float in ordinal column
        raw.loc[4, "GenHlth"] = 2.5
        # Row 5: valid

        cleaned, report = clean(raw)
        self.assertEqual(len(cleaned), 2)
        steps = {step["rule"]: step for step in report["steps"]}
        self.assertEqual(steps["R3_range_check"]["rows_dropped"], 4)

    def test_clean_drops_missing_target_but_preserves_missing_features_for_m03(self) -> None:
        raw = _make_valid_raw_df(6).astype(object)
        # Corrupt ID should NOT pollute R5 missing_cells after R1 drops ID.
        raw.loc[0, "ID"] = "corrupted_id"
        # Row 1 has missing target -> must be dropped in R5.
        raw.loc[1, TARGET] = np.nan
        # Row 2 has missing feature -> must survive R3 for M03 fold-level SimpleImputer.
        raw.loc[2, "BMI"] = np.nan

        cleaned, report = clean(raw)
        self.assertEqual(len(cleaned), 5)
        self.assertEqual(int(cleaned["BMI"].isna().sum()), 1)
        self.assertEqual(str(cleaned[TARGET].dtype), "int64")
        self.assertEqual(str(cleaned["BMI"].dtype), "Int64")

        steps = {step["rule"]: step for step in report["steps"]}
        self.assertEqual(steps["R5_missing_report"]["missing_cells"], 2)
        self.assertEqual(steps["R5_missing_report"]["target_rows_dropped"], 1)
        self.assertEqual(steps["R3_range_check"]["rows_dropped"], 0)

        # Verify M03 preprocessor accepts nullable Int64 output without error.
        X = cleaned.drop(columns=[TARGET])
        ct = build_preprocessor(X, model_type="knn")
        transformed = ct.fit_transform(X)
        self.assertFalse(np.isnan(transformed).any())

    def test_ranged_and_binary_columns_cover_all_21_predictors(self) -> None:
        self.assertEqual(len(BINARY_COLUMNS), 14)
        self.assertEqual(len(RANGED_COLUMNS), 7)
        self.assertEqual(len(EXPECTED_COLUMNS), 23)


class TestCleaningRealDataIntegration(unittest.TestCase):
    @unittest.skipUnless(
        RAW_PATH.exists() and CLEAN_PATH.exists(),
        "Real raw/clean datasets not present locally (expected on clean CI checkout).",
    )
    def test_real_cleaning_matches_confirmed_counts_and_hash(self) -> None:
        raw = pd.read_csv(RAW_PATH)
        cleaned, report = clean(raw)
        self.assertEqual(cleaned.shape, (229474, 22))
        self.assertEqual(report["label_counts"], {"0": 194377, "1": 35097})
        existing_clean = pd.read_csv(CLEAN_PATH)
        pd.testing.assert_frame_equal(cleaned, existing_clean)
        self.assertEqual(
            sha256_file(CLEAN_PATH),
            "3abf2399adf6d427365f0d2def876fd0f4608ce7e86baa07dbbc00c13f9ee49a",
        )


if __name__ == "__main__":
    unittest.main()
