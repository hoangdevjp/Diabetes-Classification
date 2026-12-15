"""M05 / Hung: Unit and integration tests for metrics audit, comparison CSV, and figures."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd

from src.comparison import (
    AUXILIARY_MODELS,
    COMPARISON_COLUMNS,
    DEFAULT_OFFICIAL_N_TRAIN,
    FIGURE_FILENAMES,
    OFFICIAL_MODELS,
    OFFICIAL_SCOPE,
    audit_metrics_directory,
    build_comparison_table,
    export_comparison_csv,
    generate_comparison_figures,
    main as comparison_main,
    resolve_official_n_train,
)
from src.data_split import ROOT, load_config
from src.evaluation import build_metrics_record


def _make_valid_record(
    model_name: str,
    *,
    ap_mean: float = 0.40,
    ap_std: float = 0.005,
    baseline_ap: float = 0.35,
    roc_auc_mean: float = 0.80,
    training_time_seconds: float = 10.0,
    score_method: str = "predict_proba",
    best_params: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    val_cv = {
        "accuracy_mean": 0.85,
        "accuracy_std": 0.001,
        "precision_mean": 0.60,
        "precision_std": 0.02,
        "recall_mean": 0.10,
        "recall_std": 0.004,
        "f1_mean": 0.17,
        "f1_std": 0.005,
        "roc_auc_mean": roc_auc_mean,
        "roc_auc_std": 0.001,
        "average_precision_mean": ap_mean,
        "average_precision_std": ap_std,
    }
    return build_metrics_record(
        model_name=model_name,
        validation_cv=val_cv,
        best_params=best_params or {"model__alpha": 1},
        training_time_seconds=training_time_seconds,
        baseline_ap_mean=baseline_ap,
        pipeline_path=f"artifacts/{model_name}.joblib",
        score_method=score_method,
        config=config,
    )


def _write_metrics_fixture(
    directory: Path,
    config: dict[str, Any],
    *,
    include_aux: bool = True,
) -> None:
    specs = {
        "gaussian_nb": {"ap_mean": 0.3561, "baseline_ap": 0.3450, "roc_auc_mean": 0.7770, "training_time_seconds": 1.67, "score_method": "predict_proba"},
        "knn": {"ap_mean": 0.4050, "baseline_ap": 0.2824, "roc_auc_mean": 0.8014, "training_time_seconds": 282.32, "score_method": "predict_proba"},
        "random_forest": {"ap_mean": 0.4307, "baseline_ap": 0.3629, "roc_auc_mean": 0.8125, "training_time_seconds": 32.99, "score_method": "predict_proba"},
        "linear_svm": {"ap_mean": 0.4055, "baseline_ap": 0.4050, "roc_auc_mean": 0.8064, "training_time_seconds": 5.80, "score_method": "decision_function"},
    }
    if include_aux:
        specs["rbf_svm"] = {
            "ap_mean": 0.4100,
            "baseline_ap": 0.3678,
            "roc_auc_mean": 0.8075,
            "training_time_seconds": 63.72,
            "score_method": "decision_function",
        }
    for name, kwargs in specs.items():
        rec = _make_valid_record(name, config=config, **kwargs)
        (directory / f"{name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


class TestComparisonAuditAndCSV(unittest.TestCase):
    """T29 & T30: metrics audit, cross-file consistency, and comparison_cv.csv."""

    def setUp(self) -> None:
        self.config = load_config()

    def test_resolve_official_n_train_falls_back_when_metadata_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "nonexistent_split_metadata.json"
            n_train = resolve_official_n_train(config=self.config, split_metadata_path=missing_path)
            self.assertEqual(n_train, DEFAULT_OFFICIAL_N_TRAIN)

            custom_path = Path(tmpdir) / "split_metadata.json"
            custom_path.write_text(json.dumps({"n_train": 123456}), encoding="utf-8")
            self.assertEqual(
                resolve_official_n_train(config=self.config, split_metadata_path=custom_path),
                123456,
            )

    def test_audit_accepts_valid_official_and_auxiliary_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = Path(tmpdir)
            _write_metrics_fixture(metrics_dir, self.config, include_aux=True)

            result = audit_metrics_directory(metrics_dir, config=self.config)
            self.assertTrue(result["passed"])
            self.assertEqual(sorted(result["official_models"]), sorted(OFFICIAL_MODELS))
            self.assertEqual(result["auxiliary_models"], ["rbf_svm"])
            self.assertEqual(len(result["records"]), 5)

    def test_audit_rejects_missing_official_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = Path(tmpdir)
            _write_metrics_fixture(metrics_dir, self.config, include_aux=True)
            (metrics_dir / "knn.json").unlink()

            with self.assertRaisesRegex(ValueError, "knn"):
                audit_metrics_directory(metrics_dir, config=self.config)

    def test_audit_rejects_unknown_json_when_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = Path(tmpdir)
            _write_metrics_fixture(metrics_dir, self.config, include_aux=True)
            extra = _make_valid_record("xgboost", config=self.config)
            (metrics_dir / "xgboost.json").write_text(json.dumps(extra), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "xgboost"):
                audit_metrics_directory(metrics_dir, config=self.config, strict_unknown=True)

    def test_audit_rejects_model_name_stem_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = Path(tmpdir)
            _write_metrics_fixture(metrics_dir, self.config, include_aux=False)
            bad = _make_valid_record("wrong_name", config=self.config)
            (metrics_dir / "knn.json").write_text(json.dumps(bad), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "model_name"):
                audit_metrics_directory(metrics_dir, config=self.config)

    def test_audit_rejects_cross_file_dataset_version_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = Path(tmpdir)
            _write_metrics_fixture(metrics_dir, self.config, include_aux=False)
            knn_path = metrics_dir / "knn.json"
            rec = json.loads(knn_path.read_text(encoding="utf-8"))
            rec["dataset_version"] = "other_dataset_v2"
            knn_path.write_text(json.dumps(rec), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "dataset_version"):
                audit_metrics_directory(metrics_dir, config=self.config)

    def test_audit_rejects_null_baseline_or_invalid_bounds_or_score_method(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = Path(tmpdir)
            _write_metrics_fixture(metrics_dir, self.config, include_aux=False)
            knn_path = metrics_dir / "knn.json"
            base_rec = json.loads(knn_path.read_text(encoding="utf-8"))

            # Case 1: null baseline AP
            rec_null = dict(base_rec)
            rec_null["baseline"] = {"average_precision_mean": None}
            knn_path.write_text(json.dumps(rec_null), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "baseline"):
                audit_metrics_directory(metrics_dir, config=self.config)

            # Case 2: invalid score_method
            rec_score = dict(base_rec)
            rec_score["score_method"] = "predict"
            knn_path.write_text(json.dumps(rec_score), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "score_method"):
                audit_metrics_directory(metrics_dir, config=self.config)

            # Case 3: mean metric out of [0, 1]
            rec_bounds = dict(base_rec)
            rec_bounds["validation_cv"] = dict(base_rec["validation_cv"])
            rec_bounds["validation_cv"]["average_precision_mean"] = 1.25
            knn_path.write_text(json.dumps(rec_bounds), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "average_precision_mean"):
                audit_metrics_directory(metrics_dir, config=self.config)

            # Case 4: negative std
            rec_std = dict(base_rec)
            rec_std["validation_cv"] = dict(base_rec["validation_cv"])
            rec_std["validation_cv"]["accuracy_std"] = -0.01
            knn_path.write_text(json.dumps(rec_std), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "accuracy_std"):
                audit_metrics_directory(metrics_dir, config=self.config)

    def test_build_comparison_table_ranks_only_official_and_excludes_rbf_aux(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = Path(tmpdir)
            _write_metrics_fixture(metrics_dir, self.config, include_aux=True)
            audit = audit_metrics_directory(metrics_dir, config=self.config)

            df = build_comparison_table(audit, official_n_samples=183579, config=self.config)
            self.assertEqual(tuple(df.columns), COMPARISON_COLUMNS)
            self.assertEqual(len(df), 5)

            official_df = df[df["evaluation_scope"] == OFFICIAL_SCOPE]
            self.assertEqual(official_df["model_name"].tolist(), ["random_forest", "linear_svm", "knn", "gaussian_nb"])
            self.assertEqual(official_df["rank_ap"].tolist(), [1, 2, 3, 4])
            self.assertTrue((official_df["n_train_samples"] == 183579).all())

            aux_df = df[df["evaluation_scope"] == AUXILIARY_MODELS["rbf_svm"]["evaluation_scope"]]
            self.assertEqual(len(aux_df), 1)
            self.assertEqual(aux_df.iloc[0]["model_name"], "rbf_svm")
            self.assertTrue(pd.isna(aux_df.iloc[0]["rank_ap"]))
            self.assertEqual(int(aux_df.iloc[0]["n_train_samples"]), 30000)

            rf_row = official_df.iloc[0]
            self.assertAlmostEqual(float(rf_row["delta_ap"]), 0.4307 - 0.3629, places=6)

    def test_build_comparison_table_reads_dynamic_rbf_n_train_samples_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metrics_dir = tmp / "metrics"
            figures_dir = tmp / "figures"
            metrics_dir.mkdir()
            _write_metrics_fixture(metrics_dir, self.config, include_aux=True)

            # Simulate a rerun of `python -m src.models.svm --mode rbf --rbf-tune-samples 10000`.
            rbf_path = metrics_dir / "rbf_svm.json"
            rec = json.loads(rbf_path.read_text(encoding="utf-8"))
            rec["n_train_samples"] = 10000
            rbf_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")

            audit = audit_metrics_directory(metrics_dir, config=self.config)
            df = build_comparison_table(audit, official_n_samples=183579, config=self.config)
            aux = df[df["model_name"] == "rbf_svm"].iloc[0]
            self.assertEqual(int(aux["n_train_samples"]), 10000)
            self.assertEqual(aux["evaluation_scope"], "auxiliary_subsample_10k")
            self.assertIn("10,000", str(aux["notes"]))

            saved = generate_comparison_figures(df, figures_dir=figures_dir)
            self.assertEqual(len(saved), 3)

    def test_export_comparison_csv_writes_integer_ranks_and_blank_for_aux(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_dir = Path(tmpdir)
            _write_metrics_fixture(metrics_dir, self.config, include_aux=True)
            audit = audit_metrics_directory(metrics_dir, config=self.config)
            df = build_comparison_table(audit, official_n_samples=183579, config=self.config)

            csv_path = metrics_dir / "comparison_cv.csv"
            written = export_comparison_csv(df, csv_path)
            self.assertEqual(written, csv_path)
            lines = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 6)
            self.assertTrue(lines[1].startswith("1,random_forest,"))
            self.assertTrue(lines[4].startswith("4,gaussian_nb,"))
            self.assertTrue(lines[5].startswith(",rbf_svm,auxiliary_subsample_30k,30000,"))

    def test_integration_real_metrics_directory_passes_and_ranks_rf_first(self) -> None:
        real_metrics_dir = ROOT / "results" / "metrics"
        audit = audit_metrics_directory(real_metrics_dir, config=self.config)
        self.assertTrue(audit["passed"])

        df = build_comparison_table(audit, config=self.config)
        self.assertEqual(len(df), 5)
        self.assertEqual(tuple(df.columns), COMPARISON_COLUMNS)

        official = df[df["evaluation_scope"] == OFFICIAL_SCOPE]
        self.assertEqual(official["rank_ap"].tolist(), [1, 2, 3, 4])
        self.assertEqual(official["model_name"].tolist(), ["random_forest", "linear_svm", "knn", "gaussian_nb"])

        aux = df.iloc[4]
        self.assertEqual(aux["model_name"], "rbf_svm")
        self.assertEqual(aux["evaluation_scope"], "auxiliary_subsample_30k")
        self.assertEqual(int(aux["n_train_samples"]), 30000)
        self.assertTrue(pd.isna(aux["rank_ap"]))


class TestComparisonFiguresAndCLI(unittest.TestCase):
    """T31 & CLI: generate 3 comparison PNGs and run end-to-end CLI in temp dirs."""

    def setUp(self) -> None:
        self.config = load_config()

    def test_generate_comparison_figures_creates_three_nonempty_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metrics_dir = tmp / "metrics"
            figures_dir = tmp / "figures"
            metrics_dir.mkdir()
            _write_metrics_fixture(metrics_dir, self.config, include_aux=True)

            audit = audit_metrics_directory(metrics_dir, config=self.config)
            df = build_comparison_table(audit, official_n_samples=183579, config=self.config)

            saved = generate_comparison_figures(df, figures_dir=figures_dir)
            self.assertEqual(set(saved.keys()), set(FIGURE_FILENAMES.keys()))
            for key, expected_filename in FIGURE_FILENAMES.items():
                fig_path = saved[key]
                self.assertEqual(fig_path.name, expected_filename)
                self.assertTrue(fig_path.is_file(), f"Missing figure: {fig_path}")
                self.assertGreater(fig_path.stat().st_size, 0, f"Empty figure: {fig_path}")

    def test_cli_check_only_and_full_run_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            metrics_dir = tmp / "metrics"
            figures_dir = tmp / "figures"
            csv_out = tmp / "comparison_cv.csv"
            metrics_dir.mkdir()
            _write_metrics_fixture(metrics_dir, self.config, include_aux=True)

            rc_check = comparison_main(
                [
                    "--metrics-dir", str(metrics_dir),
                    "--csv-out", str(csv_out),
                    "--figures-dir", str(figures_dir),
                    "--check-only",
                ]
            )
            self.assertEqual(rc_check, 0)
            self.assertFalse(csv_out.exists())
            self.assertFalse(figures_dir.exists())

            rc_full = comparison_main(
                [
                    "--metrics-dir", str(metrics_dir),
                    "--csv-out", str(csv_out),
                    "--figures-dir", str(figures_dir),
                ]
            )
            self.assertEqual(rc_full, 0)
            self.assertTrue(csv_out.is_file())
            for expected_filename in FIGURE_FILENAMES.values():
                self.assertTrue((figures_dir / expected_filename).is_file())


if __name__ == "__main__":
    unittest.main()
