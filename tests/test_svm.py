"""Unit tests for M04 SVM module (subsampling, pipeline config, CLI, and artifact export)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.data_split import load_config, split_train_test
from src.evaluation import validate_metrics_record
from src.models.svm import (
    RBF_PARAM_GRID,
    build_rbf_svm_pipeline,
    load_pipeline,
    make_stratified_subsample,
    run_svm_experiment,
)

try:
    from tests.test_preprocessing import make_synthetic_diabetes_df
except ImportError:
    from test_preprocessing import make_synthetic_diabetes_df


class TestSvmModule(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        df = make_synthetic_diabetes_df(200, seed=42)
        self.X_train, _, self.y_train, _ = split_train_test(df, self.config)

    def test_make_stratified_subsample_bounds_and_stratification(self) -> None:
        X_sub, y_sub = make_stratified_subsample(
            self.X_train, self.y_train, n_samples=80, random_state=42
        )
        self.assertEqual(len(X_sub), 80)
        self.assertEqual(len(y_sub), 80)
        self.assertAlmostEqual(float(y_sub.mean()), float(self.y_train.mean()), delta=0.03)

        X_full, y_full = make_stratified_subsample(
            self.X_train, self.y_train, n_samples=500, random_state=42
        )
        self.assertEqual(len(X_full), len(self.X_train))
        self.assertEqual(len(y_full), len(self.y_train))

        with self.assertRaises(ValueError):
            make_stratified_subsample(self.X_train, self.y_train, n_samples=0)

    def test_rbf_pipeline_and_grid_contract(self) -> None:
        pipe = build_rbf_svm_pipeline(self.X_train)
        self.assertEqual(pipe.named_steps["model"].cache_size, 1000.0)
        self.assertFalse(pipe.named_steps["model"].probability)
        self.assertIn(None, RBF_PARAM_GRID["model__class_weight"])
        self.assertIn("balanced", RBF_PARAM_GRID["model__class_weight"])

    def test_run_svm_experiment_with_subsample_tuning_exports_valid_artifacts(self) -> None:
        X_tune, y_tune = make_stratified_subsample(
            self.X_train, self.y_train, n_samples=100, random_state=42
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res = run_svm_experiment(
                model_name="rbf_svm",
                pipeline=build_rbf_svm_pipeline(self.X_train),
                param_grid={
                    "model__C": [1.0],
                    "model__gamma": ["scale"],
                    "model__class_weight": ["balanced", None],
                },
                X_train=self.X_train,
                y_train=self.y_train,
                tuning_X=X_tune,
                tuning_y=y_tune,
                config=self.config,
                artifacts_dir=tmp / "artifacts",
                metrics_dir=tmp / "metrics",
                n_jobs=1,
                verbose=0,
            )
            record = json.loads(res["metrics_path"].read_text(encoding="utf-8"))
            validate_metrics_record(record, config=self.config)
            self.assertEqual(record["score_method"], "decision_function")
            loaded = load_pipeline(res["artifact_path"])
            self.assertEqual(loaded.decision_function(self.X_train.iloc[:5]).shape, (5,))

    def test_svm_notebook_structure_and_bugfixes(self) -> None:
        import nbformat

        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "04_svm.ipynb"
        nb = nbformat.read(nb_path, as_version=4)
        code_src = "\n".join(
            cell.source for cell in nb.cells if cell.cell_type == "code"
        )
        self.assertNotIn('warnings.filterwarnings("ignore", category=UserWarning)', code_src)
        self.assertIn("make_stratified_subsample", code_src)
        self.assertIn(".isna()", code_src)
        self.assertNotIn("sum(len(v) for v in LINEAR_PARAM_GRID.values())", code_src)


if __name__ == "__main__":
    unittest.main()
