"""M05 / Hung: Audit M04 metrics.json consistency, build comparison_cv.csv, and plot figures.

Separates the 4 official full-train models (n=183,579) from auxiliary experiments
(e.g. rbf_svm on a 30,000 stratified subsample) so validation rankings never mix scales.
Never touches the sealed test split (data/splits/test.csv).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.comparison_plots import (
    DISPLAY_NAMES,
    FIGURE_FILENAMES,
    OFFICIAL_SCOPE,
    generate_comparison_figures,
)
from src.data_split import ROOT, load_config
from src.evaluation import REQUIRED_CV_KEYS, validate_metrics_record

OFFICIAL_MODELS: tuple[str, ...] = (
    "gaussian_nb",
    "knn",
    "random_forest",
    "linear_svm",
)
DEFAULT_OFFICIAL_N_TRAIN = 183579

AUXILIARY_MODELS: dict[str, dict[str, Any]] = {
    "rbf_svm": {
        "evaluation_scope": "auxiliary_subsample_30k",
        "n_train_samples": 30000,
        "notes": "Auxiliary stratified subsample 30,000; excluded from 1-4 ranking",
    }
}

VALID_SCORE_METHODS: frozenset[str] = frozenset({"predict_proba", "decision_function"})

COMPARISON_COLUMNS: tuple[str, ...] = (
    "rank_ap",
    "model_name",
    "evaluation_scope",
    "n_train_samples",
    "baseline_ap_mean",
    "average_precision_mean",
    "average_precision_std",
    "delta_ap",
    "roc_auc_mean",
    "roc_auc_std",
    "accuracy_mean",
    "accuracy_std",
    "precision_mean",
    "precision_std",
    "recall_mean",
    "recall_std",
    "f1_mean",
    "f1_std",
    "training_time_seconds",
    "score_method",
    "best_params",
    "pipeline_path",
    "notes",
)

__all__ = [
    "AUXILIARY_MODELS",
    "COMPARISON_COLUMNS",
    "DEFAULT_OFFICIAL_N_TRAIN",
    "DISPLAY_NAMES",
    "FIGURE_FILENAMES",
    "OFFICIAL_MODELS",
    "OFFICIAL_SCOPE",
    "VALID_SCORE_METHODS",
    "audit_metrics_directory",
    "build_comparison_table",
    "export_comparison_csv",
    "generate_comparison_figures",
    "main",
    "resolve_official_n_train",
    "run_m05_comparison",
]


def resolve_official_n_train(
    config: dict[str, Any] | None = None,
    split_metadata_path: Path | None = None,
) -> int:
    """Resolve official train row count from split_metadata.json, falling back for CI."""
    if split_metadata_path is None:
        if config is None:
            config = load_config()
        split_metadata_path = ROOT / config["paths"]["splits"] / "split_metadata.json"

    path = Path(split_metadata_path)
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            n_train = payload.get("n_train")
            if isinstance(n_train, int) and not isinstance(n_train, bool) and n_train > 0:
                return n_train
        except (OSError, json.JSONDecodeError):
            pass
    return DEFAULT_OFFICIAL_N_TRAIN


def _validate_single_record_m05(
    stem: str,
    record: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Validate one metrics.json payload against M03 contract and M05 extensions."""
    validate_metrics_record(record, config=config)

    if record["model_name"] != stem:
        raise ValueError(
            f"Filename/model_name mismatch: file '{stem}.json' has model_name='{record['model_name']}'."
        )

    score_method = record.get("score_method")
    if score_method not in VALID_SCORE_METHODS:
        raise ValueError(
            f"'{stem}.json' has invalid or missing score_method={score_method!r}; "
            f"expected one of {sorted(VALID_SCORE_METHODS)}."
        )

    baseline_ap = record["baseline"]["average_precision_mean"]
    if baseline_ap is None or not (0.0 <= float(baseline_ap) <= 1.0):
        raise ValueError(
            f"'{stem}.json' baseline.average_precision_mean must be in [0, 1], got {baseline_ap!r}."
        )

    val_cv = record["validation_cv"]
    for key in REQUIRED_CV_KEYS:
        val = float(val_cv[key])
        if not math.isfinite(val):
            raise ValueError(f"'{stem}.json' validation_cv['{key}'] is not finite: {val!r}.")
        if key.endswith("_mean") and not (0.0 <= val <= 1.0):
            raise ValueError(f"'{stem}.json' validation_cv['{key}'] must be in [0, 1], got {val!r}.")
        if key.endswith("_std") and val < 0.0:
            raise ValueError(f"'{stem}.json' validation_cv['{key}'] must be >= 0, got {val!r}.")

    pipeline_path = record.get("pipeline_path")
    if not isinstance(pipeline_path, str) or not pipeline_path.strip():
        raise ValueError(f"'{stem}.json' pipeline_path must be a non-empty string.")


def audit_metrics_directory(
    metrics_dir: Path | None = None,
    *,
    config: dict[str, Any] | None = None,
    official_models: tuple[str, ...] = OFFICIAL_MODELS,
    auxiliary_models: dict[str, dict[str, Any]] | None = None,
    strict_unknown: bool = True,
) -> dict[str, Any]:
    """T29: Validate schema, value bounds, and cross-file consistency of all metrics.json files."""
    if config is None:
        config = load_config()
    if metrics_dir is None:
        metrics_dir = ROOT / config["paths"]["metrics"]
    if auxiliary_models is None:
        auxiliary_models = AUXILIARY_MODELS

    metrics_path = Path(metrics_dir)
    if not metrics_path.is_dir():
        raise ValueError(f"Metrics directory does not exist: {metrics_path}")

    json_files = sorted(metrics_path.glob("*.json"))
    if not json_files:
        raise ValueError(f"No metrics JSON files found in: {metrics_path}")

    files_by_stem = {path.stem: path for path in json_files}
    missing_official = [name for name in official_models if name not in files_by_stem]
    if missing_official:
        raise ValueError(f"Missing official metrics JSON file(s): {missing_official}")

    known_names = set(official_models) | set(auxiliary_models.keys())
    unknown_names = sorted(stem for stem in files_by_stem if stem not in known_names)
    if strict_unknown and unknown_names:
        raise ValueError(
            f"Unknown metrics JSON file(s) not declared in official/auxiliary registry: {unknown_names}"
        )

    records: dict[str, dict[str, Any]] = {}
    for stem, path in files_by_stem.items():
        if stem not in known_names:
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse '{path.name}': {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"'{path.name}' must contain a JSON object.")

        _validate_single_record_m05(stem, record, config)
        records[stem] = record

    expected_version = config["dataset"].get("version", "TO_CONFIRM")
    reference_fields = (
        "dataset_version",
        "target_column",
        "positive_label",
        "train_test_split",
        "cv",
        "selection_metric",
    )
    first_stem = next(iter(records))
    first_record = records[first_stem]
    for stem, record in records.items():
        if record["dataset_version"] != expected_version:
            raise ValueError(
                f"'{stem}.json' dataset_version={record['dataset_version']!r} "
                f"does not match experiment.yaml ({expected_version!r})."
            )
        for field in reference_fields:
            if record[field] != first_record[field]:
                raise ValueError(
                    f"Cross-file mismatch in '{field}': '{stem}.json' has {record[field]!r}, "
                    f"expected {first_record[field]!r} (from '{first_stem}.json')."
                )

    found_official = [name for name in official_models if name in records]
    found_auxiliary = [name for name in sorted(auxiliary_models) if name in records]
    aux_meta = {name: dict(auxiliary_models[name]) for name in found_auxiliary}

    checks = [
        f"Validated {len(records)} metrics JSON files with M03 validate_metrics_record()",
        f"Verified official full-train coverage: {found_official}",
        f"Separated auxiliary experiments: {found_auxiliary}",
        "Verified cross-file consistency: dataset_version, target_column, positive_label, train_test_split, cv, selection_metric",
        "Verified score_method, baseline AP, [0, 1] mean bounds, and non-negative stds",
    ]
    return {
        "records": records,
        "official_models": found_official,
        "auxiliary_models": found_auxiliary,
        "auxiliary_metadata": aux_meta,
        "checks": checks,
        "passed": True,
    }


def _record_to_row(
    model_name: str,
    record: dict[str, Any],
    *,
    evaluation_scope: str,
    n_train_samples: int,
    notes: str,
    rank_ap: int | None,
) -> dict[str, Any]:
    val_cv = record["validation_cv"]
    baseline_ap = float(record["baseline"]["average_precision_mean"])
    tuned_ap = float(val_cv["average_precision_mean"])
    return {
        "rank_ap": pd.NA if rank_ap is None else int(rank_ap),
        "model_name": model_name,
        "evaluation_scope": evaluation_scope,
        "n_train_samples": int(n_train_samples),
        "baseline_ap_mean": baseline_ap,
        "average_precision_mean": tuned_ap,
        "average_precision_std": float(val_cv["average_precision_std"]),
        "delta_ap": tuned_ap - baseline_ap,
        "roc_auc_mean": float(val_cv["roc_auc_mean"]),
        "roc_auc_std": float(val_cv["roc_auc_std"]),
        "accuracy_mean": float(val_cv["accuracy_mean"]),
        "accuracy_std": float(val_cv["accuracy_std"]),
        "precision_mean": float(val_cv["precision_mean"]),
        "precision_std": float(val_cv["precision_std"]),
        "recall_mean": float(val_cv["recall_mean"]),
        "recall_std": float(val_cv["recall_std"]),
        "f1_mean": float(val_cv["f1_mean"]),
        "f1_std": float(val_cv["f1_std"]),
        "training_time_seconds": float(record["training_time_seconds"]),
        "score_method": str(record["score_method"]),
        "best_params": json.dumps(record["best_params"], sort_keys=True, ensure_ascii=False),
        "pipeline_path": str(record["pipeline_path"]),
        "notes": notes,
    }


def build_comparison_table(
    audit_result: dict[str, Any],
    *,
    official_n_samples: int | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """T30: Build ranked comparison DataFrame for official models plus unranked auxiliary rows."""
    if not audit_result.get("passed"):
        raise ValueError("Cannot build comparison table from a failed audit result.")

    n_official = (
        int(official_n_samples)
        if official_n_samples is not None
        else resolve_official_n_train(config=config)
    )
    records = audit_result["records"]
    official_names = audit_result["official_models"]

    official_rows = [
        _record_to_row(
            name,
            records[name],
            evaluation_scope=OFFICIAL_SCOPE,
            n_train_samples=n_official,
            notes=f"Full train {n_official:,}",
            rank_ap=None,
        )
        for name in official_names
    ]
    official_rows.sort(
        key=lambda row: (
            -row["average_precision_mean"],
            -row["roc_auc_mean"],
            row["average_precision_std"],
            row["model_name"],
        )
    )
    for idx, row in enumerate(official_rows, start=1):
        row["rank_ap"] = idx

    aux_rows = []
    aux_meta = audit_result.get("auxiliary_metadata", {})
    for name in sorted(audit_result.get("auxiliary_models", [])):
        meta = aux_meta[name]
        rec = records[name]
        default_n = int(meta["n_train_samples"])
        rec_n = rec.get("n_train_samples")
        n_samples = (
            int(rec_n)
            if isinstance(rec_n, int) and not isinstance(rec_n, bool) and rec_n > 0
            else default_n
        )
        if n_samples == default_n:
            scope = str(meta["evaluation_scope"])
            notes = str(meta.get("notes", ""))
        else:
            k_tag = f"{n_samples // 1000}k" if n_samples % 1000 == 0 else str(n_samples)
            scope = f"auxiliary_subsample_{k_tag}"
            notes = f"Auxiliary stratified subsample {n_samples:,}; excluded from 1-4 ranking"
        aux_rows.append(
            _record_to_row(
                name,
                rec,
                evaluation_scope=scope,
                n_train_samples=n_samples,
                notes=notes,
                rank_ap=None,
            )
        )

    df = pd.DataFrame(official_rows + aux_rows, columns=list(COMPARISON_COLUMNS))
    df["rank_ap"] = df["rank_ap"].astype("Int64")
    df["n_train_samples"] = df["n_train_samples"].astype("int64")
    return df


def export_comparison_csv(
    comparison_df: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """Write the M05 comparison table to UTF-8 CSV with empty cells for unranked rows."""
    dest = Path(output_path) if output_path is not None else ROOT / "results" / "comparison_cv.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(dest, index=False, na_rep="", encoding="utf-8")
    return dest


def run_m05_comparison(
    *,
    metrics_dir: Path | None = None,
    csv_out: Path | None = None,
    figures_dir: Path | None = None,
    config: dict[str, Any] | None = None,
    check_only: bool = False,
) -> dict[str, Any]:
    """Run T29 audit, T30 CSV build/export, and T31 figure generation."""
    if config is None:
        config = load_config()

    audit_result = audit_metrics_directory(metrics_dir=metrics_dir, config=config)
    comparison_df = build_comparison_table(audit_result, config=config)

    result: dict[str, Any] = {
        "audit": audit_result,
        "comparison_df": comparison_df,
        "csv_path": None,
        "figure_paths": {},
    }
    if not check_only:
        result["csv_path"] = export_comparison_csv(comparison_df, output_path=csv_out)
        result["figure_paths"] = generate_comparison_figures(comparison_df, figures_dir=figures_dir)
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for M05 model comparison audit and artifact generation."""
    parser = argparse.ArgumentParser(description="M05 / Hung: Model CV comparison & audit.")
    parser.add_argument("--metrics-dir", type=Path, default=None, help="Directory with metrics JSON files.")
    parser.add_argument("--csv-out", type=Path, default=None, help="Destination CSV path.")
    parser.add_argument("--figures-dir", type=Path, default=None, help="Destination directory for PNG figures.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only run T29 metrics audit without writing CSV or figures.",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    out = run_m05_comparison(
        metrics_dir=args.metrics_dir,
        csv_out=args.csv_out,
        figures_dir=args.figures_dir,
        config=cfg,
        check_only=args.check_only,
    )

    print("T29 Audit checks:")
    for item in out["audit"]["checks"]:
        print(f"  [OK] {item}")

    summary_cols = [
        "rank_ap",
        "model_name",
        "evaluation_scope",
        "n_train_samples",
        "average_precision_mean",
        "average_precision_std",
        "delta_ap",
        "roc_auc_mean",
        "training_time_seconds",
    ]
    print("\nT30 Validation CV Comparison:")
    print(out["comparison_df"][summary_cols].to_string(index=False))

    if out["csv_path"] is not None:
        print(f"\nSaved CSV    : {out['csv_path']}")
    for key, fig_path in out["figure_paths"].items():
        print(f"Saved figure : {key} -> {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
