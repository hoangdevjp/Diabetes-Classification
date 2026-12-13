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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_split import ROOT, load_config
from src.evaluation import REQUIRED_CV_KEYS, validate_metrics_record

OFFICIAL_MODELS: tuple[str, ...] = (
    "gaussian_nb",
    "knn",
    "random_forest",
    "linear_svm",
)
OFFICIAL_SCOPE = "official_full_train"
DEFAULT_OFFICIAL_N_TRAIN = 183579

AUXILIARY_MODELS: dict[str, dict[str, Any]] = {
    "rbf_svm": {
        "evaluation_scope": "auxiliary_subsample_30k",
        "n_train_samples": 30000,
        "notes": "Auxiliary stratified subsample 30,000; excluded from 1-4 ranking",
    }
}

DISPLAY_NAMES: dict[str, str] = {
    "random_forest": "Random Forest",
    "linear_svm": "Linear SVM",
    "knn": "KNN",
    "gaussian_nb": "Gaussian NB",
    "rbf_svm": "RBF SVM (30k aux)",
}

VALID_SCORE_METHODS: frozenset[str] = frozenset({"predict_proba", "decision_function"})

FIGURE_FILENAMES: dict[str, str] = {
    "ap_baseline_vs_tuned": "m05_ap_baseline_vs_tuned.png",
    "validation_metrics_overview": "m05_validation_metrics_overview.png",
    "efficiency_vs_ap": "m05_efficiency_vs_ap.png",
}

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

    # Cross-file consistency checks across all audited files.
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
        aux_rows.append(
            _record_to_row(
                name,
                records[name],
                evaluation_scope=str(meta["evaluation_scope"]),
                n_train_samples=int(meta["n_train_samples"]),
                notes=str(meta.get("notes", "")),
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


def _display_name(model_name: str) -> str:
    return DISPLAY_NAMES.get(model_name, model_name)


def _plot_ap_baseline_vs_tuned(comparison_df: pd.DataFrame, dest: Path) -> Path:
    """Plot Figure 1: Baseline vs Tuned Average Precision (+/- 1 std) + delta AP."""
    official_df = comparison_df[comparison_df["evaluation_scope"] == OFFICIAL_SCOPE].copy()
    aux_df = comparison_df[comparison_df["evaluation_scope"] != OFFICIAL_SCOPE].copy()
    ordered = pd.concat([official_df, aux_df], ignore_index=True)

    n_official = len(official_df)
    x_positions = [float(i) for i in range(n_official)]
    if len(aux_df) > 0:
        for j in range(len(aux_df)):
            x_positions.append(float(n_official) + 0.55 + float(j))

    x = np.asarray(x_positions, dtype=float)
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 5.6))

    base_vals = ordered["baseline_ap_mean"].to_numpy(dtype=float)
    tuned_vals = ordered["average_precision_mean"].to_numpy(dtype=float)
    tuned_stds = ordered["average_precision_std"].to_numpy(dtype=float)
    deltas = ordered["delta_ap"].to_numpy(dtype=float)
    is_aux = (ordered["evaluation_scope"] != OFFICIAL_SCOPE).to_numpy()

    # Plot official and auxiliary bars separately so auxiliary uses distinct hatch/color.
    off_idx = np.where(~is_aux)[0]
    aux_idx = np.where(is_aux)[0]

    if len(off_idx) > 0:
        ax.bar(
            x[off_idx] - width / 2,
            base_vals[off_idx],
            width,
            label="Baseline (5-fold CV)",
            color="#94a3b8",
            edgecolor="#475569",
            linewidth=0.8,
        )
        ax.bar(
            x[off_idx] + width / 2,
            tuned_vals[off_idx],
            width,
            yerr=tuned_stds[off_idx],
            capsize=4,
            label="Tuned (±1 std, full train n=183,579)",
            color="#2563eb",
            edgecolor="#1e3a8a",
            linewidth=0.8,
            error_kw={"ecolor": "#0f172a", "elinewidth": 1.1},
        )

    if len(aux_idx) > 0:
        divider_x = float(n_official - 1) + 0.775
        ax.axvline(divider_x, color="#64748b", linestyle="--", linewidth=1.2)
        ax.bar(
            x[aux_idx] - width / 2,
            base_vals[aux_idx],
            width,
            color="#cbd5e1",
            edgecolor="#64748b",
            hatch="///",
            linewidth=0.8,
            label="Aux Baseline (30k subsample)",
        )
        ax.bar(
            x[aux_idx] + width / 2,
            tuned_vals[aux_idx],
            width,
            yerr=tuned_stds[aux_idx],
            capsize=4,
            color="#f59e0b",
            edgecolor="#92400e",
            hatch="///",
            linewidth=0.8,
            error_kw={"ecolor": "#0f172a", "elinewidth": 1.1},
            label="Aux Tuned (30k subsample — không xếp hạng 1–4)",
        )

    for idx in range(len(ordered)):
        bx = x[idx] - width / 2
        tx = x[idx] + width / 2
        ax.text(
            bx,
            base_vals[idx] + 0.006,
            f"{base_vals[idx]:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#334155",
        )
        top_y = tuned_vals[idx] + tuned_stds[idx]
        sign = "+" if deltas[idx] >= 0 else ""
        ax.text(
            tx,
            top_y + 0.006,
            f"{tuned_vals[idx]:.4f}\n({sign}{deltas[idx]:.4f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
        )

    tick_labels = []
    for _, row in ordered.iterrows():
        name = _display_name(str(row["model_name"]))
        if pd.notna(row["rank_ap"]):
            tick_labels.append(f"#{int(row['rank_ap'])} {name}")
        else:
            tick_labels.append(f"{name}\n(không xếp hạng)")

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=9.5)
    ax.set_ylabel("Average Precision (AP)", fontsize=10.5)
    ax.set_ylim(0.0, max(float(np.max(tuned_vals + tuned_stds)) + 0.14, 0.56))
    ax.set_title(
        "M05 — So sánh Average Precision: Baseline vs Tuned (5-fold Stratified CV)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        ncol=2,
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    fig.text(
        0.5,
        0.01,
        "Ghi chú: 4 mô hình chính thức đánh giá trên full train (n=183,579). RBF SVM chạy trên stratified subsample 30,000 nên tách riêng và không xếp hạng chung.",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest


def _plot_validation_metrics_overview(comparison_df: pd.DataFrame, dest: Path) -> Path:
    """Plot Figure 2: 2-panel comparison on the 4 official full-train models."""
    official_df = comparison_df[comparison_df["evaluation_scope"] == OFFICIAL_SCOPE].copy()
    labels = [f"#{int(r['rank_ap'])} {_display_name(str(r['model_name']))}" for _, r in official_df.iterrows()]
    x = np.arange(len(official_df), dtype=float)

    fig, (ax_rank, ax_thresh) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Left panel: Threshold-independent ranking metrics (AP and ROC-AUC)
    w_left = 0.34
    ap_mean = official_df["average_precision_mean"].to_numpy(dtype=float)
    ap_std = official_df["average_precision_std"].to_numpy(dtype=float)
    roc_mean = official_df["roc_auc_mean"].to_numpy(dtype=float)
    roc_std = official_df["roc_auc_std"].to_numpy(dtype=float)

    ax_rank.bar(
        x - w_left / 2,
        ap_mean,
        w_left,
        yerr=ap_std,
        capsize=4,
        label="Average Precision (AP — metric chính)",
        color="#2563eb",
        edgecolor="#1e3a8a",
    )
    ax_rank.bar(
        x + w_left / 2,
        roc_mean,
        w_left,
        yerr=roc_std,
        capsize=4,
        label="ROC-AUC",
        color="#0ea5e9",
        edgecolor="#0369a1",
    )
    for idx in range(len(official_df)):
        ax_rank.text(
            x[idx] - w_left / 2,
            ap_mean[idx] + ap_std[idx] + 0.015,
            f"{ap_mean[idx]:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e3a8a",
        )
        ax_rank.text(
            x[idx] + w_left / 2,
            roc_mean[idx] + roc_std[idx] + 0.015,
            f"{roc_mean[idx]:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0369a1",
        )

    ax_rank.set_xticks(x)
    ax_rank.set_xticklabels(labels, fontsize=9.2)
    ax_rank.set_ylim(0.0, 0.96)
    ax_rank.set_ylabel("Điểm số CV (mean ± std)", fontsize=10)
    ax_rank.set_title("A. Ranking Metrics (Không phụ thuộc ngưỡng)", fontsize=11, fontweight="bold")
    ax_rank.grid(axis="y", linestyle=":", alpha=0.55)
    ax_rank.set_axisbelow(True)
    ax_rank.spines["top"].set_visible(False)
    ax_rank.spines["right"].set_visible(False)
    ax_rank.legend(loc="upper right", fontsize=8.5)

    # Right panel: Threshold-dependent metrics at default threshold (0.5 / 0.0)
    thresh_specs = [
        ("accuracy_mean", "Accuracy", "#64748b"),
        ("precision_mean", "Precision(1)", "#10b981"),
        ("recall_mean", "Recall(1)", "#ef4444"),
        ("f1_mean", "F1(1)", "#f59e0b"),
    ]
    w_right = 0.19
    offsets = np.linspace(-1.5 * w_right, 1.5 * w_right, len(thresh_specs))

    for offset, (col, label, color) in zip(offsets, thresh_specs):
        vals = official_df[col].to_numpy(dtype=float)
        ax_thresh.bar(x + offset, vals, w_right, label=label, color=color, edgecolor="#1e293b", linewidth=0.5)
        for idx, val in enumerate(vals):
            ax_thresh.text(
                x[idx] + offset,
                val + 0.014,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#0f172a",
            )

    ax_thresh.set_xticks(x)
    ax_thresh.set_xticklabels(labels, fontsize=9.2)
    ax_thresh.set_ylim(0.0, 1.16)
    ax_thresh.set_ylabel("Điểm số CV ở ngưỡng mặc định", fontsize=10)
    ax_thresh.set_title("B. Metrics phụ thuộc ngưỡng mặc định (0.5 / 0.0)", fontsize=11, fontweight="bold")
    ax_thresh.grid(axis="y", linestyle=":", alpha=0.55)
    ax_thresh.set_axisbelow(True)
    ax_thresh.spines["top"].set_visible(False)
    ax_thresh.spines["right"].set_visible(False)
    ax_thresh.legend(loc="upper right", ncol=2, fontsize=8.3)

    ax_thresh.text(
        0.02,
        0.97,
        "Lưu ý M06: Lớp 1 chỉ chiếm 15.29% nên ngưỡng mặc định\ncho Recall thấp (6.5%–10.7%) ở top-AP models.\nCần chỉnh decision_threshold trên validation trước khi test.",
        transform=ax_thresh.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef3c7", "edgecolor": "#d97706", "alpha": 0.94},
    )

    fig.suptitle(
        "M05 — Toàn cảnh 6 Metrics Validation CV trên 4 Mô hình Chính thức (n = 183,579)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Tách riêng rbf_svm (chạy trên 30,000 mẫu với class_weight='balanced') khỏi so sánh trực tiếp 4 mô hình 183,579 mẫu.",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest


def _plot_efficiency_vs_ap(comparison_df: pd.DataFrame, dest: Path) -> Path:
    """Plot Figure 3: 5-fold CV runtime (log scale) and AP vs Runtime trade-off."""
    official_df = comparison_df[comparison_df["evaluation_scope"] == OFFICIAL_SCOPE].copy()
    aux_df = comparison_df[comparison_df["evaluation_scope"] != OFFICIAL_SCOPE].copy()

    # Left panel sorted fastest -> slowest for official models, then auxiliary at bottom.
    official_time_sorted = official_df.sort_values("training_time_seconds", ascending=True)
    combined = pd.concat([official_time_sorted, aux_df], ignore_index=True)

    fig, (ax_time, ax_trade) = plt.subplots(1, 2, figsize=(14.2, 5.6))

    y_pos = np.arange(len(combined), dtype=float)
    times = combined["training_time_seconds"].to_numpy(dtype=float)
    is_aux = (combined["evaluation_scope"] != OFFICIAL_SCOPE).to_numpy()
    y_labels = [_display_name(str(name)) for name in combined["model_name"]]

    for idx in range(len(combined)):
        if is_aux[idx]:
            ax_time.barh(
                y_pos[idx],
                times[idx],
                height=0.55,
                color="#f59e0b",
                edgecolor="#92400e",
                hatch="///",
            )
            label_txt = f"{times[idx]:.2f}s (30k aux)"
        else:
            color = "#2563eb" if combined.iloc[idx]["model_name"] == "random_forest" else "#60a5fa"
            ax_time.barh(
                y_pos[idx],
                times[idx],
                height=0.55,
                color=color,
                edgecolor="#1e3a8a",
            )
            label_txt = f"{times[idx]:.2f}s"
        ax_time.text(
            times[idx] * 1.15,
            y_pos[idx],
            label_txt,
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if combined.iloc[idx]["model_name"] == "random_forest" else "normal",
            color="#0f172a",
        )

    ax_time.set_xscale("log")
    ax_time.set_yticks(y_pos)
    ax_time.set_yticklabels(y_labels, fontsize=9.5)
    ax_time.invert_yaxis()
    ax_time.set_xlim(0.8, max(float(np.max(times)) * 5.0, 1100.0))
    ax_time.set_xlabel("Thời gian 5-fold CV (giây, thang log)", fontsize=10)
    ax_time.set_title("A. Chi phí thời gian 5-fold CV (mỗi pipeline tối ưu)", fontsize=11, fontweight="bold")
    ax_time.grid(axis="x", linestyle=":", alpha=0.55)
    ax_time.set_axisbelow(True)
    ax_time.spines["top"].set_visible(False)
    ax_time.spines["right"].set_visible(False)

    # Right panel: Trade-off scatter (AP +/- std vs log time)
    offsets = {
        "random_forest": (0, 12, "center"),
        "linear_svm": (10, -6, "left"),
        "knn": (-8, 12, "center"),
        "gaussian_nb": (10, 4, "left"),
        "rbf_svm": (-10, -34, "right"),
    }

    for _, row in official_df.iterrows():
        name = str(row["model_name"])
        t = float(row["training_time_seconds"])
        ap = float(row["average_precision_mean"])
        std = float(row["average_precision_std"])
        is_rf = name == "random_forest"
        ax_trade.errorbar(
            t,
            ap,
            yerr=std,
            fmt="o",
            markersize=9.5 if is_rf else 7.5,
            color="#dc2626" if is_rf else "#2563eb",
            ecolor="#0f172a",
            capsize=4,
            zorder=4 if is_rf else 3,
            label="Ứng viên #1: Random Forest" if is_rf else None,
        )
        dx, dy, ha = offsets.get(name, (8, 6, "left"))
        ax_trade.annotate(
            f"#{int(row['rank_ap'])} {_display_name(name)}\n({ap:.4f}, {t:.2f}s)",
            xy=(t, ap),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.5,
            fontweight="bold" if is_rf else "normal",
            color="#991b1b" if is_rf else "#0f172a",
        )

    for _, row in aux_df.iterrows():
        name = str(row["model_name"])
        t = float(row["training_time_seconds"])
        ap = float(row["average_precision_mean"])
        std = float(row["average_precision_std"])
        ax_trade.errorbar(
            t,
            ap,
            yerr=std,
            fmt="D",
            markersize=7.5,
            markerfacecolor="none",
            markeredgecolor="#d97706",
            markeredgewidth=1.8,
            ecolor="#d97706",
            capsize=4,
            zorder=3,
            label="Phụ trợ: RBF SVM (30k subsample)",
        )
        dx, dy, ha = offsets.get(name, (8, 8, "left"))
        ax_trade.annotate(
            f"{_display_name(name)}\n({ap:.4f}±{std:.4f}, {t:.2f}s)",
            xy=(t, ap),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.3,
            color="#92400e",
        )

    ax_trade.set_xscale("log")
    ax_trade.set_xlim(0.9, max(float(comparison_df["training_time_seconds"].max()) * 3.0, 800.0))
    y_min = max(0.32, float((comparison_df["average_precision_mean"] - comparison_df["average_precision_std"]).min()) - 0.018)
    y_max = min(0.48, float((comparison_df["average_precision_mean"] + comparison_df["average_precision_std"]).max()) + 0.032)
    ax_trade.set_ylim(y_min, y_max)
    ax_trade.set_xlabel("Thời gian 5-fold CV (giây, thang log)", fontsize=10)
    ax_trade.set_ylabel("Average Precision (AP ± 1 std)", fontsize=10)
    ax_trade.set_title("B. Đánh đổi Hiệu năng AP vs Thời gian CV", fontsize=11, fontweight="bold")
    ax_trade.grid(True, linestyle=":", alpha=0.55)
    ax_trade.set_axisbelow(True)
    ax_trade.spines["top"].set_visible(False)
    ax_trade.spines["right"].set_visible(False)
    ax_trade.legend(loc="lower right", fontsize=8.4, frameon=True)

    fig.suptitle(
        "M05 — Hiệu năng Tính toán và Đánh đổi Average Precision (5-fold CV)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Lưu ý: Thực nghiệm chạy trên máy khác nhau của từng thành viên; KNN (282.32s) bị chi phối bởi chi phí query brute-force trên 5 fold.",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dest


def generate_comparison_figures(
    comparison_df: pd.DataFrame,
    figures_dir: Path | None = None,
) -> dict[str, Path]:
    """T31: Generate the 3 M05 validation comparison figures in results/figures/."""
    target_dir = Path(figures_dir) if figures_dir is not None else ROOT / "results" / "figures"
    target_dir.mkdir(parents=True, exist_ok=True)

    return {
        "ap_baseline_vs_tuned": _plot_ap_baseline_vs_tuned(
            comparison_df, target_dir / FIGURE_FILENAMES["ap_baseline_vs_tuned"]
        ),
        "validation_metrics_overview": _plot_validation_metrics_overview(
            comparison_df, target_dir / FIGURE_FILENAMES["validation_metrics_overview"]
        ),
        "efficiency_vs_ap": _plot_efficiency_vs_ap(
            comparison_df, target_dir / FIGURE_FILENAMES["efficiency_vs_ap"]
        ),
    }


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
