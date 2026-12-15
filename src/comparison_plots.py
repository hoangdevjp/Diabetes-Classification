"""M05 / Hung: Plotting helpers for validation CV comparison figures (T31)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_split import ROOT

OFFICIAL_SCOPE = "official_full_train"

DISPLAY_NAMES: dict[str, str] = {
    "random_forest": "Random Forest",
    "linear_svm": "Linear SVM",
    "knn": "KNN",
    "gaussian_nb": "Gaussian NB",
    "rbf_svm": "RBF SVM (30k aux)",
}

FIGURE_FILENAMES: dict[str, str] = {
    "ap_baseline_vs_tuned": "m05_ap_baseline_vs_tuned.png",
    "validation_metrics_overview": "m05_validation_metrics_overview.png",
    "efficiency_vs_ap": "m05_efficiency_vs_ap.png",
}


def _display_name(model_name: str, n_train_samples: int | None = None) -> str:
    if model_name == "rbf_svm" and n_train_samples is not None:
        tag = f"{n_train_samples // 1000}k" if n_train_samples % 1000 == 0 else f"{n_train_samples:,}"
        return f"RBF SVM ({tag} aux)"
    return DISPLAY_NAMES.get(model_name, model_name)


def _format_sample_count(df: pd.DataFrame, fallback: int) -> str:
    if df.empty or "n_train_samples" not in df.columns:
        return f"{fallback:,}"
    return f"{int(df['n_train_samples'].iloc[0]):,}"


def _plot_ap_baseline_vs_tuned(comparison_df: pd.DataFrame, dest: Path) -> Path:
    """Plot Figure 1: Baseline vs Tuned Average Precision (+/- 1 std) + delta AP."""
    official_df = comparison_df[comparison_df["evaluation_scope"] == OFFICIAL_SCOPE].copy()
    aux_df = comparison_df[comparison_df["evaluation_scope"] != OFFICIAL_SCOPE].copy()
    ordered = pd.concat([official_df, aux_df], ignore_index=True)

    n_off_txt = _format_sample_count(official_df, 183579)
    n_aux_txt = _format_sample_count(aux_df, 30000)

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
            label=f"Tuned (±1 std, full train n={n_off_txt})",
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
            label=f"Aux Baseline ({n_aux_txt} subsample)",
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
            label=f"Aux Tuned ({n_aux_txt} subsample — không xếp hạng 1–4)",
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
        n_samp = int(row["n_train_samples"]) if pd.notna(row.get("n_train_samples")) else None
        name = _display_name(str(row["model_name"]), n_samp)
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
        f"Ghi chú: 4 mô hình chính thức đánh giá trên full train (n={n_off_txt}). "
        f"RBF SVM chạy trên stratified subsample {n_aux_txt} nên tách riêng và không xếp hạng chung.",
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
    aux_df = comparison_df[comparison_df["evaluation_scope"] != OFFICIAL_SCOPE].copy()
    n_off_txt = _format_sample_count(official_df, 183579)
    n_aux_txt = _format_sample_count(aux_df, 30000)

    labels = [
        f"#{int(r['rank_ap'])} {_display_name(str(r['model_name']))}"
        for _, r in official_df.iterrows()
    ]
    x = np.arange(len(official_df), dtype=float)

    fig, (ax_rank, ax_thresh) = plt.subplots(1, 2, figsize=(14.4, 5.8))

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
        ax_thresh.bar(
            x + offset, vals, w_right, label=label, color=color, edgecolor="#1e293b", linewidth=0.5
        )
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
        "Lưu ý M06: Lớp 1 chỉ chiếm 15.29% nên ngưỡng mặc định\n"
        "cho Recall thấp (6.5%–10.7%) ở top-AP models.\n"
        "Cần chỉnh decision_threshold trên validation trước khi test.",
        transform=ax_thresh.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef3c7", "edgecolor": "#d97706", "alpha": 0.94},
    )

    fig.suptitle(
        f"M05 — Toàn cảnh 6 Metrics Validation CV trên 4 Mô hình Chính thức (n = {n_off_txt})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        f"Tách riêng rbf_svm (chạy trên {n_aux_txt} mẫu với class_weight='balanced') "
        f"khỏi so sánh trực tiếp 4 mô hình {n_off_txt} mẫu.",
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

    official_time_sorted = official_df.sort_values("training_time_seconds", ascending=True)
    combined = pd.concat([official_time_sorted, aux_df], ignore_index=True)

    fig, (ax_time, ax_trade) = plt.subplots(1, 2, figsize=(14.2, 5.6))

    y_pos = np.arange(len(combined), dtype=float)
    times = combined["training_time_seconds"].to_numpy(dtype=float)
    is_aux = (combined["evaluation_scope"] != OFFICIAL_SCOPE).to_numpy()
    y_labels = [
        _display_name(str(row["model_name"]), int(row["n_train_samples"]))
        for _, row in combined.iterrows()
    ]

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
            n_aux_row = int(combined.iloc[idx]["n_train_samples"])
            aux_tag = f"{n_aux_row // 1000}k" if n_aux_row % 1000 == 0 else f"{n_aux_row:,}"
            label_txt = f"{times[idx]:.2f}s ({aux_tag} aux)"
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
        n_aux_row = int(row["n_train_samples"])
        aux_tag = f"{n_aux_row // 1000}k" if n_aux_row % 1000 == 0 else f"{n_aux_row:,}"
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
            label=f"Phụ trợ: RBF SVM ({aux_tag} subsample)",
        )
        dx, dy, ha = offsets.get(name, (8, 8, "left"))
        ax_trade.annotate(
            f"{_display_name(name, n_aux_row)}\n({ap:.4f}±{std:.4f}, {t:.2f}s)",
            xy=(t, ap),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.3,
            color="#92400e",
        )

    ax_trade.set_xscale("log")
    ax_trade.set_xlim(0.9, max(float(comparison_df["training_time_seconds"].max()) * 3.0, 800.0))
    y_min = max(
        0.32,
        float((comparison_df["average_precision_mean"] - comparison_df["average_precision_std"]).min()) - 0.018,
    )
    y_max = min(
        0.48,
        float((comparison_df["average_precision_mean"] + comparison_df["average_precision_std"]).max()) + 0.032,
    )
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
        "Lưu ý: Thực nghiệm chạy trên máy khác nhau của từng thành viên; "
        "KNN bị chi phối bởi chi phí query brute-force trên 5 fold.",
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
