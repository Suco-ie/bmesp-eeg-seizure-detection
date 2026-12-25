"""Journal-style figures generated from the exported experiment results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


COLORS = {
    "navy": "#17324D",
    "teal": "#0C8B8B",
    "amber": "#E08A1E",
    "red": "#C84B31",
    "grey": "#667085",
    "light": "#E9EEF3",
    "purple": "#6B5B95",
}
MODEL_COLORS = {"logreg": COLORS["teal"], "svm": COLORS["purple"], "rf": COLORS["navy"]}
MODEL_LABELS = {"logreg": "Logistic regression", "svm": "RBF SVM", "rf": "Random forest"}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#98A2B3",
            "axes.labelcolor": COLORS["navy"],
            "text.color": COLORS["navy"],
            "xtick.color": COLORS["navy"],
            "ytick.color": COLORS["navy"],
            "grid.color": "#D0D5DD",
            "grid.linewidth": 0.6,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_dataset_overview(summary: dict, path: Path) -> None:
    counts_raw = [summary["raw_class_counts"][str(i)] for i in range(1, 6)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    colors = [COLORS["red"], COLORS["grey"], COLORS["grey"], COLORS["grey"], COLORS["grey"]]
    bars = ax.bar(["1\nseizure", "2", "3", "4", "5"], counts_raw, color=colors, width=0.68)
    for bar, value in zip(bars, counts_raw):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 60, f"{value:,}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 2650)
    ax.set_ylabel("Segments")
    ax.set_xlabel("Original dataset label")
    ax.set_title("A  Five balanced original classes", loc="left")
    ax.grid(axis="y", alpha=0.55)
    ax.set_axisbelow(True)

    ax = axes[1]
    vals = [summary["binary_counts"]["non_seizure"], summary["binary_counts"]["seizure"]]
    bars = ax.barh(["Non-seizure", "Seizure"], vals, color=[COLORS["navy"], COLORS["red"]], height=0.55)
    for bar, value in zip(bars, vals):
        ax.text(value + 120, bar.get_y() + bar.get_height() / 2, f"{value:,} ({value/sum(vals):.0%})", va="center", fontsize=8.5)
    ax.set_xlim(0, 12200)
    ax.set_xlabel("Segments after binary relabelling")
    ax.set_title("B  Detection cohort is imbalanced", loc="left")
    ax.grid(axis="x", alpha=0.55)
    ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.2)
    _save(fig, path)


def plot_signal_examples(cohort, filtered: np.ndarray, path: Path) -> None:
    # One deterministic, amplitude-typical example from each raw class.
    rows = []
    for label in range(1, 6):
        idx = np.flatnonzero(cohort.labels == label)
        amplitude = np.std(cohort.signals[idx], axis=1)
        chosen = idx[np.argmin(np.abs(amplitude - np.median(amplitude)))]
        rows.append((label, chosen))
    fig, axes = plt.subplots(5, 1, figsize=(8.3, 6.0), sharex=True)
    t = np.arange(178) / 173.61
    for ax, (label, idx) in zip(axes, rows):
        color = COLORS["red"] if label == 1 else COLORS["teal"]
        ax.plot(t, filtered[idx], color=color, lw=1.35)
        ax.axhline(0, color="#98A2B3", lw=0.55, ls="--")
        name = "Seizure" if label == 1 else "Non-seizure"
        ax.set_ylabel("Amplitude")
        ax.text(
            0.995,
            0.88,
            f"Raw label {label} · {name} · max |x| = {np.max(np.abs(filtered[idx])):.0f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            color=color,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.4},
        )
        ax.grid(axis="y", alpha=0.35)
    axes[-1].set_xlabel("Time within segment (s); nominal sampling rate 173.61 Hz")
    fig.suptitle("Amplitude-typical band-pass-filtered segments from the five original classes", y=1.005, fontsize=11.2, fontweight="bold")
    fig.tight_layout(h_pad=0.5)
    _save(fig, path)


def plot_model_comparison(main: dict, path: Path) -> None:
    models = ["logreg", "svm", "rf"]
    metrics = [("f1", "F1 score"), ("balanced_accuracy", "Balanced accuracy"), ("roc_auc", "ROC-AUC"), ("average_precision", "PR-AUC (AP)")]
    fig, ax = plt.subplots(figsize=(8.4, 3.45))
    x = np.arange(len(metrics))
    width = 0.245
    for offset, model in zip([-width, 0, width], models):
        vals = [main[model]["metrics"][k] for k, _ in metrics]
        bars = ax.bar(x + offset, vals, width=width, label=MODEL_LABELS[model], color=MODEL_COLORS[model])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=0)
    ax.set_xticks(x, [name for _, name in metrics])
    ax.set_ylim(0.915, 1.006)
    ax.set_ylabel("Out-of-fold score")
    ax.set_title("Recording-disjoint 5-fold performance", loc="left")
    ax.grid(axis="y", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.27))
    fig.tight_layout()
    _save(fig, path)


def plot_roc_pr(binary: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.75))
    for model in ["logreg", "svm", "rf"]:
        color = MODEL_COLORS[model]
        fpr, tpr, _ = roc_curve(binary, scores[model])
        axes[0].plot(fpr, tpr, color=color, lw=1.8, label=MODEL_LABELS[model])
        precision, recall, _ = precision_recall_curve(binary, scores[model])
        axes[1].step(recall, precision, where="post", color=color, lw=1.8, label=MODEL_LABELS[model])
    axes[0].plot([0, 1], [0, 1], color="#98A2B3", ls="--", lw=0.9, label="Chance")
    axes[0].set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False-positive rate", ylabel="True-positive rate")
    axes[1].axhline(binary.mean(), color="#98A2B3", ls="--", lw=0.9, label="Prevalence (0.20)")
    axes[1].set(xlim=(0, 1), ylim=(0, 1.015), xlabel="Recall (sensitivity)", ylabel="Precision (PPV)")
    for ax, title in zip(axes, ["A  ROC curves", "B  Precision–recall curves"]):
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.5)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.035), fontsize=8.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.2)
    _save(fig, path)


def plot_confusion_matrices(binary: np.ndarray, main: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.05), gridspec_kw={"wspace": 0.13})
    for panel, (ax, model) in enumerate(zip(axes, ["logreg", "svm", "rf"])):
        pred = (main[model]["scores"] >= main[model]["threshold"]).astype(int)
        cm = confusion_matrix(binary, pred, labels=[0, 1])
        row_norm = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                color = "white" if row_norm[i, j] > 0.55 else COLORS["navy"]
                ax.text(j, i, f"{cm[i, j]:,}\n({row_norm[i, j]:.1%})", ha="center", va="center", color=color, fontsize=8.6, fontweight="bold")
        ax.set_xticks([0, 1], ["Non-seizure", "Seizure"], rotation=18, ha="right")
        ax.set_yticks([0, 1], ["Non-seizure", "Seizure"])
        if panel > 0:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="both", labelsize=8.3)
        ax.set_xlabel("Predicted label", fontsize=9)
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=9.6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Reference label")
    fig.subplots_adjust(left=0.095, right=0.895, bottom=0.24, top=0.9)
    cax = fig.add_axes([0.925, 0.24, 0.017, 0.66])
    colorbar = fig.colorbar(im, cax=cax)
    colorbar.set_label("Row-normalized proportion", fontsize=9)
    colorbar.ax.tick_params(labelsize=8.3)
    _save(fig, path)


def plot_leakage(row_metrics: dict, grouped_metrics: dict, path: Path) -> None:
    keys = [("f1", "F1"), ("balanced_accuracy", "Balanced\naccuracy"), ("roc_auc", "ROC-AUC"), ("average_precision", "PR-AUC")]
    x = np.arange(len(keys))
    width = 0.33
    fig, ax = plt.subplots(figsize=(7.5, 3.15))
    a = [row_metrics[k] for k, _ in keys]
    b = [grouped_metrics[k] for k, _ in keys]
    ax.bar(x - width / 2, a, width, label="Row-level random split (leaky)", color=COLORS["amber"])
    ax.bar(x + width / 2, b, width, label="Recording-disjoint split (primary)", color=COLORS["navy"])
    for offset, vals in [(-width / 2, a), (width / 2, b)]:
        for xx, value in zip(x + offset, vals):
            ax.text(xx, value + 0.001, f"{value:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x, [label for _, label in keys])
    ax.set_ylim(0.92, 1.007)
    ax.set_ylabel("Random-forest score")
    ax.grid(axis="y", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.39), ncol=2, fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def plot_feature_importance(importance: pd.DataFrame, path: Path) -> None:
    top = importance.head(15).iloc[::-1]
    colors = [COLORS["teal"] if f == "time" else COLORS["purple"] for f in top["family"]]
    labels = [name.replace("_", " ") for name in top["feature"]]
    fig, ax = plt.subplots(figsize=(7.1, 4.55))
    ax.barh(labels, top["importance"], color=colors, height=0.72)
    ax.set_xlabel("Mean decrease in impurity across the five training folds")
    ax.grid(axis="x", alpha=0.55)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=COLORS["teal"], label="Time domain"), Patch(color=COLORS["purple"], label="Spectral")], frameon=False, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def plot_error_analysis(recording_recall: pd.DataFrame, subtype_fpr: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.25), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.hist(recording_recall["seizure_recall"], bins=np.linspace(0, 1, 24), color=COLORS["red"], alpha=0.88, edgecolor="white")
    ax.axvline(recording_recall["seizure_recall"].median(), color=COLORS["navy"], ls="--", lw=1.2, label=f"Median = {recording_recall['seizure_recall'].median():.3f}")
    ax.set_xlabel("Recall for one seizure recording (23 segments)")
    ax.set_ylabel("Number of recordings")
    ax.set_title("A  Seizure recordings are heterogeneous", loc="left")
    ax.grid(axis="y", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.02, 0.96, f"n = {len(recording_recall)} recordings", transform=ax.transAxes, va="top", fontsize=8.2, color=COLORS["grey"])

    ax = axes[1]
    bars = ax.bar(subtype_fpr["raw_label"].astype(str), subtype_fpr["false_positive_rate"], color=[COLORS["amber"], COLORS["teal"], COLORS["purple"], COLORS["navy"]], width=0.65)
    for bar, value in zip(bars, subtype_fpr["false_positive_rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.00035, f"{value:.2%}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Original non-seizure class")
    ax.set_ylabel("False-positive rate")
    ax.set_ylim(0, max(subtype_fpr["false_positive_rate"]) * 1.28 + 0.001)
    ax.set_title("B  Errors differ by non-seizure origin", loc="left")
    ax.grid(axis="y", alpha=0.45)
    ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.0)
    _save(fig, path)

