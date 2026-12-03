"""Static report figures (matplotlib, PNG). Every figure has a table equivalent in the report.

Colour roles follow the dataviz reference palette:
* triage classes use the fixed *status* colours (always shown with a text label),
* models being compared use the categorical slots in fixed order,
* confusion matrices use one sequential blue ramp,
* grid and axes are recessive; one y-axis per panel; 2 px lines.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from triage.core.types import CLASS_NAMES, RED  # noqa: E402
from triage.evaluation.calibration_metrics import reliability_curve  # noqa: E402
from triage.evaluation.metrics import roc_points  # noqa: E402

CLASS_COLORS = {"GREEN": "#0aac23", "YELLOW": "#d28e05", "RED": "#dc3c3d"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "legend.frameon": False,
    }
)


def _watermark(fig: plt.Figure, text: str | None) -> None:
    if text:
        fig.text(
            0.5,
            0.5,
            text,
            fontsize=13,
            color="#dc3c3d",
            alpha=0.18,
            ha="center",
            va="center",
            rotation=25,
            weight="bold",
        )


def _save(fig: plt.Figure, path: Path, watermark: str | None) -> Path:
    _watermark(fig, watermark)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_roc(y: np.ndarray, probs: np.ndarray, path: Path, watermark: str | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", label="chance")
    for k, name in enumerate(CLASS_NAMES):
        pos = y == k
        if 0 < pos.sum() < len(y):
            fpr, tpr, _ = roc_points(pos, probs[:, k])
            from sklearn.metrics import roc_auc_score

            auc = roc_auc_score(pos, probs[:, k])
            ax.plot(fpr, tpr, color=CLASS_COLORS[name], label=f"{name} vs rest (AUC {auc:.3f})")
    ax.set(
        xlabel="1 − specificity (false-positive rate)",
        ylabel="Sensitivity (true-positive rate)",
        title="ROC curves (one-vs-rest)",
        xlim=(0, 1),
        ylim=(0, 1.01),
    )
    ax.legend(loc="lower right")
    return _save(fig, path, watermark)


def plot_pr(y: np.ndarray, probs: np.ndarray, path: Path, watermark: str | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for k, name in enumerate(CLASS_NAMES):
        pos = y == k
        if 0 < pos.sum() < len(y):
            prec, rec, _ = precision_recall_curve(pos, probs[:, k])
            ax.plot(rec, prec, color=CLASS_COLORS[name], label=f"{name} (prevalence {pos.mean():.2f})")
            ax.axhline(pos.mean(), color=CLASS_COLORS[name], lw=1, ls=":")
    ax.set(
        xlabel="Recall (sensitivity)",
        ylabel="Precision (PPV)",
        title="Precision–recall (dotted = chance)",
        xlim=(0, 1),
        ylim=(0, 1.01),
    )
    ax.legend(loc="lower left")
    return _save(fig, path, watermark)


def plot_confusion(cm: np.ndarray, path: Path, watermark: str | None = None) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), gridspec_kw={"wspace": 0.45})
    row = cm.sum(1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    for ax, mat, title, fmt in (
        (axes[0], cm, "Counts", "{:d}"),
        (axes[1], norm, "Row-normalised (recall)", "{:.2f}"),
    ):
        ax.imshow(mat, cmap=SEQ_BLUE, vmin=0, vmax=mat.max() if mat.max() > 0 else 1)
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                dark = val > 0.6 * (mat.max() or 1)
                ax.text(
                    j,
                    i,
                    fmt.format(int(val) if fmt == "{:d}" else val),
                    ha="center",
                    va="center",
                    color="white" if dark else TEXT,
                    fontsize=10,
                )
        ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        ax.set(xlabel="Predicted", ylabel="True", title=title)
    fig.suptitle("Confusion matrix (below diagonal = under-triage)", fontsize=10)
    return _save(fig, path, watermark)


def plot_reliability(
    curves: Mapping[str, tuple[np.ndarray, np.ndarray]],
    path: Path,
    n_bins: int = 10,
    watermark: str | None = None,
) -> Path:
    """curves: label -> (confidence, correct). Top panel = reliability, bottom = sample counts."""
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(4.4, 5), height_ratios=[3, 1], sharex=True)
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", label="perfect calibration")
    for i, (label, (conf, correct)) in enumerate(curves.items()):
        rc = reliability_curve(conf, correct, n_bins)
        ax.plot(rc["confidence"], rc["accuracy"], marker="o", ms=4, color=SERIES[i], label=label)
        axh.hist(conf, bins=rc["edges"], color=SERIES[i], alpha=0.5, label=label)
    ax.set(ylabel="Observed frequency", title="Reliability diagram", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="upper left")
    axh.set(xlabel="Predicted probability", ylabel="Clips")
    return _save(fig, path, watermark)


def plot_decision_curve(dca: pd.DataFrame, path: Path, watermark: str | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.plot(dca.threshold, dca.model, color=SERIES[0], label="model (RED alert)")
    ax.plot(dca.threshold, dca.treat_all, color=SERIES[1], ls="--", label="alert everyone")
    ax.plot(dca.threshold, dca.treat_none, color=TEXT2, lw=1, label="alert no one")
    top = max(float(dca[["model", "treat_all"]].max().max()), 0.01)
    ax.set(
        xlabel="Threshold probability p_t",
        ylabel="Net benefit",
        title="Decision curve — RED alert",
        ylim=(-0.05 * top * 4, top * 1.15),
    )
    ax.legend(loc="upper right")
    return _save(fig, path, watermark)


def plot_red_score_distribution(
    y: np.ndarray, p_red: np.ndarray, tau: float | None, path: Path, watermark: str | None = None
) -> Path:
    fig, axes = plt.subplots(len(CLASS_NAMES), 1, figsize=(4.6, 4.6), sharex=True)
    bins = np.linspace(0, 1, 26)
    for k, (ax, name) in enumerate(zip(axes, CLASS_NAMES, strict=True)):
        ax.hist(p_red[y == k], bins=bins, color=CLASS_COLORS[name], rwidth=0.9)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=3))
        ax.set_ylabel(f"true {name}\n(n={int((y == k).sum())})", rotation=0, ha="right", va="center")
        if tau is not None:
            ax.axvline(tau, color=TEXT, lw=1, ls="--")
    axes[0].set_title("Calibrated p(RED) by true class" + (f" — dashed line = τ ({tau:.2f})" if tau else ""))
    axes[-1].set_xlabel("p(RED)")
    return _save(fig, path, watermark)


def plot_model_roc(
    y_bin: np.ndarray, scores: Mapping[str, np.ndarray], path: Path, title: str, watermark: str | None = None
) -> Path:
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", label="chance")
    from sklearn.metrics import roc_auc_score

    for i, (name, s) in enumerate(scores.items()):
        fpr, tpr, _ = roc_points(y_bin, s)
        ax.plot(fpr, tpr, color=SERIES[i % len(SERIES)], label=f"{name} (AUC {roc_auc_score(y_bin, s):.3f})")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", title=title, xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path, watermark)


__all__ = [
    "RED",
    "plot_roc",
    "plot_pr",
    "plot_confusion",
    "plot_reliability",
    "plot_decision_curve",
    "plot_red_score_distribution",
    "plot_model_roc",
]
