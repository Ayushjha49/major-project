"""Calibration metrics: is a predicted 30 % really right about 30 % of the time?

* ECE (Expected Calibration Error): bin predictions by confidence and take the weighted mean
  of |accuracy − confidence|. ``strategy='uniform'`` uses equal-width bins (classic, Guo et
  al. 2017). ``'quantile'`` uses equal-mass bins (adaptive ECE, less sensitive to empty bins).
* ``mode='top'`` uses the top-label confidence. ``mode='classwise'`` averages per-class ECE,
  which matters here because the RED probability itself drives alerts.
* MCE: the worst bin gap. Brier: mean squared error of the probability vector. NLL: log loss.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from triage.core.types import CLASS_NAMES, NUM_CLASSES
from triage.evaluation.metrics import check_inputs


def _bin_edges(conf: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "quantile":
        edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        return np.unique(edges)
    raise ValueError(f"unknown binning strategy {strategy!r}")


def reliability_curve(
    conf: np.ndarray, correct: np.ndarray, n_bins: int = 15, strategy: str = "uniform"
) -> dict[str, np.ndarray]:
    """Per-bin mean confidence, observed frequency and count (empty bins dropped)."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    edges = _bin_edges(conf, n_bins, strategy)
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, len(edges) - 2)
    count = np.bincount(idx, minlength=len(edges) - 1)
    s_conf = np.bincount(idx, weights=conf, minlength=len(edges) - 1)
    s_acc = np.bincount(idx, weights=correct, minlength=len(edges) - 1)
    keep = count > 0
    return {
        "confidence": s_conf[keep] / count[keep],
        "accuracy": s_acc[keep] / count[keep],
        "count": count[keep],
        "edges": edges,
    }


def _ece_mce(conf: np.ndarray, correct: np.ndarray, n_bins: int, strategy: str) -> tuple[float, float]:
    rc = reliability_curve(conf, correct, n_bins, strategy)
    if rc["count"].sum() == 0:
        return float("nan"), float("nan")
    gap = np.abs(rc["accuracy"] - rc["confidence"])
    return float((gap * rc["count"]).sum() / rc["count"].sum()), float(gap.max())


def calibration_report(
    y_true: Any, probs: Any, n_bins: int = 15, strategy: str = "uniform"
) -> dict[str, Any]:
    y, p = check_inputs(y_true, probs)
    pred = p.argmax(1)
    top_conf = p.max(1)
    ece_top, mce_top = _ece_mce(top_conf, pred == y, n_bins, strategy)
    ece_ada, _ = _ece_mce(top_conf, pred == y, n_bins, "quantile")
    classwise = {}
    for k, name in enumerate(CLASS_NAMES):
        classwise[name] = _ece_mce(p[:, k], y == k, n_bins, strategy)[0]
    onehot = np.eye(NUM_CLASSES)[y]
    return {
        "ece": ece_top,
        "ece_adaptive": ece_ada,
        "mce": mce_top,
        "ece_classwise": classwise,
        "ece_classwise_mean": float(np.mean(list(classwise.values()))),
        "brier": float(((p - onehot) ** 2).sum(1).mean()),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
        "n_bins": n_bins,
        "strategy": strategy,
    }
