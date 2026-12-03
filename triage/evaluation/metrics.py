"""Core classification metrics.

Decision rule (ADR-008)
-----------------------
RED is a *safety* class: the operating point is chosen for RED sensitivity, not for
argmax accuracy. With a threshold ``tau_red``:

    predict RED                         if p_RED >= tau_red
    otherwise argmax(p_GREEN, p_YELLOW)

With ``tau_red=None`` the rule is plain argmax.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    matthews_corrcoef,
    roc_auc_score,
)

from triage.core.types import CLASS_NAMES, NUM_CLASSES, RED


def check_inputs(y_true: Any, probs: Any) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[1] != NUM_CLASSES:
        raise ValueError(f"probs must have shape (N, {NUM_CLASSES}), got {p.shape}")
    if y.shape != (p.shape[0],):
        raise ValueError(f"y_true shape {y.shape} does not match probs {p.shape}")
    if y.size and (y.min() < 0 or y.max() >= NUM_CLASSES):
        raise ValueError("y_true contains invalid class indices")
    if not np.all(np.isfinite(p)) or (p < -1e-9).any():
        raise ValueError("probs must be finite and non-negative")
    if not np.allclose(p.sum(1), 1.0, atol=1e-4):
        raise ValueError("probs rows must sum to 1 (pass softmax outputs, not logits)")
    return y, p


def predict_labels(probs: np.ndarray, tau_red: float | None = None) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if tau_red is None:
        return p.argmax(1)
    pred = np.where(p[:, 1] > p[:, 0], 1, 0)  # ties go to the less severe class (GREEN)
    pred[p[:, RED] >= tau_red] = RED
    return pred


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int = NUM_CLASSES) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def per_class_stats(cm: np.ndarray) -> dict[str, dict[str, float]]:
    """One-vs-rest sensitivity (recall), specificity, PPV (precision), NPV, F1 and support."""
    total = cm.sum()
    out: dict[str, dict[str, float]] = {}
    for k, name in enumerate(CLASS_NAMES[: cm.shape[0]]):
        tp = cm[k, k]
        fn = cm[k].sum() - tp
        fp = cm[:, k].sum() - tp
        tn = total - tp - fn - fp
        sens, ppv = _safe_div(tp, tp + fn), _safe_div(tp, tp + fp)
        out[name] = {
            "sensitivity": sens,
            "specificity": _safe_div(tn, tn + fp),
            "ppv": ppv,
            "npv": _safe_div(tn, tn + fn),
            "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
            "support": int(tp + fn),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }
    return out


def classification_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(y_true, y_pred)
    stats = per_class_stats(cm)
    support = np.array([stats[c]["support"] for c in CLASS_NAMES])
    f1 = np.array([stats[c]["f1"] for c in CLASS_NAMES])
    sens = np.array([stats[c]["sensitivity"] for c in CLASS_NAMES])
    present = support > 0
    return {
        "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan"),
        "balanced_accuracy": float(np.nanmean(sens[present])) if present.any() else float("nan"),
        "macro_f1": float(np.nanmean(np.where(np.isnan(f1), 0.0, f1)[present])),
        "weighted_f1": float(np.nansum(np.nan_to_num(f1) * support) / max(support.sum(), 1)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float("nan"),
        "quadratic_kappa": _qwk(y_true, y_pred),
    }


def _qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(np.unique(np.concatenate([y_true, y_pred]))) < 2:
        return float("nan")
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=list(range(NUM_CLASSES))))


def discrimination(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Threshold-free metrics: one-vs-rest ROC-AUC and PR-AUC per class, macro and micro.

    A class with no positives (or no negatives) in ``y_true`` gets NaN and is left out of
    the macro average. ``n_classes_in_macro`` says how many classes were averaged.
    """
    y, p = check_inputs(y_true, probs)
    onehot = np.eye(NUM_CLASSES, dtype=int)[y]
    auc, ap = {}, {}
    for k, name in enumerate(CLASS_NAMES):
        pos = onehot[:, k]
        if 0 < pos.sum() < len(pos):
            auc[name] = float(roc_auc_score(pos, p[:, k]))
            ap[name] = float(average_precision_score(pos, p[:, k]))
        else:
            auc[name] = ap[name] = float("nan")
    valid = [v for v in auc.values() if not np.isnan(v)]
    micro = (
        float(roc_auc_score(onehot.ravel(), p.ravel()))
        if 0 < onehot.sum() < onehot.size and len(valid) > 0
        else float("nan")
    )
    return {
        "auc": auc,
        "pr_auc": ap,
        "prevalence": {n: float(onehot[:, k].mean()) for k, n in enumerate(CLASS_NAMES)},
        "macro_auc": float(np.mean(valid)) if valid else float("nan"),
        "micro_auc": micro,
        "red_auc": auc["RED"],
        "n_classes_in_macro": len(valid),
    }


def binary_at_threshold(y_bin: np.ndarray, score: np.ndarray, tau: float) -> dict[str, float]:
    """Sensitivity/specificity/PPV/NPV for ``score >= tau``."""
    y = np.asarray(y_bin, bool)
    pred = np.asarray(score) >= tau
    tp, fn = int((pred & y).sum()), int((~pred & y).sum())
    fp, tn = int((pred & ~y).sum()), int((~pred & ~y).sum())
    return {
        "tau": float(tau),
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "ppv": _safe_div(tp, tp + fp),
        "npv": _safe_div(tn, tn + fn),
        "alert_rate": _safe_div(tp + fp, len(y)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def roc_points(y_bin: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fpr, tpr, thresholds), with thresholds descending; thresholds[0] = +inf."""
    y = np.asarray(y_bin, bool)
    s = np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    P, N = max(y.sum(), 1), max((~y).sum(), 1)
    return np.r_[0.0, fps / N], np.r_[0.0, tps / P], np.r_[np.inf, s[distinct]]


def threshold_for_sensitivity(y_bin: np.ndarray, score: np.ndarray, target: float) -> float:
    """Largest threshold whose sensitivity is >= ``target`` (keeps specificity as high as possible).

    Used on the VALIDATION set to set the RED alert threshold tau. Never tune it on test.
    """
    if not 0 < target <= 1:
        raise ValueError("target sensitivity must be in (0, 1]")
    y = np.asarray(y_bin, bool)
    if y.sum() == 0:
        raise ValueError("no positive cases; cannot choose a sensitivity threshold")
    pos_scores = np.sort(np.asarray(score, float)[y])[::-1]
    k = int(np.ceil(target * len(pos_scores)))  # need at least k positives at or above tau
    return float(pos_scores[k - 1])


def sensitivity_at_specificity(y_bin: np.ndarray, score: np.ndarray, spec: float) -> float:
    fpr, tpr, _ = roc_points(y_bin, score)
    ok = fpr <= (1 - spec) + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def specificity_at_sensitivity(y_bin: np.ndarray, score: np.ndarray, sens: float) -> float:
    fpr, tpr, _ = roc_points(y_bin, score)
    ok = tpr >= sens - 1e-12
    return float(1 - fpr[ok].min()) if ok.any() else 0.0
