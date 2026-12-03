"""Comparing models on the same test patients.

* **DeLong test** (DeLong et al. 1988; fast algorithm by Sun & Xu 2014) for two *correlated*
  ROC-AUCs on the same cases. Used for the binary RED-vs-rest AUC, the safety-critical one.
* **Paired patient-level bootstrap** of the difference in any metric (e.g. macro AUC).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from triage.evaluation.bootstrap import MetricFn


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _delong_cov(y_bin: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """scores: (k, n). Returns (aucs (k,), covariance (k, k))."""
    y = np.asarray(y_bin, bool)
    pos, neg = scores[:, y], scores[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        raise ValueError("DeLong needs at least 2 positive and 2 negative cases")
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.concatenate([pos, neg], axis=1)])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_ci(y_bin: np.ndarray, score: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    aucs, cov = _delong_cov(y_bin, np.asarray(score, float)[None, :])
    se = float(np.sqrt(cov[0, 0]))
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "auc": float(aucs[0]),
        "se": se,
        "lo": max(0.0, aucs[0] - z * se),
        "hi": min(1.0, aucs[0] + z * se),
    }


def delong_test(y_bin: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict[str, float]:
    """Two-sided test of H0: AUC_a == AUC_b on the same cases."""
    aucs, cov = _delong_cov(y_bin, np.vstack([score_a, score_b]).astype(float))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = float(aucs[0] - aucs[1])
    if var <= 0:
        z, p = (0.0, 1.0) if diff == 0 else (float("inf"), 0.0)
    else:
        z = diff / float(np.sqrt(var))
        p = float(2 * stats.norm.sf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": diff, "z": float(z), "p_value": p}


def paired_bootstrap_diff(
    fn: MetricFn,
    key: str,
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """CI of metric(a) − metric(b) using the *same* patient resamples for both models."""
    from triage.evaluation.bootstrap import flatten

    y = np.asarray(y_true)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)

    def val(probs: np.ndarray, idx: np.ndarray) -> float:
        return flatten(fn(y[idx], probs[idx])).get(key, float("nan"))

    full = np.arange(len(y))
    point = val(probs_a, full) - val(probs_b, full)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        try:
            delta = val(probs_a, idx) - val(probs_b, idx)
        except ValueError:
            continue
        if np.isfinite(delta):
            diffs.append(delta)
    d = np.asarray(diffs)
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2]) if len(d) >= 20 else (np.nan, np.nan)
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else float("nan")
    return {"metric": key, "diff": float(point), "lo": float(lo), "hi": float(hi), "p_value": p}
