"""Confidence intervals.

* **Patient-level (cluster) bootstrap.** Resample *patients* with replacement and keep all of
  each patient's clips. Clips from one patient are correlated, so resampling clips would give
  CIs that are too narrow.
* **Wilson score interval** for a single proportion (e.g. RED sensitivity with few RED cases).
  It behaves well near 0 or 1 and for small n, unlike the normal approximation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy import stats

MetricFn = Callable[[np.ndarray, np.ndarray], Mapping[str, Any]]


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """{'auc': {'RED': .9}} -> {'auc.RED': .9}; non-numeric values are dropped."""
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(flatten(v, key + "."))
        elif isinstance(v, int | float | np.floating | np.integer) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def bootstrap_ci(
    fn: MetricFn,
    y_true: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Percentile CIs for every scalar returned by ``fn(y, probs)``.

    Returns {metric: {"point", "lo", "hi", "n_valid"}}. ``n_valid`` counts the resamples where
    the metric was defined (e.g. RED AUC is undefined in a resample without any RED patients).
    """
    y = np.asarray(y_true)
    p = np.asarray(probs)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    n_groups = len(members)
    point = flatten(fn(y, p))
    samples: dict[str, list[float]] = {k: [] for k in point}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, n_groups, n_groups)
        idx = np.concatenate([members[g] for g in pick])
        try:
            vals = flatten(fn(y[idx], p[idx]))
        except ValueError:
            continue
        for k in point:
            v = vals.get(k, float("nan"))
            if np.isfinite(v):
                samples[k].append(v)
    out: dict[str, dict[str, float]] = {}
    for k, pt in point.items():
        s = np.asarray(samples[k])
        lo, hi = np.quantile(s, [alpha / 2, 1 - alpha / 2]) if len(s) >= 20 else (np.nan, np.nan)
        out[k] = {"point": pt, "lo": float(lo), "hi": float(hi), "n_valid": int(len(s))}
    return out
