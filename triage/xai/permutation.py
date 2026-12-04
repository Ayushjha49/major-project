"""Permutation importance of the clip-level pose features for the classical baselines (no torch).

For each feature: shuffle its column (breaking its link to the label while keeping its
distribution), re-score, and record the drop in the chosen metric; repeat ``n_repeats`` times.
Model-agnostic, so logistic regression and gradient boosting are explained the same way.

Use the **validation** split: features are ranked on data the model was not fitted on, and the test
split stays untouched. Correlated features share importance (shuffling one leaves its partner
intact), so a low score does not prove a feature is useless (ADR-038).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from triage.evaluation.metrics import discrimination

METRICS = ("red_auc", "macro_auc")


def permutation_importance(
    predict_proba: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    y: np.ndarray,
    rng: np.random.Generator,
    metric: str = "red_auc",
    n_repeats: int = 10,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Rows: feature, importance (mean drop), std, baseline score; sorted by importance."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    y = np.asarray(y, dtype=int)

    def score(df: pd.DataFrame) -> float:
        return float(discrimination(y, predict_proba(df))[metric])

    base = score(X)
    if np.isnan(base):
        raise ValueError(f"{metric} is undefined on these labels (a class is missing)")
    rows = []
    for f in features or list(X.columns):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            drops.append(base - score(Xp))
        rows.append({"feature": f, "importance": float(np.mean(drops)), "std": float(np.std(drops)),
                     "baseline": base, "metric": metric})  # fmt: skip
    return pd.DataFrame(rows).sort_values("importance", ascending=False, ignore_index=True)
