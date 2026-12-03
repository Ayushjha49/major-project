"""Subgroup (fairness / robustness) analysis by age, sex, time of arrival, camera and activity.

Subgroups with fewer than ``min_n`` patients or no RED cases are reported but flagged:
their metrics are too unstable to interpret.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from triage.core.types import RED
from triage.evaluation.metrics import binary_at_threshold, discrimination, predict_labels


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(age, errors="coerce"), [0, 40, 65, 200], right=False, labels=["18-39", "40-64", "65+"]
    ).astype("string")


def time_of_day(ts: pd.Series) -> pd.Series:
    h = pd.to_datetime(ts, errors="coerce").dt.hour
    return pd.cut(
        h, [0, 8, 16, 24], right=False, labels=["night 00-08", "day 08-16", "evening 16-24"]
    ).astype("string")


SUBGROUPS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "age_band": lambda m: age_band(m["age"]),
    "sex": lambda m: m["sex"].astype("string"),
    "time_of_day": lambda m: time_of_day(m["arrival_ts"]),
    "camera": lambda m: m["camera"].astype("string"),
    "activity_tag": lambda m: m["activity_tag"].astype("string"),
}
_REQUIRES = {"age_band": "age", "time_of_day": "arrival_ts"}


def subgroup_metrics(
    y_true: np.ndarray, probs: np.ndarray, meta: pd.DataFrame, tau_red: float | None, min_n: int = 30
) -> pd.DataFrame:
    y, p = np.asarray(y_true), np.asarray(probs)
    meta = meta.reset_index(drop=True)
    yhat = predict_labels(p, tau_red)
    rows = []
    for name, fn in SUBGROUPS.items():
        col = _REQUIRES.get(name, name)
        if col not in meta or meta[col].isna().all():
            continue
        values = fn(meta)
        for v in sorted(values.dropna().unique()):
            mask = (values == v).to_numpy()
            n_pat = meta.loc[mask, "patient_id"].nunique() if "patient_id" in meta else int(mask.sum())
            d = discrimination(y[mask], p[mask])
            tau = tau_red if tau_red is not None else 0.5
            b = binary_at_threshold(y[mask] == RED, p[mask, RED], tau)
            rows.append(
                {
                    "subgroup": name,
                    "value": str(v),
                    "n_clips": int(mask.sum()),
                    "n_patients": int(n_pat),
                    "n_red": int((y[mask] == RED).sum()),
                    "macro_auc": d["macro_auc"],
                    "red_auc": d["red_auc"],
                    "red_sensitivity": b["sensitivity"],
                    "red_specificity": b["specificity"],
                    "accuracy": float((yhat[mask] == y[mask]).mean()),
                    "flag": "small n" if n_pat < min_n else ("no RED" if not (y[mask] == RED).any() else ""),
                }
            )
    return pd.DataFrame(rows)
