"""Error analysis: which patients does the model get wrong, and in what situations?

Missed REDs (false negatives) are the most important errors to review. The report lists them
with their activity tag and camera, so recurring failure modes (e.g. "seated patients",
"overhead camera") become visible and can be fed back into data collection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from triage.core.types import CLASS_NAMES, RED
from triage.evaluation.metrics import predict_labels

_META_COLS = ["clip_id", "patient_id", "activity_tag", "camera", "age", "sex"]


def _frame(y: np.ndarray, p: np.ndarray, yhat: np.ndarray, meta: pd.DataFrame | None) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "true": [CLASS_NAMES[i] for i in y],
            "pred": [CLASS_NAMES[i] for i in yhat],
            "p_green": p[:, 0],
            "p_yellow": p[:, 1],
            "p_red": p[:, RED],
        }
    )
    if meta is not None:
        m = meta.reset_index(drop=True)
        for c in _META_COLS:
            if c in m:
                df[c] = m[c].to_numpy()
    return df


def error_analysis(
    y_true: np.ndarray, probs: np.ndarray, meta: pd.DataFrame | None, tau_red: float | None, k: int = 10
) -> dict[str, pd.DataFrame]:
    y, p = np.asarray(y_true), np.asarray(probs)
    yhat = predict_labels(p, tau_red)
    df = _frame(y, p, yhat, meta)
    missed = df[(y == RED) & (yhat != RED)].sort_values("p_red").head(k)
    false_alerts = df[(y != RED) & (yhat == RED)].sort_values("p_red", ascending=False).head(k)
    out = {"missed_red": missed, "false_alerts": false_alerts}
    if "activity_tag" in df and df["activity_tag"].notna().any():
        g = df.assign(error=(y != yhat), under=(yhat < y)).groupby("activity_tag", dropna=True)
        out["by_activity"] = g.agg(
            n=("error", "size"), error_rate=("error", "mean"), under_triage_rate=("under", "mean")
        ).reset_index()
    return out
