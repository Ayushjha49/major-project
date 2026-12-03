"""Clinically meaningful metrics beyond AUC.

* **Under-triage**: predicted less severe than the truth (``pred < true``). This is the
  dangerous error. *Critical under-triage* = a true RED patient not flagged RED.
* **Over-triage**: predicted more severe than the truth. It wastes scarce resources.
* **Decision curve analysis** (Vickers & Elkin 2006): the net benefit of acting on the RED
  alert at a threshold probability p_t, compared with "alert everyone" and "alert no one":
  ``NB = TP/N − FP/N · p_t / (1 − p_t)``.
* **Alert burden**: alerts per hour of ED operation. If the burden is too high, nurses stop
  responding (alarm fatigue).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from triage.core.types import RED


def triage_error_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y, yp = np.asarray(y_true), np.asarray(y_pred)
    n = len(y)
    red = y == RED
    return {
        "under_triage_rate": float((yp < y).mean()) if n else float("nan"),
        "over_triage_rate": float((yp > y).mean()) if n else float("nan"),
        "correct_rate": float((yp == y).mean()) if n else float("nan"),
        "critical_under_triage_rate": float((yp[red] != RED).mean()) if red.any() else float("nan"),
        "red_as_green_rate": float((yp[red] == 0).mean()) if red.any() else float("nan"),
        "n_red": int(red.sum()),
    }


def net_benefit(y_bin: np.ndarray, score: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y_bin, bool)
    s = np.asarray(score, float)
    n = len(y)
    prev = y.mean()
    rows = []
    for pt in thresholds:
        w = pt / (1 - pt)
        act = s >= pt
        tp, fp = (act & y).sum(), (act & ~y).sum()
        rows.append(
            {
                "threshold": float(pt),
                "model": tp / n - fp / n * w,
                "treat_all": prev - (1 - prev) * w,
                "treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def alert_burden(alerts: np.ndarray, arrival_ts: pd.Series | None) -> dict[str, Any]:
    a = np.asarray(alerts, bool)
    out: dict[str, Any] = {
        "n_alerts": int(a.sum()),
        "alert_rate": float(a.mean()) if len(a) else float("nan"),
    }
    if arrival_ts is not None:
        ts = pd.to_datetime(arrival_ts)
        if ts.notna().sum() >= 2:
            hours = (ts.max() - ts.min()).total_seconds() / 3600
            if hours > 0:
                out["alerts_per_hour"] = float(a.sum() / hours)
                out["alerts_per_day"] = float(a.sum() / hours * 24)
                out["span_hours"] = float(hours)
    return out


def sensitivity_at_alert_rate(y_bin: np.ndarray, score: np.ndarray, rate: float) -> dict[str, float]:
    """If staff can handle alerts for a fraction ``rate`` of arrivals, how many REDs are caught?"""
    y = np.asarray(y_bin, bool)
    s = np.asarray(score, float)
    k = max(1, int(np.floor(rate * len(s))))
    tau = float(np.sort(s)[::-1][k - 1])
    flagged = s >= tau
    return {
        "alert_rate": float(flagged.mean()),
        "tau": tau,
        "sensitivity": float((flagged & y).sum() / y.sum()) if y.any() else float("nan"),
    }
