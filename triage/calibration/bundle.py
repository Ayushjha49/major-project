"""Temperature + τ fitted together on validation, saved as ``calibration.json``.

The guard: ``fit_calibration`` takes the split label of every row and raises ``SplitError`` unless
all of them are "val". Tuning T or τ on test would leak test information into the operating point
and inflate the reported sensitivity; the test split is used once, for final reporting (PROJECT_RULES.md).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from triage.calibration.temperature import TemperatureResult, apply_temperature, fit_temperature
from triage.calibration.threshold import ThresholdResult, choose_red_threshold
from triage.evaluation.calibration_metrics import calibration_report


class SplitError(RuntimeError):
    """Calibration was asked to fit on data that is not the validation split."""


@dataclass
class CalibrationResult:
    temperature: float
    tau: float
    target_sensitivity: float
    temperature_fit: TemperatureResult
    threshold_fit: ThresholdResult
    ece_before: float
    ece_after: float
    sources: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def calibrated_probs(self, logits: np.ndarray) -> np.ndarray:
        return apply_temperature(logits, self.temperature)

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "tau": self.tau,
            "target_sensitivity": self.target_sensitivity,
            "temperature_fit": self.temperature_fit.to_dict(),
            "threshold_fit": self.threshold_fit.to_dict(),
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "fitted_on": "val",
            "sources": self.sources,
            "meta": self.meta,
        }

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: Path | str) -> CalibrationResult:
        d = json.loads(Path(path).read_text())
        tf, th = d["temperature_fit"], d["threshold_fit"]
        th["val_sensitivity_ci"] = tuple(th["val_sensitivity_ci"])
        return cls(
            temperature=d["temperature"],
            tau=d["tau"],
            target_sensitivity=d["target_sensitivity"],
            temperature_fit=TemperatureResult(**tf),
            threshold_fit=ThresholdResult(**th),
            ece_before=d["ece_before"],
            ece_after=d["ece_after"],
            sources=d.get("sources", []),
            meta=d.get("meta", {}),
        )


def fit_calibration(
    logits: np.ndarray,
    y_true: np.ndarray,
    splits: Any,
    *,
    target_sensitivity: float = 0.85,
    min_red: int = 20,
    ece_bins: int = 15,
    sources: Any = None,
    meta: dict[str, Any] | None = None,
) -> CalibrationResult:
    split_values = set(np.asarray(splits, dtype=object).tolist())
    if split_values != {"val"}:
        raise SplitError(
            f"calibration must be fitted on the validation split only, got splits {sorted(split_values)}"
        )
    z, y = np.asarray(logits, float), np.asarray(y_true, int)
    tf = fit_temperature(z, y)
    probs = apply_temperature(z, tf.temperature)
    th = choose_red_threshold(y, probs, target_sensitivity, min_red)
    ece_b = calibration_report(y, apply_temperature(z, 1.0), n_bins=ece_bins)["ece"]
    ece_a = calibration_report(y, probs, n_bins=ece_bins)["ece"]
    src = sorted({str(s) for s in np.asarray(sources, dtype=object).tolist()}) if sources is not None else []
    return CalibrationResult(
        tf.temperature, th.tau, target_sensitivity, tf, th, ece_b, ece_a, src, meta or {}
    )
