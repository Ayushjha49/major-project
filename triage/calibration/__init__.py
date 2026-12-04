"""Post-hoc calibration and the RED alert threshold, fitted on the VALIDATION split only.

* ``fit_temperature``       one scalar T: calibrated probs = softmax(logits / T)  (Guo et al. 2017)
* ``choose_red_threshold``  τ = largest threshold with validation RED sensitivity ≥ target (ADR-008)
* ``fit_calibration``       both, with a guard that refuses any non-validation data (``SplitError``)

No torch: the same code runs after training and inside the inference engine.
"""

from triage.calibration.bundle import CalibrationResult, SplitError, fit_calibration
from triage.calibration.temperature import TemperatureResult, apply_temperature, fit_temperature, softmax
from triage.calibration.threshold import ThresholdResult, choose_red_threshold

__all__ = [
    "CalibrationResult",
    "SplitError",
    "TemperatureResult",
    "ThresholdResult",
    "apply_temperature",
    "choose_red_threshold",
    "fit_calibration",
    "fit_temperature",
    "softmax",
]
