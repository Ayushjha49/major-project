"""RED alert threshold τ (ADR-008).

Decision rule (``triage.evaluation.metrics.predict_labels``): RED if p_RED ≥ τ, else the more
likely of GREEN / YELLOW. τ is the **largest** threshold whose RED sensitivity on the validation
set is ≥ the target (default 0.85): the safety target is met on validation with as few alerts as
possible. It is chosen on *calibrated* probabilities, and the same temperature must be applied
before τ at test and inference time.

With few RED cases τ is unstable: with 3 RED clips, sensitivity can only be 0, 1/3, 2/3 or 1. The
result therefore reports the RED count and a Wilson interval for the validation sensitivity, and
flags ``stable = False`` when there are fewer than ``min_red`` RED cases.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from triage.core.logging import get_logger
from triage.core.types import RED
from triage.evaluation.bootstrap import wilson_ci
from triage.evaluation.metrics import binary_at_threshold, threshold_for_sensitivity

log = get_logger(__name__)


@dataclass
class ThresholdResult:
    tau: float
    target_sensitivity: float
    val_sensitivity: float
    val_sensitivity_ci: tuple[float, float]
    val_specificity: float
    val_alert_rate: float  # share of validation clips that would raise a RED alert
    n_red: int
    n: int
    stable: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def choose_red_threshold(
    y_true: np.ndarray, probs: np.ndarray, target_sensitivity: float = 0.85, min_red: int = 20
) -> ThresholdResult:
    y = np.asarray(y_true, int)
    p = np.asarray(probs, float)
    if p.ndim != 2 or p.shape[0] != len(y):
        raise ValueError("probs must be (n, 3) aligned with y_true")
    is_red = y == RED
    n_red = int(is_red.sum())
    if n_red == 0:
        raise ValueError("no RED cases in validation: τ cannot be chosen (collect more data or use k-fold)")
    tau = threshold_for_sensitivity(is_red, p[:, RED], target_sensitivity)
    stats = binary_at_threshold(is_red, p[:, RED], tau)
    tp = int(((p[:, RED] >= tau) & is_red).sum())
    stable = n_red >= min_red
    if not stable:
        log.warning(
            "only %d RED cases in validation (< %d): τ = %.4f is unstable; report it as such",
            n_red,
            min_red,
            tau,
        )
    return ThresholdResult(
        tau=float(tau),
        target_sensitivity=float(target_sensitivity),
        val_sensitivity=tp / n_red,
        val_sensitivity_ci=wilson_ci(tp, n_red),
        val_specificity=float(stats["specificity"]),
        val_alert_rate=float((p[:, RED] >= tau).mean()),
        n_red=n_red,
        n=len(y),
        stable=stable,
    )
