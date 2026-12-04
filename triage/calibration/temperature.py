"""Temperature scaling (Guo et al. 2017).

Deep networks trained with cross-entropy are usually over-confident. Temperature scaling divides
all logits by one scalar T > 0 before the softmax and picks T to minimise the negative
log-likelihood (NLL) on held-out validation data:

    p = softmax(z / T)        T > 1 softens (less confident), T < 1 sharpens

Why this method: it has one parameter, so it cannot overfit a small validation set the way
histogram binning or isotonic regression can; it never changes the argmax, so accuracy is
untouched; and the NLL is a proper scoring rule, so minimising it targets calibration directly.
NLL is convex in 1/T, so a bounded 1-D search finds the global optimum.

What it cannot fix: miscalibration that differs between classes or between subgroups (one T for
everything). That is why class-wise ECE and subgroup calibration are still reported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return softmax(np.asarray(logits, float) / temperature)


def nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    z = np.asarray(logits, float) / temperature
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(y)), np.asarray(y, int)].mean())


@dataclass
class TemperatureResult:
    temperature: float
    nll_before: float
    nll_after: float
    n: int
    degenerate: (
        bool  # validation already fitted perfectly, or the optimum hit a search bound: T is not meaningful
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_temperature(
    logits: np.ndarray, y: np.ndarray, bounds: tuple[float, float] = (0.05, 20.0)
) -> TemperatureResult:
    z = np.asarray(logits, float)
    y = np.asarray(y, int)
    if z.ndim != 2 or len(z) != len(y) or len(y) == 0:
        raise ValueError("logits must be (n, k) with one label per row")
    if not np.isfinite(z).all():
        raise ValueError("logits contain NaN or inf")
    lo, hi = bounds
    before = nll(z, y, 1.0)
    if before < 1e-9:  # every validation clip already predicted with certainty: nothing to calibrate
        return TemperatureResult(1.0, before, before, len(y), True)
    # optimise u = log T: unconstrained scale, symmetric around T = 1
    res = minimize_scalar(
        lambda u: nll(z, y, float(np.exp(u))),
        bounds=(np.log(lo), np.log(hi)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    T = float(np.exp(res.x))
    after = nll(z, y, T)
    if after > before:  # numerical safety: never return something worse than no scaling
        T, after = 1.0, before
    at_bound = bool(np.isclose(T, lo, rtol=1e-3) or np.isclose(T, hi, rtol=1e-3))
    # NLL ≈ 0 after scaling: validation is perfectly separated and T only makes the model "certain"
    return TemperatureResult(T, before, after, len(y), at_bound or after < 1e-9)
