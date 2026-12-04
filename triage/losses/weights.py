"""Class-weight schemes for imbalanced data (no torch; returns numpy).

All schemes are rescaled so the weights average 1 over classes, which keeps the loss scale (and
therefore a tuned learning rate) comparable between schemes.

* ``none``          all ones
* ``inverse``       w_c ∝ 1 / n_c
* ``sqrt_inverse``  w_c ∝ 1 / sqrt(n_c)  (milder)
* ``effective``     w_c ∝ (1 − β) / (1 − β^n_c)  (Cui et al. 2019, "effective number of samples")
* ``fixed``         explicit values, e.g. the proposal's GREEN 1, YELLOW 1.5, RED 5
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SCHEMES = ("none", "inverse", "sqrt_inverse", "effective", "fixed")


def class_weights(
    counts: Sequence[int] | np.ndarray | None = None,
    scheme: str = "inverse",
    *,
    beta: float = 0.999,
    values: Sequence[float] | None = None,
) -> np.ndarray:
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")
    if scheme == "fixed":
        if values is None:
            raise ValueError("scheme 'fixed' needs values")
        w = np.asarray(values, float)
    else:
        if counts is None:
            raise ValueError(f"scheme {scheme!r} needs class counts")
        n = np.asarray(counts, float)
        if (n <= 0).any():
            raise ValueError(f"every class needs at least one training example, got counts {n.tolist()}")
        if scheme == "none":
            w = np.ones_like(n)
        elif scheme == "inverse":
            w = 1.0 / n
        elif scheme == "sqrt_inverse":
            w = 1.0 / np.sqrt(n)
        else:
            if not 0 < beta < 1:
                raise ValueError("beta must be in (0, 1)")
            w = (1 - beta) / (1 - beta**n)
    if (w <= 0).any():
        raise ValueError("class weights must be positive")
    return w / w.mean()
