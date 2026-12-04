"""Classical baselines on clip-level pose features (no torch).

Input ``X``: a DataFrame of named features (``triage.pose.features.feature_table``; NaN = not
computable, ADR-020). Output: ``predict_proba(X)`` of shape (n, 3) in the fixed class order
GREEN, YELLOW, RED (ADR-001), even if a class was absent from the training data (its column is
then 0 and a warning is logged; this can happen in small k-fold splits with few RED patients).

* ``prevalence``   predicts the training class frequencies for everyone. AUC is exactly 0.5; it is
                   the floor every model must beat, and it shows what accuracy alone hides.
* ``pose_logreg``  median imputation + missing-value indicators → standardise → multinomial
                   logistic regression. Interpretable (one coefficient per feature and class).
* ``pose_gbm``     gradient-boosted trees (scikit-learn); handles NaN natively and non-linear effects.

Class imbalance: by default **no reweighting** (ADR-026). For these models reweighting mainly
moves the intercepts, which the RED threshold τ, chosen on validation, already does; leaving it
out keeps probabilities better calibrated. ``class_weight: balanced`` is available as an option.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from triage.core.logging import get_logger
from triage.core.types import CLASS_NAMES, NUM_CLASSES
from triage.models.registry import CLASSICAL

log = get_logger(__name__)


class _Base:
    name = "base"

    def __init__(self, features: Sequence[str] | None = None) -> None:
        self.features = list(features) if features is not None else None
        self.classes_: np.ndarray | None = None

    def _X(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a DataFrame of named features")
        if fit and self.features is None:
            self.features = list(X.columns)
        assert self.features is not None
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise KeyError(f"missing feature columns: {missing}")
        return X[self.features].to_numpy(float)

    def _y(self, y: Any) -> np.ndarray:
        y = np.asarray(y, int)
        if y.ndim != 1 or ((y < 0) | (y >= NUM_CLASSES)).any():
            raise ValueError("y must be class indices 0..2 (GREEN, YELLOW, RED)")
        self.classes_ = np.unique(y)
        absent = [CLASS_NAMES[c] for c in range(NUM_CLASSES) if c not in self.classes_]
        if absent:
            log.warning("%s: class(es) %s absent from training data; their probability will be 0",
                        self.name, absent)  # fmt: skip
        return np.searchsorted(self.classes_, y)  # encode present classes as 0..k-1

    def _expand(self, p: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        out = np.zeros((len(p), NUM_CLASSES))
        out[:, self.classes_] = p
        return out

    def fit(self, X: pd.DataFrame, y: Any) -> _Base:
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "features": self.features}


@CLASSICAL.register("prevalence")
class PrevalenceBaseline(_Base):
    name = "prevalence"

    def fit(self, X: pd.DataFrame, y: Any) -> PrevalenceBaseline:
        y = np.asarray(y, int)
        self._y(y)
        self.prior_ = np.bincount(y, minlength=NUM_CLASSES) / len(y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.prior_, (len(X), 1))


@CLASSICAL.register("pose_logreg")
class PoseLogReg(_Base):
    name = "pose_logreg"

    def __init__(
        self, features: Sequence[str] | None = None, C: float = 1.0, class_weight: str | None = None,
        max_iter: int = 5000, seed: int = 0,
    ) -> None:  # fmt: skip
        super().__init__(features)
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.params = {"C": C, "class_weight": class_weight, "max_iter": max_iter, "seed": seed}
        self.pipe = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter, random_state=seed),
        )

    def fit(self, X: pd.DataFrame, y: Any) -> PoseLogReg:
        self.pipe.fit(self._X(X, fit=True), self._y(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._expand(self.pipe.predict_proba(self._X(X)))

    def coefficients(self) -> pd.DataFrame:
        """Standardised coefficients (rows: classes seen in training; columns: features + missing flags)."""
        imp, lr = self.pipe[0], self.pipe[-1]
        names = list(imp.get_feature_names_out(self.features))
        assert self.classes_ is not None
        rows = [CLASS_NAMES[c] for c in self.classes_]
        coef = lr.coef_ if lr.coef_.shape[0] == len(rows) else np.vstack([-lr.coef_[0], lr.coef_[0]])
        return pd.DataFrame(coef, index=rows, columns=names)

    def describe(self) -> dict[str, Any]:
        return super().describe() | self.params


@CLASSICAL.register("pose_gbm")
class PoseGBM(_Base):
    """Gradient-boosted trees (scikit-learn ``HistGradientBoostingClassifier``). Missing values are
    handled natively (each split learns which side NaN goes to). Used instead of XGBoost because
    XGBoost and PyTorch load two different OpenMP runtimes and hang in one process on macOS (ADR-030)."""

    name = "pose_gbm"

    def __init__(
        self, features: Sequence[str] | None = None, max_iter: int = 300, max_depth: int | None = 3,
        learning_rate: float = 0.05, min_samples_leaf: int = 10, l2_regularization: float = 0.0,
        class_weight: str | None = None, seed: int = 0,
    ) -> None:  # fmt: skip
        super().__init__(features)
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.params = dict(
            max_iter=max_iter, max_depth=max_depth, learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization,
            class_weight=class_weight, random_state=seed,
        )  # fmt: skip
        # no early stopping: it would hold out a random 10 % of an already small training set
        self.model = HistGradientBoostingClassifier(early_stopping=False, **self.params)

    def fit(self, X: pd.DataFrame, y: Any) -> PoseGBM:
        Xa = self._X(X, fit=True)
        # a feature that is NaN for every training clip carries no information (and breaks binning)
        self.keep_ = ~np.isnan(Xa).all(0)
        assert self.features is not None
        self.dropped_ = [f for f, k in zip(self.features, self.keep_, strict=True) if not k]
        if self.dropped_:
            log.info("pose_gbm: dropping features with no value in training: %s", self.dropped_)
        self.model.fit(Xa[:, self.keep_], self._y(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._expand(self.model.predict_proba(self._X(X)[:, self.keep_]))

    def describe(self) -> dict[str, Any]:
        return super().describe() | self.params | {"dropped_features": getattr(self, "dropped_", [])}
