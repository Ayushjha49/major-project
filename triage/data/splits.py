"""Leakage-safe train/val/test splitting (ADR-006).

Rules
-----
* **Patient-level**: all clips of one patient go to the same split (re-scoring produces
  several clips per patient; splitting clips would leak identity and appearance).
* **Temporal** (primary for PAHS): train on early arrivals, test on later ones. This mimics
  deployment and exposes drift (seasons, staff, camera changes).
* **Stratified-group** (fallback / small data): patient-level, stratified by label.
* **Stratified-group k-fold** for cross-validation when data is scarce.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from triage.core.seed import make_rng


def _patient_table(df: pd.DataFrame) -> pd.DataFrame:
    agg: dict[str, str] = {"label": "first"}
    if "arrival_ts" in df:
        agg["arrival_ts"] = "min"
    return df.groupby("patient_id", sort=True).agg(agg).reset_index()


def _check_fracs(fracs: tuple[float, float, float]) -> None:
    if len(fracs) != 3 or any(f < 0 for f in fracs) or not np.isclose(sum(fracs), 1.0):
        raise ValueError(f"fractions must be 3 non-negative numbers summing to 1, got {fracs}")


def stratified_group_split(
    df: pd.DataFrame, fracs: tuple[float, float, float] = (0.70, 0.15, 0.15), seed: int = 0
) -> pd.DataFrame:
    """Patient-level split, stratified by label, so rare RED patients appear in every split."""
    _check_fracs(fracs)
    rng = make_rng(seed)
    pt = _patient_table(df)
    assign: dict[str, str] = {}
    for _, grp in pt.groupby(pt["label"].fillna("__none__"), sort=True):
        ids = grp["patient_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_tr = int(round(fracs[0] * n))
        n_va = int(round(fracs[1] * n))
        # guarantee >=1 val/test example for a class with >=3 patients
        if n >= 3 and fracs[1] > 0 and n_va == 0:
            n_va = 1
        if n >= 3 and fracs[2] > 0 and n - n_tr - n_va <= 0:
            n_tr = max(1, n - n_va - 1)
        for i, pid in enumerate(ids):
            assign[pid] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    out = df.copy()
    out["split"] = out["patient_id"].map(assign)
    return out


def temporal_split(df: pd.DataFrame, fracs: tuple[float, float, float] = (0.70, 0.15, 0.15)) -> pd.DataFrame:
    """Split patients by first arrival time: earliest → train, then val, latest → test."""
    _check_fracs(fracs)
    if "arrival_ts" not in df or df["arrival_ts"].isna().all():
        raise ValueError("temporal split requires a populated 'arrival_ts' column")
    pt = _patient_table(df)
    if pt["arrival_ts"].isna().any():
        raise ValueError(f"{int(pt['arrival_ts'].isna().sum())} patients have no arrival_ts")
    pt = pt.sort_values(["arrival_ts", "patient_id"]).reset_index(drop=True)
    n = len(pt)
    n_tr, n_va = int(round(fracs[0] * n)), int(round(fracs[1] * n))
    split = np.array(["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va))
    assign = dict(zip(pt["patient_id"], split, strict=True))
    out = df.copy()
    out["split"] = out["patient_id"].map(assign)
    return out


def group_kfold(df: pd.DataFrame, k: int = 5, seed: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Stratified group k-fold over patients. Yields (train_idx, test_idx) row indices into df."""
    if k < 2:
        raise ValueError("k must be >= 2")
    rng = make_rng(seed)
    pt = _patient_table(df)
    fold_of: dict[str, int] = {}
    for _, grp in pt.groupby(pt["label"].fillna("__none__"), sort=True):
        ids = grp["patient_id"].to_numpy().copy()
        rng.shuffle(ids)
        offset = int(rng.integers(k))  # rotate so small classes don't always land in fold 0
        for i, pid in enumerate(ids):
            fold_of[pid] = (i + offset) % k
    folds = df["patient_id"].map(fold_of).to_numpy()
    for f in range(k):
        yield np.flatnonzero(folds != f), np.flatnonzero(folds == f)


def make_split(df: pd.DataFrame, strategy: str, fracs=(0.70, 0.15, 0.15), seed: int = 0) -> pd.DataFrame:
    if strategy == "temporal":
        return temporal_split(df, fracs)
    if strategy == "stratified_group":
        return stratified_group_split(df, fracs, seed)
    if strategy == "predefined":
        if "split" not in df or df["split"].isna().any():
            raise ValueError("strategy 'predefined' needs a complete 'split' column")
        return df.copy()
    raise ValueError(f"unknown split strategy {strategy!r}")


def check_leakage(df: pd.DataFrame, temporal: bool = False) -> list[str]:
    """Return a list of problems (empty = clean)."""
    problems: list[str] = []
    per_patient = df.groupby("patient_id")["split"].nunique()
    leaked = per_patient[per_patient > 1]
    if len(leaked):
        problems.append(f"{len(leaked)} patients appear in more than one split")
    if df["split"].isna().any():
        problems.append(f"{int(df['split'].isna().sum())} clips have no split")
    if temporal and "arrival_ts" in df:
        order = ["train", "val", "test"]
        g = df.groupby("split")["arrival_ts"]
        mins, maxs = g.min().to_dict(), g.max().to_dict()
        for a, b in zip(order, order[1:], strict=False):
            if a in maxs and b in mins and maxs[a] > mins[b]:
                problems.append(f"temporal overlap: {a} ends after {b} starts")
    return problems


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Patients per split × label (for reports and the data-sufficiency gate)."""
    pt = df.drop_duplicates("patient_id")
    return pd.crosstab(pt["split"], pt["label"].fillna("UNLABELLED"), margins=True)
