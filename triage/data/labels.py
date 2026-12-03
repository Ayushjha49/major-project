"""Map raw EMR dispositions to triage classes.

The mapping lives in config (``data.label_map``) and not in code: the proposal's rule
(ICU/HDU/death → RED, ward → YELLOW, discharge → GREEN) may need refining once the real
EMR vocabulary is known (e.g. "LAMA", "referred", "OT").
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from triage.core.types import CLASS_NAMES

DEFAULT_LABEL_MAP: dict[str, str] = {
    "icu": "RED",
    "hdu": "RED",
    "death": "RED",
    "died": "RED",
    "ward": "YELLOW",
    "admitted": "YELLOW",
    "discharge": "GREEN",
    "discharged": "GREEN",
}


def map_outcome(outcome: str | None, label_map: Mapping[str, str] | None = None) -> str | None:
    """Return GREEN/YELLOW/RED for a raw outcome string, or None if unmapped."""
    if outcome is None or (isinstance(outcome, float) and pd.isna(outcome)) or outcome is pd.NA:
        return None
    m = {k.lower(): v.upper() for k, v in (label_map or DEFAULT_LABEL_MAP).items()}
    for v in m.values():
        if v not in CLASS_NAMES:
            raise ValueError(f"label_map target {v!r} is not one of {CLASS_NAMES}")
    return m.get(str(outcome).strip().lower())


def apply_label_map(
    df: pd.DataFrame, label_map: Mapping[str, str] | None = None, overwrite: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """Fill ``label`` from ``outcome_raw``. Returns (df, unmapped outcome values)."""
    df = df.copy()
    mapped = df["outcome_raw"].map(lambda o: map_outcome(o, label_map))
    if overwrite or "label" not in df:
        df["label"] = mapped
    else:
        df["label"] = df["label"].where(df["label"].notna(), mapped)
    unmapped = sorted(
        {str(o) for o, m in zip(df["outcome_raw"], mapped, strict=True) if pd.notna(o) and pd.isna(m)}
    )
    return df, unmapped
