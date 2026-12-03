"""The manifest: the single interface between any data source and the rest of the system.

Every source adapter (synthetic, mock ED, PAHS, NTU, ...) must emit a table with these
columns, one row per clip. Everything downstream (splits, datasets, evaluation,
subgroup analysis) reads only this table. When the real PAHS data arrives, the only new
code is an adapter that produces this table (see docs/data_contract.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from triage.core.types import CLASS_NAMES, DataSource


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str  # "str" | "float" | "int" | "datetime"
    required: bool  # column must exist
    nullable: bool  # values may be missing
    doc: str


MANIFEST_COLUMNS: tuple[Column, ...] = (
    Column("clip_id", "str", True, False, "Unique clip identifier"),
    Column("patient_id", "str", True, False, "Pseudonymous patient/encounter id (grouping key for splits)"),
    Column("source", "str", True, False, "Provenance: synthetic | mock_ed | pahs | public"),
    Column("video_path", "str", True, True, "Path to clip video, relative to the source root"),
    Column("pose_path", "str", False, True, "Path to cached pose array (.npy, T×17×3)"),
    Column("t_start", "float", False, True, "Clip start (s) within the source recording"),
    Column("t_end", "float", False, True, "Clip end (s) within the source recording"),
    Column("fps", "float", False, True, "Frame rate of the clip"),
    Column("camera", "str", False, True, "Camera id: entry | overhead | ..."),
    Column("arrival_ts", "datetime", False, True, "Patient arrival timestamp (temporal split, subgroups)"),
    Column("label", "str", True, True, "Target class GREEN | YELLOW | RED (null = unlabelled)"),
    Column("outcome_raw", "str", False, True, "Raw disposition from EMR before mapping to label"),
    Column("nurse_triage", "str", False, True, "Nurse triage category at the time (baseline comparator)"),
    Column("age", "float", False, True, "Age in years"),
    Column("sex", "str", False, True, "M | F | other"),
    Column("activity_tag", "str", False, True, "walking | sitting | lying | assisted | collapsed"),
    Column("split", "str", False, True, "train | val | test (assigned by triage.data.splits)"),
)  # fmt: skip

COLUMN_BY_NAME = {c.name: c for c in MANIFEST_COLUMNS}
REQUIRED = [c.name for c in MANIFEST_COLUMNS if c.required]
VALID_SPLITS = {"train", "val", "test"}
VALID_ACTIVITY = {"walking", "sitting", "lying", "assisted", "collapsed", "stretcher"}


class ManifestError(ValueError):
    pass


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_errors(self) -> None:
        if self.errors:
            raise ManifestError("Manifest validation failed:\n  - " + "\n  - ".join(self.errors))

    def __str__(self) -> str:
        lines = [f"errors={len(self.errors)} warnings={len(self.warnings)}"]
        lines += [f"ERROR: {e}" for e in self.errors] + [f"WARN: {w}" for w in self.warnings]
        return "\n".join(lines)


def empty_manifest() -> pd.DataFrame:
    return pd.DataFrame({c.name: pd.Series(dtype="object") for c in MANIFEST_COLUMNS})


def normalise_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing optional columns, coerce dtypes and canonicalise categorical values."""
    df = df.copy()
    for c in MANIFEST_COLUMNS:
        if c.name not in df.columns and not c.required:
            df[c.name] = pd.NA
    for c in MANIFEST_COLUMNS:
        if c.name not in df.columns:
            continue
        if c.dtype == "float":
            df[c.name] = pd.to_numeric(df[c.name], errors="coerce")
        elif c.dtype == "datetime":
            df[c.name] = pd.to_datetime(df[c.name], errors="coerce")
        elif c.dtype == "str":
            df[c.name] = df[c.name].astype("string").str.strip()
    if "label" in df:
        df["label"] = df["label"].str.upper()
    if "nurse_triage" in df:
        df["nurse_triage"] = df["nurse_triage"].str.upper()
    if "source" in df:
        df["source"] = df["source"].str.lower()
    if "split" in df:
        df["split"] = df["split"].str.lower()
    return df


def validate_manifest(df: pd.DataFrame, *, require_labels: bool = False) -> ValidationReport:
    """Check structural and semantic rules. Returns a report; call ``raise_if_errors``."""
    rep = ValidationReport()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        rep.errors.append(f"missing required columns: {missing}")
        return rep
    unknown = sorted(set(df.columns) - set(COLUMN_BY_NAME))
    if unknown:
        rep.warnings.append(f"extra columns ignored by the pipeline: {unknown}")
    if df.empty:
        rep.errors.append("manifest is empty")
        return rep

    for c in MANIFEST_COLUMNS:
        if c.name in df.columns and not c.nullable and df[c.name].isna().any():
            rep.errors.append(f"column '{c.name}' has {int(df[c.name].isna().sum())} missing values")

    dup = df["clip_id"][df["clip_id"].duplicated()]
    if len(dup):
        rep.errors.append(f"duplicate clip_id: {dup.head(5).tolist()}")

    _check_values(rep, df, "source", {s.value for s in DataSource})
    _check_values(rep, df, "label", set(CLASS_NAMES))
    if "nurse_triage" in df:
        _check_values(rep, df, "nurse_triage", set(CLASS_NAMES))
    if "split" in df:
        _check_values(rep, df, "split", VALID_SPLITS)
    if "activity_tag" in df:
        _check_values(rep, df, "activity_tag", VALID_ACTIVITY, warn_only=True)

    if require_labels and df["label"].isna().any():
        rep.errors.append(f"{int(df['label'].isna().sum())} clips have no label")

    if {"t_start", "t_end"} <= set(df.columns):
        bad = df["t_end"].notna() & df["t_start"].notna() & (df["t_end"] <= df["t_start"])
        if bad.any():
            rep.errors.append(f"{int(bad.sum())} clips with t_end <= t_start")
    if "age" in df:
        bad = df["age"].notna() & ((df["age"] < 0) | (df["age"] > 120))
        if bad.any():
            rep.errors.append(f"{int(bad.sum())} rows with implausible age")
        minors = df["age"].notna() & (df["age"] < 18)
        if minors.any():
            rep.warnings.append(f"{int(minors.sum())} clips with age < 18 (protocol excludes paediatrics)")

    # One patient must have a single label and a single source (labels are per encounter).
    g = df.groupby("patient_id")
    multi_label = g["label"].nunique(dropna=True)
    if (multi_label > 1).any():
        rep.errors.append(
            f"patients with conflicting labels: {multi_label[multi_label > 1].index[:5].tolist()}"
        )
    multi_src = g["source"].nunique()
    if (multi_src > 1).any():
        rep.errors.append(f"patients spanning several sources: {multi_src[multi_src > 1].index[:5].tolist()}")
    if "split" in df:
        multi_split = g["split"].nunique(dropna=True)
        if (multi_split > 1).any():
            rep.errors.append(
                f"patient leakage across splits: {multi_split[multi_split > 1].index[:5].tolist()}"
            )

    if df["label"].notna().any():
        counts = df.dropna(subset=["label"]).drop_duplicates("patient_id")["label"].value_counts()
        for cls in CLASS_NAMES:
            if counts.get(cls, 0) == 0:
                rep.warnings.append(f"no patients with label {cls}")
    return rep


def _check_values(
    rep: ValidationReport, df: pd.DataFrame, col: str, allowed: set[str], warn_only: bool = False
) -> None:
    vals = df[col].dropna()
    bad = sorted(set(vals.astype(str)) - allowed)
    if bad:
        msg = f"column '{col}' has invalid values {bad[:5]} (allowed: {sorted(allowed)})"
        (rep.warnings if warn_only else rep.errors).append(msg)


def read_manifest(path: Path | str, *, validate: bool = True) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df = normalise_manifest(df)
    if validate:
        validate_manifest(df).raise_if_errors()
    return df


def write_manifest(df: pd.DataFrame, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_manifest(df).raise_if_errors()
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
