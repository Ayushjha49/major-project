"""Build a source's manifest from its config: adapter → label map → split → leakage check → write.

One path for every source (``scripts/build_manifest.py --data <source>``), so adding a source never
changes this code: the adapter is found by name in ``SOURCES`` (module ``triage.data.sources.<name>``).
The synthetic source keeps its own ``prepare`` (it also generates data) and gives the same result.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Any

import pandas as pd

from triage.core.logging import get_logger
from triage.core.paths import PROJECT_ROOT
from triage.core.registry import _to_dict
from triage.data.labels import apply_label_map
from triage.data.schema import normalise_manifest, write_manifest
from triage.data.sources import SOURCES
from triage.data.splits import check_leakage, make_split

log = get_logger(__name__)


def _resolve(v: Any) -> Any:
    """Relative ``*_csv`` / ``*_dir`` / ``*_export`` paths in ``build:`` are relative to the project root."""
    return PROJECT_ROOT / str(v) if isinstance(v, str) and not Path(v).is_absolute() else v


def build_source(data_cfg: Any, *, root: Path | None = None) -> pd.DataFrame:
    d = dict(_to_dict(data_cfg))
    source = str(d["source"])
    if not re.fullmatch(r"[a-z_]+", source):
        raise ValueError(f"bad source name {source!r}")
    importlib.import_module(f"triage.data.sources.{source}")  # registers the adapter
    root = Path(root) if root is not None else PROJECT_ROOT / str(d["root"])
    build = dict(_to_dict(d.get("build") or {}))
    build = {k: (_resolve(v) if re.search(r"_(csv|dir|export)$", k) else v) for k, v in build.items()}
    df = normalise_manifest(SOURCES.get(source)(root, **build))
    if (df["source"] != source).any():
        raise ValueError(f"adapter {source} emitted rows of another source: {sorted(df['source'].unique())}")
    if d.get("label_map") and df["outcome_raw"].notna().any():
        df, unmapped = apply_label_map(df, d["label_map"])
        if unmapped:
            log.warning("outcomes with no label (excluded from training): %s", unmapped)
    split = dict(_to_dict(d.get("split") or {}))
    strategy = str(split.get("strategy", "stratified_group"))
    df = make_split(df, strategy, tuple(split.get("fracs", (0.70, 0.15, 0.15))), seed=int(d.get("seed", 0)))
    problems = check_leakage(df, temporal=strategy == "temporal")
    if problems:
        raise ValueError(f"leakage check failed: {problems}")
    write_manifest(df, root / "manifest.csv")
    return df
