"""Core contracts shared by every module (types, registry, config, seeding, paths)."""

from triage.core.registry import Registry
from triage.core.types import (
    CLASS_NAMES,
    NUM_CLASSES,
    DataSource,
    Prediction,
    TriageClass,
)

__all__ = [
    "CLASS_NAMES",
    "NUM_CLASSES",
    "DataSource",
    "Prediction",
    "Registry",
    "TriageClass",
]
