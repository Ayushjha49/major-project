"""Typed data contracts exchanged between modules.

Design rule: modules never pass ad-hoc dicts across boundaries; they pass these
types. Core deliberately does not import torch so that lightweight modules
(evaluation, data schema, serving) can be used without a deep-learning stack.
Tensor-valued fields are therefore typed as ``Any`` (np.ndarray or torch.Tensor).

Class-index convention (ADR-001)
--------------------------------
Indices are ordered by *ascending severity*::

    0 = GREEN (stable / ED discharge)
    1 = YELLOW (urgent / ward admission)
    2 = RED (critical / ICU, HDU or in-hospital death)

This makes the label ordinal: ``pred < true`` is under-triage and
``pred > true`` is over-triage, and quadratic-weighted kappa works directly.
The proposal writes the output vector as [p_RED, p_YEL, p_GRN]; display code
may use that order, but all arrays in code use the index order above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

import numpy as np


class TriageClass(IntEnum):
    GREEN = 0
    YELLOW = 1
    RED = 2

    @classmethod
    def from_name(cls, name: str) -> TriageClass:
        key = name.strip().upper()
        aliases = {"YEL": "YELLOW", "GRN": "GREEN", "R": "RED", "Y": "YELLOW", "G": "GREEN"}
        key = aliases.get(key, key)
        try:
            return cls[key]
        except KeyError as e:
            raise ValueError(f"Unknown triage class name: {name!r}") from e


NUM_CLASSES: int = len(TriageClass)
CLASS_NAMES: tuple[str, ...] = tuple(c.name for c in TriageClass)  # ("GREEN","YELLOW","RED")
RED: int = int(TriageClass.RED)


class DataSource(StrEnum):
    """Provenance of a clip. Only PAHS data may produce *research* results (ADR-004)."""

    SYNTHETIC = "synthetic"  # procedurally generated; pipeline testing only
    MOCK_ED = "mock_ed"  # campus students simulating patients; smoke tests / phase 1
    PAHS = "pahs"  # real ED CCTV from Patan Academy of Health Sciences
    PUBLIC = "public"  # public datasets (NTU RGB+D, UCF-Crime, Kinetics) for pre-training

    @property
    def is_research(self) -> bool:
        return self is DataSource.PAHS


# Number of COCO keypoints used throughout (ADR-002: YOLOv8-pose, not MediaPipe-33).
NUM_KEYPOINTS: int = 17
COCO_KEYPOINTS: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)  # fmt: skip


@dataclass
class Sample:
    """One model input: a sampled video clip plus its pose sequence.

    video: (T, C, H, W) float in [0, 1] (normalisation is applied by the model's transform)
    pose:  (Tp, 17, 3) float with (x, y, confidence); x, y normalised to the person bbox
    label: class index or None (unlabelled / live inference)
    """

    clip_id: str
    patient_id: str
    video: Any | None
    pose: Any | None
    label: int | None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Prediction:
    """Output of the inference engine for one clip."""

    clip_id: str
    probs: np.ndarray  # raw softmax, index order GREEN, YELLOW, RED
    calibrated_probs: np.ndarray  # after temperature scaling
    alert: bool  # calibrated p_RED > tau
    tau: float
    latency_ms: float | None = None
    track_id: int | None = None
    xai_ref: str | None = None  # path/URI of heatmap artefact
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def p_red(self) -> float:
        return float(self.calibrated_probs[RED])

    @property
    def predicted_class(self) -> TriageClass:
        return TriageClass(int(np.argmax(self.calibrated_probs)))
