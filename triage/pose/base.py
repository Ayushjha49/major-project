"""Backend interface: anything that turns RGB frames into per-frame person detections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from triage.core.registry import Registry
from triage.core.types import NUM_KEYPOINTS


@dataclass
class Detection:
    """One person in one frame. All coordinates in pixels of the input frame."""

    box: np.ndarray  # (4,) xyxy
    score: float  # person detection confidence
    keypoints: np.ndarray  # (17, 3) x, y, confidence

    def __post_init__(self) -> None:
        self.box = np.asarray(self.box, np.float32).reshape(4)
        self.keypoints = np.asarray(self.keypoints, np.float32)
        if self.keypoints.shape != (NUM_KEYPOINTS, 3):
            raise ValueError(f"keypoints must be ({NUM_KEYPOINTS}, 3), got {self.keypoints.shape}")

    @property
    def area(self) -> float:
        return float(max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1]))


class PoseBackend(Protocol):
    name: str

    def detect(self, frames: np.ndarray) -> list[list[Detection]]:
        """frames: uint8 RGB (T, H, W, 3) → one list of detections per frame."""
        ...

    def describe(self) -> dict[str, Any]:
        """Provenance: model, weights hash, thresholds, library versions."""
        ...


POSE_BACKENDS: Registry[PoseBackend] = Registry("pose backend")


def build_backend(cfg: Any) -> PoseBackend:
    if "yolo" not in POSE_BACKENDS:  # register built-ins lazily (avoids importing torch on package import)
        from triage.pose import yolo  # noqa: F401
    return POSE_BACKENDS.build(cfg)
