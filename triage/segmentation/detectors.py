"""Person detectors for tracking, chosen by name (``DETECTORS``).

* ``yolo_pose`` (default): the YOLOv8n-pose backend from ``triage.pose``. One network gives the
  boxes for tracking and the keypoints for pose (ADR-002). Its confidence threshold is set **low**
  (``conf`` = the tracker's ``track_low_thresh``): ByteTrack's second association step needs the
  low-score boxes, and the pose config's 0.25 would silently remove them (ADR-041). Live inference
  (M10) runs pose again on each clip with the *training* settings (confidence 0.25, 15 fps), not
  these tracking detections, so the model sees the pose it was trained on (ADR-045).
* ``motion_blobs``: MOG2 foreground blobs as "people". **Pipeline test only**: lets the whole
  segmentation path run on synthetic scenes without pretrained weights. It cannot tell a person from
  a moving trolley, merges people who touch, and its background model only learns on the frames
  it is called on (the gate and ``stride`` skip some).
* ``scripted``: returns given boxes per frame (tests, and synthetic scenes with known truth).

All detectors take one RGB frame and return ``(boxes (N, 4) xyxy px, scores (N,))``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from triage.core.registry import Registry


class PersonDetector(Protocol):
    name: str

    def __call__(self, image: np.ndarray, frame_index: int) -> tuple[np.ndarray, np.ndarray]: ...

    def describe(self) -> dict[str, Any]: ...


DETECTORS: Registry[PersonDetector] = Registry("person detector")


def build_detector(cfg: Any, **extra: Any) -> PersonDetector:
    return DETECTORS.build(cfg, **extra)


def _empty() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)


@DETECTORS.register("yolo_pose")
class YoloPoseDetector:
    """Wraps a ``triage.pose`` backend (loaded lazily, so building the segmenter does not import torch)."""

    name = "yolo_pose"

    def __init__(self, backend: dict[str, Any] | None = None, conf: float = 0.1, **_: Any) -> None:
        from triage.pose import build_backend

        cfg = dict(backend or {"name": "yolo"})
        cfg["conf"] = conf  # low threshold for ByteTrack's second stage (ADR-041)
        cfg["batch"] = 1
        self.conf = conf
        self.backend = build_backend(cfg)
        self.last_detections: list[Any] = []  # keypoints of the latest frame (not used for scoring)

    def __call__(self, image: np.ndarray, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        dets = self.backend.detect(image[None])[0]
        self.last_detections = dets
        if not dets:
            return _empty()
        return np.stack([d.box for d in dets]).astype(np.float32), np.array(
            [d.score for d in dets], np.float32
        )

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "conf": self.conf, "backend": self.backend.describe()}


@DETECTORS.register("motion_blobs")
class MotionBlobDetector:
    """Connected foreground regions of a MOG2 model (pipeline test only; see module docstring)."""

    name = "motion_blobs"

    def __init__(
        self,
        min_area_frac: float = 0.002,
        max_area_frac: float = 0.5,
        history: int = 200,
        var_threshold: float = 16.0,
        learning_rate: float = 0.002,
        score: float = 0.9,
        close_kernel: int = 5,
        **_: Any,
    ) -> None:
        import cv2

        self.min_area_frac, self.max_area_frac, self.score = min_area_frac, max_area_frac, score
        # fixed slow rate: OpenCV's automatic rate (1 / frames seen) is high at first and absorbs a
        # uniformly coloured person into the background within a few frames
        self.learning_rate = learning_rate
        self._mog = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=False
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        self._settings = {
            "min_area_frac": min_area_frac,
            "max_area_frac": max_area_frac,
            "history": history,
            "var_threshold": var_threshold,
            "learning_rate": learning_rate,
        }

    def __call__(self, image: np.ndarray, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        fg = (
            self._mog.apply(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), learningRate=self.learning_rate) == 255
        ).astype(np.uint8)
        fg = cv2.morphologyEx(
            cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel), cv2.MORPH_CLOSE, self._kernel
        )
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        H, W = fg.shape
        boxes = [
            [x, y, x + w, y + h]
            for x, y, w, h, area in stats[1:n]
            if self.min_area_frac * H * W <= area <= self.max_area_frac * H * W  # huge blob = lighting change
        ]
        if not boxes:
            return _empty()
        return np.asarray(boxes, np.float32), np.full(len(boxes), self.score, np.float32)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "pipeline_test_only": True, **self._settings}


@DETECTORS.register("scripted")
class ScriptedDetector:
    """Returns pre-computed detections: ``boxes[t]`` (N_t, 4) and ``scores[t]`` (N_t,) per stream frame."""

    name = "scripted"

    def __init__(self, boxes: Sequence[np.ndarray], scores: Sequence[np.ndarray], **_: Any) -> None:
        if len(boxes) != len(scores):
            raise ValueError("boxes and scores need one entry per frame")
        self.boxes, self.scores = list(boxes), list(scores)

    def __call__(self, image: np.ndarray, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        if frame_index >= len(self.boxes):
            return _empty()
        return (
            np.asarray(self.boxes[frame_index], np.float32).reshape(-1, 4),
            np.asarray(self.scores[frame_index], np.float32).reshape(-1),
        )

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "frames": len(self.boxes), "pipeline_test_only": True}
