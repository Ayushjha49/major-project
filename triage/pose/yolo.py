"""YOLOv8-pose backend (ultralytics).

One forward pass gives person boxes and 17 COCO keypoints for every person in the frame,
which is why it replaced the proposal's "YOLOv8n + MediaPipe" pair (ADR-002): MediaPipe Pose
outputs 33 landmarks for a single person, so it would need a second model per person and a
33→17 mapping.

Details that matter:
* ultralytics treats numpy images as **BGR** (OpenCV convention). Our frames are RGB, so they
  are converted here. Measured on the bundled bus.jpg, RGB passed as-is lowered mean keypoint
  confidence (0.586 vs 0.616).
* ultralytics' anonymous usage analytics (``settings['sync']``) are switched off on load:
  this code runs next to hospital data.
* ultralytics' automatic ``pip install`` of missing packages is switched off (``YOLO_AUTOINSTALL``,
  unless already set): in M9 importing its tracker silently installed ``lap`` into the environment
  (ADR-040). Missing packages must fail loudly, not change the environment.
* Weights are loaded from a local path and their SHA-256 is recorded in every extraction's
  provenance, so a cache can always be traced to the exact model.
"""

from __future__ import annotations

import hashlib
import os
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from triage.core.logging import get_logger
from triage.core.paths import PROJECT_ROOT
from triage.pose.base import POSE_BACKENDS, Detection

log = get_logger(__name__)
os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # read when ultralytics is first imported


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@POSE_BACKENDS.register("yolo")
class YoloPoseBackend:
    name = "yolo"

    def __init__(
        self,
        weights: str = "weights/yolov8n-pose.pt",
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        device: str = "auto",
        batch: int = 16,
        half: bool = False,
        max_det: int = 20,
        allow_download: bool = False,
    ) -> None:
        path = Path(weights)
        self.weights = path if path.is_absolute() else PROJECT_ROOT / path
        if not self.weights.is_file() and not allow_download:
            raise FileNotFoundError(
                f"pose weights not found at {self.weights}. Download once with allow_download=true "
                "(or place the file there) so runs never fetch weights silently."
            )
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.device = resolve_device(device)
        self.batch, self.half, self.max_det = batch, half, max_det

    @cached_property
    def model(self) -> Any:
        from ultralytics import YOLO, settings

        settings.update({"sync": False})
        model = YOLO(str(self.weights))
        if model.task != "pose":
            raise ValueError(f"{self.weights} is a '{model.task}' model, not a pose model")
        log.info("loaded %s on %s", self.weights.name, self.device)
        return model

    def detect(self, frames: np.ndarray) -> list[list[Detection]]:
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB (T, H, W, 3), got {frames.dtype} {frames.shape}")
        out: list[list[Detection]] = []
        for start in range(0, len(frames), self.batch):
            chunk = [
                np.ascontiguousarray(f[..., ::-1]) for f in frames[start : start + self.batch]
            ]  # RGB→BGR
            results = self.model.predict(
                chunk,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                half=self.half,
                max_det=self.max_det,
                verbose=False,
            )
            for r in results:
                dets: list[Detection] = []
                if r.boxes is not None and len(r.boxes) and r.keypoints is not None:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    scores = r.boxes.conf.cpu().numpy()
                    kps = r.keypoints.data.cpu().numpy()
                    dets = [Detection(b, float(s), k) for b, s, k in zip(boxes, scores, kps, strict=True)]
                out.append(dets)
        return out

    def describe(self) -> dict[str, Any]:
        import torch
        import ultralytics

        return {
            "backend": self.name,
            "weights": self.weights.name,
            "weights_sha256": sha256_file(self.weights),
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
            "device": self.device,
            "half": self.half,
            "max_det": self.max_det,
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
        }
