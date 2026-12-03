"""Compose spatial resizing, optional de-identification and normalisation into one callable.

``VideoPreprocessor`` is what ``ClipDataset(video_transform=...)`` and the inference engine use:

    frames uint8 (T, H, W, 3)  →  [face blur]  →  resize (mode)  →  normalise  →  float32 (T, 3, S, S)

Temporal sampling happens before this (the dataset reads only the sampled frames). Face blur runs
*before* resizing, at full resolution, so the head box from pose coordinates is exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from triage.preprocess.normalize import from_model_input, resolve_stats, to_model_input
from triage.preprocess.privacy import BlurMethod, anonymize_frames, head_boxes_from_pose
from triage.preprocess.spatial import RESIZE_MODES, resize_frames


@dataclass
class PreprocessConfig:
    size: int = 224
    resize_mode: str = "letterbox"  # letterbox | center_crop | squash | person_crop
    fallback_mode: str = "letterbox"  # used by person_crop when no box is given
    pad_value: int = 0
    crop_margin: float = 0.15
    norm_preset: str | None = "unit"
    mean: Sequence[float] | None = None  # explicit stats override the preset (M5: from checkpoint)
    std: Sequence[float] | None = None
    face_blur: bool = False  # model input: off by default (ADR-014)
    blur_method: BlurMethod = "gaussian"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.size < 16:
            raise ValueError("size must be >= 16")
        for m in (self.resize_mode, self.fallback_mode):
            if m not in RESIZE_MODES:
                raise ValueError(f"unknown resize mode {m!r}; choose from {RESIZE_MODES}")


class VideoPreprocessor:
    def __init__(self, cfg: PreprocessConfig | None = None) -> None:
        self.cfg = cfg or PreprocessConfig()
        self.mean, self.std = resolve_stats(self.cfg.norm_preset, self.cfg.mean, self.cfg.std)

    def __call__(
        self, frames: np.ndarray, box: Sequence[float] | None = None, pose: np.ndarray | None = None
    ) -> np.ndarray:
        """``box``: person box (xyxy px, original frame) for person_crop. ``pose``: (T,17,3) keypoints
        normalised to the original frame, aligned with ``frames``, needed only when face_blur is on."""
        c = self.cfg
        if c.face_blur:
            if pose is None:
                raise ValueError("face_blur=True needs pose keypoints aligned with the frames")
            boxes = head_boxes_from_pose(pose, (frames.shape[1], frames.shape[2]))
            frames, _ = anonymize_frames(frames, boxes, method=c.blur_method)
        x = resize_frames(frames, c.size, c.resize_mode, box=box, pad_value=c.pad_value,
                          margin=c.crop_margin, fallback=c.fallback_mode)  # fmt: skip
        return to_model_input(x, self.mean, self.std)

    def to_uint8(self, x: np.ndarray) -> np.ndarray:
        """Model input back to viewable frames (T, S, S, 3)."""
        return from_model_input(x, self.mean, self.std)


def build_video_preprocessor(cfg: Any | None = None) -> VideoPreprocessor:
    """From a dict/OmegaConf node with PreprocessConfig keys (unknown keys are rejected)."""
    if cfg is None:
        return VideoPreprocessor()
    from omegaconf import DictConfig, OmegaConf

    raw: Any = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else cfg
    if not isinstance(raw, dict):
        raise TypeError(f"preprocess config must be a mapping, got {type(raw).__name__}")
    params = {str(k): v for k, v in raw.items() if not str(k).startswith("_")}
    return VideoPreprocessor(PreprocessConfig(**params))
