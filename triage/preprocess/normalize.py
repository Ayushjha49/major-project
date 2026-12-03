"""Pixel normalisation and tensor layout.

The proposal normalises to [0, 1] per channel. Pretrained backbones also expect the
mean/std normalisation used in *their* pretraining; feeding [0,1] pixels to a network trained on
standardised pixels shifts every activation and wastes the pretrained weights. So we do both:

    x = (pixel / 255 − mean) / std          (mean = 0, std = 1 reproduces plain [0, 1])

The statistics are named presets or explicit values in config. They are **not** assumed for
TimeSformer here: Milestone 5 reads them from the checkpoint's own preprocessor configuration and
passes them in (ADR-013). Layout changes from (T, H, W, C), the decoder's output, to (T, C, H, W),
the layout HF video transformers take per sample.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

NORM_PRESETS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "unit": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),  # plain [0, 1], as in the proposal
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "kinetics": ((0.45, 0.45, 0.45), (0.225, 0.225, 0.225)),
}


def resolve_stats(
    preset: str | None = None, mean: Sequence[float] | None = None, std: Sequence[float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Explicit mean/std win over a preset; neither → 'unit'."""
    if mean is not None or std is not None:
        if mean is None or std is None:
            raise ValueError("give both mean and std, or a preset")
        m, s = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    else:
        name = preset or "unit"
        if name not in NORM_PRESETS:
            raise ValueError(f"unknown normalisation preset {name!r}; choose from {sorted(NORM_PRESETS)}")
        m, s = (np.asarray(v, np.float32) for v in NORM_PRESETS[name])
    if m.shape != (3,) or s.shape != (3,) or (s <= 0).any():
        raise ValueError("mean and std need 3 values each, std > 0")
    return m, s


def to_model_input(frames: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """uint8 (T, H, W, 3) → float32 (T, 3, H, W), normalised."""
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected uint8 (T, H, W, 3), got {frames.dtype} {frames.shape}")
    x = frames.astype(np.float32) / 255.0
    x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def from_model_input(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_model_input` (for visualising inputs and XAI overlays)."""
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"expected (T, 3, H, W), got {x.shape}")
    img = x.transpose(0, 2, 3, 1) * std + mean
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
