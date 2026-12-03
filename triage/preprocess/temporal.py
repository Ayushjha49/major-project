"""Temporal sampling: which frames of a clip are fed to a model.

A 5 s clip at 30 fps has 150 frames. TimeSformer-base was pretrained on 8 frames (ADR-003),
so the video stream samples 8. The pose stream is cheap per frame and benefits from denser
motion, so it samples at a fixed rate (default 15 fps).

All samplers share one call signature, ``sampler(num_frames, fps=None) -> int indices``, and
are chosen by name from config through the ``SAMPLERS`` registry.

| name             | use                    | behaviour                                                |
|------------------|------------------------|----------------------------------------------------------|
| ``uniform``      | val / test / inference | centre frame of N equal segments (deterministic)         |
| ``random_segment`` | training             | one random frame inside each of N segments (TSN-style)   |
| ``fixed_rate``   | pose stream            | every k-th frame so the output rate ≈ ``target_fps``     |
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from triage.core.registry import Registry


class FrameSampler(Protocol):
    def __call__(self, num_frames: int, fps: float | None = None) -> np.ndarray: ...


SAMPLERS: Registry[FrameSampler] = Registry("frame sampler")


def _check(num_frames: int) -> None:
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")


def uniform_indices(num_frames: int, num_samples: int) -> np.ndarray:
    """Centre of ``num_samples`` equal segments. Clips shorter than ``num_samples`` repeat frames."""
    _check(num_frames)
    edges = np.linspace(0, num_frames, num_samples + 1)
    return np.clip(((edges[:-1] + edges[1:]) / 2).astype(int), 0, num_frames - 1)


@SAMPLERS.register("uniform")
class UniformSampler:
    def __init__(self, num_frames: int = 8) -> None:
        if num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        self.num_frames = num_frames

    def __call__(self, num_frames: int, fps: float | None = None) -> np.ndarray:
        return uniform_indices(num_frames, self.num_frames)


@SAMPLERS.register("random_segment")
class RandomSegmentSampler:
    """One random frame inside each of ``num_frames`` equal segments (temporal jitter for training).

    Each call draws new positions; pass ``seed`` for a reproducible sequence of draws.
    """

    def __init__(self, num_frames: int = 8, seed: int | None = None) -> None:
        if num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        self.num_frames = num_frames
        self.rng = np.random.default_rng(seed)

    def __call__(self, num_frames: int, fps: float | None = None) -> np.ndarray:
        _check(num_frames)
        edges = np.linspace(0, num_frames, self.num_frames + 1)
        lo = np.floor(edges[:-1]).astype(int)
        hi = np.maximum(np.ceil(edges[1:]).astype(int), lo + 1)  # exclusive; >=1 frame per segment
        idx = self.rng.integers(lo, hi)
        return np.clip(idx, 0, num_frames - 1)


@SAMPLERS.register("fixed_rate")
class FixedRateSampler:
    """Resample to ~``target_fps``. Needs the source fps (from the manifest or the video header).

    If the source is already at or below the target rate, every frame is kept. ``max_frames``
    caps the length (frames are then taken uniformly over the clip).
    """

    def __init__(
        self, target_fps: float = 15.0, default_fps: float | None = None, max_frames: int | None = None
    ):
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.target_fps = target_fps
        self.default_fps = default_fps
        self.max_frames = max_frames

    def __call__(self, num_frames: int, fps: float | None = None) -> np.ndarray:
        _check(num_frames)
        src = fps if fps and fps > 0 else self.default_fps
        if not src:
            raise ValueError("fixed_rate sampling needs the source fps (manifest 'fps' or default_fps)")
        step = max(1.0, src / self.target_fps)
        idx = np.clip(np.round(np.arange(0, num_frames, step)).astype(int), 0, num_frames - 1)
        if self.max_frames is not None and len(idx) > self.max_frames:
            idx = idx[uniform_indices(len(idx), self.max_frames)]
        return idx


def build_sampler(cfg: Any) -> FrameSampler:
    """Build from ``{"name": ..., **kwargs}`` (dict or OmegaConf)."""
    return SAMPLERS.build(cfg)
