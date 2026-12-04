"""Helpers shared by the attribution methods."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from triage.core.types import ModelBatch


def need(x: Any | None, what: str) -> Any:
    """The batch tensor a method needs (``ModelBatch`` fields are optional)."""
    if x is None:
        raise ValueError(f"this explanation needs {what}; the batch has none")
    return x


def target_score(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(B,) logit of each clip's target class. Logits, not probabilities: dividing by the
    temperature T only rescales the gradient, so maps normalised per clip are unchanged."""
    return logits.gather(1, target.view(-1, 1)).squeeze(1)


def calibrated_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(logits / temperature, dim=1)


def with_inputs(batch: ModelBatch, video: Any = None, pose: Any = None) -> ModelBatch:
    return ModelBatch(
        clip_ids=batch.clip_ids,
        video=batch.video if video is None else video,
        pose=batch.pose if pose is None else pose,
        labels=batch.labels,
    )


@contextmanager
def capture(module: torch.nn.Module, *, inputs: bool) -> Iterator[dict[str, torch.Tensor]]:
    """Record a module's first input (``inputs=True``) or its output during the next forward."""
    store: dict[str, torch.Tensor] = {}

    def pre(_m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        store["act"] = args[0] if args else kwargs["hidden_states"]

    def post(_m: Any, _args: Any, out: Any) -> None:
        store["act"] = out[0] if isinstance(out, tuple) else out

    handle = (
        module.register_forward_pre_hook(pre, with_kwargs=True)
        if inputs
        else module.register_forward_hook(post)
    )
    try:
        yield store
    finally:
        handle.remove()


def upsample(maps: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """(B, t, h, w) → (B, T, H, W), trilinear (bilinear in space when t == T)."""
    return F.interpolate(maps[:, None].float(), size=size, mode="trilinear", align_corners=False)[:, 0]


def normalise_map(m: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale a non-negative map to [0, 1] by its clip maximum. Returns (map, max before scaling)."""
    mx = float(m.max()) if m.size else 0.0
    return (m / mx if mx > 0 else np.zeros_like(m)).astype(np.float32), mx


def frame_share(m: np.ndarray) -> np.ndarray:
    """(T, ...) non-negative map → share of its total mass per frame (zeros if the map is empty)."""
    per = m.reshape(len(m), -1).sum(1).astype(np.float64)
    tot = per.sum()
    return (per / tot if tot > 0 else np.zeros_like(per)).astype(np.float32)
