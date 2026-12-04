"""``Sample`` list → ``ModelBatch`` of torch tensors (the collate function for DataLoaders)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from triage.core.types import ModelBatch, Sample


def _stack(arrays: list[np.ndarray], what: str) -> torch.Tensor:
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(
            f"cannot batch {what} of different shapes {sorted(shapes)}; use a fixed-length sampler / "
            "PoseModelInput so every clip has the same shape"
        )
    return torch.from_numpy(np.ascontiguousarray(np.stack(arrays), dtype=np.float32))


def collate(samples: Sequence[Sample]) -> ModelBatch:
    if not samples:
        raise ValueError("empty batch")
    videos = [s.video for s in samples]
    poses = [s.pose for s in samples]
    labels = [s.label for s in samples]
    for name, items in (("video", videos), ("pose", poses)):
        if any(v is None for v in items) and not all(v is None for v in items):
            raise ValueError(f"some samples have {name} and some do not")
    return ModelBatch(
        clip_ids=[s.clip_id for s in samples],
        video=None if videos[0] is None else _stack(videos, "video"),  # type: ignore[arg-type]
        pose=None if poses[0] is None else _stack(poses, "pose"),  # type: ignore[arg-type]
        labels=None if any(y is None for y in labels) else torch.tensor(labels, dtype=torch.long),
    )
