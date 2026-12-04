"""Freezing schedule for staged fine-tuning (the proposal's three phases).

    phase 1  set_trainable(model, video_blocks=0)    backbone frozen; pose encoder + heads train
    phase 2  set_trainable(model, video_blocks=4)    + last 4 backbone blocks and the final norm
    phase 3  set_trainable(model, video_blocks=-1)   everything

The phase → setting mapping and learning rates live in the training config (M6). Frozen
BatchNorm layers are also kept in eval mode by ``TriageNet.train`` (see net.py).
"""

from __future__ import annotations

from torch import nn


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def _set(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def set_trainable(
    model: nn.Module, video_blocks: int = -1, pose: bool = True, heads: bool = True
) -> dict[str, int]:
    """``video_blocks``: -1 = whole backbone, 0 = frozen, k > 0 = last k blocks + final norm.
    Returns the parameter counts after the change."""
    video = getattr(model, "video", None)
    if video is not None:
        blocks = video.blocks()
        if video_blocks < -1 or video_blocks > len(blocks):
            raise ValueError(f"video_blocks must be -1 or 0..{len(blocks)}, got {video_blocks}")
        _set(video, video_blocks == -1)
        if video_blocks > 0:
            for b in blocks[-video_blocks:] + video.post_blocks():
                _set(b, True)
        _set(model.video_norm, heads)  # type: ignore[arg-type]
    elif video_blocks not in (-1, 0):
        raise ValueError("this model has no video backbone")
    if getattr(model, "pose", None) is not None:
        _set(model.pose, pose)  # type: ignore[arg-type]
    for name in ("head", "pose_head"):
        h = getattr(model, name, None)
        if h is not None:
            _set(h, heads)
    model.train(model.training)  # re-apply the frozen-BatchNorm rule
    return count_parameters(model)
