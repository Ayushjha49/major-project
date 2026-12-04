"""Loss registry and the shared output type."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from triage.core.registry import Registry

LOSSES: Registry[nn.Module] = Registry("loss")


@dataclass
class LossOutput:
    """``total`` is what training back-propagates; ``parts`` holds each detached term for logging."""

    total: torch.Tensor
    parts: dict[str, float] = field(default_factory=dict)


def build_loss(cfg: Any) -> nn.Module:
    # importing the modules registers their losses
    from triage.losses import composite, focal  # noqa: F401

    return LOSSES.build(cfg)


def compute_loss(loss: nn.Module, out: Any, target: torch.Tensor) -> LossOutput:
    """One call for every loss: the composite loss takes the whole ``ModelOutput``; plain losses
    (ce, focal) are applied to the main logits."""
    if getattr(loss, "takes_model_output", False):
        result = loss(out, target)
        assert isinstance(result, LossOutput)
        return result
    value = loss(out.logits, target)
    return LossOutput(value, {"main": float(value.detach())})
