"""Cross-entropy and multi-class focal loss.

Focal loss (Lin et al. 2017) scales each example's cross-entropy by (1 − p_t)^γ, where p_t is the
predicted probability of the true class. Easy, confidently-correct examples (most GREEN patients)
contribute little, so the gradient is dominated by hard ones. ``alpha`` adds a per-class weight.

Normalisation: the weighted mean Σ α_y·l_i / Σ α_y, the same as ``torch.nn.CrossEntropyLoss`` with
``weight=``. So focal with γ = 0 is *exactly* weighted cross-entropy (a unit test checks this),
and changing γ changes only the focusing, not the scale.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from triage.core.types import NUM_CLASSES
from triage.losses.base import LOSSES


def _full(x: torch.Tensor) -> torch.Tensor:
    """Half-precision logits (mixed-precision training) are upcast; float32/64 are kept."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _weights(alpha: Sequence[float] | None) -> torch.Tensor | None:
    if alpha is None:
        return None
    w = torch.as_tensor(list(alpha), dtype=torch.float32)
    if w.shape != (NUM_CLASSES,) or (w <= 0).any():
        raise ValueError(
            f"class weights need {NUM_CLASSES} positive values (GREEN, YELLOW, RED), got {alpha}"
        )
    return w


@LOSSES.register("ce")
class CrossEntropy(nn.Module):
    weight: torch.Tensor | None

    def __init__(self, weight: Sequence[float] | None = None, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("weight", _weights(weight))
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, target, weight=self.weight, label_smoothing=self.label_smoothing)


@LOSSES.register("focal")
class FocalLoss(nn.Module):
    alpha: torch.Tensor | None

    def __init__(self, gamma: float = 2.0, alpha: Sequence[float] | None = None) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be >= 0")
        self.gamma = gamma
        self.register_buffer("alpha", _weights(alpha))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(_full(logits), dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t).clamp(min=0) ** self.gamma) * logp_t
        if self.alpha is None:
            return loss.mean()
        a = self.alpha.to(loss.dtype)[target]
        return (a * loss).sum() / a.sum()
