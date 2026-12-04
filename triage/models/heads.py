"""Classification head shared by all neural models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from triage.core.types import NUM_CLASSES


class ClassifierHead(nn.Module):
    """``in_dim → [Linear(hidden) → GELU → Dropout] → Linear(3)``; ``hidden=0`` gives a linear head.

    ``prior``: optional class prior (GREEN, YELLOW, RED). The output bias is initialised to
    log(prior), so the untrained model already predicts the base rates instead of 1/3 each. With
    a 5 % RED rate this avoids a large, uninformative loss spike in the first steps (the same idea
    as RetinaNet's prior initialisation for focal loss).
    """

    def __init__(
        self, in_dim: int, hidden: int = 0, dropout: float = 0.0, prior: Sequence[float] | None = None
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Dropout(dropout)] if dropout > 0 else []
        if hidden > 0:
            layers += [nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout)]
            in_dim = hidden
        self.out = nn.Linear(in_dim, NUM_CLASSES)
        self.net = nn.Sequential(*layers, self.out)
        if prior is not None:
            p = np.asarray(prior, float)
            if p.shape != (NUM_CLASSES,) or (p <= 0).any():
                raise ValueError("prior needs 3 positive values (GREEN, YELLOW, RED)")
            with torch.no_grad():
                self.out.bias.copy_(torch.as_tensor(np.log(p / p.sum()), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
