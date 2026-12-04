"""Where each token of a video backbone sits in space and time.

HuggingFace TimeSformer (divided space-time attention) keeps one sequence per clip:
``[CLS, tokens…]`` with the patch tokens ordered **patch-major, frame-minor**: token ``1 + p·T + t``
is patch ``p = row·Wp + col`` of frame ``t`` (``TimesformerEmbeddings`` builds them this way and
every layer reshapes them as ``(B, Hp, Wp, T, D)``). A test checks this against the model by
perturbing a single patch of a single frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class TokenGrid:
    frames: int  # T
    rows: int  # Hp
    cols: int  # Wp
    patch: int  # pixels per patch side

    @property
    def patches(self) -> int:
        return self.rows * self.cols


def timesformer_grid(backbone: Any) -> TokenGrid:
    cfg = backbone.model.config
    if cfg.attention_type != "divided_space_time":
        raise NotImplementedError(f"XAI supports divided space-time attention, not {cfg.attention_type!r}")
    n = int(cfg.image_size) // int(cfg.patch_size)
    return TokenGrid(int(cfg.num_frames), n, n, int(cfg.patch_size))


def tokens_to_grid(hidden: torch.Tensor, grid: TokenGrid) -> torch.Tensor:
    """(B, 1 + P·T, D) TimeSformer hidden states → patch tokens (B, T, Hp, Wp, D); CLS dropped."""
    B, L, D = hidden.shape
    if 1 + grid.patches * grid.frames != L:
        raise ValueError(f"expected {1 + grid.patches * grid.frames} tokens for {grid}, got {L}")
    return hidden[:, 1:].reshape(B, grid.rows, grid.cols, grid.frames, D).permute(0, 3, 1, 2, 4)
