"""Pose stream: body-normalised keypoints (B, T, 17, 3) → embedding (B, out_dim).

Per frame, the 17 × (x, y, conf) = 51 values (the proposal's pose vector) go through a small MLP.
The proposal does not say how frames are combined. Mean/max pooling alone would make the encoder
blind to time order (a sequence and its reverse give the same embedding), and therefore to speed,
cadence and the *direction* of a collapse. Two remedies, both configurable (ADR-025):

* ``use_velocity`` (default on): append the frame-to-frame change of x and y (34 values), so each
  frame carries its own motion. Pooling then still sees how fast the patient moves.
* ``temporal: gru``: a bidirectional GRU over frames instead of pooling.

Frames whose keypoints all have confidence 0 (missing detection or zero padding) are masked out of
pooling. A clip with no valid frame gives a zero summary rather than NaN.
"""

from __future__ import annotations

import torch
from torch import nn

from triage.core.types import NUM_KEYPOINTS

TEMPORAL = ("pool", "gru")


def _masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].to(h.dtype)
    n = m.sum(1).clamp(min=1.0)
    mean = (h * m).sum(1) / n
    neg = torch.finfo(h.dtype).min
    mx = h.masked_fill(~mask[..., None], neg).amax(1)
    mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=1)


class PoseEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        out_dim: int = 64,
        temporal: str = "pool",
        use_velocity: bool = True,
        dropout: float = 0.1,
        min_conf: float = 0.0,
    ) -> None:
        super().__init__()
        if temporal not in TEMPORAL:
            raise ValueError(f"temporal must be one of {TEMPORAL}")
        self.temporal, self.use_velocity, self.min_conf = temporal, use_velocity, min_conf
        self.out_dim = out_dim
        in_dim = NUM_KEYPOINTS * 3 + (NUM_KEYPOINTS * 2 if use_velocity else 0)
        self.frame_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )  # fmt: skip
        if temporal == "gru":
            self.gru = nn.GRU(hidden_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(nn.Linear(2 * hidden_dim, out_dim), nn.LayerNorm(out_dim))

    def frame_mask(self, pose: torch.Tensor) -> torch.Tensor:
        """(B, T) bool: frames with at least one keypoint above ``min_conf``."""
        return (pose[..., 2] > self.min_conf).any(-1)

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        if pose.ndim != 4 or pose.shape[2:] != (NUM_KEYPOINTS, 3):
            raise ValueError(f"pose must be (B, T, {NUM_KEYPOINTS}, 3), got {tuple(pose.shape)}")
        B, T = pose.shape[:2]
        mask = self.frame_mask(pose)
        x = pose.reshape(B, T, -1)
        if self.use_velocity:
            xy = pose[..., :2]
            vis = (pose[..., 2] > self.min_conf).to(pose.dtype)[..., None]
            vel = torch.zeros_like(xy)
            # velocity only where the joint is visible in both frames; else 0 (unknown, not "still")
            vel[:, 1:] = (xy[:, 1:] - xy[:, :-1]) * vis[:, 1:] * vis[:, :-1]
            x = torch.cat([x, vel.reshape(B, T, -1)], dim=2)
        h = self.frame_mlp(x)
        if self.temporal == "gru":
            h = h * mask[..., None].to(h.dtype)
            # trailing zero padding is excluded from the recurrence (packed sequence); gaps inside
            # the clip are fed as zeros and masked out of the pooling below
            idx = torch.arange(1, T + 1, device=pose.device).expand(B, T)
            lengths = (idx * mask).amax(1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        return self.proj(_masked_mean_max(h, mask))
