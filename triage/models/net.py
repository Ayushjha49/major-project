"""``TriageNet``: one module for the pose-only, video-only and fused models.

    video (B,T,C,H,W) → backbone → LayerNorm ─┐
                                               ├─ concat → head → logits (B, 3)
    pose (B,Tp,17,3) → PoseEncoder (64-d) ────┘
                         └→ pose aux head → aux_logits["pose"]   (fusion only)

Registered builders: ``pose_net``, ``video_net``, ``fusion_net`` (see configs/model/).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from triage.core.types import ModelBatch, ModelOutput, VideoInputSpec
from triage.models import video as _video  # noqa: F401  (registers backbones)
from triage.models.heads import ClassifierHead
from triage.models.pose_encoder import PoseEncoder
from triage.models.registry import MODELS, VIDEO_BACKBONES


class TriageNet(nn.Module):
    def __init__(
        self,
        video: Any = None,
        pose: PoseEncoder | None = None,
        head: dict[str, Any] | None = None,
        aux_pose_head: bool = False,
        name: str = "triage_net",
    ) -> None:
        super().__init__()
        if video is None and pose is None:
            raise ValueError("a model needs a video backbone, a pose encoder, or both")
        if aux_pose_head and (pose is None or video is None):
            raise ValueError("aux_pose_head only makes sense for a fused model")
        self.name = name
        self.video: Any = video
        self.pose: PoseEncoder | None = pose
        dim = 0
        if video is not None:
            self.video_norm = nn.LayerNorm(int(video.out_dim))  # CNN features are not normalised
            dim += int(video.out_dim)
        if pose is not None:
            dim += pose.out_dim
        self.embed_dim = dim
        self.head = ClassifierHead(dim, **(head or {}))
        self.pose_head = ClassifierHead(pose.out_dim) if aux_pose_head and pose is not None else None

    @property
    def input_spec(self) -> VideoInputSpec | None:
        return None if self.video is None else self.video.spec

    @property
    def needs(self) -> set[str]:
        return ({"video"} if self.video is not None else set()) | (
            {"pose"} if self.pose is not None else set()
        )

    def forward(self, batch: ModelBatch) -> ModelOutput:
        parts: list[torch.Tensor] = []
        aux: dict[str, torch.Tensor] = {}
        if self.video is not None:
            if batch.video is None:
                raise ValueError(f"{self.name} needs video; the batch has none (load_video=True)")
            if batch.video.ndim != 5 or batch.video.shape[2] != 3:
                raise ValueError(f"video must be (B, T, 3, H, W), got {tuple(batch.video.shape)}")
            parts.append(self.video_norm(self.video(batch.video)))
        if self.pose is not None:
            if batch.pose is None:
                raise ValueError(f"{self.name} needs pose; the batch has none (load_pose=True)")
            z_pose = self.pose(batch.pose)
            parts.append(z_pose)
            if self.pose_head is not None:
                aux["pose"] = self.pose_head(z_pose)
        emb = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return ModelOutput(logits=self.head(emb), aux_logits=aux, embedding=emb)

    def train(self, mode: bool = True) -> TriageNet:
        """Frozen BatchNorm layers stay in eval mode: with small clinical batches, updating their
        running statistics would overwrite the pretrained ones even though the weights are frozen."""
        super().train(mode)
        if mode:
            for m in self.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(
                    p.requires_grad for p in m.parameters()
                ):
                    m.eval()
        return self

    def describe(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "embed_dim": self.embed_dim, "needs": sorted(self.needs)}
        if self.video is not None:
            d["video"] = self.video.describe()
        if self.pose is not None:
            p = self.pose
            d["pose"] = {"temporal": p.temporal, "use_velocity": p.use_velocity, "out_dim": p.out_dim}
        return d


@MODELS.register("pose_net")
def pose_net(pose_encoder: dict[str, Any] | None = None, head: dict[str, Any] | None = None) -> TriageNet:
    return TriageNet(pose=PoseEncoder(**(pose_encoder or {})), head=head, name="pose_net")


@MODELS.register("video_net")
def video_net(backbone: dict[str, Any], head: dict[str, Any] | None = None) -> TriageNet:
    return TriageNet(video=VIDEO_BACKBONES.build(backbone), head=head, name="video_net")


@MODELS.register("fusion_net")
def fusion_net(
    backbone: dict[str, Any],
    pose_encoder: dict[str, Any] | None = None,
    head: dict[str, Any] | None = None,
    aux_pose_head: bool = True,
) -> TriageNet:
    return TriageNet(
        video=VIDEO_BACKBONES.build(backbone),
        pose=PoseEncoder(**(pose_encoder or {})),
        head=head,
        aux_pose_head=aux_pose_head,
        name="fusion_net",
    )
