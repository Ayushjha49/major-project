"""The proposal's combined loss, with the consistency term defined.

    L = w_main · L_main(fused) + w_pose · L_pose(pose head) + w_cons · L_consistency

The proposal writes α = 1.0, β = 0.3, γ = 0.2 (renamed ``w_main``, ``w_pose``, ``w_consistency``
here, because α and γ already name focal-loss parameters). It calls the pose term "BCE", but the
pose head predicts 3 classes, so it is a multi-class loss (CE by default). It does not define
L_consistency; we define it as knowledge distillation (Hinton et al. 2015) from the fused head to
the pose head (ADR-027):

    L_consistency = T² · KL( softmax(z_fused / T) ‖ softmax(z_pose / T) )

with the fused distribution detached by default, so the pose stream learns to agree with the
fused prediction without dragging the fused prediction towards the weaker pose-only one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from triage.core.types import ModelOutput
from triage.losses.base import LOSSES, LossOutput
from triage.losses.focal import _full

DIRECTIONS = ("fused_to_pose", "pose_to_fused", "symmetric")


def consistency_kl(
    teacher_logits: torch.Tensor, student_logits: torch.Tensor, temperature: float = 2.0, detach: bool = True
) -> torch.Tensor:
    """T² · KL(p_teacher ‖ p_student) on temperature-softened distributions, mean over the batch."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    t = teacher_logits.detach() if detach else teacher_logits
    log_p_t = F.log_softmax(_full(t) / temperature, dim=1)
    log_p_s = F.log_softmax(_full(student_logits) / temperature, dim=1)
    kl = F.kl_div(log_p_s, log_p_t, log_target=True, reduction="batchmean")
    return kl * temperature**2


@LOSSES.register("composite")
class CompositeLoss(nn.Module):
    takes_model_output = True

    def __init__(
        self,
        main: Any = None,
        pose: Any = None,
        w_main: float = 1.0,
        w_pose: float = 0.3,
        w_consistency: float = 0.2,
        temperature: float = 2.0,
        direction: str = "fused_to_pose",
    ) -> None:
        super().__init__()
        from triage.losses.base import build_loss

        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        if min(w_main, w_pose, w_consistency) < 0:
            raise ValueError("loss weights must be >= 0")
        self.main = build_loss(main or {"name": "ce"})
        self.pose = build_loss(pose or {"name": "ce"})
        self.w_main, self.w_pose, self.w_consistency = w_main, w_pose, w_consistency
        self.temperature, self.direction = temperature, direction

    def forward(self, out: ModelOutput, target: torch.Tensor) -> LossOutput:
        parts: dict[str, torch.Tensor] = {"main": self.main(out.logits, target)}
        needs_pose = self.w_pose > 0 or self.w_consistency > 0
        pose_logits = out.aux_logits.get("pose")
        if needs_pose and pose_logits is None:
            raise ValueError(
                "composite loss has w_pose or w_consistency > 0 but the model has no 'pose' aux head "
                "(use fusion_net, or set both weights to 0)"
            )
        if not needs_pose:
            pose_logits = out.logits  # unused below; keeps the type a Tensor
        assert pose_logits is not None
        if self.w_pose > 0:
            parts["pose"] = self.pose(pose_logits, target)
        if self.w_consistency > 0:
            z_f, z_p, T = out.logits, pose_logits, self.temperature
            if self.direction == "fused_to_pose":
                parts["consistency"] = consistency_kl(z_f, z_p, T, detach=True)
            elif self.direction == "pose_to_fused":
                parts["consistency"] = consistency_kl(z_p, z_f, T, detach=True)
            else:
                parts["consistency"] = 0.5 * (
                    consistency_kl(z_f, z_p, T, detach=False) + consistency_kl(z_p, z_f, T, detach=False)
                )
        w = {"main": self.w_main, "pose": self.w_pose, "consistency": self.w_consistency}
        total = sum(w[k] * v for k, v in parts.items())
        assert isinstance(total, torch.Tensor)
        return LossOutput(total, {k: float(v.detach()) for k, v in parts.items()})
