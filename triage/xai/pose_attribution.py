"""Which joints, frames and input stream drove the score (pose and fused models).

**Integrated gradients** (Sundararajan et al. 2017), ``pose_ig``. For pose input x and a baseline
x′, the attribution of each input value is

    (x − x′) · ∫₀¹ ∂f(x′ + α(x − x′)) / ∂x dα          (midpoint rule, ``steps`` points)

and the attributions sum to f(x) − f(x′) (*completeness*). The gap is computed and stored in
``meta`` as a built-in check. f is the target-class logit.

Baseline (ADR-038): **the same detections with every joint at the body centre**. x and y are
body-normalised (centred on the hips, scaled by torso length), so 0 is "a person with no posture
and no movement". Confidences are kept, so the model's frame and joint masks are the same all
along the path. The obvious alternative, all zeros ("nobody detected"), switches every mask off at
α = 0 only, which makes f jump there; IG would then miss that jump and completeness fails.
Attributions are therefore on x and y; the confidence channel gets 0.

**Joint occlusion**, ``joint_occlusion``. Remove one joint in every frame (as if the detector had
missed it: confidence 0, x = y = 0) and record the drop in calibrated p(target). It needs no
gradients and matches a failure the model meets in practice.

**Modality occlusion**, ``modality_occlusion`` (fused model only). Drop in calibrated p(target) when
the pose is removed (no person detected) or the video is replaced by its normalisation mean (grey
for Kinetics statistics). It shows how much a prediction leans on each stream.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from triage.core.types import ModelBatch
from triage.xai.common import calibrated_probs, need, target_score, with_inputs
from triage.xai.registry import XAI_METHODS


def _needs_pose(model: Any) -> str | None:
    return None if "pose" in getattr(model, "needs", set()) else "the model has no pose input"


@XAI_METHODS.register("pose_ig")
class PoseIntegratedGradients:
    needs = "pose"

    def __init__(self, steps: int = 32, chunk: int = 64) -> None:
        if steps < 1:
            raise ValueError("steps must be >= 1")
        self.steps, self.chunk = int(steps), int(chunk)

    applicable = staticmethod(_needs_pose)

    def attribute(
        self, model: Any, batch: ModelBatch, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(attributions (B, Tp, 17, 3), f(x) (B,), f(baseline) (B,))."""
        x = need(batch.pose, "pose").detach()
        base = x.clone()
        base[..., :2] = 0.0
        B = x.shape[0]
        alphas = (torch.arange(self.steps, dtype=x.dtype) + 0.5) / self.steps
        grads = torch.zeros_like(x)
        # all (alpha, clip) pairs in chunks; the video (if any) is repeated alongside
        pairs = [(a, i) for a in range(self.steps) for i in range(B)]
        with torch.enable_grad():
            for s in range(0, len(pairs), self.chunk):
                part = pairs[s : s + self.chunk]
                ai = torch.tensor([p[0] for p in part])
                ci = torch.tensor([p[1] for p in part])
                a = alphas[ai].view(-1, 1, 1, 1)
                xp = (base[ci] + a * (x[ci] - base[ci])).requires_grad_(True)
                sub = ModelBatch(
                    clip_ids=[batch.clip_ids[int(i)] for i in ci],
                    video=None if batch.video is None else batch.video[ci],
                    pose=xp,
                )
                score = target_score(model(sub).logits, target[ci]).sum()
                (g,) = torch.autograd.grad(score, xp)
                grads.index_add_(0, ci, g)
            with torch.no_grad():
                fx = target_score(model(batch).logits, target)
                fb = target_score(model(with_inputs(batch, pose=base)).logits, target)
        attr = (x - base) * grads / self.steps
        return attr.detach(), fx.detach(), fb.detach()

    def __call__(self, model: Any, batch: ModelBatch, target: torch.Tensor) -> list[dict[str, Any]]:
        attr, fx, fb = self.attribute(model, batch, target)
        a = attr.cpu().numpy()
        res = []
        for i in range(len(batch)):
            total, delta = float(a[i].sum()), float(fx[i] - fb[i])
            gap = abs(total - delta) / max(abs(delta), 1e-6)
            meta = {
                "steps": self.steps,
                "baseline": "joints at body centre, same confidences",
                "f_x": float(fx[i]),
                "f_baseline": float(fb[i]),
                "sum_attr": total,
                "completeness_gap": gap,
            }
            if gap > 0.05:
                meta["warning"] = f"completeness gap {gap:.1%}: increase steps"
            res.append(
                {
                    "pose_keypoint_attr": a[i].astype(np.float32),
                    "pose_joint_attr": {"ig": a[i].sum(axis=(0, 2)).astype(np.float32)},
                    "pose_frame_attr": a[i].sum(axis=(1, 2)).astype(np.float32),
                    "meta": {"pose_ig": meta},
                }
            )
        return res


@XAI_METHODS.register("joint_occlusion")
class JointOcclusion:
    needs = "pose"

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    applicable = staticmethod(_needs_pose)

    def __call__(self, model: Any, batch: ModelBatch, target: torch.Tensor) -> list[dict[str, Any]]:
        x = need(batch.pose, "pose")
        B, _, J, _ = x.shape
        with torch.no_grad():
            p0 = calibrated_probs(model(batch).logits, self.temperature)
            p0 = p0.gather(1, target.view(-1, 1)).squeeze(1)
            drops = torch.zeros(B, J)
            for j in range(J):
                occ = x.clone()
                occ[:, :, j, :] = 0.0
                p = calibrated_probs(model(with_inputs(batch, pose=occ)).logits, self.temperature)
                drops[:, j] = p0 - p.gather(1, target.view(-1, 1)).squeeze(1)
        return [
            {"pose_joint_attr": {"occlusion": drops[i].numpy().astype(np.float32)},
             "meta": {"joint_occlusion": {"temperature": self.temperature, "p_target": float(p0[i])}}}
            for i in range(B)
        ]  # fmt: skip


@XAI_METHODS.register("modality_occlusion")
class ModalityOcclusion:
    needs = "both"

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    @staticmethod
    def applicable(model: Any) -> str | None:
        return None if {"video", "pose"} <= set(getattr(model, "needs", set())) else "needs a fused model"

    def __call__(self, model: Any, batch: ModelBatch, target: torch.Tensor) -> list[dict[str, Any]]:
        def p_target(b: ModelBatch) -> torch.Tensor:
            p = calibrated_probs(model(b).logits, self.temperature)
            return p.gather(1, target.view(-1, 1)).squeeze(1)

        with torch.no_grad():
            p0 = p_target(batch)
            no_pose = p_target(with_inputs(batch, pose=torch.zeros_like(need(batch.pose, "pose"))))
            # zeros after mean/std normalisation = the normalisation mean colour
            no_video = p_target(with_inputs(batch, video=torch.zeros_like(need(batch.video, "video"))))
        return [
            {"modality": {"pose": float(p0[i] - no_pose[i]), "video": float(p0[i] - no_video[i])},
             "meta": {"modality_occlusion": {"temperature": self.temperature, "p_target": float(p0[i])}}}
            for i in range(len(batch))
        ]  # fmt: skip
