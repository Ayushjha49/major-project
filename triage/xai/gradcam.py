"""Grad-CAM for the video backbones (Selvaraju et al. 2017), generalised to space-time.

For activations A (T × h × w × D channels) at a chosen layer and the gradient G of the target
class logit with respect to A:

    α_d  = mean over (t, y, x) of G[t, y, x, d]         one weight per channel, for the whole clip
    cam  = ReLU( Σ_d α_d · A[t, y, x, d] )              (T, h, w), then upsampled to the input frames

ReLU keeps only evidence *for* the target class. The map is scaled by its clip maximum, so frames
of one clip are comparable with each other, but maps of different clips are not.

**TimeSformer (ADR-037).** A ViT has no convolutional feature map; the patch tokens, reshaped to
their (frame, row, col) positions (``layout.py``), play that role. The tokens are taken at the
**input** of a block (default: the last block), not its output. Only the CLS token of the final
block's output reaches the classifier, so the final patch tokens get exactly zero gradient; at the
last block's input they still feed CLS through its temporal and spatial attention. Resolution is
the patch grid (14 × 14 per frame for the base model), which is why maps look coarse.

**3D CNNs (S3D, R(2+1)D).** Classical Grad-CAM on the output of a backbone block (default: last);
its time axis is shorter than the input's and is interpolated back.
"""

from __future__ import annotations

from typing import Any

import torch

from triage.core.types import ModelBatch
from triage.xai.common import capture, frame_share, need, normalise_map, target_score, upsample, with_inputs
from triage.xai.layout import timesformer_grid, tokens_to_grid
from triage.xai.registry import XAI_METHODS


def _backbone_kind(model: Any) -> str:
    video = getattr(model, "video", None)
    if video is None:
        return "none"
    return str(video.describe().get("name"))


@XAI_METHODS.register("gradcam")
class GradCAM:
    needs = "video"

    def __init__(self, layer: int = -1) -> None:
        self.layer = int(layer)

    def applicable(self, model: Any) -> str | None:
        kind = _backbone_kind(model)
        return None if kind in ("timesformer", "video_cnn") else f"no supported video backbone ({kind})"

    def _hook_and_grid(self, model: Any) -> tuple[torch.nn.Module, bool, Any]:
        bb = model.video
        if _backbone_kind(model) == "timesformer":
            layers = bb.model.encoder.layer
            return layers[self.layer], True, timesformer_grid(bb)
        return bb.blocks()[self.layer], False, None

    def __call__(self, model: Any, batch: ModelBatch, target: torch.Tensor) -> list[dict[str, Any]]:
        module, inputs, grid = self._hook_and_grid(model)
        video_in = need(batch.video, "video")
        video = video_in.detach().clone().requires_grad_(True)  # a graph even if all weights are frozen
        with torch.enable_grad(), capture(module, inputs=inputs) as store:
            out = model(with_inputs(batch, video=video))
            act = store["act"]
            (grad,) = torch.autograd.grad(target_score(out.logits, target).sum(), act)
        if grid is not None:
            A, G = tokens_to_grid(act, grid), tokens_to_grid(grad, grid)  # (B, T, h, w, D)
        else:
            A, G = act.permute(0, 2, 3, 4, 1), grad.permute(0, 2, 3, 4, 1)  # (B, C, t, h, w) → channel-last
        alpha = G.mean(dim=(1, 2, 3), keepdim=True)
        cam = torch.relu((A * alpha).sum(-1)).detach()  # (B, t, h, w)
        T, H, W = video_in.shape[1], video_in.shape[3], video_in.shape[4]
        full = upsample(cam, (T, H, W)).clamp_min(0).cpu().numpy()
        res = []
        for i in range(len(batch)):
            m, mx = normalise_map(full[i])
            meta = {"layer": self.layer, "token_grid": list(cam.shape[1:]), "raw_max": mx}
            if mx == 0:
                meta["warning"] = "empty map: no positive evidence for the target class at this layer"
            res.append(
                {
                    "video_maps": {"gradcam": m},
                    "frame_importance": {"gradcam": frame_share(m)},
                    "meta": {"gradcam": meta},
                }
            )
        return res
