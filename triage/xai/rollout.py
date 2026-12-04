"""Attention-based explanations for TimeSformer's divided space-time attention.

* ``rollout``       attention rollout (Abnar & Zuidema 2020): class-agnostic
* ``grad_rollout``  gradient-weighted attention (Chefer, Gur & Wolf 2021, *Generic
                    Attention-model Explainability*): class-specific

**Rollout** asks: through the chain of attention layers, how much of the final CLS token comes from
each input patch? Each attention step with its residual connection is treated as a mixing matrix
``M = ½ I + ½ Ā`` (Ā = attention averaged over heads; rows sum to 1), and the matrices of all steps
are multiplied. MLPs and LayerNorms act on each token separately and are ignored. Rollout ignores
the classifier and the target class: it shows where the backbone gathers information, not what
pushed the score towards RED.

**Gradient-weighted rollout** keeps the same propagation, but weights each attention entry by its
gradient for the target logit and keeps only the positive part: ``Ā = mean_h (A ⊙ ∂z/∂A)⁺``,
``R ← R + R·Ā``. It is class-specific. On a planted-evidence test it points at the evidence patch
in every clip, where Grad-CAM on the tokens fails on about half (ADR-037,
``tests/unit/test_xai.py``).

TimeSformer has **two** attention steps per block:
* temporal: each patch position attends over the T frames at that position; CLS is unchanged;
* spatial:  in each frame t, [CLS, patches of t] attend to each other. CLS is copied into every
  frame and its T outputs are **averaged**, so CLS mixes ``mean_t Ā_t[CLS, ·]``.

Only the CLS row of the product is needed, so relevance is propagated from the top down as a
vector (cost linear in the number of layers), not by multiplying (1 + P·T)² matrices. A test
checks this against the full matrix product.

The attention tensors are captured by temporarily replacing each ``TimesformerSelfAttention``
forward with an identical one that keeps its attention probabilities (a test checks the outputs
are unchanged). Attention weights are not explanations by themselves (Jain & Wallace 2019): value
vectors, MLPs and the temporal projection are ignored.
"""

from __future__ import annotations

import types
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from triage.core.types import ModelBatch
from triage.xai.common import frame_share, need, normalise_map, target_score, upsample
from triage.xai.gradcam import _backbone_kind
from triage.xai.layout import TokenGrid, timesformer_grid
from triage.xai.registry import XAI_METHODS

FUSIONS = ("mean", "max", "min")
FLAT = 1.5  # max/min below this: the rollout map is called nearly flat

AttentionLayers = list[
    tuple[torch.Tensor, torch.Tensor]
]  # per block: temporal (B,P,T,T), spatial (B,T,1+P,1+P)


def _keep_probs_forward(store: list[torch.Tensor]) -> Any:
    def forward(self: Any, hidden_states: torch.Tensor, output_attentions: bool = False) -> tuple[Any, ...]:
        # identical to transformers' TimesformerSelfAttention.forward, plus `store.append`
        B, L, C = hidden_states.shape
        qkv = (
            self.qkv(hidden_states)
            .reshape(B, L, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        probs = ((query @ key.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        probs = self.attn_drop(probs)
        store.append(probs)
        context = (probs @ value).transpose(1, 2).reshape(B, L, C)
        return (context, probs) if output_attentions else (context,)

    return forward


@contextmanager
def recording_attention(backbone: Any) -> Iterator[list[torch.Tensor]]:
    """While active, every self-attention call appends its (N, heads, L, L) probabilities, in call
    order: block 0 temporal, block 0 spatial, block 1 temporal, …"""
    store: list[torch.Tensor] = []
    mods = []
    for layer in backbone.model.encoder.layer:
        mods += [layer.temporal_attention.attention, layer.attention.attention]
    for m in mods:
        m.forward = types.MethodType(_keep_probs_forward(store), m)
    try:
        yield store
    finally:
        for m in mods:
            del m.forward  # back to the class method


def _fuse(att: torch.Tensor, fusion: str) -> torch.Tensor:
    if fusion == "mean":
        return att.mean(1)
    fused = att.amax(1) if fusion == "max" else att.amin(1)
    return fused / fused.sum(-1, keepdim=True).clamp_min(1e-12)  # rows must sum to 1 again


def capture_attention(
    model: Any, batch: ModelBatch, *, fusion: str = "mean", target: torch.Tensor | None = None
) -> tuple[AttentionLayers, TokenGrid]:
    """Per block (temporal (B, P, T, T), spatial (B, T, 1+P, 1+P)) and the token grid.

    ``target=None``: head-fused attention (rollout). Otherwise mean over heads of
    (A ⊙ ∂z_target/∂A)⁺ (gradient-weighted, Chefer et al. 2021)."""
    bb = model.video
    grid = timesformer_grid(bb)
    with recording_attention(bb) as store:
        if target is None:
            with torch.no_grad():
                model(batch)
            mats = [_fuse(a, fusion) for a in store]
        else:
            with torch.enable_grad():
                video = need(batch.video, "video").detach().clone().requires_grad_(True)
                b = ModelBatch(batch.clip_ids, video=video, pose=batch.pose, labels=batch.labels)
                score = target_score(model(b).logits, target).sum()
                grads = torch.autograd.grad(score, store)
            mats = [torch.relu(a.detach() * g).mean(1) for a, g in zip(store, grads, strict=True)]
    B, T, P = len(batch), grid.frames, grid.patches
    layers = [
        (mats[2 * i].reshape(B, P, T, T), mats[2 * i + 1].reshape(B, T, 1 + P, 1 + P))
        for i in range(len(mats) // 2)
    ]
    return layers, grid


def propagate_cls(
    layers: AttentionLayers, keep: float = 0.5, mix: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """CLS row of Π_l (keep·I + mix·Ā_l), from the last block down to the input tokens.

    Rollout: keep = mix = ½ (each step row-stochastic, so the result sums to 1). Gradient-weighted
    rollout: keep = mix = 1. Returns (input patch relevance (B, T, P), relevance on CLS (B,))."""
    s_last = layers[-1][1]
    B, T, P = s_last.shape[0], s_last.shape[1], s_last.shape[2] - 1
    r_cls = torch.ones(B, dtype=s_last.dtype)
    r_pat = torch.zeros(B, T, P, dtype=s_last.dtype)
    for t_att, s_att in reversed(layers):
        # spatial step (last in the forward pass, so first on the way down)
        w = torch.cat([(r_cls / T)[:, None, None].expand(B, T, 1), r_pat], dim=2)  # (B, T, 1+P)
        contrib = mix * torch.einsum("btl,btlm->btm", w, s_att)
        r_cls = keep * r_cls + contrib[:, :, 0].sum(1)
        r_pat = keep * r_pat + contrib[:, :, 1:]
        # temporal step: patches at one position mix over frames; CLS is untouched
        r_pt = r_pat.permute(0, 2, 1)  # (B, P, T)
        r_pt = keep * r_pt + mix * torch.einsum("bpt,bptu->bpu", r_pt, t_att)
        r_pat = r_pt.permute(0, 2, 1)
    return r_pat, r_cls


def _applicable(model: Any) -> str | None:
    if _backbone_kind(model) != "timesformer":
        return "attention methods need a TimeSformer backbone"
    if model.video.model.config.attention_type != "divided_space_time":
        return "only divided space-time attention is supported"
    return None


def _maps(batch: ModelBatch, grid: TokenGrid, r_pat: torch.Tensor) -> tuple[torch.Tensor, Any]:
    maps = r_pat.reshape(len(batch), grid.frames, grid.rows, grid.cols)
    video = need(batch.video, "video")
    T, H, W = video.shape[1], video.shape[3], video.shape[4]
    return maps, upsample(maps, (T, H, W)).clamp_min(0).cpu().numpy()


@XAI_METHODS.register("rollout")
class AttentionRollout:
    needs = "video"
    applicable = staticmethod(_applicable)

    def __init__(self, head_fusion: str = "mean") -> None:
        if head_fusion not in FUSIONS:
            raise ValueError(f"head_fusion must be one of {FUSIONS}")
        self.head_fusion = head_fusion

    def __call__(self, model: Any, batch: ModelBatch, target: torch.Tensor) -> list[dict[str, Any]]:
        layers, grid = capture_attention(model, batch, fusion=self.head_fusion)
        r_pat, r_cls = propagate_cls(layers)
        maps, full = _maps(batch, grid, r_pat)
        res = []
        for i in range(len(batch)):
            # Rollout maps are never zero and often nearly flat: shown min–max scaled with the max/min
            # ratio recorded, because scaling by the maximum alone paints a flat map uniformly "hot".
            lo = float(full[i].min())
            m, _ = normalise_map(full[i] - lo)
            ratio = float(full[i].max() / lo) if lo > 0 else float("inf")
            meta = {"head_fusion": self.head_fusion, "cls_share": float(r_cls[i]), "class_agnostic": True,
                    "scaling": "min-max", "max_over_min": ratio}  # fmt: skip
            if ratio < FLAT:
                meta["warning"] = f"nearly flat map (max/min {ratio:.2f}): attention is almost uniform"
            res.append({"video_maps": {"rollout": m},
                        "frame_importance": {"rollout": frame_share(maps[i].cpu().numpy())},
                        "meta": {"rollout": meta}})  # fmt: skip
        return res


@XAI_METHODS.register("grad_rollout")
class GradientWeightedRollout:
    needs = "video"
    applicable = staticmethod(_applicable)

    def __call__(self, model: Any, batch: ModelBatch, target: torch.Tensor) -> list[dict[str, Any]]:
        layers, grid = capture_attention(model, batch, target=target)
        r_pat, _ = propagate_cls(layers, keep=1.0, mix=1.0)
        maps, full = _maps(batch, grid, r_pat)
        res = []
        for i in range(len(batch)):
            m, mx = normalise_map(full[i])
            meta: dict[str, Any] = {"raw_max": mx, "class_agnostic": False}
            if mx == 0:
                meta["warning"] = "empty map: no positively weighted attention for the target class"
            res.append({"video_maps": {"grad_rollout": m},
                        "frame_importance": {"grad_rollout": frame_share(maps[i].cpu().numpy())},
                        "meta": {"grad_rollout": meta}})  # fmt: skip
        return res
