"""``Explainer``: model + config → one ``Explanation`` per clip.

Methods are chosen by name from ``configs/xai/default.yaml`` (registry ``XAI_METHODS``). Methods that
do not apply to the model (rollout on a CNN, pose methods on a video-only model) are skipped, and
the reason is written into ``meta["skipped"]``, so a missing map is never silent.

The target class is fixed (default RED: "why would this clip raise an alert?") or ``predicted``.
Probabilities use the run's temperature, so they match what the nurse would see.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from triage.core.registry import _to_dict
from triage.core.types import CLASS_NAMES, RED, Explanation, ModelBatch, TriageClass
from triage.xai import gradcam as _gradcam  # noqa: F401  (registers methods)
from triage.xai import pose_attribution as _pose  # noqa: F401
from triage.xai import rollout as _rollout  # noqa: F401
from triage.xai.common import calibrated_probs
from triage.xai.registry import XAI_METHODS

DEFAULT_METHODS: dict[str, dict[str, Any]] = {
    "gradcam": {"layer": -1},
    "rollout": {"head_fusion": "mean"},
    "grad_rollout": {},
    "pose_ig": {"steps": 32},
    "joint_occlusion": {},
    "modality_occlusion": {},
}
_TEMPERATURE_METHODS = ("joint_occlusion", "modality_occlusion")


def resolve_target(target: str | int) -> int | None:
    """Class index, or None for 'predicted'."""
    if isinstance(target, int):
        if target not in (0, 1, 2):
            raise ValueError(f"target must be 0, 1 or 2, got {target}")
        return target
    if str(target).lower() == "predicted":
        return None
    return int(TriageClass.from_name(str(target)))


class Explainer:
    def __init__(
        self,
        model: Any,
        methods: Mapping[str, Any] | None = None,
        *,
        temperature: float = 1.0,
        target: str | int = "RED",
        primary_video_method: str = "grad_rollout",
    ) -> None:
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Explainer is for neural models; use permutation_importance for classical ones")
        self.model = model.eval()
        self.temperature = float(temperature)
        self.target = resolve_target(target)
        self.primary_video_method = primary_video_method
        cfg = dict(_to_dict(methods)) if methods is not None else DEFAULT_METHODS
        self.methods: dict[str, Any] = {}
        self.skipped: dict[str, str] = {}
        for name, params in cfg.items():
            if params is False:  # `gradcam: false` switches a method off
                continue
            kwargs = {k: v for k, v in dict(params or {}).items() if not str(k).startswith("_")}
            if name in _TEMPERATURE_METHODS:
                kwargs["temperature"] = self.temperature
            method = XAI_METHODS.build({"name": name, **kwargs})
            reason = method.applicable(self.model)
            if reason is None:
                self.methods[name] = method
            else:
                self.skipped[name] = reason

    def _primary(self) -> str | None:
        """The configured primary video map if it was computed, else the first video map computed."""
        video = [n for n, m in self.methods.items() if m.needs == "video"]
        return (
            self.primary_video_method if self.primary_video_method in video else (video[0] if video else None)
        )

    def targets(self, logits: torch.Tensor) -> torch.Tensor:
        if self.target is None:
            return logits.argmax(1)
        return torch.full((logits.shape[0],), self.target, dtype=torch.long)

    def explain(self, batch: ModelBatch) -> list[Explanation]:
        with torch.no_grad():
            logits = self.model(batch).logits
        probs = calibrated_probs(logits, self.temperature).cpu().numpy()
        target = self.targets(logits)
        out = [
            Explanation(
                clip_id=cid,
                target=int(target[i]),
                probs=probs[i].astype(np.float64),
                meta={"target_name": CLASS_NAMES[int(target[i])], "temperature": self.temperature,
                      "p_red": float(probs[i][RED]), "skipped": dict(self.skipped),
                      "primary_video_method": self._primary()},
            )
            for i, cid in enumerate(batch.clip_ids)
        ]  # fmt: skip
        for _name, method in self.methods.items():
            for e, part in zip(out, method(self.model, batch, target), strict=True):
                _merge(e, part)
        return out


def _merge(e: Explanation, part: Mapping[str, Any]) -> None:
    for key, value in part.items():
        current = getattr(e, key)
        if isinstance(current, dict):
            current.update(value)
        else:
            setattr(e, key, value)
