"""Model registries. Importing this module does not import torch."""

from __future__ import annotations

from typing import Any

from triage.core.registry import Registry, _to_dict

MODELS: Registry[Any] = Registry("model")  # torch models: ModelBatch -> ModelOutput
VIDEO_BACKBONES: Registry[Any] = Registry("video backbone")  # (B,T,C,H,W) -> (B, D)
CLASSICAL: Registry[Any] = Registry("classical model")  # fit(X, y) / predict_proba(X)

_CLASSICAL_NAMES = ("prevalence", "pose_logreg", "pose_gbm")


def is_classical(cfg: Any) -> bool:
    return str(dict(_to_dict(cfg)).get("name")) in _CLASSICAL_NAMES


# Keys in a model config that configure the data side, not the constructor.
DATA_KEYS = ("pose_input",)


def build_model(cfg: Any, **extra: Any) -> Any:
    """Build a model from a config with a ``name`` key. Torch is imported only for neural models.
    ``pose_input`` (settings for ``PoseModelInput``) is read by the data wiring and skipped here."""
    cfg = {k: v for k, v in dict(_to_dict(cfg)).items() if k not in DATA_KEYS}
    if is_classical(cfg):
        from triage.models import classical  # noqa: F401

        return CLASSICAL.build(cfg, **extra)
    from triage.models import net  # noqa: F401  (registers neural models and backbones)

    return MODELS.build(cfg, **extra)
