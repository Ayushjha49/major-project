"""Guard against stacked class-imbalance corrections (ADR-026, ADR-031).

Two kinds of correction raise the weight of a rare class by a *class-level* factor:

* **loss class weights**: ``alpha`` in focal loss or ``weight`` in cross-entropy, if not uniform
* **resampling**: ``oversample`` factors in the training config, if not all equal

Used together, their factors multiply: the proposal's class weight 5 for RED and 5× RED
oversampling make RED count roughly 25× a GREEN patient, so the model over-predicts RED and its
probabilities are mis-calibrated. Training therefore refuses the combination unless the config
says ``allow_stacked_imbalance: true`` (for a deliberate ablation); then it is logged and recorded
in the run.

Focal loss's γ is not counted: it re-weights *each example* by how hard it is, whatever its class,
and fades as the model improves. It is recorded in the summary for transparency.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from triage.core.logging import get_logger
from triage.core.registry import _to_dict
from triage.core.types import CLASS_NAMES

log = get_logger(__name__)


class ImbalanceConfigError(ValueError):
    pass


def _non_uniform(values: Any) -> bool:
    if values is None:
        return False
    v = np.asarray(list(values), float)
    return bool(v.size and not np.allclose(v, v[0]))


def _walk_loss(cfg: Any, path: str, weighting: list[str], gammas: dict[str, float]) -> None:
    d = dict(_to_dict(cfg)) if cfg is not None else {"name": "ce"}
    name = d.get("name")
    if name == "composite":
        _walk_loss(d.get("main"), f"{path}.main", weighting, gammas)
        if float(d.get("w_pose", 0.3)) > 0:
            _walk_loss(d.get("pose"), f"{path}.pose", weighting, gammas)
        return
    key = {"focal": "alpha", "ce": "weight"}.get(str(name))
    if key and _non_uniform(d.get(key)):
        weighting.append(f"{path}.{key}={list(d[key])}")
    if name == "focal":
        gammas[path] = float(d.get("gamma", 2.0))


def check_imbalance(
    loss_cfg: Any, oversample: dict[str, float] | None, allow_stacked: bool = False
) -> dict[str, Any]:
    """Return a summary for the run record; raise ``ImbalanceConfigError`` if corrections are stacked
    and not explicitly allowed."""
    weighting: list[str] = []
    gammas: dict[str, float] = {}
    _walk_loss(loss_cfg, "loss", weighting, gammas)
    resampling = []
    # classes not listed are sampled with factor 1, so {RED: 5} means (1, 1, 5): compare all three
    if oversample and _non_uniform([float(oversample.get(c, 1.0)) for c in CLASS_NAMES]):
        resampling.append(f"oversample={dict(oversample)}")
    stacked = bool(weighting and resampling)
    summary = {
        "loss_class_weights": weighting,
        "resampling": resampling,
        "focal_gamma": gammas,
        "stacked": stacked,
        "allowed": allow_stacked,
    }
    if stacked and not allow_stacked:
        raise ImbalanceConfigError(
            "class-imbalance corrections are stacked: "
            f"{'; '.join(weighting + resampling)}. Their effects multiply and mis-calibrate the model "
            "(ADR-026). Use one of them, or set train.allow_stacked_imbalance: true for a deliberate "
            "ablation."
        )
    if stacked:
        log.warning("stacked imbalance corrections ALLOWED by config: %s", weighting + resampling)
    return summary
