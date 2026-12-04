"""Sanity checks for saliency maps (Adebayo et al. 2018, *Sanity Checks for Saliency Maps*).

**Model-parameter randomisation test.** Re-initialise the model's weights from the top down
(classifier head, then backbone blocks from the last one), recompute the maps and compare them
with the original ones by Spearman rank correlation. A method that explains the *model* must
change when the model is destroyed. A method whose maps survive randomisation is showing the
input (edges, the person's outline), not what the model learned.

Expected behaviour, and what the tests check:
* GradCAM depends on the head and the blocks, so its correlation falls.
* Rollout ignores the head (class-agnostic), so randomising only the head leaves it **unchanged**
  (correlation 1). It must change once attention blocks are randomised.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from triage.core.types import ModelBatch


def _reinit(module: torch.nn.Module) -> None:
    for m in module.modules():
        reset = getattr(m, "reset_parameters", None)
        if callable(reset):
            reset()


def cascade_stages(model: Any, max_blocks: int | None = None) -> list[tuple[str, list[torch.nn.Module]]]:
    """Cumulative stages: ['head'], ['head', last block], ['head', last 2 blocks], …"""
    heads = [model.head] + ([model.pose_head] if getattr(model, "pose_head", None) is not None else [])
    stages: list[tuple[str, list[torch.nn.Module]]] = [("head", heads)]
    if getattr(model, "video", None) is not None:
        blocks = list(model.video.blocks())[::-1]
        for k in range(1, min(len(blocks), max_blocks or len(blocks)) + 1):
            stages.append((f"head + last {k} block{'s' if k > 1 else ''}", heads + blocks[:k]))
    return stages


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a.ravel(), b.ravel()).statistic)


def randomization_test(
    model: Any,
    batch: ModelBatch,
    maps_fn: Callable[[Any, ModelBatch], dict[str, np.ndarray]],
    seed: int = 0,
    max_blocks: int | None = None,
) -> pd.DataFrame:
    """``maps_fn(model, batch)`` → {method: (B, …) maps}. Returns one row per stage × method ×
    clip with the Spearman correlation to the original map (NaN if either map is constant)."""
    original = maps_fn(model, batch)
    rows = []
    for k, (stage, modules) in enumerate(cascade_stages(model, max_blocks)):
        rnd = copy.deepcopy(model)
        names = {id(m): n for n, m in model.named_modules()}
        targets = dict(rnd.named_modules())
        torch.manual_seed(seed + k)
        for m in modules:
            _reinit(targets[names[id(m)]])
        rnd.eval()
        new = maps_fn(rnd, batch)
        for method, maps in original.items():
            for i in range(len(maps)):
                rows.append({"stage": stage, "method": method, "clip_id": batch.clip_ids[i],
                             "spearman": _corr(maps[i], new[method][i])})  # fmt: skip
    return pd.DataFrame(rows)


# --- localisation check with known ground truth ("pointing game") ---------------------------------
def planted_evidence(
    gen: np.random.Generator,
    n: int,
    size: int = 32,
    patch: int = 8,
    frames: int = 2,
    distractor: bool = False,
) -> tuple:
    """Clips whose class is decided by a bright square in one patch cell: RED clips carry it (in every
    frame), GREEN clips do not. Returns (video (n, frames, 3, size, size) float32 tensor, labels (n,)
    tensor, cell index (n,)). A localising explanation of RED must point at that cell.

    ``distractor=True`` adds, to **every** clip, an even brighter square (red channel only) in another
    cell. It is salient but decides nothing, so a class-specific method should ignore it."""
    k = size // patch
    v = gen.normal(0, 0.3, size=(n, frames, 3, size, size)).astype(np.float32)
    y = gen.integers(0, 2, n) * 2  # GREEN = 0, RED = 2
    cell = gen.integers(0, k * k, n)
    for i in np.flatnonzero(y == 2):
        r, c = divmod(int(cell[i]), k)
        v[i, :, :, r * patch : (r + 1) * patch, c * patch : (c + 1) * patch] += 2.0
    if distractor:
        for i in range(n):
            d = (int(cell[i]) + 1 + int(gen.integers(0, k * k - 1))) % (k * k)  # any other cell
            r, c = divmod(d, k)
            v[i, :, 0, r * patch : (r + 1) * patch, c * patch : (c + 1) * patch] += 4.0
    return torch.from_numpy(v), torch.from_numpy(y), cell


def pointing_accuracy(maps: list[np.ndarray] | np.ndarray, cells: np.ndarray, patch: int = 8) -> float:
    """Share of clips whose hottest patch cell (map averaged over frames) is the planted one."""
    hits = []
    for m, c in zip(maps, cells, strict=True):
        H, W = m.shape[1:]
        cellmap = m.mean(0).reshape(H // patch, patch, W // patch, patch).mean((1, 3))
        hits.append(int(cellmap.argmax()) == int(c))
    return float(np.mean(hits))
