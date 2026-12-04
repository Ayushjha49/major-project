"""Datasets and loaders for training, built from the model's own input requirements.

* Video (if the model needs it): frame count, image size and mean/std come from
  ``model.input_spec`` (ADR-024); the resize mode and the samplers come from the ``preprocess``
  config (random-segment for training, uniform for validation, ADR-011).
* Pose (if needed): pixel keypoints → ``PoseModelInput`` with the model config's ``pose_input``.
* Oversampling (optional): ``WeightedRandomSampler`` with a per-class weight. The imbalance guard
  decides whether that is allowed together with loss class weights.

Splits: this module serves any split, but ``run_experiment`` asks only for train and val.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, WeightedRandomSampler

from triage.core.paths import PROJECT_ROOT
from triage.core.registry import _to_dict
from triage.core.types import CLASS_NAMES
from triage.data.datasets import ClipDataset
from triage.data.schema import read_manifest
from triage.models.batch import collate
from triage.pose.features import PoseModelInput
from triage.preprocess.pipeline import PreprocessConfig, VideoPreprocessor
from triage.preprocess.temporal import build_sampler

DEFAULT_PREPROCESS = {
    "video": {
        "sampler": {"name": "uniform"},
        "train_sampler": {"name": "random_segment"},
        "transform": {"resize_mode": "letterbox"},
    }
}


def load_manifest(data_cfg: Any) -> tuple[pd.DataFrame, Path]:
    root = PROJECT_ROOT / str(data_cfg["root"])
    df = read_manifest(root / "manifest.csv")
    sources = sorted(df["source"].dropna().unique().tolist())
    if len(sources) != 1:
        raise ValueError(f"a manifest must hold exactly one source, found {sources} (PROJECT_RULES.md)")
    if str(data_cfg.get("source", sources[0])) != sources[0]:
        raise ValueError(
            f"data config says source={data_cfg.get('source')} but the manifest holds {sources[0]}"
        )
    return df, root


def pose_frame_hw(data_cfg: Any) -> tuple[int, int] | None:
    """Frame size for pose files that do not store it (.npy): ``pose_frame_hw`` or the synthetic
    generator's ``build.frame_size``. Pose-cache .npz files carry their own."""
    d = dict(_to_dict(data_cfg))
    hw = d.get("pose_frame_hw") or (d.get("build") or {}).get("frame_size")
    return None if hw is None else (int(hw[0]), int(hw[1]))


def video_pipeline(
    model: Any, preprocess_cfg: Any = None, *, train: bool = False, seed: int = 0
) -> tuple[Any, VideoPreprocessor]:
    """(frame sampler, video transform) for ``model``. Shared by training, evaluation and the live
    inference engine, so a clip is prepared the same way everywhere (train/serve parity, ADR-045)."""
    pre = dict(_to_dict(preprocess_cfg)) if preprocess_cfg is not None else DEFAULT_PREPROCESS
    spec = model.input_spec
    vcfg = dict(pre["video"])
    sampler_cfg = dict(vcfg["train_sampler" if train else "sampler"]) | {"num_frames": spec.num_frames}
    if sampler_cfg["name"] == "random_segment":
        sampler_cfg["seed"] = seed
    tcfg = {k: v for k, v in dict(vcfg.get("transform", {})).items() if not str(k).startswith("_")}
    tcfg |= {"size": spec.image_size, "mean": list(spec.mean), "std": list(spec.std), "norm_preset": None}
    return build_sampler(sampler_cfg), VideoPreprocessor(PreprocessConfig(**tcfg))


def pose_pipeline(model_cfg: Any) -> PoseModelInput:
    """Pose transform (pixel keypoints → model input) from the model config's ``pose_input``."""
    return PoseModelInput(**dict(dict(_to_dict(model_cfg)).get("pose_input") or {}))


def build_dataset(
    manifest: pd.DataFrame,
    root: Path,
    split: str,
    model: Any,
    *,
    model_cfg: Any,
    preprocess_cfg: Any = None,
    data_cfg: Any = None,
    train: bool = False,
    seed: int = 0,
) -> ClipDataset:
    needs = model.needs
    kwargs: dict[str, Any] = {"load_video": "video" in needs, "load_pose": "pose" in needs}
    if "video" in needs:
        kwargs["frame_sampler"], kwargs["video_transform"] = video_pipeline(
            model, preprocess_cfg, train=train, seed=seed
        )
    if "pose" in needs:
        kwargs["pose_units"] = "pixels"
        kwargs["pose_frame_hw"] = pose_frame_hw(data_cfg) if data_cfg is not None else None
        kwargs["pose_transform"] = pose_pipeline(model_cfg)
    return ClipDataset(manifest, root, split, **kwargs)


def _seed_worker(worker_id: int) -> None:
    """Each worker gets its own stream for random frame sampling (otherwise all workers would draw
    the same 'random' frames)."""
    info = torch.utils.data.get_worker_info()
    if info is not None:
        sampler = getattr(info.dataset, "frame_sampler", None)
        if hasattr(sampler, "rng"):
            sampler.rng = np.random.default_rng(torch.initial_seed() % 2**32)  # type: ignore[union-attr]


def make_loader(
    ds: ClipDataset,
    batch_size: int,
    *,
    train: bool,
    generator: torch.Generator | None = None,
    oversample: dict[str, float] | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    sampler: Any
    if train and oversample:
        w_class = np.array([float(oversample.get(name, 1.0)) for name in CLASS_NAMES])
        weights = w_class[ds.labels].tolist()
        sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True, generator=generator)
    elif train:
        sampler = RandomSampler(ds, generator=generator)
    else:
        sampler = SequentialSampler(ds)
    return DataLoader(
        ds,  # type: ignore[arg-type]
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collate,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=generator,
        pin_memory=pin_memory,
        drop_last=False,
    )
