"""Manifest-driven clip dataset.

``ClipDataset`` reads one manifest split and yields :class:`triage.core.types.Sample`.
It does not know about TimeSformer, YOLO or any specific model. Frame sampling and
transforms are injected as callables (built by ``triage.preprocess``), so the same
dataset serves the video model, the pose-only baselines and evaluation.

It works without torch (it returns numpy arrays). ``triage.training`` wraps it into a
``torch.utils.data.Dataset`` with a collate function.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from triage.core.types import Sample, TriageClass
from triage.data.video_io import read_frames, video_info

FrameSampler = Callable[[int], np.ndarray]  # num_frames -> indices
Transform = Callable[[np.ndarray], Any]


def uniform_indices(num_frames: int, num_samples: int) -> np.ndarray:
    """Centre of ``num_samples`` equal segments (deterministic; TSN-style test sampling)."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    edges = np.linspace(0, num_frames, num_samples + 1)
    return np.clip(((edges[:-1] + edges[1:]) / 2).astype(int), 0, num_frames - 1)


class ClipDataset:
    def __init__(
        self,
        manifest: pd.DataFrame,
        root: Path | str,
        split: str | None = None,
        *,
        load_video: bool = True,
        load_pose: bool = True,
        frame_sampler: FrameSampler | None = None,
        video_transform: Transform | None = None,
        pose_transform: Transform | None = None,
        require_labels: bool = True,
    ) -> None:
        df = manifest if split is None else manifest[manifest["split"] == split]
        if require_labels:
            df = df[df["label"].notna()]
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.load_video = load_video
        self.load_pose = load_pose
        self.frame_sampler = frame_sampler or (lambda n: uniform_indices(n, 8))
        self.video_transform = video_transform
        self.pose_transform = pose_transform
        if load_pose and self.df["pose_path"].isna().any():
            raise ValueError("load_pose=True but some clips have no pose_path (run extract_pose first)")
        if load_video and self.df["video_path"].isna().any():
            raise ValueError("load_video=True but some clips have no video_path")

    def __len__(self) -> int:
        return len(self.df)

    @property
    def labels(self) -> np.ndarray:
        return np.array([int(TriageClass.from_name(x)) for x in self.df["label"]], dtype=int)

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=len(TriageClass))

    def __getitem__(self, i: int) -> Sample:
        row = self.df.iloc[i]
        video = pose = None
        if self.load_video:
            path = self.root / str(row["video_path"])
            n, _ = video_info(path)
            video = read_frames(path, self.frame_sampler(n).tolist())
            if self.video_transform is not None:
                video = self.video_transform(video)
        if self.load_pose:
            pose = np.load(self.root / str(row["pose_path"])).astype(np.float32)
            if self.pose_transform is not None:
                pose = self.pose_transform(pose)
        label = None if pd.isna(row["label"]) else int(TriageClass.from_name(str(row["label"])))
        meta = {str(k): (None if pd.isna(v) else v) for k, v in row.items()}
        return Sample(str(row["clip_id"]), str(row["patient_id"]), video, pose, label, meta)
