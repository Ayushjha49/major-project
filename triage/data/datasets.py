"""Manifest-driven clip dataset.

``ClipDataset`` reads one manifest split and yields :class:`triage.core.types.Sample`.
It does not know about TimeSformer, YOLO or any specific model. Which frames to read
(``frame_sampler``) and how to transform them are model decisions, injected as callables
built by ``triage.preprocess`` from config. Without a sampler, all frames are read. The same
dataset therefore serves the video model, the pose-only baselines and evaluation.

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

# (num_frames, fps or None) -> frame indices; see triage.preprocess.temporal.FrameSampler
FrameSampler = Callable[[int, float | None], np.ndarray]
Transform = Callable[[np.ndarray], Any]


def load_pose(path: Path) -> tuple[np.ndarray, tuple[int, int] | None]:
    """(keypoints (T, 17, 3) as stored — x, y fractions of the frame —, frame (H, W) or None).

    Pose-cache ``.npz`` files carry ``frame_hw``; plain ``.npy`` arrays do not."""
    if path.suffix == ".npz":
        with np.load(path) as z:
            hw = tuple(int(v) for v in z["frame_hw"]) if "frame_hw" in z else None
            return z["keypoints"].astype(np.float32), hw  # type: ignore[return-value]
    return np.load(path).astype(np.float32), None


def load_pose_array(path: Path) -> np.ndarray:
    """Keypoints (T, 17, 3) from a ``.npy`` array or a pose-cache ``.npz`` (key ``keypoints``)."""
    return load_pose(path)[0]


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
        pose_units: str = "frame",
        pose_frame_hw: tuple[int, int] | None = None,
    ) -> None:
        """``pose_units``: "frame" returns keypoints as stored (fractions of the frame); "pixels"
        converts them with the file's ``frame_hw`` or, for files without it, ``pose_frame_hw``.
        Geometry (body normalisation, angles) must be done in pixels (ADR-017)."""
        if pose_units not in ("frame", "pixels"):
            raise ValueError("pose_units must be 'frame' or 'pixels'")
        df = manifest if split is None else manifest[manifest["split"] == split]
        if require_labels:
            df = df[df["label"].notna()]
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.load_video = load_video
        self.load_pose = load_pose
        self.frame_sampler = frame_sampler
        self.video_transform = video_transform
        self.pose_transform = pose_transform
        self.pose_units = pose_units
        self.pose_frame_hw = pose_frame_hw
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
            n, header_fps = video_info(path)
            fps = float(row["fps"]) if "fps" in row and pd.notna(row["fps"]) else (header_fps or None)
            indices = None if self.frame_sampler is None else self.frame_sampler(n, fps).tolist()
            video = read_frames(path, indices)
            if self.video_transform is not None:
                video = self.video_transform(video)
        if self.load_pose:
            path = self.root / str(row["pose_path"])
            pose, hw = load_pose(path)
            if self.pose_units == "pixels":
                hw = hw or self.pose_frame_hw
                if hw is None:
                    raise ValueError(f"frame size unknown for {path}; pass pose_frame_hw=(H, W)")
                pose = pose.copy()
                pose[..., 0] *= hw[1]
                pose[..., 1] *= hw[0]
            if self.pose_transform is not None:
                pose = self.pose_transform(pose)
        label = None if pd.isna(row["label"]) else int(TriageClass.from_name(str(row["label"])))
        meta = {str(k): (None if pd.isna(v) else v) for k, v in row.items()}
        return Sample(str(row["clip_id"]), str(row["patient_id"]), video, pose, label, meta)
