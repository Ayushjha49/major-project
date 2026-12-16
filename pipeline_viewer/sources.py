"""Which clips the viewer shows: phone clips from ``samples/``, else synthetic scenes.

Phone clips are labelled data source ``mock_ed`` (team members acting; never ``pahs``). If
``samples/`` holds no video, three synthetic scenes are generated in memory with the project's
own generators (``synthetic`` source, pipeline test). Each clip is processed into its own output
folder, so sources are never mixed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pipeline_viewer import SAMPLES_DIR
from pipeline_viewer.zones import load_zone_file
from triage.capture.sources import ArraySource, FileSource

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


@dataclass
class ClipInput:
    clip_id: str  # safe folder name
    title: str
    source: str  # data source: mock_ed (phone clips) | synthetic
    seg_config: str  # configs/segmentation/<name>.yaml (merged over default)
    inference_config: str  # configs/inference/<name>.yaml (merged over default)
    path: Path | None = None
    frames: np.ndarray | None = None  # synthetic scenes (in memory)
    fps: float | None = None
    zone: list[list[float]] | None = None  # from samples/<name>.yaml
    zone_file: str | None = None
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def open(self, max_side: int | None, max_seconds: float | None) -> LimitedSource:
        if self.frames is not None:
            assert self.fps is not None
            inner: Any = ArraySource(self.frames, self.fps, max_side=max_side)
            total = len(self.frames)
        else:
            assert self.path is not None
            inner = FileSource(self.path, max_side=max_side)
            total = inner.num_frames
        limit = total if not max_seconds else min(total, int(round(max_seconds * inner.fps)))
        return LimitedSource(inner, limit)


class LimitedSource:
    """A frame source cut after ``max_frames`` frames (long phone clips). Same interface as the
    project's ``FrameSource`` (``fps``, ``frame_hw``, iteration, ``describe``)."""

    def __init__(self, inner: Any, max_frames: int) -> None:
        self.inner, self.max_frames = inner, int(max_frames)
        self.fps, self.frame_hw = float(inner.fps), tuple(inner.frame_hw)
        self.cut = max_frames < getattr(inner, "num_frames", max_frames)

    def __iter__(self) -> Any:
        for frame in self.inner:
            if frame.index >= self.max_frames:
                break
            yield frame

    def describe(self) -> dict[str, Any]:
        return {**self.inner.describe(), "max_frames": self.max_frames, "cut": self.cut}


def safe_id(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "clip"


def sample_clips(samples_dir: Path = SAMPLES_DIR) -> list[ClipInput]:
    clips = []
    for p in sorted(samples_dir.iterdir()) if samples_dir.is_dir() else []:
        if p.suffix.lower() not in VIDEO_EXTENSIONS or p.name.startswith("."):
            continue
        zone_path = p.with_suffix(".yaml")
        clips.append(
            ClipInput(
                clip_id=safe_id(p.stem),
                title=p.name,
                source="mock_ed",
                seg_config="default",
                inference_config="default",
                path=p,
                zone=load_zone_file(zone_path),
                zone_file=zone_path.name if zone_path.is_file() else None,
                description="Phone clip from samples/ (team member acting; not patient data).",
            )
        )
    return clips


def synthetic_clips() -> list[ClipInput]:
    """Three synthetic scenes (pipeline test): upright walk-in, walk-in then slump, and two people of
    whom only one comes through the door."""
    from triage.inference.synthetic import make_deterioration_scene
    from triage.segmentation.synthetic_scene import ScenePerson, make_entrance_scene

    upright = make_deterioration_scene(80, appear=12, stop=45, slump=None, seed=1)
    slump = make_deterioration_scene(80, appear=12, stop=35, slump=(25, 50), seed=2)
    two = make_entrance_scene(
        80,
        [ScenePerson(5, 110, 105, -0.3, colour=(20, 90, 30)), ScenePerson(14, -14, 100, 2.0, stop_frame=50)],
        seed=3,
    )
    common: dict[str, Any] = {
        "source": "synthetic",
        "seg_config": "synthetic",
        "inference_config": "synthetic",
    }
    return [
        ClipInput(
            "synthetic_1_upright",
            "Synthetic 1: walks in upright",
            frames=upright.frames,
            fps=upright.fps,
            description="Synthetic scene: one person walks in and stands upright.",
            **common,
        ),
        ClipInput(
            "synthetic_2_slump",
            "Synthetic 2: walks in, then slumps",
            frames=slump.frames,
            fps=slump.fps,
            description="Synthetic scene: one person walks in and slowly goes from upright to lying.",
            **common,
        ),
        ClipInput(
            "synthetic_3_two_people",
            "Synthetic 3: one arrival, one already inside",
            frames=two.frames,
            fps=two.fps,
            description="Synthetic scene: someone already inside (not an arrival) and "
            "one person entering through the door (an arrival).",
            **common,
        ),
    ]


def discover(samples_dir: Path = SAMPLES_DIR) -> tuple[list[ClipInput], bool]:
    """(clips, used_synthetic_fallback)."""
    clips = sample_clips(samples_dir)
    if clips:
        return clips, False
    return synthetic_clips(), True
