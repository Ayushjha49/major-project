"""Fixtures for the viewer's own tests (run with `uv run pytest pipeline_viewer/tests`; not part of
`make check`). Tiny synthetic scenes only (120 × 160 px): no YOLO weights, low memory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pipeline_viewer.sources import ClipInput, synthetic_clips


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def _synthetic(clip_id: str, frames: np.ndarray, fps: float) -> ClipInput:
    return ClipInput(
        clip_id,
        clip_id,
        source="synthetic",
        seg_config="synthetic",
        inference_config="synthetic",
        frames=frames,
        fps=fps,
        description="test scene",
    )


@pytest.fixture(scope="session")
def viewer_out(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Precompute three scenes once: a normal arrival (+ someone already inside), an empty room, and a
    person who never comes through the door (viewer fallback)."""
    from pipeline_viewer.precompute import run
    from triage.segmentation.synthetic_scene import ScenePerson, make_entrance_scene

    out = tmp_path_factory.mktemp("viewer_out")
    two = synthetic_clips()[2]
    empty = make_entrance_scene(40, [], seed=4)
    inside = make_entrance_scene(70, [ScenePerson(5, 110, 105, -0.3, colour=(20, 90, 30))], seed=5)
    clips = [
        two,
        _synthetic("t_empty", empty.frames, empty.fps),
        _synthetic("t_inside", inside.frames, inside.fps),
    ]
    entries = run(out_root=out, blur=True, force=True, clips=clips)
    return {"out": Path(out), "entries": entries, "ids": [c.clip_id for c in clips]}
