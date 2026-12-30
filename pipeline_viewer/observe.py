"""Watching the real ``Segmenter`` without changing it.

``Segmenter.run`` keeps its motion gate, tracker and entrance decisions internal. The viewer needs
them on screen, so it:

* wraps the detector (:class:`RecordingDetector`) to record every call: which frames the motion gate
  let through, and the boxes and scores the detector returned;
* wraps the frame source (:class:`ObservingSource`) to keep downscaled copies of the display frames
  and feed a **second** ``MotionGate`` built from the same config. MOG2 is deterministic, so it
  learns the same background and gives the same foreground mask as the gate inside the segmenter;
* replays the recorded detections through the real ``ByteTracker`` and ``EntryZone``
  (:func:`replay_tracks`). This mirrors the ten lines of ``Segmenter.run`` that call them; the
  components themselves are the project's. A test checks that the replay finds the same arrival
  frame as the real segmenter.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from triage.segmentation.entry import EntryZone
from triage.segmentation.motion import MotionGate
from triage.segmentation.tracker import TRACKERS


def _empty() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)


class RecordingDetector:
    """Pass-through detector that records each call: frame index → (boxes, scores)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = str(getattr(inner, "name", "detector"))
        self.calls: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, image: np.ndarray, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        boxes, scores = self.inner(image, frame_index)
        self.calls[int(frame_index)] = (np.array(boxes, np.float32), np.array(scores, np.float32))
        return boxes, scores

    def describe(self) -> dict[str, Any]:
        return dict(self.inner.describe())

    def as_lists(self, n_frames: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Per-frame boxes and scores (empty where the detector was not called), the input format of
        the project's ``ScriptedDetector``."""
        boxes, scores = [], []
        for i in range(n_frames):
            b, s = self.calls.get(i, _empty())
            boxes.append(b)
            scores.append(s)
        return boxes, scores


class ObservingSource:
    """Pass-through frame source that keeps display frames and a shadow MOG2 gate's masks."""

    def __init__(self, inner: Any, display_idx: set[int], motion_cfg: dict[str, Any]) -> None:
        self.inner = inner
        self.fps, self.frame_hw = inner.fps, inner.frame_hw
        self.display_idx = set(display_idx)
        self.gate = MotionGate(self.fps, **{k: v for k, v in motion_cfg.items() if k != "name"})
        self.fg_frac: list[float] = []
        self.frames: dict[int, np.ndarray] = {}
        self.masks: dict[int, np.ndarray] = {}
        self.count = 0

    def __iter__(self) -> Iterator[Any]:
        for frame in self.inner:
            fg = self.gate.foreground(frame.image)
            self.fg_frac.append(float(fg.mean()))
            if frame.index in self.display_idx:
                self.frames[frame.index] = frame.image.copy()
                self.masks[frame.index] = fg.copy()
            self.count += 1
            yield frame

    def describe(self) -> dict[str, Any]:
        return dict(self.inner.describe())


@dataclass
class TrackRecord:
    track_id: int
    start_frame: int
    first_box: np.ndarray
    judged_frame: int  # processed frame at which the segmenter decides arrival / not arrival
    arrival: bool
    anchor: tuple[float, float]  # normalised foot point of the first box
    boxes: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass
class Replay:
    tracks: dict[int, TrackRecord]
    per_frame: dict[int, list[tuple[int, np.ndarray]]]  # frame → [(track id, detected box)]

    def first_judged(self) -> TrackRecord | None:
        recs = sorted(self.tracks.values(), key=lambda r: (r.judged_frame, r.track_id))
        return recs[0] if recs else None

    def arrivals(self) -> list[TrackRecord]:
        return sorted((r for r in self.tracks.values() if r.arrival), key=lambda r: r.judged_frame)


def replay_tracks(
    calls: dict[int, tuple[np.ndarray, np.ndarray]],
    n_frames: int,
    fps: float,
    seg_cfg: dict[str, Any],
    frame_hw: tuple[int, int],
    polygon: list[list[float]],
) -> Replay:
    """Feed the recorded detections through the real ByteTracker and EntryZone in the same order as
    ``Segmenter.run`` (processed frames only; empty detections where the gate was closed)."""
    stride = int(seg_cfg.get("stride", 1))
    tracker = TRACKERS.build(seg_cfg.get("tracker", {"name": "bytetrack"}), fps=fps / stride)
    zone = EntryZone(**{**seg_cfg.get("entry", {}), "polygon": polygon})
    judged: set[int] = set()
    tracks: dict[int, TrackRecord] = {}
    per_frame: dict[int, list[tuple[int, np.ndarray]]] = {}
    for i in range(n_frames):
        if i % stride:
            continue
        boxes, scores = calls.get(i, _empty())
        matched = tracker.update(boxes, scores, i)
        per_frame[i] = [(t.track_id, np.asarray(t.history[i], np.float32)) for t in matched]
        for t in matched:
            if t.track_id in tracks:
                tracks[t.track_id].boxes[i] = np.asarray(t.history[i], np.float32)
        for t in tracker.tracked:
            if not t.confirmed or t.track_id in judged or t.hits < zone.min_track_frames:
                continue
            judged.add(t.track_id)
            first = np.asarray(t.first_box, np.float32)
            rec = TrackRecord(
                track_id=t.track_id,
                start_frame=int(t.start_frame),
                first_box=first,
                judged_frame=i,
                arrival=bool(t.first_box is not None and zone.contains(first, frame_hw)),
                anchor=zone.anchor_point(first, frame_hw),
                boxes={int(k): np.asarray(v, np.float32) for k, v in t.history.items()},
            )
            tracks[t.track_id] = rec
    return Replay(tracks, per_frame)
