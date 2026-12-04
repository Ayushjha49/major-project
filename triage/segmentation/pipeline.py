"""Segmenter: a frame stream in, one 5 s clip per arrival out.

    Frame ─► FrameBuffer (pre-roll)
      │
      ├─► MotionGate (MOG2) ── closed and nobody tracked? ──► skip the detector
      │
      └─► every ``stride``-th frame: PersonDetector ─► ByteTracker ─► confirmed tracks
                                                                      │
             EntryZone: first seen in the doorway and ≥ min_track_frames? ─► ClipRecorder.start
                                                                      │
                                                  ClipRecorder.push(frame, boxes) ─► clips/*.mp4 + *.boxes.npz

Re-scoring (M10, off by default): with ``rescore.every_s`` set, each arrived track that is still
tracked gets a new clip (``reason="rescore"``, no pre-roll) every ``every_s`` seconds after its
previous clip started. ``on_segment`` is called with each finished clip, so the live inference loop
(``triage.inference.live``) can score it at once instead of waiting for the end of the stream.

Outputs in ``out_dir``: ``clips/``, ``segments.csv`` (one row per :class:`ClipSegment`), and
``segmentation.json`` (provenance: data source, camera, capture, every setting, detector, git revision,
and counts such as how often the gate let the detector run).

Data-source separation (ADR-004, ADR-039): the run records its ``source``; if ``out_dir`` is inside
``data/`` it must be inside ``data/<source>/``, and an ``out_dir`` that already holds segments of
another source is refused. Clips of different provenance can therefore not end up together.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from triage.capture.buffer import FrameBuffer
from triage.capture.sources import FrameSource
from triage.core.logging import get_logger
from triage.core.paths import DATA_DIR, git_revision
from triage.core.types import ClipSegment, DataSource
from triage.segmentation.clipper import ClipRecorder
from triage.segmentation.detectors import PersonDetector, build_detector
from triage.segmentation.entry import EntryZone
from triage.segmentation.motion import MotionGate
from triage.segmentation.tracker import TRACKERS

log = get_logger(__name__)


class SourceLocationError(RuntimeError):
    """Clips of one data source would be written where another source's data lives (ADR-004)."""


@dataclass
class SegmentationResult:
    segments: list[ClipSegment]
    summary: dict[str, Any]
    out_dir: Path


def check_output_location(out_dir: Path, source: str) -> None:
    src = DataSource(source).value
    out = Path(out_dir).resolve()
    data = DATA_DIR.resolve()
    if out.is_relative_to(data) and not out.is_relative_to(data / src):
        raise SourceLocationError(f"{src} clips may not be written to {out}; use {data / src} or outputs/")
    prov = out / "segmentation.json"
    if prov.is_file():
        old = json.loads(prov.read_text()).get("source")
        if old != src:
            raise SourceLocationError(f"{out} already holds {old} segments; refusing to add {src} clips")


class Segmenter:
    def __init__(self, cfg: dict[str, Any], detector: PersonDetector | None = None) -> None:
        self.cfg = cfg
        self.stride = int(cfg.get("stride", 1))
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
        self.detector = detector if detector is not None else build_detector(cfg["detector"])

    def _check_buffer(self, fps: float) -> int:
        clip = self.cfg.get("clip", {})
        entry = self.cfg.get("entry", {})
        buf = int(round(float(self.cfg.get("buffer_s", 3.0)) * fps))
        need = (
            int(round(float(clip.get("pre_roll_s", 1.0)) * fps))
            + int(entry.get("min_track_frames", 3)) * self.stride
        )
        if buf < need + 1:
            raise ValueError(
                f"buffer_s too short: {buf} frames < pre-roll + confirmation ({need + 1} frames) "
                f"at {fps:g} fps"
            )
        return buf

    def run(
        self,
        source: FrameSource,
        out_dir: Path | str,
        data_source: str,
        camera: str | None = None,
        run_tag: str | None = None,
        on_segment: Callable[[ClipSegment], None] | None = None,
    ) -> SegmentationResult:
        out_dir = Path(out_dir)
        check_output_location(out_dir, data_source)
        out_dir.mkdir(parents=True, exist_ok=True)
        camera = camera or str(self.cfg.get("camera", "entry"))
        fps = float(source.fps)
        hw = (int(source.frame_hw[0]), int(source.frame_hw[1]))
        run_tag = run_tag or datetime.now().strftime("%Y%m%d%H%M%S")
        buffer = FrameBuffer(self._check_buffer(fps))
        proc_fps = fps / self.stride
        gate = MotionGate(fps, **{k: v for k, v in self.cfg.get("motion", {}).items() if k != "name"})
        tracker = TRACKERS.build(self.cfg.get("tracker", {"name": "bytetrack"}), fps=proc_fps)
        zone = EntryZone(**self.cfg.get("entry", {}))
        recorder = ClipRecorder(
            out_dir,
            fps,
            hw,
            camera,
            DataSource(data_source).value,
            run_tag,
            **self.cfg.get("clip", {}),
        )
        keep_history = buffer.maxlen + recorder.length
        judged: set[int] = set()
        every_s = (self.cfg.get("rescore") or {}).get("every_s")
        rescore_frames = None if every_s is None else max(1, int(round(float(every_s) * fps)))
        if rescore_frames is not None and rescore_frames < recorder.length:
            raise ValueError("rescore.every_s must be at least the clip length")
        last_clip: dict[int, tuple[int, int]] = {}  # arrived track → (entry frame, last clip start)
        emitted = 0
        counts = {
            "frames": 0,
            "processed": 0,
            "detector_calls": 0,
            "detections": 0,
            "tracks_confirmed": 0,
            "arrivals": 0,
            "not_arrivals": 0,
            "rescore_clips": 0,
        }
        t0 = time.perf_counter()
        det_time = 0.0
        for frame in source:
            counts["frames"] += 1
            buffer.push(frame)
            gate_state = gate.update(frame.image, keep_open=bool(tracker.tracked or tracker.lost))
            matched: dict[int, np.ndarray] = {}
            if frame.index % self.stride == 0:
                counts["processed"] += 1
                if gate_state.open:
                    td = time.perf_counter()
                    boxes, scores = self.detector(frame.image, frame.index)
                    det_time += time.perf_counter() - td
                    counts["detector_calls"] += 1
                    counts["detections"] += len(boxes)
                else:
                    boxes, scores = np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
                for tr in tracker.update(boxes, scores, frame.index):
                    matched[tr.track_id] = tr.history[frame.index]
                for tr in tracker.tracked:
                    if not tr.confirmed or tr.track_id in judged or tr.hits < zone.min_track_frames:
                        continue
                    judged.add(tr.track_id)
                    counts["tracks_confirmed"] += 1
                    if tr.first_box is not None and zone.contains(tr.first_box, hw):
                        counts["arrivals"] += 1
                        log.info("arrival: track %d first seen at frame %d", tr.track_id, tr.start_frame)
                        recorder.start(tr.track_id, tr.start_frame, tr.history, buffer)
                        last_clip[tr.track_id] = (tr.start_frame, recorder.active[-1].start)
                    else:
                        counts["not_arrivals"] += 1
                if rescore_frames is not None:
                    recording = {r.track_id for r in recorder.active}
                    for tid in matched:  # only tracks seen in this frame: the clip must show the person
                        if tid in last_clip and tid not in recording:
                            entry, last = last_clip[tid]
                            if frame.index - last >= rescore_frames:
                                recorder.start(tid, entry, {frame.index: matched[tid]}, buffer,
                                               reason="rescore", clip_start=frame.index)  # fmt: skip
                                last_clip[tid] = (entry, frame.index)
                                counts["rescore_clips"] += 1
                if counts["processed"] % max(1, int(fps)) == 0:
                    tracker.prune_history(frame.index - keep_history)
            recorder.push(frame, matched)
            if on_segment is not None:
                for seg in recorder.completed[emitted:]:
                    on_segment(seg)
            emitted = len(recorder.completed)
        recorder.close()
        if on_segment is not None:
            for seg in recorder.completed[emitted:]:
                on_segment(seg)
        elapsed = time.perf_counter() - t0

        segments = recorder.completed
        call_share = counts["detector_calls"] / max(counts["processed"], 1)
        summary = {
            "source": DataSource(data_source).value,
            "pipeline_test": not DataSource(data_source).is_research,
            "camera": camera,
            "run_tag": run_tag,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "git": git_revision(),
            "capture": source.describe(),
            "fps": fps,
            "frame_hw": list(hw),
            "stride": self.stride,
            "buffer_frames": buffer.maxlen,
            "config": self.cfg,
            "detector": self.detector.describe(),
            "tracker": tracker.describe(),
            "motion": gate.describe(),
            "entry": zone.describe(),
            "counts": {
                **counts,
                "clips": len(segments),
                "clips_flagged": sum(bool(s.flags) for s in segments),
            },
            "gate": dict(gate.counts),
            "detector_call_share": call_share,
            "timing_s": {"total": round(elapsed, 3), "detector": round(det_time, 3)},
        }
        write_segments(segments, out_dir / "segments.csv")
        (out_dir / "segmentation.json").write_text(json.dumps(summary, indent=2, default=str))
        log.info(
            "%d frames, detector on %.0f%% of processed frames, %d arrivals → %d clips (%s)",
            counts["frames"],
            100 * call_share,
            counts["arrivals"],
            len(segments),
            out_dir,
        )
        return SegmentationResult(segments, summary, out_dir)


SEGMENT_COLUMNS = [f.name for f in fields(ClipSegment)]


def write_segments(segments: list[ClipSegment], path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, SEGMENT_COLUMNS)
        w.writeheader()
        for s in segments:
            row = asdict(s)
            row["flags"] = ";".join(s.flags)
            w.writerow(row)


def read_segments(path: Path | str) -> list[ClipSegment]:
    out: list[ClipSegment] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out.append(
                ClipSegment(
                    clip_id=row["clip_id"],
                    track_id=int(row["track_id"]),
                    camera=row["camera"],
                    source=row["source"],
                    video_path=row["video_path"],
                    boxes_path=row["boxes_path"],
                    frame_start=int(row["frame_start"]),
                    frame_end=int(row["frame_end"]),
                    fps=float(row["fps"]),
                    t_start=float(row["t_start"]),
                    t_end=float(row["t_end"]),
                    entry_frame=int(row["entry_frame"]),
                    reason=row["reason"],
                    wall_start=row["wall_start"] or None,
                    track_coverage=float(row["track_coverage"]),
                    flags=[f for f in row["flags"].split(";") if f],
                )
            )
    return out
