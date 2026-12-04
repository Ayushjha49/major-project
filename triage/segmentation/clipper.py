"""Cut a fixed-length clip (default 5 s) per arrival, streaming frames to disk.

A recording starts when an arrival is confirmed. Its first frame is ``pre_roll_s`` before the track's
first detection, taken from the rolling buffer, so the clip shows the person walking in rather than
starting mid-stride. Later frames are appended as they arrive, so at most one frame per recording is
held in memory (plus the shared buffer). Several people arriving together give several overlapping
clips, each with its own track's boxes.

Each clip is written with a sidecar ``<clip_id>.boxes.npz``:

* ``boxes`` (T, 4) float32 — the tracked person's **detected** box per clip frame (pixels, xyxy);
  frames the detector did not process (``stride``) are linearly interpolated when the gap is at most
  ``interp_max_gap`` frames; otherwise NaN;
* ``frame_indices`` (T,) stream frame index of each clip frame; ``frame_hw``; ``track_id``; ``fps``.

That box sequence is the ``target_box`` for pose subject selection (``triage.pose.select_subject``),
so pose follows the person the tracker followed (ADR-018).

Clips are raw footage. Face blur is applied only when footage leaves the access-controlled store
(export, sheets), as for all other clips (ADR-014).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from triage.capture.buffer import FrameBuffer
from triage.capture.sources import Frame
from triage.core.logging import get_logger
from triage.core.types import ClipSegment

log = get_logger(__name__)

FORMATS = ("mp4", "npy")


class _Writer:
    """mp4 is streamed (mp4v); npy collects frames in memory and is meant for small test clips only."""

    def __init__(self, path: Path, fps: float, frame_hw: tuple[int, int], fmt: str) -> None:
        self.path, self.fmt, self.count = path, fmt, 0
        self._frames: list[np.ndarray] = []
        self._cv: Any = None
        if fmt == "mp4":
            import cv2

            H, W = frame_hw
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
            self._cv = cv2.VideoWriter(str(path), fourcc, fps, (W, H))
            if not self._cv.isOpened():
                raise OSError(f"cannot open video writer for {path}")

    def write(self, image: np.ndarray) -> None:
        if self.fmt == "mp4":
            import cv2

            self._cv.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        else:
            self._frames.append(image.copy())
        self.count += 1

    def close(self) -> None:
        if self._cv is not None:
            self._cv.release()
        elif self._frames:
            np.save(self.path, np.stack(self._frames))
        self._frames = []


@dataclass
class _Recording:
    track_id: int
    entry_frame: int
    start: int
    end: int  # exclusive, planned
    reason: str
    writer: _Writer
    boxes_path: Path
    clip_id: str
    wall_start: str | None
    t_start: float
    next_index: int = 0
    boxes: dict[int, np.ndarray] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)


def interpolate_boxes(boxes: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill NaN runs of length ≤ ``max_gap`` that have a known box on both sides."""
    out = boxes.copy()
    known = np.flatnonzero(np.isfinite(out).all(1))
    for a, b in zip(known[:-1], known[1:], strict=True):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            w = (np.arange(1, gap + 1) / (gap + 1))[:, None]
            out[a + 1 : b] = (1 - w) * out[a] + w * out[b]
    return out


class ClipRecorder:
    def __init__(
        self,
        out_dir: Path,
        fps: float,
        frame_hw: tuple[int, int],
        camera: str,
        source: str,
        run_tag: str,
        length_s: float = 5.0,
        pre_roll_s: float = 1.0,
        format: str = "mp4",  # noqa: A002 - config key
        interp_max_gap: int = 1,
        min_coverage: float = 0.5,
    ) -> None:
        if format not in FORMATS:
            raise ValueError(f"clip format must be one of {FORMATS}")
        self.clip_dir = Path(out_dir) / "clips"
        self.clip_dir.mkdir(parents=True, exist_ok=True)
        self.fps, self.frame_hw = float(fps), (int(frame_hw[0]), int(frame_hw[1]))
        self.camera, self.source, self.run_tag = camera, source, run_tag
        self.length = max(1, int(round(length_s * fps)))
        self.pre_roll = max(0, int(round(pre_roll_s * fps)))
        self.format, self.interp_max_gap, self.min_coverage = format, int(interp_max_gap), float(min_coverage)
        self.active: list[_Recording] = []
        self.completed: list[ClipSegment] = []

    def start(
        self,
        track_id: int,
        entry_frame: int,
        history: dict[int, np.ndarray],
        buffer: FrameBuffer,
        reason: str = "entry",
        clip_start: int | None = None,
    ) -> None:
        """Begin a clip for ``track_id`` whose first detection was at stream frame ``entry_frame``.
        Writes the buffered frames from the clip start up to the newest buffered frame.

        ``clip_start``: first stream frame of the clip; default ``entry_frame - pre_roll`` (an arrival
        clip). Re-score clips (``reason="rescore"``) start at the current frame and keep
        ``entry_frame`` as the arrival moment."""
        if not len(buffer):
            raise ValueError("buffer is empty")
        flags: list[str] = []
        want = entry_frame - self.pre_roll if clip_start is None else int(clip_start)
        oldest = int(buffer.oldest_index)  # type: ignore[arg-type]
        start = max(want, oldest)
        if start > max(want, 0):
            flags.append("short_pre_roll")  # the buffer no longer held the planned first frame
        past = buffer.since(start)
        first = past[0]
        start = first.index
        clip_id = f"{self.camera}_{self.run_tag}_f{start:07d}_tr{track_id:03d}"
        ext = ".mp4" if self.format == "mp4" else ".npy"
        rec = _Recording(
            track_id=track_id,
            entry_frame=entry_frame,
            start=start,
            end=start + self.length,
            reason=reason,
            writer=_Writer(self.clip_dir / f"{clip_id}{ext}", self.fps, self.frame_hw, self.format),
            boxes_path=self.clip_dir / f"{clip_id}.boxes.npz",
            clip_id=clip_id,
            wall_start=first.wall_time.isoformat() if first.wall_time else None,
            t_start=first.t,
            next_index=start,
            boxes={k: v for k, v in history.items() if k >= start},
            flags=flags,
        )
        self.active.append(rec)
        for f in past:
            self._write(rec, f)

    def push(self, frame: Frame, matched: dict[int, np.ndarray]) -> None:
        """Add the current frame to every running clip; ``matched`` maps track id → detected box in
        this frame (only for frames the detector processed)."""
        for rec in self.active:
            if rec.track_id in matched and rec.start <= frame.index < rec.end:
                rec.boxes[frame.index] = np.asarray(matched[rec.track_id], np.float32)
            if rec.next_index == frame.index:
                self._write(rec, frame)
        self._finish([r for r in self.active if r.next_index >= r.end])

    def close(self) -> None:
        """End of stream: finish running clips as truncated."""
        for rec in self.active:
            rec.flags.append("truncated")
        self._finish(list(self.active))

    def _write(self, rec: _Recording, frame: Frame) -> None:
        if frame.index != rec.next_index or frame.index >= rec.end:
            return
        rec.writer.write(frame.image)
        rec.next_index += 1

    def _finish(self, done: list[_Recording]) -> None:
        for rec in done:
            self.active.remove(rec)
            rec.writer.close()
            n = rec.writer.count
            if n == 0:
                log.warning("clip %s has no frames; skipped", rec.clip_id)
                continue
            idx = np.arange(rec.start, rec.start + n)
            boxes = np.full((n, 4), np.nan, np.float32)
            for k, b in rec.boxes.items():
                if rec.start <= k < rec.start + n:
                    boxes[k - rec.start] = b
            boxes = interpolate_boxes(boxes, self.interp_max_gap).astype(np.float32)
            coverage = float(np.isfinite(boxes).all(1).mean())
            if coverage < self.min_coverage:
                rec.flags.append("low_coverage")
            np.savez_compressed(
                rec.boxes_path,
                boxes=boxes,
                frame_indices=idx,
                frame_hw=np.asarray(self.frame_hw),
                track_id=np.asarray(rec.track_id),
                fps=np.asarray(self.fps),
            )
            seg = ClipSegment(
                clip_id=rec.clip_id,
                track_id=rec.track_id,
                camera=self.camera,
                source=self.source,
                video_path=str(rec.writer.path),
                boxes_path=str(rec.boxes_path),
                frame_start=rec.start,
                frame_end=rec.start + n,
                fps=self.fps,
                t_start=rec.t_start,
                t_end=rec.t_start + n / self.fps,
                entry_frame=rec.entry_frame,
                reason=rec.reason,
                wall_start=rec.wall_start,
                track_coverage=coverage,
                flags=list(rec.flags),
            )
            self.completed.append(seg)
            log.info("clip %s: %d frames, coverage %.2f %s", seg.clip_id, n, coverage, seg.flags or "")


def load_clip_boxes(path: Path | str) -> tuple[np.ndarray, tuple[int, int], np.ndarray]:
    """Read a clip's box sidecar → (boxes (T, 4) px with NaN, frame_hw, frame_indices). Index ``boxes``
    with the same frame indices as the clip's sampler to get ``target_box`` for pose selection."""
    with np.load(path) as z:
        hw = z["frame_hw"]
        return z["boxes"].astype(np.float32), (int(hw[0]), int(hw[1])), z["frame_indices"].astype(int)
