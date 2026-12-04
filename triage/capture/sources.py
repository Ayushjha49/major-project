"""Frame sources: one iterator interface over video files, live streams (RTSP / webcam) and arrays.

Every source yields :class:`Frame` objects in **RGB** (the project-wide convention; OpenCV decodes
BGR, so it is converted here once). Sources are chosen by name from config (``CAPTURE_SOURCES``),
so the segmenter does not care whether it reads a recorded export or the live entrance camera.

Time:
* ``t`` is seconds since the first frame, from the frame index and the stream's fps. It is
  reproducible, so a clip's ``t_start`` / ``t_end`` can be found again in the recording.
* ``wall_time`` is the real clock time if known: the live clock for streams, ``start_time + t``
  for files when the recording's start time is given. It becomes the arrival timestamp
  (``arrival_ts``) that the temporal split needs.

Memory: a 1080p RGB frame is ~6 MB. ``max_side`` downsizes frames at capture (INTER_AREA) if the
rest of the pipeline does not need full resolution (TimeSformer uses 224², pose 640).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from triage.core.logging import get_logger
from triage.core.registry import Registry

log = get_logger(__name__)


@dataclass
class Frame:
    index: int  # 0-based position in the stream
    t: float  # seconds since the first frame (index / fps)
    image: np.ndarray  # uint8 RGB (H, W, 3)
    wall_time: datetime | None = None


class FrameSource(Protocol):
    fps: float
    frame_hw: tuple[int, int]  # after any resizing

    def __iter__(self) -> Iterator[Frame]: ...

    def describe(self) -> dict[str, Any]: ...


CAPTURE_SOURCES: Registry[FrameSource] = Registry("capture source")


def build_source(cfg: Any, **extra: Any) -> FrameSource:
    return CAPTURE_SOURCES.build(cfg, **extra)


def resize_max_side(image: np.ndarray, max_side: int | None) -> np.ndarray:
    """Shrink so the longer side is ``max_side`` (never enlarges)."""
    if not max_side:
        return image
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return image
    import cv2

    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _hw(image: np.ndarray) -> tuple[int, int]:
    return int(image.shape[0]), int(image.shape[1])


def _parse_time(value: str | datetime | None) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


@CAPTURE_SOURCES.register("array")
class ArraySource:
    """In-memory frames (tests and synthetic scenes)."""

    def __init__(
        self,
        frames: np.ndarray,
        fps: float,
        start_time: str | datetime | None = None,
        max_side: int | None = None,
    ) -> None:
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB (T, H, W, 3), got {frames.dtype} {frames.shape}")
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self.frames, self.fps, self.max_side = frames, float(fps), max_side
        self.start_time = _parse_time(start_time)
        self.frame_hw = _hw(resize_max_side(frames[0], max_side)) if len(frames) else (0, 0)

    def __iter__(self) -> Iterator[Frame]:
        for i, f in enumerate(self.frames):
            t = i / self.fps
            wall = self.start_time + timedelta(seconds=t) if self.start_time else None
            yield Frame(i, t, resize_max_side(f, self.max_side), wall)

    def describe(self) -> dict[str, Any]:
        return {"source": "array", "fps": self.fps, "frames": len(self.frames), "max_side": self.max_side}


@CAPTURE_SOURCES.register("file")
class FileSource:
    """A recorded video (mp4/avi/mkv via OpenCV) or a ``.npy`` frame stack, decoded one frame at a time.

    ``fps`` is read from the container; ``.npy`` stacks have no fps, so it must be given.
    """

    def __init__(
        self,
        path: str | Path,
        fps: float | None = None,
        start_time: str | datetime | None = None,
        max_side: int | None = None,
    ) -> None:
        from triage.data.video_io import video_info

        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        n, file_fps = video_info(self.path)
        self.num_frames = n
        self.fps = float(fps or file_fps)
        if self.fps <= 0:
            raise ValueError(f"fps unknown for {self.path}; pass fps")
        if fps and file_fps and abs(fps - file_fps) > 0.01:
            log.warning("fps override %.3f differs from the container's %.3f", fps, file_fps)
        self.start_time = _parse_time(start_time)
        self.max_side = max_side
        first = next(iter(self), None)
        self.frame_hw = _hw(first.image) if first is not None else (0, 0)

    def __iter__(self) -> Iterator[Frame]:
        from triage.data.video_io import iter_frames

        for i, img in iter_frames(self.path):
            t = i / self.fps
            wall = self.start_time + timedelta(seconds=t) if self.start_time else None
            yield Frame(i, t, resize_max_side(img, self.max_side), wall)

    def describe(self) -> dict[str, Any]:
        return {
            "source": "file",
            "path": str(self.path),
            "fps": self.fps,
            "frames": self.num_frames,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "max_side": self.max_side,
        }


@CAPTURE_SOURCES.register("stream")
class StreamSource:
    """A live camera: RTSP URL, HTTP stream, or a webcam index (``"0"``).

    Live streams drop: on a failed read the capture is reopened up to ``reconnect`` times in a row
    (waiting ``reconnect_wait_s``) before the source ends. Frame indices keep counting across
    reconnects, so ``t`` stays monotonic; frames lost during the outage are simply absent, and the
    number of reconnects is reported in ``describe()``. ``wall_time`` is the local clock at read time.

    ``fps`` is the camera's nominal rate (many RTSP cameras report 0 or a wrong value, so it can be
    given in config). ``opener`` exists for tests.
    """

    def __init__(
        self,
        url: str | int,
        fps: float | None = None,
        max_side: int | None = None,
        reconnect: int = 5,
        reconnect_wait_s: float = 2.0,
        max_frames: int | None = None,
        opener: Callable[[Any], Any] | None = None,
    ) -> None:
        import cv2

        self.url: str | int = int(url) if isinstance(url, str) and url.isdigit() else url
        self.max_side, self.reconnect, self.reconnect_wait_s = max_side, reconnect, reconnect_wait_s
        self.max_frames = max_frames
        self._open = opener or cv2.VideoCapture
        self.reconnects = 0
        self._cap = self._open(self.url)
        if not self._cap.isOpened():
            raise OSError(f"cannot open stream {self.url!r}")
        cam_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = float(fps or cam_fps)
        if self.fps <= 0:
            raise ValueError(f"stream {self.url!r} reports no fps; set fps in config")
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_hw = _hw(resize_max_side(np.zeros((h, w, 3), np.uint8), max_side))

    def __iter__(self) -> Iterator[Frame]:
        import cv2

        i, failures = 0, 0
        try:
            while self.max_frames is None or i < self.max_frames:
                ok, f = self._cap.read()
                if not ok:
                    if failures >= self.reconnect:
                        log.warning("stream %r ended after %d failed reconnects", self.url, failures)
                        break
                    failures += 1
                    self.reconnects += 1
                    self._cap.release()
                    time.sleep(self.reconnect_wait_s)
                    self._cap = self._open(self.url)
                    continue
                failures = 0
                img = resize_max_side(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), self.max_side)
                yield Frame(i, i / self.fps, img, datetime.now().astimezone())
                i += 1
        finally:
            self._cap.release()

    def describe(self) -> dict[str, Any]:
        url = self.url
        if isinstance(url, str) and "@" in url:  # never write camera credentials into provenance
            scheme, _, rest = url.partition("://")
            url = f"{scheme}://***@{rest.split('@', 1)[1]}"
        return {
            "source": "stream",
            "url": url,
            "fps": self.fps,
            "max_side": self.max_side,
            "reconnects": self.reconnects,
        }
