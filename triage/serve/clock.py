"""Stream time for the overdue timer, and a frame-source wrapper that keeps it current.

The live loop measures time in **stream seconds** (seconds since the first frame, ``Frame.t``). The
re-score-overdue check needs "now" on that axis even when no clip arrives. That is exactly the case
it exists for: a patient left view, or the camera stalled. ``StreamClock`` holds the newest frame's
stream time and the monotonic wall time at which it was seen. Its ``now()`` is that frame time plus
the wall time elapsed since, so the clock keeps running when frames stop (a stalled camera does not
freeze the overdue check).

For a live camera, stream time and wall time advance together, so this is exact up to capture jitter.
For a recording replayed faster than real time, ``now()`` runs a little ahead between frames. That
only matters for tests, and ``ClockedSource(realtime=True)`` paces a replay at its own fps.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from triage.capture import Frame


class StreamClock:
    def __init__(self, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._mono = monotonic
        self._lock = threading.Lock()
        self._t: float | None = None
        self._seen = 0.0

    def tick(self, t: float) -> None:
        with self._lock:
            self._t, self._seen = float(t), self._mono()

    def now(self) -> float | None:
        """Estimated current stream time; None before the first frame."""
        with self._lock:
            if self._t is None:
                return None
            return self._t + max(0.0, self._mono() - self._seen)


class ClockedSource:
    """Wraps a ``FrameSource``: ticks the clock on every frame, stops when ``stop`` is set (so a live
    stream ends cleanly and the segmenter flushes its clips), and with ``realtime`` paces a recording
    at its own fps."""

    def __init__(self, source: Any, clock: StreamClock, stop: threading.Event | None = None,
                 realtime: bool = False) -> None:  # fmt: skip
        self.source, self.clock, self.realtime = source, clock, bool(realtime)
        self.stop = stop or threading.Event()
        self.fps = source.fps
        self.frame_hw = source.frame_hw

    def describe(self) -> dict[str, Any]:
        return dict(self.source.describe()) | {"realtime_replay": self.realtime}

    def __iter__(self) -> Iterator[Frame]:
        t0 = time.monotonic()
        for frame in self.source:
            if self.stop.is_set():
                return
            if self.realtime:
                wait = frame.t - (time.monotonic() - t0)
                if wait > 0 and self.stop.wait(wait):
                    return
            self.clock.tick(frame.t)
            yield frame


__all__ = ["ClockedSource", "StreamClock"]
