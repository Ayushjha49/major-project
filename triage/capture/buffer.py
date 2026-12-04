"""Rolling frame buffer: the last few seconds of the stream, so a clip can start *before* the moment
the arrival was confirmed.

Why it is needed: a track is only confirmed a few frames after the person first appears (to reject
flicker), and the clip should also include a short pre-roll before the first detection. By then
those frames have already gone past; the buffer keeps them. Memory is bounded by ``maxlen``
(seconds × fps frames), e.g. 3 s × 30 fps × 6 MB = 540 MB at 1080p, so ``buffer_s`` and the capture
``max_side`` are the two knobs that matter on a small machine.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator

from triage.capture.sources import Frame


class FrameBuffer:
    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1")
        self._frames: deque[Frame] = deque(maxlen=maxlen)

    @classmethod
    def for_seconds(cls, seconds: float, fps: float) -> FrameBuffer:
        return cls(max(1, int(round(seconds * fps))))

    @property
    def maxlen(self) -> int:
        return int(self._frames.maxlen or 0)

    def push(self, frame: Frame) -> None:
        if self._frames and frame.index <= self._frames[-1].index:
            raise ValueError("frames must be pushed in increasing index order")
        self._frames.append(frame)

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> Iterator[Frame]:
        return iter(self._frames)

    @property
    def oldest_index(self) -> int | None:
        return self._frames[0].index if self._frames else None

    def since(self, index: int) -> list[Frame]:
        """Buffered frames with ``frame.index >= index`` (oldest first)."""
        return [f for f in self._frames if f.index >= index]
