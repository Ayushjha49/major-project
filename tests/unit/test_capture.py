"""triage.capture: frame sources and the rolling buffer (tiny frames only)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from triage.capture import ArraySource, FileSource, Frame, FrameBuffer, StreamSource, build_source
from triage.data.video_io import write_video


def _frames(rng, n=12, hw=(24, 32)):
    return rng.integers(0, 255, (n, *hw, 3), dtype=np.uint8)


def test_array_source_times_wall_clock_and_resize(rng):
    fr = _frames(rng)
    src = ArraySource(fr, fps=4.0, start_time="2026-12-04T10:00:00+05:45", max_side=16)
    out = list(src)
    assert [f.index for f in out] == list(range(12))
    assert out[5].t == pytest.approx(1.25)
    assert out[5].wall_time == datetime.fromisoformat("2026-12-04T10:00:00+05:45") + timedelta(seconds=1.25)
    assert out[0].image.shape == (12, 16, 3) and src.frame_hw == (12, 16)
    with pytest.raises(ValueError):
        ArraySource(fr.astype(np.float32), fps=4.0)  # type: ignore[arg-type]


def test_file_source_mp4_and_npy(rng, tmp_path):
    fr = _frames(rng)
    write_video(tmp_path / "a.mp4", fr, fps=8.0)
    src = build_source({"name": "file", "path": str(tmp_path / "a.mp4")})
    out = list(src)
    assert len(out) == 12 and src.fps == pytest.approx(8.0) and src.frame_hw == (24, 32)
    assert out[-1].t == pytest.approx(11 / 8)
    np.save(tmp_path / "b.npy", fr)
    with pytest.raises(ValueError, match="fps unknown"):
        FileSource(tmp_path / "b.npy")
    out = list(FileSource(tmp_path / "b.npy", fps=5.0))
    assert np.array_equal(out[3].image, fr[3])  # npy is lossless and RGB as stored


class _FakeCap:
    """Plays a list of frames; ``fail_after`` reads fail (stream drop)."""

    def __init__(self, frames, fail_after=None):
        self.frames, self.i, self.fail_after = frames, 0, fail_after

    def isOpened(self):  # noqa: N802 - OpenCV API
        return True

    def get(self, prop):
        import cv2

        return {cv2.CAP_PROP_FPS: 0.0, cv2.CAP_PROP_FRAME_WIDTH: 32, cv2.CAP_PROP_FRAME_HEIGHT: 24}.get(
            prop, 0
        )

    def read(self):
        if (self.fail_after is not None and self.i >= self.fail_after) or self.i >= len(self.frames):
            return False, None
        self.i += 1
        return True, self.frames[self.i - 1]

    def release(self):
        pass


def test_stream_source_reconnects_and_hides_credentials(rng):
    fr = _frames(rng, n=5)
    caps = iter([_FakeCap(fr, fail_after=3), _FakeCap(fr[3:]), _FakeCap([]), _FakeCap([])])
    src = StreamSource(
        "rtsp://user:secret@10.0.0.5/live",
        fps=10,
        reconnect=2,
        reconnect_wait_s=0,
        opener=lambda url: next(caps),
    )
    out = list(src)
    assert [f.index for f in out] == [0, 1, 2, 3, 4]  # indices continue across the reconnect
    assert np.array_equal(out[3].image, fr[3][..., ::-1])  # BGR from OpenCV → RGB
    assert all(isinstance(f.wall_time, datetime) for f in out)
    d = src.describe()
    assert src.reconnects == 3 and "secret" not in str(d) and d["url"] == "rtsp://***@10.0.0.5/live"
    with pytest.raises(ValueError, match="no fps"):
        StreamSource("0", opener=lambda url: _FakeCap(fr))


def test_frame_buffer(rng):
    buf = FrameBuffer.for_seconds(0.5, fps=10)
    assert buf.maxlen == 5
    img = np.zeros((2, 2, 3), np.uint8)
    for i in range(8):
        buf.push(Frame(i, i / 10, img))
    assert len(buf) == 5 and buf.oldest_index == 3
    assert [f.index for f in buf.since(5)] == [5, 6, 7]
    assert [f.index for f in buf.since(0)] == [3, 4, 5, 6, 7]
    with pytest.raises(ValueError):
        buf.push(Frame(7, 0.7, img))
