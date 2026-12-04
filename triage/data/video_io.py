"""Video reading/writing behind one small interface.

Supports real video files (mp4/avi/mkv via OpenCV) and ``.npy`` frame stacks (lossless;
used by the synthetic source). Callers ask for specific frame indices, so a 5 s, 30 fps
clip never has to be fully decoded when only 8 frames are needed.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np


def video_info(path: Path | str) -> tuple[int, float]:
    """Return (num_frames, fps). For .npy, fps is unknown (0.0)."""
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
        return int(arr.shape[0]), 0.0
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return n, fps


def read_frames(path: Path | str, indices: Sequence[int] | None = None) -> np.ndarray:
    """Read frames as uint8 RGB (T, H, W, 3). ``indices=None`` reads all frames."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
        out = arr if indices is None else arr[np.asarray(indices, dtype=int)]
        return np.ascontiguousarray(out, dtype=np.uint8)
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    frames: list[np.ndarray] = []
    try:
        if indices is None:
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        else:
            wanted = sorted(set(int(i) for i in indices))
            got: dict[int, np.ndarray] = {}
            i, last = 0, None
            for target in wanted:  # sequential decode with grab() is faster than seeking
                while i <= target:
                    ok = cap.grab()
                    if not ok:
                        break
                    if i == target:
                        ok, f = cap.retrieve()
                        if ok:
                            last = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                    i += 1
                if last is not None:
                    got[target] = last  # past the end: repeat the last decoded frame
            if not got:
                raise OSError(f"no frames decoded from {path}")
            frames = [got.get(int(k), last) for k in indices]  # type: ignore[misc]
    finally:
        cap.release()
    if not frames:
        raise OSError(f"no frames decoded from {path}")
    return np.stack(frames).astype(np.uint8)


def iter_frames(path: Path | str, indices: Sequence[int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, uint8 RGB frame) for the requested indices (sorted, de-duplicated), decoding
    the file once in a single pass. Memory stays at one frame, which matters for 1080p clips."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    wanted = None if indices is None else sorted({int(i) for i in indices})
    if path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
        for i in range(arr.shape[0]) if wanted is None else wanted:
            if 0 <= i < arr.shape[0]:
                yield i, np.ascontiguousarray(arr[i], dtype=np.uint8)
        return
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    try:
        want = None if wanted is None else set(wanted)
        last = -1 if wanted is None else wanted[-1]
        i = 0
        while wanted is None or i <= last:
            if want is None or i in want:
                ok, f = cap.read()
                if not ok:
                    break
                yield i, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            elif not cap.grab():
                break
            i += 1
    finally:
        cap.release()


def write_video(path: Path | str, frames: np.ndarray, fps: float) -> None:
    """Write uint8 RGB (T, H, W, 3) frames. ``.npy`` is lossless; others use mp4v."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npy":
        np.save(path, frames.astype(np.uint8))
        return
    import cv2

    T, H, W, _ = frames.shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, (W, H))
    if not writer.isOpened():
        raise OSError(f"cannot open writer for {path}")
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()


class Mp4Writer:
    """Write uint8 RGB frames one at a time (mp4v), so long recordings are cut without holding a clip in
    memory. Use as a context manager; ``count`` is the number of frames written."""

    def __init__(self, path: Path | str, fps: float, frame_hw: tuple[int, int]) -> None:
        import cv2

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frame_hw
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        self._w = cv2.VideoWriter(str(self.path), fourcc, fps, (w, h))
        if not self._w.isOpened():
            raise OSError(f"cannot open writer for {self.path}")
        self._cv2 = cv2
        self.count = 0

    def write(self, frame: np.ndarray) -> None:
        self._w.write(self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2BGR))
        self.count += 1

    def close(self) -> None:
        self._w.release()

    def __enter__(self) -> Mp4Writer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
