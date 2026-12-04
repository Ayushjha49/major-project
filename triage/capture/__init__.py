"""Frame capture: video files, live streams and arrays behind one ``Frame`` iterator, plus a rolling
buffer for clip pre-roll. No torch. See docs/modules/segmentation.md (capture is documented with
segmentation, its only consumer so far)."""

from triage.capture.buffer import FrameBuffer
from triage.capture.sources import (
    CAPTURE_SOURCES,
    ArraySource,
    FileSource,
    Frame,
    FrameSource,
    StreamSource,
    build_source,
    resize_max_side,
)

__all__ = [
    "CAPTURE_SOURCES",
    "ArraySource",
    "FileSource",
    "Frame",
    "FrameBuffer",
    "FrameSource",
    "StreamSource",
    "build_source",
    "resize_max_side",
]
