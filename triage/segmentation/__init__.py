"""Entrance segmentation: MOG2 motion gate → person detection → ByteTrack → one 5 s clip per arrival.

See docs/modules/segmentation.md. Importing this package does not import torch; only the
``yolo_pose`` detector loads it, when it is built.
"""

from triage.segmentation.clipper import ClipRecorder, interpolate_boxes, load_clip_boxes
from triage.segmentation.detectors import DETECTORS, PersonDetector, build_detector
from triage.segmentation.entry import EntryZone
from triage.segmentation.motion import GateDecision, MotionGate
from triage.segmentation.pipeline import (
    SegmentationResult,
    Segmenter,
    SourceLocationError,
    check_output_location,
    read_segments,
    write_segments,
)
from triage.segmentation.tracker import (
    TRACKERS,
    ByteTracker,
    Track,
    TrackState,
    iou_matrix,
    linear_assignment,
)

__all__ = [
    "DETECTORS",
    "TRACKERS",
    "ByteTracker",
    "ClipRecorder",
    "EntryZone",
    "GateDecision",
    "MotionGate",
    "PersonDetector",
    "SegmentationResult",
    "Segmenter",
    "SourceLocationError",
    "Track",
    "TrackState",
    "build_detector",
    "check_output_location",
    "interpolate_boxes",
    "iou_matrix",
    "linear_assignment",
    "load_clip_boxes",
    "read_segments",
    "write_segments",
]
