"""Pose extraction: detect people and their 17 COCO keypoints, pick the patient, derive features.

    frames (RGB) ──backend.detect──► detections per frame ──select_subject──► PoseSequence
                                                                              │
                                         features: body-normalised (T,17,3) / (T,51), clip features

Backends are chosen by name (``POSE_BACKENDS``). YOLOv8n-pose is the default (ADR-002, ADR-016).
"""

from triage.pose.base import POSE_BACKENDS, Detection, PoseBackend, build_backend
from triage.pose.select import select_subject

__all__ = ["POSE_BACKENDS", "Detection", "PoseBackend", "build_backend", "select_subject"]
