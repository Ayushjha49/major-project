"""Typed data contracts exchanged between modules.

Design rule: modules never pass ad-hoc dicts across boundaries; they pass these
types. Core deliberately does not import torch so that lightweight modules
(evaluation, data schema, serving) can be used without a deep-learning stack.
Tensor-valued fields are therefore typed as ``Any`` (np.ndarray or torch.Tensor).

Class-index convention (ADR-001)
--------------------------------
Indices are ordered by *ascending severity*::

    0 = GREEN (stable / ED discharge)
    1 = YELLOW (urgent / ward admission)
    2 = RED (critical / ICU, HDU or in-hospital death)

This makes the label ordinal: ``pred < true`` is under-triage and
``pred > true`` is over-triage, and quadratic-weighted kappa works directly.
The proposal writes the output vector as [p_RED, p_YEL, p_GRN]; display code
may use that order, but all arrays in code use the index order above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

import numpy as np


class TriageClass(IntEnum):
    GREEN = 0
    YELLOW = 1
    RED = 2

    @classmethod
    def from_name(cls, name: str) -> TriageClass:
        key = name.strip().upper()
        aliases = {"YEL": "YELLOW", "GRN": "GREEN", "R": "RED", "Y": "YELLOW", "G": "GREEN"}
        key = aliases.get(key, key)
        try:
            return cls[key]
        except KeyError as e:
            raise ValueError(f"Unknown triage class name: {name!r}") from e


NUM_CLASSES: int = len(TriageClass)
CLASS_NAMES: tuple[str, ...] = tuple(c.name for c in TriageClass)  # ("GREEN","YELLOW","RED")
RED: int = int(TriageClass.RED)


class DataSource(StrEnum):
    """Provenance of a clip. Only PAHS data may produce *research* results (ADR-004)."""

    SYNTHETIC = "synthetic"  # procedurally generated; pipeline testing only
    MOCK_ED = "mock_ed"  # campus students simulating patients; smoke tests / phase 1
    PAHS = "pahs"  # real ED CCTV from Patan Academy of Health Sciences
    PUBLIC = "public"  # public datasets (NTU RGB+D, UCF-Crime, Kinetics) for pre-training

    @property
    def is_research(self) -> bool:
        return self is DataSource.PAHS


# Number of COCO keypoints used throughout (ADR-002: YOLOv8-pose, not MediaPipe-33).
NUM_KEYPOINTS: int = 17
COCO_KEYPOINTS: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)  # fmt: skip


@dataclass
class Sample:
    """One model input: a sampled video clip plus its pose sequence.

    video: (T, C, H, W) float32, normalised with the backbone's mean/std (``VideoInputSpec``)
    pose:  (Tp, 17, 3) float32 (x, y, confidence). As stored, x and y are fractions of the frame
           (ADR-017); after ``triage.pose.features.PoseModelInput`` they are body-normalised.
    label: class index or None (unlabelled / live inference)
    """

    clip_id: str
    patient_id: str
    video: Any | None
    pose: Any | None
    label: int | None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Prediction:
    """Output of the inference engine for one clip.

    ``alert`` is the model's flag at the validated operating point (calibrated p_RED >= τ, the same
    rule the evaluation uses). It is **not** a nurse-facing alert: ``triage.inference.alerts`` turns
    flags and trends into :class:`Alert` objects, which always need a nurse's decision.
    ``meta`` holds the clip's camera, stream times, quality flags, per-stage latency and provenance
    (see docs/modules/inference.md)."""

    clip_id: str
    probs: np.ndarray  # raw softmax, index order GREEN, YELLOW, RED
    calibrated_probs: np.ndarray  # after temperature scaling
    alert: bool  # calibrated p_RED >= tau
    tau: float
    latency_ms: float | None = None
    track_id: int | None = None
    xai_ref: str | None = None  # path/URI of heatmap artefact
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def p_red(self) -> float:
        return float(self.calibrated_probs[RED])

    @property
    def predicted_class(self) -> TriageClass:
        return TriageClass(int(np.argmax(self.calibrated_probs)))


@dataclass
class Explanation:
    """Why the model scored one clip as it did: the contract between ``triage.xai`` and its consumers
    (report, dashboard, inference engine). Numpy only, so consumers need no torch.

    target:      class index explained (GREEN=0, YELLOW=1, RED=2)
    probs:       calibrated probabilities of the clip (softmax(logits / T))
    video_maps:  method → (T, H, W) float32 in [0, 1], aligned with the **model-input frames**
                 (after sampling and letterboxing), e.g. {"gradcam": …, "rollout": …}
    frame_importance: method → (T,) share of the map's mass per frame (sums to 1, or all 0)
    pose_keypoint_attr: (Tp, 17, 3) signed attribution of every pose input value (integrated gradients)
    pose_joint_attr:    method → (17,) per joint, e.g. {"ig": …, "occlusion": …}
    pose_frame_attr:    (Tp,) signed attribution per pose frame
    modality:    {"video": Δp, "pose": Δp}: drop in calibrated p(target) when that input is removed
    meta:        method settings, layer, completeness checks, warnings ("empty map", …)
    """

    clip_id: str
    target: int
    probs: np.ndarray
    video_maps: dict[str, np.ndarray] = field(default_factory=dict)
    frame_importance: dict[str, np.ndarray] = field(default_factory=dict)
    pose_keypoint_attr: np.ndarray | None = None
    pose_joint_attr: dict[str, np.ndarray] = field(default_factory=dict)
    pose_frame_attr: np.ndarray | None = None
    modality: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PoseSequence:
    """Pose of ONE subject over a clip: the contract between ``triage.pose`` and its consumers.

    keypoints: (T, 17, 3) float32 — (x, y, confidence), x and y **normalised to the frame**
               (x / W, y / H; [0, 1] inside the frame). Frames without a detection have all zeros
               (confidence 0 marks "missing"; never NaN, so arrays stay model-safe).
    boxes:     (T, 4) float32 person box xyxy in **pixels**; NaN where there is no detection.
    box_conf:  (T,) float32 detector confidence; 0 where missing.
    frame_hw:  (H, W) of the source frames (needed to convert between pixels and normalised).
    meta:      backend name, weights hash, selection strategy, ... (provenance)
    """

    keypoints: np.ndarray
    boxes: np.ndarray
    box_conf: np.ndarray
    frame_hw: tuple[int, int]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        T = self.keypoints.shape[0]
        if self.keypoints.shape != (T, NUM_KEYPOINTS, 3):
            raise ValueError(f"keypoints must be (T, {NUM_KEYPOINTS}, 3), got {self.keypoints.shape}")
        if self.boxes.shape != (T, 4) or self.box_conf.shape != (T,):
            raise ValueError("boxes must be (T, 4) and box_conf (T,)")

    def __len__(self) -> int:
        return int(self.keypoints.shape[0])

    @property
    def detected(self) -> np.ndarray:
        """(T,) bool: frames where the subject was detected."""
        return np.isfinite(self.boxes).all(1)

    def keypoints_px(self) -> np.ndarray:
        """Keypoints with x, y in pixels."""
        H, W = self.frame_hw
        out = self.keypoints.copy()
        out[..., 0] *= W
        out[..., 1] *= H
        return out


@dataclass(frozen=True)
class VideoInputSpec:
    """What a video backbone expects. Preprocessing is configured from this (ADR-013, ADR-024),
    so the mean/std come from the checkpoint rather than being typed into a config by hand."""

    num_frames: int
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    min_frames: int = 1  # e.g. S3D needs >= 14 frames


@dataclass
class ModelBatch:
    """A collated batch for the neural models (torch tensors, typed Any to keep core torch-free).

    video:  (B, T, C, H, W) or None      pose: (B, Tp, 17, 3) or None
    labels: (B,) int64 or None (unlabelled)
    """

    clip_ids: list[str]
    video: Any | None = None
    pose: Any | None = None
    labels: Any | None = None

    def __len__(self) -> int:
        return len(self.clip_ids)


@dataclass
class ModelOutput:
    """Output of every neural model.

    logits:     (B, 3) main prediction (index order GREEN, YELLOW, RED)
    aux_logits: auxiliary heads by name, e.g. {"pose": (B, 3)} for the fusion model's pose head
    embedding:  (B, D) representation fed to the main head (for analysis / XAI)
    """

    logits: Any
    aux_logits: dict[str, Any] = field(default_factory=dict)
    embedding: Any | None = None


@dataclass
class ClipSegment:
    """One clip cut from a continuous recording or live stream by ``triage.segmentation``: the contract
    between segmentation and its consumers (source adapters, the inference engine).

    Not a manifest row: it has no patient id or label. A source adapter links it to the EMR
    (by camera and time) and only then writes manifest rows.

    frame_start / frame_end: stream frame indices, end exclusive; ``t_start`` / ``t_end`` the same in
                 seconds from the start of the stream (the manifest's ``t_start`` / ``t_end``).
    entry_frame: stream frame where the track was first detected (the arrival moment).
    wall_start:  ISO time of ``frame_start`` if the stream's wall clock is known, else None.
    boxes_path:  ``.npz`` with the tracked person's box per clip frame (pixels, NaN when unknown); this
                 is the ``target_box`` for pose subject selection (ADR-018).
    track_coverage: share of clip frames with a box for this track.
    flags:       quality notes, e.g. "short_pre_roll", "truncated", "low_coverage".
    """

    clip_id: str
    track_id: int
    camera: str
    source: str
    video_path: str
    boxes_path: str
    frame_start: int
    frame_end: int
    fps: float
    t_start: float
    t_end: float
    entry_frame: int
    reason: str = "entry"
    wall_start: str | None = None
    track_coverage: float = 0.0
    flags: list[str] = field(default_factory=list)

    @property
    def num_frames(self) -> int:
        return self.frame_end - self.frame_start


class AlertStatus(StrEnum):
    """An alert is PENDING until a named nurse confirms or dismisses it. Nothing resolves it
    automatically: the system supports the nurse's decision and never makes it (PROJECT_RULES.md)."""

    PENDING = "pending"
    CONFIRMED = "confirmed"  # nurse agrees the patient needs urgent review
    DISMISSED = "dismissed"  # nurse judged the alert not warranted


@dataclass
class Alert:
    """A nurse-facing alert for one tracked person: the contract between ``triage.inference`` and the
    serving layer (M11). One card per track: while it is pending, later scores update or escalate it
    instead of opening new cards.

    kind:       "rising_trend" (p_RED rose by ≥ δ within the window; a prompt, not validated) or
                "red_threshold" (calibrated p_RED ≥ τ, the validated operating point)
    p_red:      calibrated p_RED of the latest clip that raised or updated the alert
    suggested:  the model's class for that clip, shown as a suggestion only
    reason:     plain-language rule that fired, e.g. "p_RED 0.91 ≥ τ 0.62"
    created_t:  stream seconds; ``created_wall`` ISO wall time if known
    updates:    later scores while pending ({t, clip_id, p_red, kind})
    nurse_id / decided_wall / note / nurse_category: the acknowledgement (``nurse_category`` is the
                nurse's own triage class, if given: useful later as a nurse comparator)
    pipeline_test: True unless both the model and the stream are PAHS data (ADR-004)
    """

    alert_id: str
    camera: str
    track_id: int
    kind: str
    status: AlertStatus
    created_t: float
    clip_id: str
    p_red: float
    tau: float
    suggested: str
    reason: str
    created_wall: str | None = None
    updates: list[dict[str, Any]] = field(default_factory=list)
    nurse_id: str | None = None
    decided_t: float | None = None
    decided_wall: str | None = None
    note: str | None = None
    nurse_category: str | None = None
    pipeline_test: bool = True

    @property
    def track_key(self) -> str:
        return f"{self.camera}:{self.track_id}"


@dataclass
class TriageEvent:
    """One entry of the live audit trail (predictions, alert decisions including suppressions,
    acknowledgements, overdue re-scores). Append-only; M11 stores these in SQLite.

    kind: "prediction" | "alert_created" | "alert_updated" | "alert_escalated" | "alert_suppressed"
          | "alert_confirmed" | "alert_dismissed" | "rescore_overdue"
    """

    kind: str
    t: float  # stream seconds
    wall: str  # ISO wall-clock time the event was recorded
    camera: str
    track_id: int
    clip_id: str | None = None
    alert_id: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)
