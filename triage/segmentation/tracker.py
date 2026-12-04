"""ByteTrack multi-person tracking (Zhang et al., ECCV 2022), implemented here in numpy + scipy.

Why ByteTrack: it links detections frame to frame with motion (Kalman) and box overlap only, no
appearance model, so it is fast on CPU and needs no re-identification network. Its idea is to **also
use low-confidence detections**: a person who is partly hidden behind a nurse is often still detected,
but with a low score. Trackers that drop low scores lose that person and later give them a new ID;
ByteTrack matches the low-score boxes to *existing* tracks in a second step (they never start new
tracks, so their false positives do no harm).

One update:
1. split detections into high (score ≥ ``track_high_thresh``) and low (``track_low_thresh`` < score <
   high);
2. predict every confirmed or lost track one frame ahead (Kalman);
3. **first association**: tracks ↔ high detections by IoU distance (fused with score), Hungarian
   matching, max distance ``match_thresh``; a matched lost track is re-found with its old ID;
4. **second association**: remaining *tracked* tracks ↔ low detections by plain IoU (max distance 0.5);
   tracks still unmatched become **lost**;
5. tentative tracks (born last frame) ↔ leftover high detections (max distance 0.7); matched ones are
   **confirmed**, the rest discarded;
6. leftover high detections with score ≥ ``new_track_thresh`` start tentative tracks;
7. lost tracks older than ``track_buffer_s`` are removed; duplicate tracked/lost pairs are merged.

Matching with a cost limit follows the reference code (``lap.lapjv(extend_cost=True, cost_limit)``):
leaving a track and a detection both unmatched costs ``cost_limit``. We build that extended matrix
for ``scipy.optimize.linear_sum_assignment``, which gives the same assignment without the ``lap``
package.

Differences from the reference, on purpose (ADR-040):
* IDs are given when a track is **confirmed**, not when a tentative track is born, so IDs are
  consecutive and a one-frame false positive never consumes one;
* the lost-track buffer is in seconds (``track_buffer_s``), converted with the processing rate, so the
  same config works for 30 fps and for every 2nd frame;
* the stream frame index of each matched detection is kept per track (``history``), because the clip
  cutter needs the person's box in every clip frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

from triage.core.registry import Registry
from triage.segmentation.kalman import KalmanBoxFilter, xyah_to_xyxy, xyxy_to_xyah


class TrackState(IntEnum):
    TENTATIVE = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


@dataclass
class Track:
    mean: np.ndarray
    cov: np.ndarray
    score: float
    start_frame: int  # stream frame of the first detection
    start_step: int  # tracker step of the first detection
    last_frame: int
    last_step: int
    state: TrackState = TrackState.TENTATIVE
    track_id: int = -1  # assigned on confirmation
    hits: int = 1
    det_index: int | None = None  # index of the detection matched in the latest update (None if not matched)
    history: dict[int, np.ndarray] = field(default_factory=dict)  # stream frame → detected box (xyxy px)
    first_box: np.ndarray | None = None  # detected box at ``start_frame`` (never pruned): where they appeared

    @property
    def box(self) -> np.ndarray:
        """Kalman-smoothed box, xyxy pixels."""
        return xyah_to_xyxy(self.mean)

    @property
    def confirmed(self) -> bool:
        return self.track_id >= 0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in ``a`` (N, 4) and ``b`` (M, 4), xyxy."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def linear_assignment(
    cost: np.ndarray, cost_limit: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Min-cost matching where leaving a row and a column unmatched costs ``cost_limit`` (as in
    ``lap.lapjv(extend_cost=True, cost_limit=...)``). Returns matches, unmatched rows, unmatched cols."""
    from scipy.optimize import linear_sum_assignment

    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    ext = np.full((n + m, n + m), cost_limit / 2.0)
    ext[n:, m:] = 0.0
    ext[:n, :m] = cost
    rows, cols = linear_sum_assignment(ext)
    matches = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if r < n and c < m]
    mr = {r for r, _ in matches}
    mc = {c for _, c in matches}
    return matches, [r for r in range(n) if r not in mr], [c for c in range(m) if c not in mc]


class ByteTracker:
    def __init__(
        self,
        fps: float,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        match_thresh: float = 0.8,
        track_buffer_s: float = 2.0,
        fuse_score: bool = True,
    ) -> None:
        if not 0 <= track_low_thresh < track_high_thresh <= new_track_thresh + 1e-9:
            raise ValueError("need 0 <= track_low_thresh < track_high_thresh <= new_track_thresh")
        self.fps = float(fps)
        self.high, self.low, self.new = track_high_thresh, track_low_thresh, new_track_thresh
        self.match_thresh, self.fuse_score = match_thresh, fuse_score
        self.track_buffer_s = track_buffer_s
        self.buffer_steps = max(1, int(round(track_buffer_s * fps)))
        self.kf = KalmanBoxFilter()
        self.tracked: list[Track] = []  # TENTATIVE + TRACKED
        self.lost: list[Track] = []
        self.step = 0
        self._next_id = 1

    # -- public -------------------------------------------------------------------------------------
    @property
    def active(self) -> list[Track]:
        """Tracks currently being followed (confirmed and tentative, not lost)."""
        return list(self.tracked)

    def update(self, boxes: np.ndarray, scores: np.ndarray, frame_index: int) -> list[Track]:
        """Feed one processed frame's detections (``boxes`` (N, 4) xyxy px, ``scores`` (N,)).
        Returns the confirmed tracks matched to a detection in this frame (``det_index`` set)."""
        self.step += 1
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        for t in self.tracked + self.lost:
            t.det_index = None
        hi = np.flatnonzero(scores >= self.high)
        lo = np.flatnonzero((scores > self.low) & (scores < self.high))

        confirmed = [t for t in self.tracked if t.state == TrackState.TRACKED]
        tentative = [t for t in self.tracked if t.state == TrackState.TENTATIVE]
        pool = confirmed + self.lost
        for t in pool:
            if t.state != TrackState.TRACKED:
                t.mean = t.mean.copy()
                t.mean[7] = 0.0  # as in the reference: a lost track's height stops changing
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)

        # 1) pool ↔ high detections
        matches, u_pool, u_hi = linear_assignment(self._dist(pool, boxes[hi], scores[hi]), self.match_thresh)
        for p, d in matches:
            self._match(pool[p], boxes[hi[d]], scores[hi[d]], int(hi[d]), frame_index)
        # 2) remaining tracked ↔ low detections (IoU only)
        rest = [pool[i] for i in u_pool if pool[i].state == TrackState.TRACKED]
        dist_lo = 1.0 - iou_matrix(np.array([t.box for t in rest]), boxes[lo])
        matches, u_rest, _ = linear_assignment(dist_lo.reshape(len(rest), len(lo)), 0.5)
        for r, d in matches:
            self._match(rest[r], boxes[lo[d]], scores[lo[d]], int(lo[d]), frame_index)
        for r in u_rest:
            rest[r].state = TrackState.LOST
        # 3) tentative ↔ leftover high detections
        left = hi[u_hi]
        matches, u_tent, u_left = linear_assignment(self._dist(tentative, boxes[left], scores[left]), 0.7)
        for k, d in matches:
            self._match(tentative[k], boxes[left[d]], scores[left[d]], int(left[d]), frame_index)
        for k in u_tent:
            tentative[k].state = TrackState.REMOVED
        # 4) new tentative tracks
        born: list[Track] = []
        for d in left[u_left]:
            if scores[d] < self.new:
                continue
            mean, cov = self.kf.initiate(xyxy_to_xyah(boxes[d]))
            t = Track(mean, cov, float(scores[d]), frame_index, self.step, frame_index, self.step)
            t.history[frame_index] = t.first_box = boxes[d].astype(np.float32)
            t.det_index = int(d)
            if self.step == 1:  # reference behaviour: tracks on the very first frame are confirmed at once
                self._confirm(t)
            born.append(t)
        # 5) bookkeeping
        everyone = self.tracked + self.lost + born
        for t in everyone:
            if t.state == TrackState.LOST and self.step - t.last_step > self.buffer_steps:
                t.state = TrackState.REMOVED
        self.tracked = [t for t in everyone if t.state in (TrackState.TENTATIVE, TrackState.TRACKED)]
        self.lost = [t for t in everyone if t.state == TrackState.LOST]
        self._remove_duplicates()
        return [
            t for t in self.tracked if t.confirmed and t.det_index is not None and t.last_step == self.step
        ]

    def prune_history(self, before_frame: int) -> None:
        """Forget detected boxes older than ``before_frame`` (bounded memory on long streams)."""
        for t in self.tracked + self.lost:
            for k in [k for k in t.history if k < before_frame]:
                del t.history[k]

    def describe(self) -> dict[str, Any]:
        return {
            "name": "bytetrack",
            "track_high_thresh": self.high,
            "track_low_thresh": self.low,
            "new_track_thresh": self.new,
            "match_thresh": self.match_thresh,
            "track_buffer_s": self.track_buffer_s,
            "buffer_steps": self.buffer_steps,
            "fuse_score": self.fuse_score,
            "fps": self.fps,
        }

    # -- internals ----------------------------------------------------------------------------------
    def _dist(self, tracks: list[Track], boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        sim = iou_matrix(np.array([t.box for t in tracks]), boxes).reshape(len(tracks), len(boxes))
        if self.fuse_score:
            sim = sim * scores[None, :]
        return 1.0 - sim

    def _match(self, t: Track, box: np.ndarray, score: float, det_index: int, frame_index: int) -> None:
        t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xyah(box))
        t.score = float(score)
        t.last_frame, t.last_step = frame_index, self.step
        t.hits += 1
        t.det_index = det_index
        t.history[frame_index] = np.asarray(box, np.float32)
        if t.state == TrackState.TENTATIVE:
            self._confirm(t)
        t.state = TrackState.TRACKED

    def _confirm(self, t: Track) -> None:
        t.track_id = self._next_id
        self._next_id += 1
        t.state = TrackState.TRACKED

    def _remove_duplicates(self) -> None:
        """A lost track and an active one on the same person (IoU > 0.85): keep the longer-lived one."""
        tr = list(self.tracked)
        if not tr or not self.lost:
            return
        ious = iou_matrix(np.array([t.box for t in tr]), np.array([t.box for t in self.lost]))
        drop_tr, drop_lost = set(), set()
        for i, j in zip(*np.nonzero(ious > 0.85), strict=True):
            age_tr = (
                tr[i].last_step - tr[i].start_step
            )  # as in the reference: frames between first and last match
            age_lost = self.lost[j].last_step - self.lost[j].start_step
            if age_tr > age_lost:
                drop_lost.add(int(j))
            else:
                drop_tr.add(int(i))
        if drop_tr:
            ids = {id(tr[i]) for i in drop_tr}
            for t in tr:
                if id(t) in ids:
                    t.state = TrackState.REMOVED
            self.tracked = [t for t in self.tracked if id(t) not in ids]
        self.lost = [t for j, t in enumerate(self.lost) if j not in drop_lost]


TRACKERS: Registry[ByteTracker] = Registry("tracker")
TRACKERS.register("bytetrack")(ByteTracker)
