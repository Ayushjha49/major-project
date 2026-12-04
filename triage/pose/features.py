"""Pose features: what the pose stream and the classical baselines actually consume.

Two outputs:

1. **Body-normalised keypoints** (T, 17, 3) → flattened (T, 51), the proposal's "51-dimensional
   pose vector per frame", for the learned pose encoder (M5). Each frame is centred on the hip
   midpoint and the whole clip is scaled by the median torso length (shoulder midpoint → hip
   midpoint). Translation and person size drop out (near vs far from the camera, left vs right of
   the view). Posture and motion stay. One scale per clip, not per frame, keeps real changes
   such as crouching visible.
2. **Named clip features** (dict of floats): interpretable gait and posture measures for the
   pose-only logistic regression / gradient-boosting baselines and for explaining predictions (SHAP, M8).

Coordinates must be **pixels** before any geometry. Keypoints are stored normalised to the frame
(x/W, y/H), and on a 16:9 frame one unit of x is 1.78 units of y, so angles and distances
computed in those coordinates would be wrong. Use ``to_pixels`` first.

Missing keypoints (confidence < ``min_conf``) never take part in a computation; a feature that
cannot be computed is NaN (gradient boosting handles NaN natively; logistic regression imputes, M5).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from triage.core.types import NUM_KEYPOINTS, PoseSequence

NOSE, L_SHO, R_SHO, L_WRI, R_WRI, L_HIP, R_HIP, L_ANK, R_ANK = 0, 5, 6, 9, 10, 11, 12, 15, 16
LEFT_RIGHT_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
FLIP_PERMUTATION = np.arange(NUM_KEYPOINTS)
for _a, _b in LEFT_RIGHT_PAIRS:
    FLIP_PERMUTATION[_a], FLIP_PERMUTATION[_b] = _b, _a

CLIP_FEATURE_NAMES: tuple[str, ...] = (
    "detected_frac",
    "visibility",
    "trunk_angle_mean",
    "trunk_angle_max",
    "lying_frac",
    "collapse_angle_rise",
    "hip_drop",
    "speed",
    "sway",
    "jitter",
    "cadence_hz",
    "stride_amp",
    "arm_swing",
)


def to_pixels(kp: np.ndarray, frame_hw: tuple[int, int]) -> np.ndarray:
    H, W = frame_hw
    out = np.asarray(kp, np.float32).copy()
    out[..., 0] *= W
    out[..., 1] *= H
    return out


def visible(kp: np.ndarray, min_conf: float = 0.3) -> np.ndarray:
    return kp[..., 2] >= min_conf


def fill_gaps(kp: np.ndarray, min_conf: float = 0.3, max_gap: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate each keypoint through gaps of ≤ ``max_gap`` frames.

    Only gaps with a visible keypoint on both sides are filled (no extrapolation). Filled points
    get confidence ``min_conf``, so they count as visible but carry the lowest trusted value.
    Returns (filled keypoints, bool mask of filled entries).
    """
    out = np.asarray(kp, np.float32).copy()
    filled = np.zeros(out.shape[:2], bool)
    vis = visible(out, min_conf)
    for k in range(out.shape[1]):
        idx = np.flatnonzero(vis[:, k])
        for a, b in zip(idx[:-1], idx[1:], strict=True):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                w = (np.arange(1, gap + 1) / (gap + 1))[:, None]
                out[a + 1 : b, k, :2] = (1 - w) * out[a, k, :2] + w * out[b, k, :2]
                out[a + 1 : b, k, 2] = min_conf
                filled[a + 1 : b, k] = True
    return out, filled


def _mid(kp: np.ndarray, a: int, b: int, vis: np.ndarray) -> np.ndarray:
    """(T, 2) midpoint of keypoints a and b; NaN where either is not visible."""
    m = (kp[:, a, :2] + kp[:, b, :2]) / 2
    m[~(vis[:, a] & vis[:, b])] = np.nan
    return m


def torso_lengths(kp_px: np.ndarray, min_conf: float = 0.3) -> np.ndarray:
    vis = visible(kp_px, min_conf)
    return np.linalg.norm(_mid(kp_px, L_SHO, R_SHO, vis) - _mid(kp_px, L_HIP, R_HIP, vis), axis=1)


def body_normalize(kp_px: np.ndarray, min_conf: float = 0.3) -> tuple[np.ndarray, dict[str, Any]]:
    """Centre each frame on the hips and scale the clip by its median torso length.

    Centre fallback per frame: hip midpoint → shoulder midpoint → mean of visible keypoints.
    Scale fallback: median torso length → median extent of visible keypoints → 1.
    Missing keypoints come out as (0, 0, 0).
    """
    kp = np.asarray(kp_px, np.float32)
    vis = visible(kp, min_conf)
    centre = _mid(kp, L_HIP, R_HIP, vis)
    sho = _mid(kp, L_SHO, R_SHO, vis)
    centre_src = np.where(np.isfinite(centre).all(1), "hips", "none").astype(object)
    use_sho = ~np.isfinite(centre).all(1) & np.isfinite(sho).all(1)
    centre[use_sho] = sho[use_sho]
    centre_src[use_sho] = "shoulders"
    for t in np.flatnonzero(~np.isfinite(centre).all(1) & vis.any(1)):
        centre[t] = kp[t, vis[t], :2].mean(0)
        centre_src[t] = "mean"
    torso = torso_lengths(kp, min_conf)
    scale_src = "torso"
    scale = float(np.nanmedian(torso)) if np.isfinite(torso).any() else np.nan
    if not np.isfinite(scale) or scale <= 0:
        ext = [float(np.ptp(kp[t, vis[t], :2], axis=0).max()) for t in range(len(kp)) if vis[t].sum() >= 2]
        scale, scale_src = (float(np.median(ext)), "extent") if ext and np.median(ext) > 0 else (1.0, "unit")
    out = np.zeros_like(kp)
    ok = np.isfinite(centre).all(1)
    out[ok, :, :2] = (kp[ok, :, :2] - centre[ok, None, :]) / scale
    out[..., 2] = np.where(vis, kp[..., 2], 0.0)
    out[~vis] = 0.0
    info = {
        "scale_px": scale,
        "scale_source": scale_src,
        "centre_source_counts": {
            s: int((centre_src == s).sum()) for s in ("hips", "shoulders", "mean", "none")
        },
    }
    return out, info


def flatten(kp_norm: np.ndarray) -> np.ndarray:
    """(T, 17, 3) → (T, 51): the proposal's per-frame pose vector."""
    return np.asarray(kp_norm, np.float32).reshape(len(kp_norm), NUM_KEYPOINTS * 3)


def flip_horizontal(kp: np.ndarray, space: str = "body") -> np.ndarray:
    """Mirror left↔right. ``space='body'``: x → −x (body-normalised). ``'image'``: x → 1 − x
    (frame-normalised). Left/right keypoints swap identity, or a mirrored left arm would still be
    called 'left'. The video must be flipped with the same decision (joint augmentation, M6)."""
    out = np.asarray(kp, np.float32)[:, FLIP_PERMUTATION].copy()
    present = out[..., 2] > 0
    if space == "body":
        out[..., 0] = np.where(present, -out[..., 0], 0.0)
    elif space == "image":
        out[..., 0] = np.where(present, 1.0 - out[..., 0], 0.0)
    else:
        raise ValueError("space must be 'body' or 'image'")
    return out


def _window_max_rise(x: np.ndarray, w: int) -> float:
    """Largest increase x[t+d] − x[t] for 0 < d ≤ w over finite values (NaN if none)."""
    best = np.nan
    for d in range(1, max(1, w) + 1):
        if d >= len(x):
            break
        diff = x[d:] - x[:-d]
        if np.isfinite(diff).any():
            m = float(np.nanmax(diff))
            best = m if not np.isfinite(best) else max(best, m)
    return best


def _dominant_freq(sig: np.ndarray, fps: float, band: tuple[float, float]) -> float:
    s = np.asarray(sig, float)
    ok = np.isfinite(s)
    if ok.sum() < max(8, int(1.5 * fps / band[0] / 2)) or ok.mean() < 0.7:
        return np.nan
    t = np.arange(len(s))
    s = np.interp(t, t[ok], s[ok])
    s = s - np.polyval(np.polyfit(t, s, 1), t)  # remove drift (walking across the view)
    n = len(s) * 4  # zero-pad for a finer frequency grid
    spec = np.abs(np.fft.rfft(s * np.hanning(len(s)), n))
    freqs = np.fft.rfftfreq(n, 1 / fps)
    sel = (freqs >= band[0]) & (freqs <= band[1])
    if not sel.any() or spec[sel].max() <= 1e-9:
        return np.nan
    return float(freqs[sel][np.argmax(spec[sel])])


def clip_features(
    kp_px: np.ndarray, fps: float, min_conf: float = 0.3, lying_deg: float = 60.0
) -> dict[str, float]:
    """Interpretable per-clip pose features (pixel keypoints in, torso-length units out).

    * trunk angle: angle of hip→shoulder vector from vertical (0° upright, 90° horizontal)
    * lying_frac: share of frames with trunk angle > ``lying_deg``
    * collapse_angle_rise: largest trunk-angle increase within 1 s (falling over)
    * hip_drop: largest downward hip movement within 1 s
    * speed: median hip speed; sway: spread of hip x around its linear trend;
      jitter: median |second difference| of hip position (unsteadiness)
    * cadence_hz: dominant frequency (0.3–3 Hz) of the left−right ankle distance (gait rhythm)
    * stride_amp / arm_swing: spread of ankle / wrist left−right distance
    """
    kp = np.asarray(kp_px, float)
    if fps <= 0:
        raise ValueError("fps must be positive")
    vis = visible(kp, min_conf)
    T = len(kp)
    f: dict[str, float] = dict.fromkeys(CLIP_FEATURE_NAMES, np.nan)
    f["detected_frac"] = float(vis.any(1).mean()) if T else np.nan
    f["visibility"] = float(vis.mean()) if T else np.nan
    torso = torso_lengths(kp, min_conf)
    scale = float(np.nanmedian(torso)) if np.isfinite(torso).any() else np.nan
    if not np.isfinite(scale) or scale <= 0:
        return f
    hip = _mid(kp, L_HIP, R_HIP, vis) / scale
    sho = _mid(kp, L_SHO, R_SHO, vis) / scale
    v = sho - hip
    angle = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))  # y points down in images
    w = max(1, int(round(fps)))
    if np.isfinite(angle).any():
        f["trunk_angle_mean"] = float(np.nanmean(angle))
        f["trunk_angle_max"] = float(np.nanmax(angle))
        f["lying_frac"] = float(np.nanmean(angle[np.isfinite(angle)] > lying_deg))
        f["collapse_angle_rise"] = _window_max_rise(angle, w)
    if np.isfinite(hip).all(1).sum() >= 3:
        f["hip_drop"] = _window_max_rise(hip[:, 1], w)
        vel = np.diff(hip, axis=0) * fps
        sp = np.linalg.norm(vel, axis=1)
        f["speed"] = float(np.nanmedian(sp)) if np.isfinite(sp).any() else np.nan
        ok = np.isfinite(hip[:, 0])
        t = np.arange(T)[ok]
        f["sway"] = float(np.std(hip[ok, 0] - np.polyval(np.polyfit(t, hip[ok, 0], 1), t)))
        acc = np.linalg.norm(hip[2:] - 2 * hip[1:-1] + hip[:-2], axis=1)
        f["jitter"] = float(np.nanmedian(acc)) if np.isfinite(acc).any() else np.nan
    ank = np.where(vis[:, L_ANK] & vis[:, R_ANK], (kp[:, L_ANK, 0] - kp[:, R_ANK, 0]) / scale, np.nan)
    if np.isfinite(ank).sum() >= 3:
        f["stride_amp"] = float(np.nanstd(ank))
        f["cadence_hz"] = _dominant_freq(ank, fps, (0.3, 3.0))
    wri = np.where(vis[:, L_WRI] & vis[:, R_WRI], (kp[:, L_WRI, 0] - kp[:, R_WRI, 0]) / scale, np.nan)
    if np.isfinite(wri).sum() >= 3:
        f["arm_swing"] = float(np.nanstd(wri))
    return f


def sequence_features(
    seq: PoseSequence, fps: float, min_conf: float = 0.3, max_gap: int = 5
) -> dict[str, Any]:
    """Convenience: gap-fill → pixels → (body-normalised (T,17,3), flat (T,51), clip features)."""
    filled, mask = fill_gaps(seq.keypoints, min_conf, max_gap)
    px = to_pixels(filled, seq.frame_hw)
    norm, info = body_normalize(px, min_conf)
    return {
        "normalized": norm,
        "flat": flatten(norm),
        "clip": clip_features(px, fps, min_conf),
        "filled_frac": float(mask.mean()),
        **info,
    }


class PoseModelInput:
    """Pose transform for the neural models: pixel keypoints (T, 17, 3) → (num_frames, 17, 3) float32.

    Steps: fill short gaps → body-normalise (hip-centred, clip torso scale) → crop or zero-pad in
    time to ``num_frames``. Time is cropped or padded, **never resampled**: resampling a 7 s clip
    into 75 frames would make the patient look faster, and speed is a triage signal. Padded and
    missing frames are all zeros (confidence 0), which the pose encoder masks out.

    Use with ``ClipDataset(pose_units="pixels", pose_transform=PoseModelInput(...))``.
    """

    def __init__(self, num_frames: int = 75, min_conf: float = 0.3, max_gap: int = 5, crop: str = "center"):
        if num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        if crop not in ("center", "start"):
            raise ValueError("crop must be 'center' or 'start'")
        self.num_frames, self.min_conf, self.max_gap, self.crop = num_frames, min_conf, max_gap, crop

    def __call__(self, kp_px: np.ndarray) -> np.ndarray:
        kp = np.asarray(kp_px, np.float32)
        if kp.ndim != 3 or kp.shape[1:] != (NUM_KEYPOINTS, 3):
            raise ValueError(f"expected (T, {NUM_KEYPOINTS}, 3) pixel keypoints, got {kp.shape}")
        filled, _ = fill_gaps(kp, self.min_conf, self.max_gap)
        norm, _ = body_normalize(filled, self.min_conf)
        T, n = len(norm), self.num_frames
        if n <= T:
            start = (T - n) // 2 if self.crop == "center" else 0
            out = norm[start : start + n]
        else:
            out = np.concatenate([norm, np.zeros((n - T, NUM_KEYPOINTS, 3), norm.dtype)])
        return np.ascontiguousarray(out, dtype=np.float32)


def keypoint_rate(fps: float | None, frame_idx: np.ndarray | None) -> float | None:
    """Rate (Hz) of a pose sequence sampled at ``frame_idx`` from a video at ``fps``.

    Pose-cache files store the **video's** fps and the sampled frame indices; with the default
    ``fixed_rate`` sampler (15 fps) on a 30 fps video the keypoints are 15 Hz. Time-based features
    (speed, cadence, 1 s windows) need the keypoint rate, not the video rate (ADR-043)."""
    if not fps:
        return None
    idx = np.asarray(frame_idx if frame_idx is not None else [], float)
    if len(idx) < 2:
        return float(fps)
    step = float(np.median(np.diff(idx)))
    return float(fps) / step if step > 0 else float(fps)


def feature_table(
    manifest: Any,
    root: Any,
    *,
    min_conf: float = 0.3,
    max_gap: int = 5,
    lying_deg: float = 60.0,
    frame_hw: tuple[int, int] | None = None,
) -> Any:
    """Clip-level features (one row per manifest clip, columns ``CLIP_FEATURE_NAMES``) for the
    classical baselines. Pose-cache ``.npz`` files supply their own fps and frame size; plain
    ``.npy`` files use the manifest ``fps`` and ``frame_hw``. NaN = not computable (ADR-020)."""
    from pathlib import Path

    import pandas as pd

    from triage.data.datasets import load_pose

    rows = []
    for _, r in manifest.iterrows():
        path = Path(root) / str(r["pose_path"])
        kp, hw = load_pose(path)
        fps = float(r["fps"]) if "fps" in r and pd.notna(r["fps"]) else None
        if path.suffix == ".npz":
            with np.load(path) as z:
                fps = float(z["fps"]) if "fps" in z else fps
                fps = keypoint_rate(fps, z.get("frame_idx"))
        hw = hw or frame_hw
        if hw is None or not fps:
            raise ValueError(f"{path}: frame size or fps unknown (pass frame_hw / set manifest fps)")
        rows.append(clip_feature_row(kp, hw, fps, min_conf=min_conf, max_gap=max_gap, lying_deg=lying_deg))
    return pd.DataFrame(rows, columns=list(CLIP_FEATURE_NAMES), index=manifest.index)


def clip_feature_row(
    kp: np.ndarray,
    frame_hw: tuple[int, int],
    rate: float,
    *,
    min_conf: float = 0.3,
    max_gap: int = 5,
    lying_deg: float = 60.0,
) -> dict[str, float]:
    """Clip features of one frame-normalised pose sequence sampled at ``rate`` Hz: gap-fill → pixels →
    :func:`clip_features`. The classical baselines get their features from here both in training
    (``feature_table``) and in live inference, so the two cannot drift apart (ADR-045)."""
    filled, _ = fill_gaps(np.asarray(kp, np.float32), min_conf, max_gap)
    return clip_features(to_pixels(filled, frame_hw), rate, min_conf, lying_deg)
