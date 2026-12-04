"""Procedural synthetic patients, used ONLY to test the pipeline (ADR-004).

Each synthetic patient is a 2-D stick figure (17 COCO keypoints) whose motion depends on
the class. The class distributions **overlap on purpose** (controlled by ``difficulty``),
so models can learn something but cannot be perfect. That is enough to exercise training,
calibration and evaluation end to end. These clips are not medically realistic, and no
number computed on them says anything about clinical performance.

Class-dependent factors (all sampled with noise):
    gait frequency and walking speed   (GREEN fast → RED slow)
    trunk lean angle                   (GREEN upright → RED stooped)
    lateral sway / jitter              (instability)
    scenario: walking / assisted / lying on stretcher / collapsing during the clip
    head (face) colour                 (crude pallor/cyanosis proxy for the RGB stream)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from triage.core.seed import make_rng
from triage.core.types import CLASS_NAMES, NUM_KEYPOINTS, DataSource
from triage.data.sources import SOURCES

# COCO indices
NOSE, LEYE, REYE, LEAR, REAR = 0, 1, 2, 3, 4
LSHO, RSHO, LELB, RELB, LWRI, RWRI = 5, 6, 7, 8, 9, 10
LHIP, RHIP, LKNE, RKNE, LANK, RANK = 11, 12, 13, 14, 15, 16
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (LSHO, RSHO),
    (LSHO, LELB),
    (LELB, LWRI),
    (RSHO, RELB),
    (RELB, RWRI),
    (LSHO, LHIP),
    (RSHO, RHIP),
    (LHIP, RHIP),
    (LHIP, LKNE),
    (LKNE, LANK),
    (RHIP, RKNE),
    (RKNE, RANK),
    (NOSE, LEYE),
    (NOSE, REYE),
    (LEYE, LEAR),
    (REYE, REAR),
)

# Per class: (mean, sd) of each motion parameter. Index = class (GREEN, YELLOW, RED).
_PARAMS = {
    "gait_hz": [(1.8, 0.25), (1.3, 0.30), (0.8, 0.35)],
    "speed": [(0.12, 0.03), (0.08, 0.03), (0.04, 0.025)],  # frame widths / s
    "lean_deg": [(5.0, 5.0), (14.0, 8.0), (24.0, 11.0)],
    "sway": [(0.004, 0.003), (0.010, 0.005), (0.018, 0.008)],
    "pallor": [(0.0, 0.15), (0.15, 0.2), (0.4, 0.25)],  # 0 = normal skin, 1 = pale/blue
}
# Scenario probabilities per class: walking, assisted, lying (stretcher), collapse
_SCENARIOS = ("walking", "assisted", "lying", "collapsed")
_SCENARIO_P = [(0.93, 0.05, 0.02, 0.00), (0.65, 0.20, 0.13, 0.02), (0.30, 0.20, 0.35, 0.15)]
_OUTCOMES = {0: ["discharge"], 1: ["ward"], 2: ["icu", "hdu", "death"]}


@dataclass
class SyntheticConfig:
    num_patients: int = 300
    clips_per_patient: int = 1
    class_prior: tuple[float, float, float] = (0.70, 0.25, 0.05)
    duration_s: float = 5.0
    fps: float = 15.0
    frame_size: tuple[int, int] = (224, 224)  # (H, W)
    difficulty: float = 0.5  # 0 = classes far apart; 1 = class means pulled together
    render_video: bool = True
    video_format: str = "npy"  # "npy" (lossless, fast) or "mp4"
    nurse_accuracy: float = 0.59  # simulated nurse triage label (pipeline test of baseline code)
    seed: int = 0


def _sample_param(name: str, cls: int, rng: np.random.Generator, difficulty: float) -> float:
    means = np.array([m for m, _ in _PARAMS[name]])
    mu, sd = _PARAMS[name][cls]
    mu = (1 - difficulty) * mu + difficulty * means.mean()  # pull towards the grand mean
    return float(rng.normal(mu, sd))


def generate_pose_sequence(
    cls: int, n_frames: int, fps: float, rng: np.random.Generator, difficulty: float = 0.5
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return *observed* keypoints (T, 17, 3) in normalised image coords (x, y ∈ [0,1], y down) + params."""
    observed, _, params = generate_pose_with_truth(cls, n_frames, fps, rng, difficulty)
    return observed, params


def generate_pose_with_truth(
    cls: int, n_frames: int, fps: float, rng: np.random.Generator, difficulty: float = 0.5
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (observed, true, params), both (T, 17, 3).

    ``true`` is the body as it actually moves (including tremor/sway, confidence 1); the video is
    rendered from it. ``observed`` is what a pose detector would report: the true keypoints plus
    localisation noise, with occasional occluded keypoints (low confidence, displaced). Keeping
    them apart matters: a keypoint the detector misses must not move the person in the video.
    """
    scen = _SCENARIOS[int(rng.choice(4, p=_SCENARIO_P[cls]))]
    hz = max(0.3, _sample_param("gait_hz", cls, rng, difficulty))
    speed = max(0.0, _sample_param("speed", cls, rng, difficulty))
    lean = np.deg2rad(np.clip(_sample_param("lean_deg", cls, rng, difficulty), -5, 60))
    sway = max(0.0, _sample_param("sway", cls, rng, difficulty))
    pallor = float(np.clip(_sample_param("pallor", cls, rng, difficulty), 0, 1))
    if scen == "assisted":
        speed *= 0.6
        hz *= 0.8
    h = rng.uniform(0.40, 0.55)  # body height in frame units
    direction = rng.choice([-1.0, 1.0])
    x0 = 0.5 - direction * rng.uniform(0.1, 0.25)
    y_hip = rng.uniform(0.55, 0.65)
    t = np.arange(n_frames) / fps
    phase = 2 * np.pi * hz * t + rng.uniform(0, 2 * np.pi)

    kp = np.zeros((n_frames, NUM_KEYPOINTS, 2))
    leg_amp, arm_amp = (0.45, 0.35) if scen in ("walking", "assisted") else (0.0, 0.0)
    for i in range(n_frames):
        hip = np.array([x0 + direction * speed * t[i] + sway * np.sin(phase[i] / 2), y_hip])
        if scen == "lying":
            hip = np.array([x0 + direction * speed * 0.3 * t[i], y_hip])
        up = np.array([np.sin(lean) * direction, -np.cos(lean)])  # trunk direction
        side = np.array([1.0, 0.0])
        neck = hip + up * 0.30 * h
        kp[i, NOSE] = neck + up * 0.10 * h
        kp[i, LEYE] = kp[i, NOSE] + up * 0.02 * h - side * 0.015 * h
        kp[i, REYE] = kp[i, NOSE] + up * 0.02 * h + side * 0.015 * h
        kp[i, LEAR] = kp[i, NOSE] - side * 0.035 * h
        kp[i, REAR] = kp[i, NOSE] + side * 0.035 * h
        kp[i, LSHO], kp[i, RSHO] = neck - side * 0.08 * h, neck + side * 0.08 * h
        kp[i, LHIP], kp[i, RHIP] = hip - side * 0.05 * h, hip + side * 0.05 * h
        sw = np.sin(phase[i])
        down = -up
        for sho, elb, wri, sign in ((LSHO, LELB, LWRI, 1), (RSHO, RELB, RWRI, -1)):
            a = -sign * arm_amp * sw
            d = np.array([np.sin(a) * direction, np.cos(a)])
            kp[i, elb] = kp[i, sho] + d * 0.15 * h
            kp[i, wri] = kp[i, elb] + d * 0.13 * h
        for hp, kn, an, sign in ((LHIP, LKNE, LANK, 1), (RHIP, RKNE, RANK, -1)):
            a = sign * leg_amp * sw
            d = np.array([np.sin(a) * direction, np.cos(a)]) + down * 0.0
            kp[i, kn] = kp[i, hp] + d * 0.22 * h
            bend = max(0.0, sign * sw) * 0.4 * (leg_amp > 0)
            d2 = np.array([np.sin(a - bend * direction) * direction, np.cos(a - bend)])
            kp[i, an] = kp[i, kn] + d2 * 0.22 * h

    # rotate whole body: lying (horizontal throughout) or collapsing (falls over ~1 s)
    feet = (kp[:, LANK] + kp[:, RANK]) / 2
    if scen in ("lying", "collapsed"):
        if scen == "lying":
            angle = np.full(n_frames, np.pi / 2 * direction)
        else:
            t_c = rng.uniform(0.3, 0.6) * t[-1]
            angle = np.clip((t - t_c) / 1.0, 0, 1) * (np.pi / 2) * direction
        c, s = np.cos(angle), np.sin(angle)
        rel = kp - feet[:, None, :]
        kp = feet[:, None, :] + np.stack(
            [
                c[:, None] * rel[..., 0] - s[:, None] * rel[..., 1],
                s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1],
            ],
            axis=-1,
        )

    # true motion: tremor / instability proportional to sway (visible in the video)
    kp += rng.normal(0, sway * 0.3, size=kp.shape)
    true = np.concatenate([kp, np.ones((n_frames, NUM_KEYPOINTS, 1))], axis=-1).astype(np.float32)
    # observation: detector localisation noise and occasional occlusion (pose files only)
    kp = kp + rng.normal(0, 0.003, size=kp.shape)
    conf = np.clip(rng.normal(0.9, 0.05, size=(n_frames, NUM_KEYPOINTS)), 0, 1)
    occl = rng.random((n_frames, NUM_KEYPOINTS)) < 0.03
    conf[occl] = rng.uniform(0, 0.3, size=int(occl.sum()))
    kp[occl] += rng.normal(0, 0.03, size=(int(occl.sum()), 2))
    pose = np.concatenate([kp, conf[..., None]], axis=-1).astype(np.float32)
    params = {
        "scenario": scen,
        "gait_hz": hz,
        "speed": speed,
        "lean_deg": float(np.rad2deg(lean)),
        "sway": sway,
        "pallor": pallor,
    }
    return pose, true, params


def render_frames(
    pose: np.ndarray, pallor: float, frame_size: tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    """Draw the stick figure on a noisy background. Returns uint8 (T, H, W, 3) RGB."""
    import cv2  # vision extra

    H, W = frame_size
    T = pose.shape[0]
    bg = np.full((H, W, 3), rng.integers(90, 140), np.uint8)
    for _ in range(3):  # static clutter (furniture, door frame)
        x1, y1 = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.rectangle(
            bg,
            (x1, y1),
            (x1 + int(rng.integers(10, 60)), y1 + int(rng.integers(10, 60))),
            tuple(int(v) for v in rng.integers(40, 200, 3)),
            -1,
        )
    normal_skin = np.array([200, 160, 130])
    pale_blue = np.array([190, 195, 215])
    skin = tuple(int(v) for v in (1 - pallor) * normal_skin + pallor * pale_blue)
    cloth = tuple(int(v) for v in rng.integers(20, 220, 3))
    frames = np.empty((T, H, W, 3), np.uint8)
    for i in range(T):
        f = bg.copy()
        pts = (pose[i, :, :2] * [W, H]).astype(int)
        for a, b in SKELETON_EDGES:
            if pose[i, a, 2] > 0.3 and pose[i, b, 2] > 0.3:
                cv2.line(f, tuple(map(int, pts[a])), tuple(map(int, pts[b])), cloth, 3)
        head_r = max(3, int(0.06 * np.linalg.norm(pts[LSHO] - pts[LHIP]) + 4))
        cv2.circle(f, tuple(map(int, pts[NOSE])), head_r, skin, -1)
        noise = rng.normal(0, 4, f.shape)
        frames[i] = np.clip(f + noise, 0, 255).astype(np.uint8)
    return frames


def _noisy_nurse_label(cls: int, accuracy: float, rng: np.random.Generator) -> str:
    if rng.random() < accuracy:
        return CLASS_NAMES[cls]
    others = [c for c in range(3) if c != cls]
    # nurse errors are mostly to adjacent categories
    w = np.array([1.0 / (abs(o - cls)) ** 2 for o in others])
    return CLASS_NAMES[int(rng.choice(others, p=w / w.sum()))]


def generate(cfg: SyntheticConfig, root: Path) -> pd.DataFrame:
    """Generate a synthetic dataset under ``root`` and return its manifest."""
    rng = make_rng(cfg.seed)
    root = Path(root)
    (root / "clips").mkdir(parents=True, exist_ok=True)
    (root / "pose").mkdir(parents=True, exist_ok=True)
    n_frames = int(round(cfg.duration_s * cfg.fps))
    start = datetime(2026, 1, 1)
    rows = []
    prior = np.asarray(cfg.class_prior, float)
    prior = prior / prior.sum()
    for p in range(cfg.num_patients):
        cls = int(rng.choice(3, p=prior))
        pid = f"SYN{p:05d}"
        arrival = start + timedelta(minutes=float(rng.uniform(0, 60 * 24 * 60)))
        age = float(np.clip(rng.normal([38, 52, 63][cls], 16), 18, 95))
        sex = str(rng.choice(["M", "F"]))
        nurse = _noisy_nurse_label(cls, cfg.nurse_accuracy, rng)
        outcome = str(rng.choice(_OUTCOMES[cls]))
        for c in range(cfg.clips_per_patient):
            cid = f"{pid}_c{c}"
            pose, true_pose, params = generate_pose_with_truth(cls, n_frames, cfg.fps, rng, cfg.difficulty)
            pose_rel = f"pose/{cid}.npy"
            np.save(root / pose_rel, pose)
            video_rel: str | None = None
            if cfg.render_video:
                frames = render_frames(true_pose, params["pallor"], cfg.frame_size, rng)
                video_rel = f"clips/{cid}.{cfg.video_format}"
                if cfg.video_format == "npy":
                    np.save(root / video_rel, frames)
                else:
                    from triage.data.video_io import write_video

                    write_video(root / video_rel, frames, cfg.fps)
            rows.append(
                {
                    "clip_id": cid,
                    "patient_id": pid,
                    "source": DataSource.SYNTHETIC.value,
                    "video_path": video_rel,
                    "pose_path": pose_rel,
                    "t_start": c * cfg.duration_s * 60.0,
                    "t_end": c * cfg.duration_s * 60.0 + cfg.duration_s,
                    "fps": cfg.fps,
                    "camera": "overhead" if params["scenario"] == "lying" else "entry",
                    "arrival_ts": arrival + timedelta(minutes=5 * c),
                    "label": CLASS_NAMES[cls],
                    "outcome_raw": outcome,
                    "nurse_triage": nurse,
                    "age": round(age),
                    "sex": sex,
                    "activity_tag": params["scenario"],
                }
            )
    from triage.data.schema import normalise_manifest

    return normalise_manifest(pd.DataFrame(rows))


@SOURCES.register("synthetic")
def build_manifest(root: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Registry entry: generate (if absent) and return the synthetic manifest."""
    root = Path(root)
    manifest_path = root / "manifest.csv"
    if manifest_path.is_file() and not kwargs.pop("regenerate", False):
        from triage.data.schema import read_manifest

        return read_manifest(manifest_path)
    kwargs.pop("regenerate", None)
    kwargs.pop("source", None)
    if "frame_size" in kwargs:
        kwargs["frame_size"] = tuple(kwargs["frame_size"])
    if "class_prior" in kwargs:
        kwargs["class_prior"] = tuple(kwargs["class_prior"])
    df = generate(SyntheticConfig(**kwargs), root)
    from triage.data.schema import write_manifest

    write_manifest(df, manifest_path)
    return df


def prepare(data_cfg: Any, regenerate: bool = False, root: Path | None = None) -> pd.DataFrame:
    """Generate (or reuse) the synthetic dataset, assign splits, check leakage, write the manifest.

    ``data_cfg`` is ``configs/data/synthetic.yaml`` (dict or OmegaConf). Used by
    ``scripts/make_synthetic.py`` and the smoke pipeline. PIPELINE TESTING ONLY.
    """
    from triage.core.paths import PROJECT_ROOT
    from triage.core.registry import _to_dict
    from triage.data.schema import write_manifest
    from triage.data.splits import check_leakage, make_split

    d = dict(_to_dict(data_cfg))
    root = Path(root) if root is not None else PROJECT_ROOT / str(d["root"])
    build = dict(_to_dict(d.get("build") or {}))
    df = build_manifest(root, regenerate=regenerate, **build)
    split = dict(_to_dict(d.get("split") or {}))
    df = make_split(
        df,
        str(split.get("strategy", "stratified_group")),
        tuple(split.get("fracs", (0.70, 0.15, 0.15))),
        seed=int(build.get("seed", 0)),
    )
    problems = check_leakage(df)
    if problems:
        raise ValueError(f"leakage check failed: {problems}")
    write_manifest(df, root / "manifest.csv")
    return df
