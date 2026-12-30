"""The ten stages: each function takes what the real pipeline produced for one clip and returns a
stage dict (title, one-line caption, display blocks) for the page, writing its images on the way.

Block types understood by ``web/app.js``: images, facts, text, line, timeline, table, skeleton,
tiles, probs, tensors. No block ever carries a performance metric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline_viewer import render
from triage.core.types import CLASS_NAMES, COCO_KEYPOINTS, ClipSegment, PoseSequence
from triage.data.video_io import iter_frames, video_info
from triage.pose.features import CLIP_FEATURE_NAMES, PoseModelInput, sequence_features, visible
from triage.preprocess.pipeline import build_video_preprocessor
from triage.preprocess.spatial import resize_frames, square_crop_window, union_box
from triage.preprocess.temporal import build_sampler
from triage.segmentation.clipper import load_clip_boxes


@dataclass
class ClipContext:
    """Everything the stages need for one clip (filled by ``precompute``)."""

    clip: Any  # sources.ClipInput
    out_dir: Path
    vcfg: dict[str, Any]
    seg_cfg: dict[str, Any]
    preprocess_cfg: dict[str, Any]
    pose_input_cfg: dict[str, Any]
    fps: float
    frame_hw: tuple[int, int]
    n_frames: int
    cut: bool
    obs: Any  # observe.ObservingSource of the final segmentation pass
    calls: dict[int, tuple[np.ndarray, np.ndarray]]
    detector_desc: dict[str, Any]
    replay: Any  # observe.Replay
    polygon: list[list[float]]
    zone_origin: dict[str, Any]
    segments: list[ClipSegment]
    segment: ClipSegment | None
    fallback: str | None
    replay_consistent: bool
    blur: Any  # render.FaceBlur
    engine: Any = None
    bundle: Any = None
    display: dict[int, np.ndarray] = field(default_factory=dict)  # blurred display frames (stages 1-4)
    full_blurred: set[int] = field(default_factory=set)  # display frames blurred whole (no head found)
    raw_video_frames: dict[int, np.ndarray] = field(default_factory=dict)  # stage 7 → stage 10
    prepared: Any = None

    @property
    def width(self) -> int:
        return int(self.vcfg["display_width"])

    @property
    def scale(self) -> float:
        return render.display_scale(self.frame_hw[1], self.width)

    def img(self, name: str, image: np.ndarray) -> str:
        render.save_jpg(self.out_dir / "img" / name, image)
        return f"img/{name}"

    def t(self, frame: int) -> float:
        return round(frame / self.fps, 2)


def clean(x: Any) -> Any:
    """JSON-safe: NaN/inf → None, numpy → Python."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _fmt(v: float | None, digits: int = 2, unit: str = "") -> str:
    if v is None or not np.isfinite(v):
        return "not computable"
    return f"{v:.{digits}f}{unit}"


def _stage(sid: int, key: str, title: str, caption: str, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    return {"id": sid, "key": key, "title": title, "caption": caption, "blocks": blocks}


def _no_clip(ctx: ClipContext, sid: int, key: str, title: str, caption: str) -> dict[str, Any]:
    return _stage(
        sid,
        key,
        title,
        caption,
        [
            {
                "type": "text",
                "tone": "warn",
                "text": "No person was tracked in this video, so no clip was cut and this step has "
                "nothing to show. Try a clip where someone walks into view.",
            }
        ],
    )


def _ranges(flags: np.ndarray) -> list[tuple[int, int]]:
    """Consecutive True runs → [(start, end_exclusive)]."""
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(flags)))
    return out


def _even(seq: list[int], k: int) -> list[int]:
    if len(seq) <= k:
        return list(seq)
    pos = np.linspace(0, len(seq) - 1, k).round().astype(int)
    return [seq[i] for i in pos]


# ---------------------------------------------------------------------------------------------- 1
def stage_raw(ctx: ClipContext) -> dict[str, Any]:
    H, W = ctx.frame_hw
    items = [
        {
            "src": ctx.img(f"s01_{i:06d}.jpg", ctx.display[i]),
            "caption": f"frame {i} · {ctx.t(i)} s"
            + (" · nobody found, whole frame blurred (privacy)" if i in ctx.full_blurred else ""),
        }
        for i in sorted(ctx.display)
    ]
    facts = [
        ["Frame size (as processed)", f"{W} × {H} px"],
        ["Frame rate", f"{ctx.fps:g} fps"],
        [
            "Length",
            f"{ctx.n_frames} frames = {ctx.n_frames / ctx.fps:.1f} s"
            + (f" (cut at {ctx.vcfg['max_seconds']} s)" if ctx.cut else ""),
        ],
        ["Data source", ctx.clip.source + (" (pipeline test)" if ctx.clip.source != "pahs" else "")],
    ]
    if ctx.clip.source == "mock_ed":
        facts.append(["Shrunk to", f"long side ≤ {ctx.vcfg['max_side']} px when decoded (memory)"])
    return _stage(
        1,
        "raw",
        "Raw frames",
        "The camera gives us a stream of ordinary pictures, many per second; this is all the "
        "system starts from.",
        [{"type": "images", "items": items, "size": "s"}, {"type": "facts", "rows": facts}],
    )


# ---------------------------------------------------------------------------------------------- 2
def _full_mask(ctx: ClipContext, mask: np.ndarray) -> np.ndarray:
    """Foreground mask (ROI, working scale) placed back into a frame-sized image."""
    H, W = ctx.frame_hw
    x0, y0, x1, y1 = ctx.obs.gate.roi
    full = np.zeros((H, W), np.uint8)
    ya, yb, xa, xb = (
        int(y0 * H),
        max(int(y1 * H), int(y0 * H) + 1),
        int(x0 * W),
        max(int(x1 * W), int(x0 * W) + 1),
    )
    full[ya:yb, xa:xb] = cv2.resize(
        mask.astype(np.uint8), (xb - xa, yb - ya), interpolation=cv2.INTER_NEAREST
    )
    return full


def stage_motion(ctx: ClipContext) -> dict[str, Any]:
    m = ctx.seg_cfg.get("motion", {})
    items = []
    for i in _even(sorted(ctx.obs.masks), 6):
        frame = ctx.display[i]
        mk = render.mask_overlay(frame, _full_mask(ctx, ctx.obs.masks[i]))
        frac = ctx.obs.fg_frac[i]
        called = i in ctx.calls
        items.append(
            {
                "src": ctx.img(f"s02_{i:06d}.jpg", render.side_by_side(frame, mk)),
                "caption": f"{ctx.t(i)} s · moving pixels {100 * frac:.2f} % · detector "
                f"{'runs' if called else 'skipped'}",
            }
        )
    gate_open = np.array([i in ctx.calls for i in range(ctx.n_frames)])
    bands = [
        {"start": a / ctx.fps, "end": b / ctx.fps, "label": "gate open: detector runs", "kind": "open"}
        for a, b in _ranges(gate_open)
    ]
    t = [round(i / ctx.fps, 3) for i in range(len(ctx.obs.fg_frac))]
    share = len(ctx.calls) / max(ctx.n_frames // int(ctx.seg_cfg.get("stride", 1)), 1)
    return _stage(
        2,
        "motion",
        "Motion mask (MOG2)",
        "A background model learns what the empty room looks like; white pixels are things that "
        "moved. If nothing moves, the expensive person detector is skipped.",
        [
            {"type": "images", "items": items, "size": "m"},
            {
                "type": "line",
                "title": "Share of moving pixels per frame",
                "xlabel": "time (s)",
                "ylabel": "moving pixels (%)",
                "series": [{"name": "moving pixels", "x": t, "y": [100 * f for f in ctx.obs.fg_frac]}],
                "hlines": [{"y": 100 * float(m.get("min_fg_frac", 0.002)), "label": "motion threshold"}],
            },
            {
                "type": "timeline",
                "title": "When the gate let the detector run",
                "duration_s": ctx.n_frames / ctx.fps,
                "bands": bands,
                "markers": [],
            },
            {
                "type": "facts",
                "rows": [
                    ["Method", "MOG2 background subtraction (OpenCV), shadows count as background"],
                    [
                        "Learns over",
                        f"{m.get('history')} frames; warm-up {m.get('warmup_frames')} frames "
                        "(gate open while learning)",
                    ],
                    [
                        "Opens when",
                        f"≥ {100 * float(m.get('min_fg_frac', 0)):.2f} % of pixels move for "
                        f"{m.get('open_frames')} frames; stays open {m.get('hold_s')} s and while "
                        "anyone is tracked",
                    ],
                    ["Detector ran on", f"{100 * share:.0f} % of frames in this video"],
                ],
            },
        ],
    )


# ---------------------------------------------------------------------------------------------- 3
def stage_detect(ctx: ClipContext) -> dict[str, Any]:
    s = ctx.scale
    items = []
    for i in sorted(ctx.display):
        img = ctx.display[i].copy()
        if i in ctx.calls:
            boxes, scores = ctx.calls[i]
            for b, sc in zip(boxes, scores, strict=True):
                render.draw_box(img, b * s, (255, 64, 64), f"person {sc:.2f}")
            cap = f"{ctx.t(i)} s · {len(boxes)} detection(s)"
        else:
            render.label(img, "detector skipped (nothing moving)", (6, 24), (200, 200, 200))
            cap = f"{ctx.t(i)} s · gate closed"
        items.append({"src": ctx.img(f"s03_{i:06d}.jpg", img), "caption": cap})
    d = ctx.detector_desc
    n_det = sum(len(b) for b, _ in ctx.calls.values())
    name = d.get("name", "?")
    what = (
        "YOLOv8n-pose (pretrained person + keypoint network)"
        if name == "yolo_pose"
        else "motion blobs (synthetic scenes only: painted figures, YOLO cannot see them)"
    )
    return _stage(
        3,
        "detect",
        "Person detection",
        "A neural network draws a box around every person it finds, with a confidence score from 0 to 1.",
        [
            {"type": "images", "items": items, "size": "s"},
            {
                "type": "facts",
                "rows": [
                    ["Detector", what],
                    [
                        "Kept boxes above",
                        f"confidence {d.get('conf', ctx.seg_cfg['detector'].get('conf', '–'))} "
                        "(low on purpose: the tracker uses weak boxes too)",
                    ],
                    ["Detector calls", f"{len(ctx.calls)} frames, {n_det} boxes in total"],
                ],
            },
        ],
    )


# ---------------------------------------------------------------------------------------------- 4
def stage_track(ctx: ClipContext) -> dict[str, Any]:
    s = ctx.scale
    rep = ctx.replay
    arrival = rep.arrivals()[0] if rep.arrivals() else None
    items = []
    for i in sorted(ctx.display):
        img = ctx.display[i].copy()
        render.draw_polygon(img, ctx.polygon)
        for tid, box in rep.per_frame.get(i, []):
            render.draw_box(img, box * s, render.colour(tid), f"ID {tid}")
        for rec in rep.tracks.values():
            if rec.start_frame == i:
                fx, fy = rec.anchor[0] * img.shape[1], rec.anchor[1] * img.shape[0]
                cv2.circle(img, (int(fx), int(fy)), max(5, img.shape[1] // 90), (255, 0, 255), -1)
                render.label(img, f"ID {rec.track_id} first seen", (int(fx) + 8, int(fy)), (255, 0, 255))
        hl = arrival is not None and i == arrival.judged_frame
        cap = f"{ctx.t(i)} s"
        if hl and arrival is not None:
            cap += f" · ARRIVAL: ID {arrival.track_id} first appeared inside the entrance zone"
        items.append({"src": ctx.img(f"s04_{i:06d}.jpg", img), "caption": cap, "highlight": hl})
    rows = []
    for rec in sorted(rep.tracks.values(), key=lambda r: r.track_id):
        rows.append(
            [
                f"ID {rec.track_id}",
                f"{ctx.t(rec.start_frame)} s",
                f"({rec.anchor[0]:.2f}, {rec.anchor[1]:.2f})",
                "yes" if rec.arrival else "no",
                f"arrival → clip starts (decided at {ctx.t(rec.judged_frame)} s)"
                if rec.arrival
                else "not an arrival (was already inside)",
            ]
        )
    blocks: list[dict[str, Any]] = [
        {"type": "images", "items": items, "size": "s"},
        {"type": "text", "tone": "info", "text": "Entrance zone (yellow): " + ctx.zone_origin["text"]},
    ]
    if rows:
        blocks.append(
            {
                "type": "table",
                "columns": ["Track", "First seen", "Foot point (x, y)", "Inside zone?", "Decision"],
                "rows": rows,
            }
        )
    else:
        blocks.append({"type": "text", "tone": "warn", "text": "No track was confirmed in this video."})
    blocks.append(
        {
            "type": "facts",
            "rows": [
                ["Tracker", "ByteTrack: matches boxes frame to frame (motion prediction + overlap)"],
                [
                    "Arrival rule",
                    f"a new ID whose feet are first seen inside the zone, matched in "
                    f"≥ {ctx.seg_cfg.get('entry', {}).get('min_track_frames', 3)} frames",
                ],
            ],
        }
    )
    return _stage(
        4,
        "track",
        "Tracking IDs and the arrival trigger",
        "Each person keeps the same ID number from frame to frame. Someone who first appears in "
        "the doorway (yellow zone) counts as a new arrival.",
        blocks,
    )


# ---------------------------------------------------------------------------------------------- 5
def stage_window(ctx: ClipContext) -> dict[str, Any]:
    clip = ctx.seg_cfg.get("clip", {})
    title, caption = (
        "The 5 s clip window",
        (
            "An arrival starts a 5-second clip that begins 1 second "
            "earlier (a rolling buffer remembers the last 3 s)."
        ),
    )
    seg = ctx.segment
    if seg is None:
        return _no_clip(ctx, 5, "window", title, caption)
    bands = [
        {
            "start": seg.frame_start / ctx.fps,
            "end": seg.entry_frame / ctx.fps,
            "label": "pre-roll (from buffer)",
            "kind": "pre",
        },
        {
            "start": seg.entry_frame / ctx.fps,
            "end": seg.frame_end / ctx.fps,
            "label": "after arrival",
            "kind": "clip",
        },
    ]
    markers = [{"t": seg.entry_frame / ctx.fps, "label": f"ID {seg.track_id} first seen", "kind": "entry"}]
    blocks: list[dict[str, Any]] = []
    if ctx.fallback:
        blocks.append({"type": "text", "tone": "warn", "text": ctx.fallback})
    blocks += [
        {
            "type": "timeline",
            "title": "Whole video and the clip that is cut from it",
            "duration_s": ctx.n_frames / ctx.fps,
            "bands": bands,
            "markers": markers,
        },
        {
            "type": "facts",
            "rows": [
                [
                    "Clip",
                    f"{seg.t_start:.2f} s → {seg.t_end:.2f} s ({seg.frame_end - seg.frame_start} frames)",
                ],
                ["Settings", f"length {clip.get('length_s')} s, pre-roll {clip.get('pre_roll_s')} s"],
                [
                    "Tracked box present in",
                    f"{100 * seg.track_coverage:.0f} % of clip frames (saved as a sidecar file)",
                ],
                ["Flags", ", ".join(seg.flags) or "none"],
                [
                    "Arrivals in this video",
                    str(len(ctx.segments)) + (" (showing the first)" if len(ctx.segments) > 1 else ""),
                ],
            ],
        },
    ]
    if "short_pre_roll" in seg.flags:
        blocks.append(
            {
                "type": "text",
                "tone": "info",
                "text": "short_pre_roll: the person appeared less than "
                "1 s after the video started, so the buffer could not supply the full second before.",
            }
        )
    if "truncated" in seg.flags:
        blocks.append(
            {
                "type": "text",
                "tone": "info",
                "text": "truncated: the video ended before the 5 s were complete.",
            }
        )
    return _stage(5, "window", title, caption, blocks)


# ---------------------------------------------------------------------------------------------- 6
def _read(path: str, indices: list[int]) -> dict[int, np.ndarray]:
    return dict(iter_frames(path, indices))


def stage_crop(ctx: ClipContext) -> dict[str, Any]:
    title = "Crop on the patient, then 224 × 224"
    caption = (
        "The model needs a small square picture. Cropping around the person spends those pixels on "
        "the body; stretching the whole frame distorts it."
    )
    seg = ctx.segment
    if seg is None:
        return _no_clip(ctx, 6, "crop", title, caption)
    tcfg = ctx.preprocess_cfg["video"]["transform"]
    size, margin = int(tcfg["size"]), float(tcfg["crop_margin"])
    n, _ = video_info(seg.video_path)
    mid = n // 2
    frame = ctx.blur(_read(seg.video_path, [mid])[mid])
    boxes, hw, _ = load_clip_boxes(seg.boxes_path)
    try:
        ub: Any = union_box(boxes)
    except ValueError:
        ub = None
    disp = render.to_display(frame, ctx.width)
    s = render.display_scale(frame.shape[1], ctx.width)
    items = []
    if ub is not None:
        x0, y0, side = square_crop_window(ub, hw, margin)
        render.draw_box(disp, ub * s, (255, 64, 64), "person (whole clip)")
        render.draw_box(disp, np.array([x0, y0, x0 + side, y0 + side]) * s, render.CROP_RGB, "square crop")
    items.append(
        {
            "src": ctx.img("s06_frame.jpg", disp),
            "caption": f"middle frame of the clip ({frame.shape[1]} × {frame.shape[0]})",
        }
    )
    modes = [
        ("person_crop", "Person crop → 224²"),
        ("letterbox", "Letterbox → 224² (whole frame, padded)"),
        ("squash", "Plain stretched resize → 224² (distorted)"),
    ]
    for mode, lab in modes:
        if mode == "person_crop" and ub is None:
            continue
        out = resize_frames(frame[None], size, mode, box=ub, margin=margin, pad_value=int(tcfg["pad_value"]))[
            0
        ]
        items.append(
            {
                "src": ctx.img(f"s06_{mode}.jpg", render.to_display(out, 336)),
                "caption": lab,
                "highlight": mode == tcfg["resize_mode"],
            }
        )
    return _stage(
        6,
        "crop",
        title,
        caption,
        [
            {"type": "images", "items": items, "size": "m"},
            {
                "type": "facts",
                "rows": [
                    [
                        "Crop box",
                        "one square for the whole clip (union of the person's boxes + "
                        f"{int(100 * margin)} % margin), so movement stays visible as movement",
                    ],
                    [
                        "Current config",
                        f"resize_mode = {tcfg['resize_mode']} (highlighted); person_crop is the "
                        "intended mode once tracked boxes are used",
                    ],
                ],
            },
        ],
    )


# ---------------------------------------------------------------------------------------------- 7
def stage_sample(ctx: ClipContext) -> dict[str, Any]:
    title = "The 8 sampled frames"
    caption = (
        "The video model looks at 8 frames spread evenly over the 5 seconds, not all 150: enough to "
        "see movement, and what it was pretrained on."
    )
    seg = ctx.segment
    if seg is None:
        return _no_clip(ctx, 7, "sample", title, caption)
    scfg = ctx.preprocess_cfg["video"]["sampler"]
    n, _ = video_info(seg.video_path)
    idx = [int(i) for i in build_sampler(scfg)(n, seg.fps)]
    ctx.raw_video_frames = _read(seg.video_path, idx)
    items = []
    for k, i in enumerate(idx):
        f = ctx.raw_video_frames.get(i, ctx.raw_video_frames[max(ctx.raw_video_frames)])
        items.append(
            {
                "src": ctx.img(f"s07_{k}.jpg", render.to_display(ctx.blur(f), ctx.width // 2)),
                "caption": f"#{k + 1} · clip frame {i} · {i / seg.fps:.2f} s",
            }
        )
    markers = [{"t": i / seg.fps, "label": f"#{k + 1}", "kind": "sample"} for k, i in enumerate(idx)]
    return _stage(
        7,
        "sample",
        title,
        caption,
        [
            {
                "type": "timeline",
                "title": "Positions inside the 5 s clip",
                "duration_s": n / seg.fps,
                "bands": [{"start": 0, "end": n / seg.fps, "label": f"clip ({n} frames)", "kind": "clip"}],
                "markers": markers,
            },
            {"type": "images", "items": items, "size": "s"},
            {
                "type": "facts",
                "rows": [
                    [
                        "Sampler",
                        f"{scfg['name']}: centre frame of {scfg['num_frames']} equal "
                        "segments (same every time; training uses a random frame per "
                        "segment)",
                    ]
                ],
            },
        ],
    )


# ---------------------------------------------------------------------------------------------- 8
def stage_pose(ctx: ClipContext) -> dict[str, Any]:
    title = "Pose skeleton (17 keypoints)"
    caption = (
        "A second network finds 17 body points (nose, shoulders, hips, knees, ankles …) on 15 frames "
        "per second and follows the same person through the clip."
    )
    seg = ctx.segment
    if seg is None:
        return _no_clip(ctx, 8, "pose", title, caption)
    prep = ctx.engine.prepare(seg)
    ctx.prepared = prep
    pose: PoseSequence = prep.pose
    p_idx = [int(i) for i in prep.meta["pose_frame_indices"]]
    pick = _even(list(range(len(p_idx))), 8)
    frames = _read(seg.video_path, [p_idx[k] for k in pick])
    items = []
    for k in pick:
        j = p_idx[k]
        if j not in frames:
            continue
        img = render.to_display(ctx.blur(frames[j]), ctx.width // 2)
        h, w = img.shape[:2]
        if pose.detected[k]:
            kp = pose.keypoints[k].copy()
            kp[:, 0] *= w
            kp[:, 1] *= h
            render.draw_skeleton(img, kp)
            sc = w / pose.frame_hw[1]
            render.draw_box(img, pose.boxes[k] * sc, (0, 255, 128))
        else:
            render.label(img, "no pose for the tracked person", (6, 24), (255, 160, 0))
        items.append(
            {"src": ctx.img(f"s08_{k:03d}.jpg", img), "caption": f"clip frame {j} · {j / seg.fps:.2f} s"}
        )
    flags = prep.meta.get("flags", [])
    sel = ctx.engine.cfg.selection.get("strategy", "?")
    how = (
        "fallback: longest track in the clip (no usable tracked box)"
        if "no_target_box" in flags
        else f"{sel}: the person whose box overlaps the tracker's box for this arrival"
    )
    be = ctx.engine.backend.describe()
    return _stage(
        8,
        "pose",
        title,
        caption,
        [
            {"type": "images", "items": items, "size": "s"},
            {
                "type": "facts",
                "rows": [
                    [
                        "Pose model",
                        "YOLOv8n-pose"
                        if be.get("backend") == "yolo"
                        else f"{be.get('backend')} (synthetic scenes only)",
                    ],
                    ["Pose frames", f"{len(p_idx)} at {prep.meta.get('pose_rate_hz') or 0:.1f} per second"],
                    [
                        "Person found in",
                        f"{100 * prep.meta.get('pose_detected_frac', 0):.0f} % of pose frames",
                    ],
                    ["Which person", how],
                    ["Flags", ", ".join(flags) or "none"],
                ],
            },
        ],
    )


# ---------------------------------------------------------------------------------------------- 9
def stage_features(ctx: ClipContext) -> dict[str, Any]:
    title = "Body-normalised skeleton and movement features"
    caption = (
        "The skeleton is moved so the hips sit at the centre and scaled by torso length, so a person "
        "near or far from the camera looks the same; then lean, speed, sway and step rhythm are measured."
    )
    seg, prep = ctx.segment, ctx.prepared
    if seg is None or prep is None:
        return _no_clip(ctx, 9, "features", title, caption)
    fcfg = ctx.engine.cfg.features
    rate = float(prep.meta.get("pose_rate_hz") or 15.0)
    sf = sequence_features(prep.pose, rate, min_conf=float(fcfg["min_conf"]), max_gap=int(fcfg["max_gap"]))
    norm = np.asarray(sf["normalized"])  # (T, 17, 3), hip-centred, torso units
    clipf = sf["clip"]
    T = len(norm)
    t = [round(k / rate, 3) for k in range(T)]
    vis = norm[..., 2] > 0
    sho = np.where((vis[:, 5] & vis[:, 6])[:, None], (norm[:, 5, :2] + norm[:, 6, :2]) / 2, np.nan)
    ank = np.where(vis[:, 15] & vis[:, 16], norm[:, 15, 0] - norm[:, 16, 0], np.nan)
    px = prep.pose.keypoints_px()
    v_px = visible(px, float(fcfg["min_conf"]))
    hip_x = np.where(
        v_px[:, 11] & v_px[:, 12], (px[:, 11, 0] + px[:, 12, 0]) / 2 / float(sf["scale_px"]), np.nan
    )
    hip_x = hip_x - np.nanmean(hip_x) if np.isfinite(hip_x).any() else hip_x
    tiles = [
        {
            "label": "Lean",
            "value": _fmt(clipf["trunk_angle_mean"], 1, "°"),
            "help": "average angle of the trunk from vertical (0° = upright, 90° = lying)",
        },
        {
            "label": "Speed",
            "value": _fmt(clipf["speed"], 2),
            "unit": "torso lengths / s",
            "help": "median speed of the hips",
        },
        {
            "label": "Sway",
            "value": _fmt(clipf["sway"], 3),
            "unit": "torso lengths",
            "help": "side-to-side wobble of the hips around their path",
        },
        {
            "label": "Cadence",
            "value": _fmt(clipf["cadence_hz"], 2),
            "unit": "Hz",
            "help": "step rhythm: main frequency of the ankles moving apart and together",
        },
    ]
    skel = [[[round(float(x), 3), round(float(y), 3), int(c > 0)] for x, y, c in fr] for fr in norm]
    return _stage(
        9,
        "features",
        title,
        caption,
        [
            {
                "type": "skeleton",
                "fps": rate,
                "frames": skel,
                "edges": render.SKELETON,
                "note": "hip-centred, scaled by the median torso length "
                f"({float(sf['scale_px']):.0f} px in this clip)",
            },
            {"type": "tiles", "items": tiles},
            {
                "type": "line",
                "title": "Lean: shoulder centre relative to the hips",
                "xlabel": "time (s)",
                "ylabel": "torso lengths",
                "series": [
                    {"name": "sideways (x)", "x": t, "y": sho[:, 0].tolist()},
                    {"name": "up (−y)", "x": t, "y": (-sho[:, 1]).tolist()},
                ],
            },
            {
                "type": "line",
                "title": "Speed and sway come from the hip path",
                "xlabel": "time (s)",
                "ylabel": "torso lengths",
                "series": [{"name": "hip x position", "x": t, "y": hip_x.tolist()}],
            },
            {
                "type": "line",
                "title": "Cadence comes from the left − right ankle distance",
                "xlabel": "time (s)",
                "ylabel": "torso lengths",
                "series": [{"name": "ankle separation", "x": t, "y": ank.tolist()}],
            },
            {
                "type": "table",
                "columns": ["All 13 clip features", "value"],
                "rows": [[k, _fmt(clipf[k], 3)] for k in CLIP_FEATURE_NAMES],
            },
        ],
    )


# ---------------------------------------------------------------------------------------------- 10
def _stats(x: np.ndarray) -> str:
    return f"min {float(x.min()):.3f}, max {float(x.max()):.3f}, mean {float(x.mean()):.3f}"


def stage_inputs(ctx: ClipContext) -> dict[str, Any]:
    title = "Model inputs and the suggestion"
    caption = (
        "Everything becomes arrays of numbers of a fixed shape; the demo model turns its input into a "
        "GREEN / YELLOW / RED suggestion that a nurse must confirm."
    )
    seg, prep = ctx.segment, ctx.prepared
    if seg is None or prep is None:
        return _no_clip(ctx, 10, "inputs", title, caption)
    tcfg = ctx.preprocess_cfg["video"]["transform"]
    vp = build_video_preprocessor(tcfg)
    idx = sorted(ctx.raw_video_frames)
    raw = np.stack([ctx.raw_video_frames[i] for i in idx])
    x = vp(raw)  # the real transform on the unblurred frames: what a video model would receive
    shown = vp.to_uint8(vp(np.stack([ctx.blur(f) for f in raw])))
    items = [
        {"src": ctx.img(f"s10_v{k}.jpg", render.to_display(f, 224)), "caption": f"x[{k}]"}
        for k, f in enumerate(shown)
    ]
    pmi = PoseModelInput(**ctx.pose_input_cfg)
    p = pmi(prep.pose.keypoints_px())
    padded = int((p[..., 2].sum(1) == 0).sum())
    feats = list(ctx.bundle.model_cfg.get("features", []))
    row = prep.features.iloc[0]
    pred = ctx.engine.predict(seg)
    cal = ctx.bundle.calibration
    tensors = [
        {
            "name": "Video tensor (for a video model such as TimeSformer)",
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "layout": "frames × colour channels × height × width",
            "detail": f"pixels / 255 then (x − mean) / std with preset '{tcfg['norm_preset']}' "
            f"(mean {vp.mean.tolist()}, std {vp.std.tolist()}); {_stats(x)}. Resize: {tcfg['resize_mode']}. "
            "A pretrained backbone replaces mean/std with its checkpoint's own values.",
        },
        {
            "name": "Pose tensor (for the pose network)",
            "shape": list(p.shape),
            "dtype": str(p.dtype),
            "layout": "pose frames × 17 keypoints × (x, y, confidence)",
            "detail": f"hip-centred, torso-scaled; always {p.shape[0]} frames (5 s at 15 per second), cut or "
            f"zero-padded, never resampled (speed matters). This clip gave {len(prep.pose)} pose frames at "
            f"{float(prep.meta.get('pose_rate_hz') or 0):.0f} per second; {padded} rows are zeros "
            "(padding or no detection).",
        },
        {
            "name": "Feature row (what THIS demo model actually uses)",
            "shape": [1, len(feats)],
            "dtype": "float64",
            "layout": ", ".join(feats),
            "detail": "; ".join(f"{k} = {_fmt(float(row[k]), 3)}" for k in feats),
        },
    ]
    return _stage(
        10,
        "inputs",
        title,
        caption,
        [
            {"type": "tensors", "items": tensors},
            {
                "type": "images",
                "items": items,
                "size": "xs",
                "title": "The video tensor turned back into pictures",
            },
            {
                "type": "probs",
                "classes": list(CLASS_NAMES),
                "values": [float(v) for v in pred.calibrated_probs],
                "tau": float(cal.tau),
                "suggested": pred.meta["suggested"],
                "alert": bool(pred.alert),
            },
            {
                "type": "facts",
                "rows": [
                    [
                        "Demo model",
                        "synthetic posture model (logistic regression on trunk angle and lying share). "
                        "It reacts "
                        "to posture only and was trained on synthetic data.",
                    ],
                    [
                        "Decision rule",
                        f"RED if calibrated P(RED) ≥ τ = {cal.tau:.2f}, otherwise the larger of GREEN / "
                        f"YELLOW (temperature T = {cal.temperature:.2f}, fitted on synthetic "
                        "validation data)",
                    ],
                    ["Flags", ", ".join(pred.meta.get("flags", [])) or "none"],
                ],
            },
            {
                "type": "text",
                "tone": "warn",
                "text": "A suggestion for a nurse to confirm, not a diagnosis. These are "
                "this clip's probabilities only, from a synthetic demo model; they say nothing about "
                "how accurate the "
                "system is.",
            },
        ],
    )


STAGES = [
    stage_raw,
    stage_motion,
    stage_detect,
    stage_track,
    stage_window,
    stage_crop,
    stage_sample,
    stage_pose,
    stage_features,
    stage_inputs,
]
__all__ = ["COCO_KEYPOINTS", "STAGES", "ClipContext", "clean"]
