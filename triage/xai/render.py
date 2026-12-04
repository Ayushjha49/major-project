"""Explanation figures (PNG). Style, colours and watermark come from ``triage.evaluation.plots``.

* heatmaps use one sequential hue (blue) over a greyscale frame. A rainbow map (jet) would invent
  boundaries where the values are smooth, and red would be confused with the RED class;
* signed attributions use the diverging blue ↔ red pair around grey, and always carry a legend
  saying which side raises p(target);
* each quantity has its own panel and axis (logits and probabilities are never on one axis).

Privacy (ADR-038): sheets are exported images. Frames of non-synthetic data are obscured unless
``show_frames=True`` is passed explicitly; the heatmaps are unchanged, and the sheet says so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from triage.core.types import CLASS_NAMES, COCO_KEYPOINTS, Explanation
from triage.evaluation.plots import GRID, SEQ_BLUE, SERIES, TEXT2, _save, plt
from triage.preprocess.privacy import obscure_region

POS, NEG = "#2370cd", "#ec4647"  # diverging pair: raises / lowers p(target)
MAX_FRAMES = 8
LABELS = {
    "gradcam": "Grad-CAM (class-specific)",
    "grad_rollout": "Gradient-weighted attention (class-specific)",
    "rollout": "Attention rollout (class-agnostic)",
}


def overlay(frame: np.ndarray, heat: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """uint8 (H, W, 3) frame + [0, 1] map (H, W) → uint8 frame: greyscale image, blue where hot."""
    if frame.shape[:2] != heat.shape:
        raise ValueError(f"frame {frame.shape[:2]} and map {heat.shape} differ in size")
    gray = frame.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    gray = np.repeat(gray[..., None], 3, axis=2) / 255.0
    col = SEQ_BLUE(np.clip(heat, 0, 1))[..., :3]
    w = alpha * np.clip(heat, 0, 1)[..., None]
    return np.clip(((1 - w) * gray + w * col) * 255, 0, 255).astype(np.uint8)


def obscure(frames: np.ndarray) -> np.ndarray:
    return np.stack([obscure_region(f, (0, 0, f.shape[1], f.shape[0])) for f in frames])


def _pick(T: int) -> np.ndarray:
    return np.unique(np.linspace(0, T - 1, min(T, MAX_FRAMES)).round().astype(int))


def _row_label(e: Explanation, method: str) -> str:
    """Row label, with the scaling a reader needs to judge the map's contrast."""
    meta = e.meta.get(method, {})
    label = LABELS.get(method, method).replace(" (", "\n(")
    if "max_over_min" in meta:
        label += f"\nmin–max scaled, max/min {meta['max_over_min']:.2f}"
        if "warning" in meta:
            label += "\nNEARLY FLAT: pattern is noise"
    elif "raw_max" in meta and meta["raw_max"] == 0:
        label += "\nempty: no positive evidence"
    return label


def _signed_bars(ax: plt.Axes, values: np.ndarray, title: str, unit: str) -> None:
    y = np.arange(len(values))
    ax.barh(y, values, color=[POS if v >= 0 else NEG for v in values], height=0.7)
    ax.set_yticks(y, [k.replace("_", " ") for k in COCO_KEYPOINTS], fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_title(title)
    ax.set_xlabel(unit)


def render_sheet(
    e: Explanation,
    frames: np.ndarray | None,
    path: Path,
    *,
    watermark: str | None,
    label: str | None = None,
    tau: float | None = None,
    show_frames: bool = True,
) -> Path:
    """One clip: frames, one row per video map, then pose and modality panels (when present).
    ``frames`` are the model-input frames, uint8 (T, H, W, 3)."""
    maps = list(e.video_maps)
    has_pose = e.pose_keypoint_attr is not None or bool(e.pose_joint_attr)
    n_img_rows = (1 + len(maps)) if frames is not None else 0
    cols = len(_pick(len(frames))) if frames is not None else 4
    width = max(1.6 * cols, 9.0)
    img_h = min(width / cols, 2.0) * 0.92  # square frames: row height follows column width
    heights = [img_h] * n_img_rows + ([3.0, 2.4] if has_pose else [2.4])
    gaps = [0.25] * max(n_img_rows - 1, 0) + [0.9] * (len(heights) - max(n_img_rows - 1, 0))
    fig_h = sum(heights) + sum(gaps) + 1.4
    fig = plt.figure(figsize=(width, fig_h))
    # one grid row per panel row, with a spacer row between them (its height is the gap)
    ratios: list[float] = []
    for h, g in zip(heights, gaps, strict=True):
        ratios += [h, g]
    gs_all = fig.add_gridspec(len(ratios) - 1, 1, height_ratios=ratios[:-1], hspace=0.0,
                              top=1 - 0.85 / fig_h, bottom=0.55 / fig_h)  # fmt: skip
    gs = [gs_all[2 * i] for i in range(len(heights))]

    if frames is not None:
        idx = _pick(len(frames))
        shown = frames if show_frames else obscure(frames)
        rows = [("input frames" + ("" if show_frames else " (obscured)"), shown[idx])]
        rows += [
            (_row_label(e, m), np.stack([overlay(shown[t], e.video_maps[m][t]) for t in idx])) for m in maps
        ]
        for r, (name, imgs) in enumerate(rows):
            sub = gs[r].subgridspec(1, cols, wspace=0.04)
            for c, img in enumerate(imgs):
                ax = fig.add_subplot(sub[c])
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if c == 0:
                    ax.set_ylabel(name, fontsize=7, rotation=0, ha="right", va="center")
                if r == 0:
                    ax.set_title(f"frame {idx[c]}", fontsize=7)

    r = n_img_rows
    if has_pose:
        top = gs[r].subgridspec(1, 3, wspace=0.55)
        if "ig" in e.pose_joint_attr:
            _signed_bars(fig.add_subplot(top[0]), e.pose_joint_attr["ig"], "Pose: integrated gradients",
                         "logit contribution")  # fmt: skip
        if "occlusion" in e.pose_joint_attr:
            _signed_bars(fig.add_subplot(top[1]), e.pose_joint_attr["occlusion"], "Pose: joint removed",
                         "drop in p(target)")  # fmt: skip
        if e.modality:
            ax = fig.add_subplot(top[2])
            names, vals = list(e.modality), list(e.modality.values())
            ax.bar(names, vals, color=[POS if v >= 0 else NEG for v in vals], width=0.6)
            ax.axhline(0, color=TEXT2, lw=1)
            ax.set_title("Input stream removed")
            ax.set_ylabel("drop in p(target)")
        r += 1
    bottom = gs[r].subgridspec(1, 2, wspace=0.3)
    ax = fig.add_subplot(bottom[0])
    for k, (m, share) in enumerate(e.frame_importance.items()):
        ax.plot(
            np.arange(len(share)), share, color=SERIES[k], marker="o", ms=4, label=LABELS.get(str(m), str(m))
        )
    ax.set_title("Video: share of the map per frame")
    ax.set_xlabel("model frame")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if e.frame_importance:
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    if e.pose_frame_attr is not None:
        ax = fig.add_subplot(bottom[1])
        pf = e.pose_frame_attr
        ax.bar(np.arange(len(pf)), pf, color=[POS if v >= 0 else NEG for v in pf], width=1.0)
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_title("Pose: integrated gradients per frame")
        ax.set_xlabel("pose frame")
        ax.set_ylabel("logit contribution")

    p = e.probs
    head = (
        f"{e.clip_id}   label {label or 'unknown'}   calibrated p: GREEN {p[0]:.2f} · YELLOW {p[1]:.2f} · "
        f"RED {p[2]:.2f}"
        + (f"   τ {tau:.3f} → {'ALERT' if p[2] >= tau else 'no alert'}" if tau is not None else "")
    )
    subtitle = (
        f"explaining {CLASS_NAMES[e.target]}. Blue = raises p({CLASS_NAMES[e.target]}), red = lowers it."
    )
    if not show_frames:
        subtitle += " Frames obscured for privacy; maps computed on the real frames."
    fig.suptitle(head + "\n" + subtitle, fontsize=9, y=0.995)
    return _save(fig, path, watermark)


def render_sanity(df: pd.DataFrame, path: Path, watermark: str | None) -> Path:
    """Mean Spearman correlation with the original map per randomisation stage and method."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    agg = df.groupby(["method", "stage"], sort=False)["spearman"].mean().reset_index()
    stages = list(dict.fromkeys(df["stage"]))
    for k, (m, g) in enumerate(agg.groupby("method", sort=False)):
        g = g.set_index("stage").reindex(stages)
        ax.plot(
            range(len(stages)),
            g["spearman"],
            color=SERIES[k],
            marker="o",
            ms=5,
            label=LABELS.get(str(m), str(m)),
        )
    ax.set_xticks(range(len(stages)), stages, rotation=20, ha="right", fontsize=7)
    ax.set_ylim(-1.05, 1.05)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_ylabel("Spearman ρ with original map")
    ax.set_title("Sanity check: weights randomised from the top down (Adebayo et al. 2018)")
    ax.legend(fontsize=7)
    return _save(fig, path, watermark)


def render_permutation(df: pd.DataFrame, path: Path, watermark: str | None, top: int = 15) -> Path:
    d = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(d) + 1.2))
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color=SERIES[0], height=0.6,
            error_kw={"ecolor": TEXT2, "lw": 1})  # fmt: skip
    ax.axvline(0, color=TEXT2, lw=1)
    metric = str(df["metric"].iloc[0]) if len(df) else ""
    ax.set_xlabel(f"drop in {metric.replace('_', ' ').upper()} when shuffled (mean ± sd)")
    ax.set_title("Permutation importance of pose features")
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, path, watermark)
