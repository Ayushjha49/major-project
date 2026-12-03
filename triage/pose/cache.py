"""Run pose extraction over a manifest once and cache the results with full provenance.

Layout::

    <root>/pose_cache/<tag>/extraction.json      backend + weights SHA-256 + selection + sampler + versions
    <root>/pose_cache/<tag>/<clip_id>.npz        keypoints (T,17,3), boxes, box_conf, frame_idx, fps, frame_hw

``tag`` = backend name + hash of the extraction settings. Changing the model, thresholds,
selection or sampling therefore gives a new folder instead of silently mixing caches. The
manifest returned has ``pose_path`` pointing into the cache.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from triage.core.logging import get_logger
from triage.core.types import PoseSequence
from triage.data.video_io import iter_frames, video_info
from triage.pose.base import PoseBackend
from triage.pose.select import select_subject

log = get_logger(__name__)
Sampler = Callable[[int, float | None], np.ndarray]


def cache_tag(backend_desc: dict[str, Any], selection: dict[str, Any], sampler_desc: dict[str, Any]) -> str:
    key = {k: v for k, v in backend_desc.items() if k not in {"device"}}  # device does not define the result
    blob = json.dumps(
        {"backend": key, "selection": selection, "sampler": sampler_desc}, sort_keys=True, default=str
    )
    return f"{backend_desc.get('backend', 'pose')}-{hashlib.sha256(blob.encode()).hexdigest()[:10]}"


def extract_clip(
    path: Path,
    backend: PoseBackend,
    sampler: Sampler | None,
    selection: dict[str, Any],
    fps: float | None = None,
) -> tuple[PoseSequence, np.ndarray, float | None]:
    n, header_fps = video_info(path)
    fps = fps or (header_fps or None)
    indices = np.arange(n) if sampler is None else np.asarray(sampler(n, fps))
    by_index: dict[int, list] = {}
    batch: list[np.ndarray] = []
    batch_idx: list[int] = []
    bsize = int(getattr(backend, "batch", 16))
    frame_hw: tuple[int, int] | None = None

    def flush() -> None:
        for j, d in zip(batch_idx, backend.detect(np.stack(batch)), strict=True):
            by_index[j] = d
        batch.clear()
        batch_idx.clear()

    for j, frame in iter_frames(path, indices.tolist()):  # decodes each needed frame once
        frame_hw = (int(frame.shape[0]), int(frame.shape[1]))
        batch.append(frame)
        batch_idx.append(j)
        if len(batch) == bsize:
            flush()
    if batch:
        flush()
    if frame_hw is None:
        raise OSError(f"no frames decoded from {path}")
    # back to the sampler's order (it may repeat indices on short clips); undecodable → no detection
    dets = [by_index.get(int(j), []) for j in indices]
    seq = select_subject(dets, frame_hw, **selection)
    return seq, indices, fps


def save_pose(path: Path, seq: PoseSequence, frame_idx: np.ndarray, fps: float | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        keypoints=seq.keypoints,
        boxes=seq.boxes,
        box_conf=seq.box_conf,
        frame_idx=np.asarray(frame_idx, np.int32),
        fps=np.float32(fps or 0.0),
        frame_hw=np.asarray(seq.frame_hw, np.int32),
    )


def load_pose_sequence(path: Path | str) -> tuple[PoseSequence, np.ndarray, float | None]:
    z = np.load(path)
    H, W = (int(v) for v in z["frame_hw"])
    seq = PoseSequence(z["keypoints"], z["boxes"], z["box_conf"], (H, W))
    fps = float(z["fps"]) or None
    return seq, z["frame_idx"], fps


def extract_manifest(
    manifest: pd.DataFrame,
    root: Path | str,
    backend: PoseBackend,
    *,
    sampler: Sampler | None,
    sampler_desc: dict[str, Any],
    selection: dict[str, Any],
    overwrite: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract (or reuse) poses for every clip with a video. Returns (manifest, summary)."""
    root = Path(root)
    desc = backend.describe()
    tag = cache_tag(desc, selection, sampler_desc)
    cache_dir = root / "pose_cache" / tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "extraction.json"
    meta = {"tag": tag, "backend": desc, "selection": selection, "sampler": sampler_desc}
    if meta_path.is_file():
        old = json.loads(meta_path.read_text())
        if {k: old.get(k) for k in meta} != json.loads(json.dumps(meta, default=str)):
            raise RuntimeError(f"cache {cache_dir} was written with different settings")
    else:
        meta_path.write_text(
            json.dumps(
                {**meta, "created": datetime.now().isoformat(timespec="seconds")}, indent=2, default=str
            )
        )
    out = manifest.copy()
    summary: dict[str, Any] = {
        "tag": tag,
        "cache_dir": str(cache_dir),
        "extracted": 0,
        "reused": 0,
        "failed": [],
        "detected_frac": [],
    }
    for i, row in out.iterrows():
        if pd.isna(row.get("video_path")):
            continue
        target = cache_dir / f"{row['clip_id']}.npz"
        rel = str(target.relative_to(root))
        if target.is_file() and not overwrite:
            summary["reused"] += 1
            out.at[i, "pose_path"] = rel
            continue
        try:
            fps = float(row["fps"]) if "fps" in row and pd.notna(row["fps"]) else None
            seq, idx, fps = extract_clip(root / str(row["video_path"]), backend, sampler, selection, fps)
        except (OSError, ValueError) as e:
            log.warning("pose extraction failed for %s: %s", row["clip_id"], e)
            summary["failed"].append(str(row["clip_id"]))
            continue
        save_pose(target, seq, idx, fps)
        out.at[i, "pose_path"] = rel
        summary["extracted"] += 1
        summary["detected_frac"].append(float(seq.detected.mean()))
    return out, summary
