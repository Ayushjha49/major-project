"""Mock-ED source: campus recordings of students acting ED arrivals, annotated in CVAT (M13).

**Not research data** (ADR-004). It exists to run the real pipeline (segmentation, pose, the
TimeSformer phases on the lab GPU, latency, alert burden) on footage that looks like an entrance camera
before any PAHS data exists. Labels are the *scripted* acuity, not a clinical outcome.

Raw layout (all under ``data/mock_ed/raw/``; docs/sops/mock_ed_annotation.md):

    recordings.csv          one row per recording: recording, annotations, camera, start_time
    recordings/<file>.mp4   the camera recordings
    cvat/<file>.xml         one "CVAT for video 1.1" export per recording

Each annotated ``patient`` track becomes one clip of ``clip_s`` seconds starting ``pre_roll_s`` before
the track's first visible frame: the same window as the live segmenter (ADR-042), so training clips
and live clips are cut alike. Each clip gets the segmenter's box sidecar ``<clip_id>.boxes.npz``, with
the *annotated* box per frame, for pose subject selection (ADR-018).

``patient_id`` is the scripted ``encounter_id``. The ``actor_id`` is kept in the import table only;
an actor who plays several encounters can end up in more than one split (appearance leakage, ADR-055).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from triage.core.logging import get_logger
from triage.core.types import CLASS_NAMES, DataSource
from triage.data.cvat import CvatError, CvatTask, parse_cvat_video
from triage.data.schema import VALID_ACTIVITY
from triage.data.sources import SOURCES

log = get_logger(__name__)

PATIENT_LABEL = "patient"
REQUIRED_ATTRS = ("encounter_id", "actor_id", "acuity", "activity")
RECORDING_COLUMNS = ("recording", "annotations", "camera", "start_time")


@dataclass
class ImportReport:
    """One row per annotated patient track, plus the problems found. Errors block the build."""

    tracks: pd.DataFrame
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def read_recordings(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in RECORDING_COLUMNS[:2] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} (need {list(RECORDING_COLUMNS)})")
    for c in RECORDING_COLUMNS[2:]:
        if c not in df.columns:
            df[c] = ""
    if df["recording"].duplicated().any():
        raise ValueError(f"{path}: a recording is listed twice")
    return df


def _check_inside(path: Path, base: Path, what: str) -> None:
    """Raw inputs must come from this source's own folder: never from another source tree (PROJECT_RULES.md)."""
    try:
        path.resolve().relative_to(base.resolve())
    except ValueError as e:
        raise ValueError(f"{what} {path} is outside the mock_ed data folder {base}") from e


def import_annotations(
    recordings_csv: Path | str,
    recordings_dir: Path | str,
    cvat_dir: Path | str,
    *,
    label: str = PATIENT_LABEL,
) -> ImportReport:
    """Parse and check every CVAT export against its recording. Does not write anything."""
    from triage.data.video_io import video_info

    recs = read_recordings(recordings_csv)
    rows: list[dict[str, Any]] = []
    rep = ImportReport(pd.DataFrame())
    for r in recs.itertuples(index=False):
        video = Path(recordings_dir) / str(r.recording)
        xml = Path(cvat_dir) / str(r.annotations)
        where = f"{r.recording}"
        if not video.is_file():
            rep.errors.append(f"{where}: recording not found ({video})")
            continue
        try:
            task = parse_cvat_video(xml, immutable=REQUIRED_ATTRS)
        except (CvatError, OSError) as e:
            rep.errors.append(f"{where}: {e}")
            continue
        n_frames, fps = video_info(video)
        hw = _frame_hw(video)
        if fps <= 0:
            rep.errors.append(f"{where}: the video reports no frame rate")
            continue
        if task.size != n_frames:
            rep.errors.append(
                f"{where}: CVAT task has {task.size} frames but the video has {n_frames}; the frame numbers "
                "cannot be trusted (was the task made from this file, step 1, from frame 0?)"
            )
            continue
        if task.frame_hw is not None and task.frame_hw != hw:
            rep.errors.append(f"{where}: CVAT frame size {task.frame_hw} ≠ video {hw}")
            continue
        rows += _track_rows(task, r, n_frames, fps, hw, label, rep)
    tracks = pd.DataFrame(rows)
    if not tracks.empty:
        _cross_checks(tracks, rep)
    rep.tracks = tracks
    return rep


def _frame_hw(video: Path) -> tuple[int, int]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    finally:
        cap.release()


def _track_rows(
    task: CvatTask, r: Any, n_frames: int, fps: float, hw: tuple[int, int], label: str, rep: ImportReport
) -> list[dict[str, Any]]:
    rows = []
    others = [t for t in task.tracks if t.label != label]
    if others:
        rep.warnings.append(f"{r.recording}: {len(others)} tracks with other labels ignored")
    for t in task.tracks:
        if t.label != label:
            continue
        where = f"{r.recording} track {t.track_id}"
        missing = [a for a in REQUIRED_ATTRS if not t.attributes.get(a)]
        if missing:
            rep.errors.append(f"{where}: missing attributes {missing}")
            continue
        acuity = t.attributes["acuity"].strip().upper()
        if acuity not in CLASS_NAMES:
            rep.errors.append(f"{where}: acuity {t.attributes['acuity']!r} not in {list(CLASS_NAMES)}")
            continue
        activity = t.attributes["activity"].strip().lower()
        if activity not in VALID_ACTIVITY:
            rep.warnings.append(f"{where}: activity {activity!r} is not a known tag")
        first, last = t.first_frame, t.last_frame
        if first is None or last is None:
            rep.errors.append(f"{where}: no visible box")
            continue
        if first == 0:
            rep.warnings.append(f"{where}: visible from frame 0, so the entry was not recorded")
        rows.append(
            {
                "recording": str(r.recording),
                "annotations": str(r.annotations),
                "camera": str(r.camera) or None,
                "start_time": str(r.start_time) or None,
                "track_id": t.track_id,
                "encounter_id": t.attributes["encounter_id"].strip(),
                "actor_id": t.attributes["actor_id"].strip(),
                "acuity": acuity,
                "activity": activity,
                "first_frame": first,
                "last_frame": last,
                "n_frames": n_frames,
                "fps": fps,
                "frame_h": hw[0],
                "frame_w": hw[1],
            }
        )
    return rows


def _cross_checks(tracks: pd.DataFrame, rep: ImportReport) -> None:
    labels = tracks.groupby("encounter_id")["acuity"].nunique()
    for enc in labels[labels > 1].index:
        rep.errors.append(f"encounter {enc}: tracks disagree on acuity")
    dup = tracks.duplicated(["recording", "encounter_id"], keep=False)
    if dup.any():
        encs = sorted(tracks.loc[dup, "encounter_id"].unique())
        rep.warnings.append(f"encounters with several tracks in one recording (re-entry?): {encs[:5]}")
    per_actor = tracks.groupby("actor_id")["encounter_id"].nunique()
    multi = per_actor[per_actor > 1]
    if len(multi):
        rep.warnings.append(
            f"{len(multi)} actors play several encounters ({multi.index[:5].tolist()}); the split groups by "
            "encounter, so an actor's appearance can occur in more than one split (ADR-055)"
        )


def clip_window(first: int, n_frames: int, fps: float, clip_s: float, pre_roll_s: float) -> tuple[int, int]:
    """[start, end) frame window: ``pre_roll_s`` before the first visible frame, ``clip_s`` long, cut at
    the end of the recording. Same rule as the live segmenter's clip recorder (ADR-042)."""
    start = max(0, first - round(pre_roll_s * fps))
    end = min(n_frames, start + round(clip_s * fps))
    return start, end


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@SOURCES.register("mock_ed")
def build_manifest(
    root: str | Path,
    *,
    recordings_csv: str | Path,
    recordings_dir: str | Path,
    cvat_dir: str | Path,
    clip_s: float = 5.0,
    pre_roll_s: float = 1.0,
    min_clip_s: float = 2.0,
    label: str = PATIENT_LABEL,
    source_base: str | Path | None = None,
) -> pd.DataFrame:
    """Cut one clip per annotated patient track into ``root/clips/`` and return the manifest (no split).

    ``source_base`` is the mock_ed data folder that every input and output must be inside (default:
    ``root``'s parent, i.e. ``data/mock_ed`` for ``data/mock_ed/processed``)."""
    from triage.data.video_io import Mp4Writer, iter_frames

    root = Path(root)
    base = Path(source_base) if source_base is not None else root.parent
    recordings_csv, recordings_dir, cvat_dir = Path(recordings_csv), Path(recordings_dir), Path(cvat_dir)
    for p, what in ((root, "root"), (recordings_csv, "recordings_csv"), (recordings_dir, "recordings_dir"),
                    (cvat_dir, "cvat_dir")):  # fmt: skip
        _check_inside(p, base, what)

    rep = import_annotations(recordings_csv, recordings_dir, cvat_dir, label=label)
    for warning in rep.warnings:
        log.warning(warning)
    if not rep.ok:
        raise ValueError("CVAT import failed:\n  - " + "\n  - ".join(rep.errors))
    if rep.tracks.empty:
        raise ValueError("no annotated patient tracks found")

    clips_dir = root / "clips"
    rows: list[dict[str, Any]] = []
    for recording, grp in rep.tracks.groupby("recording", sort=True):
        video = recordings_dir / str(recording)
        xml = cvat_dir / str(grp["annotations"].iloc[0])
        task = parse_cvat_video(xml, immutable=REQUIRED_ATTRS)
        by_id = {t.track_id: t for t in task.tracks}
        n_frames, fps = int(grp["n_frames"].iloc[0]), float(grp["fps"].iloc[0])
        hw = (int(grp["frame_h"].iloc[0]), int(grp["frame_w"].iloc[0]))
        jobs: list[tuple[str, int, int, np.ndarray, dict[str, Any]]] = []
        for t in ({str(k): v for k, v in r.items()} for r in grp.to_dict("records")):
            tid = int(t["track_id"])
            start, end = clip_window(int(t["first_frame"]), n_frames, fps, clip_s, pre_roll_s)
            if (end - start) / fps < min_clip_s:
                log.warning("%s track %s: only %.1f s left in the recording; skipped", recording, tid,
                            (end - start) / fps)  # fmt: skip
                continue
            clip_id = f"{Path(str(recording)).stem}_t{tid:03d}"
            jobs.append((clip_id, start, end, by_id[tid].boxes_array(n_frames)[start:end], t))
        if not jobs:
            continue
        # One decoding pass per recording; overlapping clips share frames; one frame in memory.
        writers = {j[0]: Mp4Writer(clips_dir / f"{j[0]}.mp4", fps, hw) for j in jobs}
        wanted = sorted({i for _, s, e, _, _ in jobs for i in range(s, e)})
        try:
            for i, frame in iter_frames(video, wanted):
                for clip_id, s, e, _, _ in jobs:
                    if s <= i < e:
                        writers[clip_id].write(frame)
        finally:
            for writer in writers.values():
                writer.close()
        for clip_id, s, e, boxes, t in jobs:
            if writers[clip_id].count != e - s:
                raise OSError(f"{clip_id}: wrote {writers[clip_id].count} of {e - s} frames from {video}")
            np.savez_compressed(
                clips_dir / f"{clip_id}.boxes.npz",
                boxes=boxes.astype(np.float32),
                frame_indices=np.arange(s, e),
                frame_hw=np.asarray(hw),
                track_id=np.asarray(int(t["track_id"])),
                fps=np.asarray(fps),
            )
            arrival = None
            if isinstance(t["start_time"], str) and t["start_time"]:
                arrival = pd.Timestamp(t["start_time"]) + timedelta(seconds=int(t["first_frame"]) / fps)
            rows.append(
                {
                    "clip_id": clip_id,
                    "patient_id": t["encounter_id"],
                    "source": DataSource.MOCK_ED.value,
                    "video_path": f"clips/{clip_id}.mp4",
                    "t_start": s / fps,
                    "t_end": e / fps,
                    "fps": fps,
                    "camera": t["camera"],
                    "arrival_ts": arrival,
                    "label": t["acuity"],
                    "outcome_raw": None,
                    "activity_tag": t["activity"],
                }
            )
    df = pd.DataFrame(rows)
    info = {
        "source": DataSource.MOCK_ED.value,
        "note": "scripted acuity on acted footage; pipeline and engineering tests only (ADR-004)",
        "clip_s": clip_s,
        "pre_roll_s": pre_roll_s,
        "min_clip_s": min_clip_s,
        "recordings_csv_sha256": _sha256(recordings_csv),
        "cvat_sha256": {
            str(a): _sha256(cvat_dir / str(a)) for a in sorted(rep.tracks["annotations"].unique())
        },
        "clips": len(df),
        "warnings": rep.warnings,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "build_info.json").write_text(json.dumps(info, indent=2))
    return df
