"""Read CVAT "CVAT for video 1.1" XML exports (mock-ED annotation, M13).

Annotation protocol (docs/sops/mock_ed_annotation.md): one CVAT task per recording, created from the
whole video with frame step 1 and start frame 0. Each simulated patient gets one **track** with the
label ``patient`` (bounding box) and immutable attributes ``encounter_id``, ``actor_id``, ``acuity``
(GREEN / YELLOW / RED) and ``activity``.

What the CVAT documentation states (docs.cvat.ai, "CVAT" format, version 1.1, checked 2026-12-04):

* root ``<annotations>`` → ``<version>1.1</version>``, ``<meta><task>…`` with ``size``, ``mode``
  (``interpolation`` for video), ``labels`` and ``original_size`` (width, height);
* ``<track id label source>`` holding ``<box frame outside occluded keyframe xtl ytl xbr ybr>``;
* attributes are ``<attribute name="…">value</attribute>`` children of each box; an immutable
  attribute "will be cloned for each location".

What the documentation does **not** state, and how this reader handles it (ADR-054):

* whether ``frame`` counts original video frames or frames after a start offset / step. The reader
  refuses exports whose meta has a non-zero ``start_frame`` or a non-empty ``frame_filter``, and the
  adapter checks ``size`` against the video's own frame count. Under those conditions both readings
  agree;
* the meaning of ``outside``. It is read as "not visible from this frame until the next box with
  ``outside=0``", the usual CVAT meaning, and the importer's tests pin that reading;
* whether every frame or only keyframes are exported. Boxes are linearly interpolated between
  consecutive visible boxes, which gives the same result in both cases.

Only the standard library is used (``xml.etree``); the file is local and produced by our own CVAT.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class CvatError(ValueError):
    """The export does not follow the CVAT 1.1 video format or the annotation protocol."""


@dataclass(frozen=True)
class CvatBox:
    frame: int
    xyxy: tuple[float, float, float, float]
    outside: bool
    occluded: bool
    keyframe: bool
    attributes: dict[str, str]


@dataclass
class CvatTrack:
    track_id: int
    label: str
    boxes: list[CvatBox]  # sorted by frame
    attributes: dict[str, str] = field(default_factory=dict)  # immutable attributes, checked constant

    @property
    def visible_frames(self) -> list[int]:
        return [b.frame for b in self.boxes if not b.outside]

    @property
    def first_frame(self) -> int | None:
        v = self.visible_frames
        return v[0] if v else None

    @property
    def last_frame(self) -> int | None:
        """Last frame on which the object is visible (a closing ``outside=1`` box ends the run before it;
        an open run lasts to its last visible box)."""
        v = self.visible_frames
        return v[-1] if v else None

    def boxes_array(self, n_frames: int) -> np.ndarray:
        """(n_frames, 4) float32 pixel xyxy; NaN where the object is outside or not annotated.
        Visible spans are linearly interpolated between consecutive visible boxes."""
        out = np.full((n_frames, 4), np.nan, np.float32)
        prev: CvatBox | None = None
        for b in self.boxes:
            if b.frame >= n_frames:
                break
            if b.outside:
                prev = None
                continue
            out[b.frame] = b.xyxy
            if prev is not None and b.frame - prev.frame > 1:
                a, z = np.asarray(prev.xyxy, np.float32), np.asarray(b.xyxy, np.float32)
                span = b.frame - prev.frame
                for k in range(1, span):
                    out[prev.frame + k] = a + (z - a) * (k / span)
            prev = b
        return out


@dataclass
class CvatTask:
    name: str
    size: int  # frames in the task (CVAT <size>)
    frame_hw: tuple[int, int] | None  # from <original_size>
    labels: list[str]
    tracks: list[CvatTrack]
    path: Path


def _text(el: ET.Element | None, tag: str) -> str | None:
    if el is None:
        return None
    child = el.find(tag)
    return None if child is None or child.text is None else child.text.strip()


def _flag(v: str | None) -> bool:
    return str(v).strip() in {"1", "true", "True"}


def parse_cvat_video(path: Path | str, immutable: Iterable[str] = ()) -> CvatTask:
    """Parse one "CVAT for video 1.1" export. ``immutable`` attribute names must keep one value along
    each track (they describe the patient, not the frame); a change raises :class:`CvatError`."""
    path = Path(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise CvatError(f"{path.name}: not valid XML ({e})") from e
    if root.tag != "annotations":
        raise CvatError(f"{path.name}: root element is <{root.tag}>, expected <annotations>")
    version = _text(root, "version")
    if version != "1.1":
        raise CvatError(f"{path.name}: CVAT XML version {version!r}; only 1.1 is supported")
    meta = root.find("meta")
    task = None
    if meta is not None:
        task = meta.find("task")
        if task is None:
            task = meta.find("job")
    if task is None:
        raise CvatError(f"{path.name}: no <meta><task> (export 'CVAT for video 1.1' from the task)")
    mode = _text(task, "mode")
    if mode != "interpolation":
        raise CvatError(f"{path.name}: task mode {mode!r}; video tasks export mode 'interpolation'")
    start = _text(task, "start_frame")
    if start not in (None, "", "0"):
        raise CvatError(f"{path.name}: start_frame={start}; create the task from frame 0 (ADR-054)")
    ffilter = _text(task, "frame_filter")
    if ffilter not in (None, ""):
        raise CvatError(f"{path.name}: frame_filter={ffilter!r}; create the task with step 1 (ADR-054)")
    size_txt = _text(task, "size")
    if size_txt is None or not size_txt.isdigit():
        raise CvatError(f"{path.name}: <size> missing")
    osz = task.find("original_size")
    hw = None
    if osz is not None and _text(osz, "height") and _text(osz, "width"):
        hw = (int(str(_text(osz, "height"))), int(str(_text(osz, "width"))))
    labels = [str(_text(lb, "name")) for lb in task.iter("label") if _text(lb, "name")]

    imm = set(immutable)
    tracks: list[CvatTrack] = []
    for tr in root.findall("track"):
        tid = int(tr.get("id", "-1"))
        label = tr.get("label", "")
        shapes = [c for c in tr if c.tag != "attribute"]
        if any(c.tag != "box" for c in shapes):
            kinds = sorted({c.tag for c in shapes} - {"box"})
            raise CvatError(f"{path.name}: track {tid} uses {kinds}; the protocol annotates boxes only")
        boxes = []
        for b in shapes:
            attrs = {a.get("name", ""): (a.text or "").strip() for a in b.findall("attribute")}
            boxes.append(
                CvatBox(
                    frame=int(b.get("frame", "-1")),
                    xyxy=tuple(float(b.get(k, "nan")) for k in ("xtl", "ytl", "xbr", "ybr")),  # type: ignore[arg-type]
                    outside=_flag(b.get("outside")),
                    occluded=_flag(b.get("occluded")),
                    keyframe=_flag(b.get("keyframe")),
                    attributes=attrs,
                )
            )
        boxes.sort(key=lambda x: x.frame)
        frames = [b.frame for b in boxes]
        if len(set(frames)) != len(frames):
            raise CvatError(f"{path.name}: track {tid} has two boxes on one frame")
        # Track-level attributes (some exports) + per-box copies (CVAT 1.1 docs) must agree.
        track_attrs = {a.get("name", ""): (a.text or "").strip() for a in tr.findall("attribute")}
        merged: dict[str, str] = dict(track_attrs)
        for box in boxes:
            if box.outside:
                continue
            for k in imm & set(box.attributes):
                v = box.attributes[k]
                if k in merged and merged[k] != v:
                    raise CvatError(
                        f"{path.name}: track {tid} attribute {k!r} changes ({merged[k]!r} → {v!r} at frame "
                        f"{box.frame}); it describes the patient and must be constant"
                    )
                merged[k] = v
        tracks.append(CvatTrack(tid, label, boxes, merged))
    return CvatTask(
        name=_text(task, "name") or path.stem,
        size=int(size_txt),
        frame_hw=hw,
        labels=labels,
        tracks=tracks,
        path=path,
    )
