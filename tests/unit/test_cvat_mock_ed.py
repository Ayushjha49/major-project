"""M13: CVAT "for video 1.1" import and the mock-ED source adapter (tiny clips, low memory)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from triage.core.paths import CONFIG_DIR
from triage.data.build import build_source
from triage.data.cvat import CvatError, parse_cvat_video
from triage.data.schema import validate_manifest
from triage.data.sources.mock_ed import build_manifest, clip_window, import_annotations
from triage.data.video_io import read_frames, video_info, write_video

H, W, FPS = 48, 64, 10.0
ATTRS = ("encounter_id", "actor_id", "acuity", "activity")


def _box(frame: int, xyxy, outside=0, keyframe=1, attrs=None) -> str:
    a = "".join(f'<attribute name="{k}">{v}</attribute>' for k, v in (attrs or {}).items())
    x0, y0, x1, y1 = xyxy
    return (f'<box frame="{frame}" outside="{outside}" occluded="0" keyframe="{keyframe}" '
            f'xtl="{x0}" ytl="{y0}" xbr="{x1}" ybr="{y1}" z_order="0">{a}</box>')  # fmt: skip


def _xml(
    size: int, tracks: list[str], meta_extra: str = "", mode: str = "interpolation", version="1.1"
) -> str:
    return f"""<?xml version="1.0" encoding="utf-8"?>
<annotations><version>{version}</version><meta><task><id>1</id><name>rec</name><size>{size}</size>
<mode>{mode}</mode>{meta_extra}<labels><label><name>patient</name><attributes/></label></labels>
<original_size><width>{W}</width><height>{H}</height></original_size></task></meta>
{"".join(tracks)}</annotations>"""


def _track(tid: int, boxes: list[str], label: str = "patient") -> str:
    return f'<track id="{tid}" label="{label}" source="manual">{"".join(boxes)}</track>'


def _attrs(enc: str, actor: str, acuity: str, activity: str = "walking") -> dict[str, str]:
    return {"encounter_id": enc, "actor_id": actor, "acuity": acuity, "activity": activity}


def _patient(tid: int, first: int, last: int, attrs: dict[str, str], close: bool = True) -> str:
    """Keyframes at ``first`` and ``last`` (box moves right by 10 px), closed by an outside box."""
    boxes = [_box(first, (0, 10, 20, 40), attrs=attrs), _box(last, (10, 10, 30, 40), attrs=attrs)]
    if close:
        boxes.append(_box(last + 1, (10, 10, 30, 40), outside=1, attrs=attrs))
    return _track(tid, boxes)


def _video(path: Path, n: int) -> None:
    """Frame i has grey level 4·i (capped at 255), so a cut clip's first frame tells where it started."""
    frames = np.stack([np.full((H, W, 3), min(4 * i, 255), np.uint8) for i in range(n)])
    write_video(path, frames, FPS)


@pytest.fixture
def mock_tree(tmp_path: Path) -> dict[str, Path]:
    base = tmp_path / "mock_ed"
    raw = base / "raw"
    (raw / "recordings").mkdir(parents=True)
    (raw / "cvat").mkdir()
    return {"base": base, "raw": raw, "root": base / "processed"}


def _write_recording(
    tree, name: str, n: int, tracks: list[str], start_time: str = "2027-01-10T08:00:00+05:45"
):
    _video(tree["raw"] / "recordings" / f"{name}.mp4", n)
    (tree["raw"] / "cvat" / f"{name}.xml").write_text(_xml(n, tracks))
    csv = tree["raw"] / "recordings.csv"
    row = pd.DataFrame([{"recording": f"{name}.mp4", "annotations": f"{name}.xml", "camera": "entry",
                         "start_time": start_time}])  # fmt: skip
    if csv.exists():
        row = pd.concat([pd.read_csv(csv, dtype=str), row])
    row.to_csv(csv, index=False)


def _paths(tree) -> dict[str, Path]:
    return {"recordings_csv": tree["raw"] / "recordings.csv", "recordings_dir": tree["raw"] / "recordings",
            "cvat_dir": tree["raw"] / "cvat"}  # fmt: skip


# --- parser --------------------------------------------------------------------------------------
def test_parse_tracks_attributes_interpolation_and_outside(tmp_path: Path) -> None:
    a = _attrs("E1", "A1", "red")
    boxes = [_box(2, (0, 0, 10, 10), attrs=a), _box(6, (4, 0, 14, 10), attrs=a),
             _box(7, (4, 0, 14, 10), outside=1, attrs=a), _box(10, (20, 0, 30, 10), attrs=a)]  # fmt: skip
    p = tmp_path / "t.xml"
    p.write_text(_xml(15, [_track(3, boxes), _track(4, [_box(0, (0, 0, 1, 1))], label="staff")]))
    task = parse_cvat_video(p, immutable=ATTRS)
    assert task.size == 15 and task.frame_hw == (H, W) and task.labels == ["patient"]
    tr = task.tracks[0]
    assert tr.track_id == 3 and tr.attributes["acuity"] == "red"
    assert (tr.first_frame, tr.last_frame) == (2, 10)
    b = tr.boxes_array(15)
    assert (
        np.isnan(b[:2]).all() and np.isnan(b[7:10]).all() and np.isnan(b[11:]).all()
    )  # outside / unannotated
    np.testing.assert_allclose(b[4], [2, 0, 12, 10])  # halfway between keyframes 2 and 6
    np.testing.assert_allclose(b[10], [20, 0, 30, 10])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"meta_extra": "<start_frame>30</start_frame>"}, "start_frame"),
        ({"meta_extra": "<frame_filter>step=2</frame_filter>"}, "step 1"),
        ({"mode": "annotation"}, "interpolation"),
        ({"version": "1.0"}, "version"),
    ],
)
def test_parser_refuses_exports_it_cannot_interpret(tmp_path: Path, kwargs, match: str) -> None:
    p = tmp_path / "t.xml"
    p.write_text(_xml(10, [], **kwargs))
    with pytest.raises(CvatError, match=match):
        parse_cvat_video(p)


def test_parser_accepts_empty_frame_filter_and_zero_start(tmp_path: Path) -> None:
    p = tmp_path / "t.xml"
    p.write_text(_xml(10, [], meta_extra="<start_frame>0</start_frame><frame_filter></frame_filter>"))
    assert parse_cvat_video(p).tracks == []


def test_parser_refuses_changing_patient_attribute_and_non_box_shapes(tmp_path: Path) -> None:
    p = tmp_path / "t.xml"
    boxes = [
        _box(0, (0, 0, 5, 5), attrs=_attrs("E1", "A1", "RED")),
        _box(3, (0, 0, 5, 5), attrs=_attrs("E1", "A1", "GREEN")),
    ]
    p.write_text(_xml(10, [_track(0, boxes)]))
    with pytest.raises(CvatError, match="acuity"):
        parse_cvat_video(p, immutable=ATTRS)
    p.write_text(_xml(10, ['<track id="0" label="patient"><polygon frame="0" points="0,0;1,1;2,2" '
                           'outside="0" occluded="0" keyframe="1"/></track>']))  # fmt: skip
    with pytest.raises(CvatError, match="boxes only"):
        parse_cvat_video(p)


# --- import checks -------------------------------------------------------------------------------
def test_import_reports_errors_and_warnings(mock_tree) -> None:
    _write_recording(mock_tree, "r1", 40, [
        _patient(0, 0, 10, _attrs("E1", "A1", "GREEN")),          # visible from frame 0 → warning
        _patient(1, 5, 12, _attrs("E2", "A1", "YELLOW")),         # actor A1 again → warning
        _patient(2, 5, 12, {"encounter_id": "E3", "acuity": "RED", "activity": "lying"}),  # no actor → error
        _patient(3, 5, 12, _attrs("E4", "A3", "ORANGE")),          # bad acuity → error
        _patient(4, 5, 12, _attrs("E2", "A1", "RED")),             # E2 conflicts → error
    ])  # fmt: skip
    rep = import_annotations(**_paths(mock_tree))
    errors = "\n".join(rep.errors)
    assert (
        "missing attributes ['actor_id']" in errors and "ORANGE" in errors and "E2: tracks disagree" in errors
    )
    warns = "\n".join(rep.warnings)
    assert "frame 0" in warns and "actors play several encounters" in warns
    assert not rep.ok


def test_import_refuses_frame_count_mismatch(mock_tree) -> None:
    _write_recording(mock_tree, "r1", 30, [_patient(0, 5, 10, _attrs("E1", "A1", "RED"))])
    (mock_tree["raw"] / "cvat" / "r1.xml").write_text(
        _xml(31, [_patient(0, 5, 10, _attrs("E1", "A1", "RED"))])
    )
    rep = import_annotations(**_paths(mock_tree))
    assert len(rep.errors) == 1 and "31 frames but the video has 30" in rep.errors[0]


# --- clip cutting ---------------------------------------------------------------------------------
def test_clip_window_matches_segmenter_rule() -> None:
    assert clip_window(first=25, n_frames=200, fps=10, clip_s=5, pre_roll_s=1) == (15, 65)
    assert clip_window(first=3, n_frames=200, fps=10, clip_s=5, pre_roll_s=1) == (0, 50)
    assert clip_window(first=190, n_frames=200, fps=10, clip_s=5, pre_roll_s=1) == (180, 200)
    seg = yaml.safe_load((CONFIG_DIR / "segmentation" / "default.yaml").read_text())["clip"]
    mock = yaml.safe_load((CONFIG_DIR / "data" / "mock_ed.yaml").read_text())["build"]
    assert (mock["clip_s"], mock["pre_roll_s"]) == (
        seg["length_s"],
        seg["pre_roll_s"],
    )  # no train/serve drift


def test_build_cuts_clips_with_sidecars_and_valid_manifest(mock_tree) -> None:
    from triage.segmentation.clipper import load_clip_boxes

    _write_recording(mock_tree, "r1", 80, [
        _patient(0, 20, 40, _attrs("E1", "A1", "red", "assisted")),
        _patient(1, 25, 60, _attrs("E2", "A2", "GREEN")),
        _patient(2, 70, 75, _attrs("E3", "A3", "YELLOW")),   # 1.0 s left after pre-roll start 60 → 2 s → kept
        _patient(3, 78, 79, _attrs("E4", "A4", "YELLOW")),   # starts at 68, 1.2 s left → skipped
    ])  # fmt: skip
    df = build_manifest(mock_tree["root"], **_paths(mock_tree), clip_s=5.0, pre_roll_s=1.0, min_clip_s=1.5)
    assert df["clip_id"].tolist() == ["r1_t000", "r1_t001", "r1_t002"]
    assert set(df["source"]) == {"mock_ed"} and df["label"].tolist() == ["RED", "GREEN", "YELLOW"]
    df["split"] = ["train", "val", "test"]
    assert validate_manifest(df).ok

    clip = mock_tree["root"] / "clips" / "r1_t000.mp4"
    assert video_info(clip)[0] == 50  # 5 s at 10 fps
    first = read_frames(clip, [0])[0].astype(float).mean()
    assert abs(first - 4 * 10) < 6  # starts at frame 10 = entry 20 − 1 s pre-roll (mp4 is lossy)
    assert video_info(mock_tree["root"] / "clips" / "r1_t002.mp4")[0] == 20  # cut at the recording's end

    boxes, hw, idx = load_clip_boxes(mock_tree["root"] / "clips" / "r1_t000.boxes.npz")
    assert hw == (H, W) and idx[0] == 10 and len(boxes) == 50
    assert np.isnan(boxes[:10]).all()  # pre-roll: patient not yet in view
    np.testing.assert_allclose(boxes[10], [0, 10, 20, 40])
    np.testing.assert_allclose(boxes[20], [5, 10, 25, 40])  # interpolated
    assert np.isnan(boxes[31:]).all()  # after the closing outside box at frame 41

    r0 = df.iloc[0]
    assert (r0["t_start"], r0["t_end"]) == (1.0, 6.0)
    assert pd.Timestamp(r0["arrival_ts"]) == pd.Timestamp("2027-01-10T08:00:02+05:45")
    assert (mock_tree["root"] / "build_info.json").is_file()


def test_build_refuses_inputs_from_another_source_tree(mock_tree, tmp_path: Path) -> None:
    _write_recording(mock_tree, "r1", 30, [_patient(0, 5, 10, _attrs("E1", "A1", "RED"))])
    paths = _paths(mock_tree) | {"recordings_dir": tmp_path / "pahs" / "raw"}
    with pytest.raises(ValueError, match="outside the mock_ed data folder"):
        build_manifest(mock_tree["root"], **paths)


def test_build_refuses_when_import_has_errors(mock_tree) -> None:
    _write_recording(mock_tree, "r1", 30, [_patient(0, 5, 10, _attrs("E1", "A1", "PURPLE"))])
    with pytest.raises(ValueError, match="CVAT import failed"):
        build_manifest(mock_tree["root"], **_paths(mock_tree))
    assert not (mock_tree["root"] / "clips").exists()


def test_build_source_end_to_end_split_and_manifest(mock_tree) -> None:
    tracks = [_patient(i, 5 + 3 * i, 8 + 3 * i, _attrs(f"E{i}", f"A{i}", ["GREEN", "YELLOW", "RED"][i % 3]))
              for i in range(9)]  # fmt: skip
    _write_recording(mock_tree, "r1", 90, tracks)
    cfg = {
        "source": "mock_ed",
        "root": str(mock_tree["root"]),
        "build": {k: str(v) for k, v in _paths(mock_tree).items()} | {"min_clip_s": 1.0},
        "split": {"strategy": "stratified_group", "fracs": [0.34, 0.33, 0.33]},
        "label_map": None,
    }
    df = build_source(cfg, root=mock_tree["root"])
    assert len(df) == 9 and set(df["split"]) == {"train", "val", "test"}
    on_disk = pd.read_csv(mock_tree["root"] / "manifest.csv")
    assert on_disk["clip_id"].tolist() == df["clip_id"].tolist()
    from triage.training.data import load_manifest

    loaded, _ = load_manifest({"source": "mock_ed", "root": str(mock_tree["root"])})
    assert len(loaded) == 9
