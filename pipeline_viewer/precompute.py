"""Precompute every stage for every clip into ``pipeline_viewer/outputs/`` (one clip at a time).

    uv run python -m pipeline_viewer.precompute              # samples/ (or synthetic fallback), faces blurred
    uv run python -m pipeline_viewer.precompute --no-blur    # without face blur
    uv run python -m pipeline_viewer.precompute --force      # redo clips that are already done
    uv run python -m pipeline_viewer.precompute --synthetic  # the synthetic scenes even if samples/ has clips

Per clip:

1. **Pass 1**: the real ``Segmenter`` runs over the video with the real detector wrapped in a
   recorder. Its clips go to a scratch folder that is deleted at once; only the detections are kept.
2. **Entrance zone**: ``samples/<name>.yaml`` if present, else the project config's polygon
   (synthetic), else a band along the frame edge nearest to where the first person appeared.
3. **Pass 2**: the real ``Segmenter`` again with the chosen zone. The detector is the project's
   ``ScriptedDetector`` replaying pass 1's detections, so YOLO runs only once. The source is watched
   for the display frames and motion masks. This pass cuts the clip that the remaining stages use.
4. Stages 6–10 run the real preprocessing, pose and inference code on that clip (``stages.py``).

The cut clip video, which is unblurred because it is the model's input, is deleted after the stages
are written unless ``--keep-clips`` is given. Only blurred images (by default), JSON and the
segmentation record stay in ``outputs/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from omegaconf import OmegaConf

from pipeline_viewer import OUTPUT_DIR, VIEWER_DIR, render
from pipeline_viewer.observe import ObservingSource, RecordingDetector, replay_tracks
from pipeline_viewer.sources import ClipInput, discover, synthetic_clips
from pipeline_viewer.stages import STAGES, ClipContext, clean
from pipeline_viewer.zones import WHOLE_FRAME, auto_zone
from triage.core.config import CONFIG_DIR, load_group_config
from triage.core.logging import get_logger
from triage.inference.engine import WATERMARK, EngineConfig, InferenceEngine
from triage.pose.base import build_backend
from triage.segmentation.detectors import ScriptedDetector, build_detector
from triage.segmentation.pipeline import Segmenter

log = get_logger("pipeline_viewer.precompute")
BANNER = f"{WATERMARK} / demo"
DRAW_HINT = "uv run python -m pipeline_viewer.draw_zone samples/<your clip>"


def load_viewer_config(path: Path = VIEWER_DIR / "config.yaml") -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


def _plain(path: Path) -> dict[str, Any]:
    out = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    assert isinstance(out, dict)
    return {str(k): v for k, v in out.items()}


class Shared:
    """Built once per run: configs read from configs/ and the demo model."""

    def __init__(self, vcfg: dict[str, Any]) -> None:
        from triage.inference.synthetic import posture_bundle  # also registers the blob_skeleton backend

        self.vcfg = vcfg
        self.preprocess_cfg = _plain(CONFIG_DIR / "preprocess" / "default.yaml")
        model_cfg = _plain(CONFIG_DIR / "model" / f"{vcfg['pose_input_model']}.yaml")
        self.pose_input_cfg = dict(model_cfg.get("pose_input") or {})
        log.info("fitting the synthetic posture demo model (pipeline test) ...")
        self.bundle = posture_bundle(seed=0)


def _display_indices(n: int, k: int, extra: list[int]) -> list[int]:
    base = np.linspace(0, max(n - 1, 0), min(k, n)).round().astype(int).tolist()
    return sorted({int(i) for i in base + extra if 0 <= i < n})


def _segment(
    clip: ClipInput,
    vcfg: dict[str, Any],
    seg_cfg: dict[str, Any],
    polygon: list[list[float]],
    detector: Any,
    out_dir: Path,
    display: set[int],
    run_tag: str,
) -> tuple[Any, ObservingSource, Any]:
    src = clip.open(vcfg["max_side"], vcfg["max_seconds"])
    obs = ObservingSource(src, display, seg_cfg.get("motion", {}))
    cfg = {**seg_cfg, "entry": {**seg_cfg.get("entry", {}), "polygon": polygon}}
    res = Segmenter(cfg, detector=detector).run(obs, out_dir, data_source=clip.source, run_tag=run_tag)
    return res, obs, src


def _choose_zone(
    clip: ClipInput, seg_cfg: dict[str, Any], vcfg: dict[str, Any], rep0: Any, hw: tuple[int, int]
) -> tuple[list[list[float]], dict[str, Any]]:
    if clip.zone is not None:
        return clip.zone, {"kind": "file", "text": f"drawn by you, from samples/{clip.zone_file}."}
    if clip.seg_config != "default":
        poly = seg_cfg["entry"]["polygon"]
        return poly, {
            "kind": "config",
            "text": f"from the project config configs/segmentation/"
            f"{clip.seg_config}.yaml (the left edge is the scene's door).",
        }
    first = rep0.first_judged()
    if first is None:
        return WHOLE_FRAME, {
            "kind": "whole",
            "text": "whole frame (nobody was tracked, so no default edge "
            f"could be chosen). Draw a zone with: {DRAW_HINT}",
        }
    az = auto_zone(first.first_box, hw, float(vcfg["auto_zone_band"]))
    name = clip.path.name if clip.path is not None else clip.title
    yaml_name = clip.path.with_suffix(".yaml").name if clip.path is not None else f"{clip.clip_id}.yaml"
    return az["polygon"], {
        "kind": "auto",
        "text": f"default: the {az['edge']} {int(round(100 * az['width']))} % of the frame, the edge nearest "
        "to "
        f"where the first person appeared (no samples/{yaml_name} found). Draw your own with: "
        f"uv run python -m pipeline_viewer.draw_zone samples/{name}",
        **az,
    }


def precompute_clip(
    clip: ClipInput, shared: Shared, out_root: Path, blur: bool, keep_clips: bool = False
) -> dict[str, Any]:
    vcfg = shared.vcfg
    t0 = time.perf_counter()
    out_dir = out_root / clip.clip_id
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    seg_cfg = load_group_config("segmentation", clip.seg_config)

    # pass 1: real segmenter + real detector (recorded); its clips are thrown away
    det1 = RecordingDetector(build_detector(seg_cfg["detector"]))
    scratch = out_dir / "_pass1"
    res1, obs1, src = _segment(clip, vcfg, seg_cfg, WHOLE_FRAME, det1, scratch, set(), "pass1")
    shutil.rmtree(scratch)
    n, fps, hw = obs1.count, float(src.fps), (int(src.frame_hw[0]), int(src.frame_hw[1]))
    if n == 0:
        raise OSError(f"no frames decoded from {clip.title}")

    rep0 = replay_tracks(det1.calls, n, fps, seg_cfg, hw, WHOLE_FRAME)
    polygon, origin = _choose_zone(clip, seg_cfg, vcfg, rep0, hw)
    rep = replay_tracks(det1.calls, n, fps, seg_cfg, hw, polygon)
    extra = [x for r in rep.arrivals()[:1] for x in (r.start_frame, r.judged_frame)]
    display = _display_indices(n, int(vcfg["num_display_frames"]), extra)

    # pass 2: real segmenter with the chosen zone; detections replayed by the project's ScriptedDetector
    boxes, scores = det1.as_lists(n)
    det2 = RecordingDetector(ScriptedDetector(boxes, scores))
    res, obs, _ = _segment(
        clip, vcfg, seg_cfg, polygon, det2, out_dir / "segmentation", set(display), "viewer"
    )
    consistent = set(det2.calls) == set(det1.calls)
    arrivals = [s for s in res.segments if s.reason == "entry"]
    fallback = None
    if not arrivals and rep.tracks:
        res_fb, _, _ = _segment(
            clip,
            vcfg,
            seg_cfg,
            WHOLE_FRAME,
            RecordingDetector(ScriptedDetector(boxes, scores)),
            out_dir / "segmentation_fallback",
            set(),
            "fallback",
        )
        arrivals = [s for s in res_fb.segments if s.reason == "entry"]
        fallback = (
            "Viewer fallback: nobody was first seen inside the entrance zone, so the system would NOT "
            "have cut a clip here. To still show the later steps, this clip was cut with the "
            "whole-frame zone (the project's default config)."
        )
    segment = arrivals[0] if arrivals else None

    # engine (demo model) and display-only face blur
    icfg = load_group_config("inference", clip.inference_config)["engine"]
    icfg["pose_batch"] = int(vcfg["pose_batch"])
    ecfg = EngineConfig.from_cfg(icfg)
    engine = InferenceEngine(shared.bundle, ecfg)
    blur_backend = None
    if blur:
        bcfg = dict(ecfg.pose_backend or {})
        if bcfg.get("name") == "yolo":
            blur_backend = build_backend(
                {**bcfg, "conf": 0.1, "batch": 1}
            )  # low threshold: blur more, not less
        else:
            blur_backend = engine.backend
    face_blur = render.FaceBlur(blur_backend)

    ctx = ClipContext(
        clip=clip,
        out_dir=out_dir,
        vcfg=vcfg,
        seg_cfg=seg_cfg,
        preprocess_cfg=shared.preprocess_cfg,
        pose_input_cfg=shared.pose_input_cfg,
        fps=fps,
        frame_hw=hw,
        n_frames=n,
        cut=bool(src.cut),
        obs=obs,
        calls=det1.calls,
        detector_desc={**det1.describe(), "conf": seg_cfg["detector"].get("conf")},
        replay=rep,
        polygon=polygon,
        zone_origin=origin,
        segments=arrivals,
        segment=segment,
        fallback=fallback,
        replay_consistent=consistent,
        blur=face_blur,
        engine=engine,
        bundle=shared.bundle,
    )
    for i, f in sorted(obs.frames.items()):
        ctx.display[i] = render.to_display(face_blur(f), ctx.width)
        if face_blur.last == "full_frame":
            ctx.full_blurred.add(i)
    obs.frames.clear()  # unblurred display frames leave memory here; they were never written to disk

    stages = []
    for fn in STAGES:
        log.info("%s: stage %s", clip.clip_id, fn.__name__)
        stages.append(fn(ctx))

    replay_arrival = rep.arrivals()[0].start_frame if rep.arrivals() else None
    doc = {
        "watermark": BANNER,
        "clip": {
            "id": clip.clip_id,
            "title": clip.title,
            "source": clip.source,
            "description": clip.description,
            "pipeline_test": clip.source != "pahs",
        },
        "faces_blurred": bool(blur),
        "blur_note": (
            "Faces blurred on screen only; the model receives unblurred frames (ADR-014)."
            if blur
            else "Face blur is OFF for this run (--no-blur)."
        ),
        "zone": {"polygon": polygon, **{k: v for k, v in origin.items() if k != "polygon"}},
        "checks": {
            "replay_matches_segmenter": bool(
                segment is None or fallback is not None or replay_arrival == segment.entry_frame
            ),
            "detector_calls_identical_in_both_passes": consistent,
            "replay_arrival_frame": replay_arrival,
            "segmenter_entry_frame": segment.entry_frame if segment else None,
        },
        "blur_stats": face_blur.stats,
        "seconds_to_precompute": round(time.perf_counter() - t0, 1),
        "stages": stages,
    }
    (out_dir / "stages.json").write_text(json.dumps(clean(doc), indent=1, ensure_ascii=False))
    if not keep_clips:
        for d in ("segmentation", "segmentation_fallback"):
            clips_dir = out_dir / d / "clips"
            if clips_dir.is_dir():
                for p in clips_dir.glob("*.mp4"):
                    p.unlink()
    log.info("%s done in %.1f s", clip.clip_id, doc["seconds_to_precompute"])
    return doc


def write_index(out_root: Path, entries: list[dict[str, Any]], synthetic: bool, vcfg: dict[str, Any]) -> None:
    index = {
        "watermark": BANNER,
        "synthetic_fallback": synthetic,
        "auto_play_seconds": vcfg["auto_play_seconds"],
        "clips": entries,
    }
    (out_root / "index.json").write_text(json.dumps(clean(index), indent=1, ensure_ascii=False))


def run(
    out_root: Path = OUTPUT_DIR,
    blur: bool | None = None,
    force: bool = False,
    synthetic: bool = False,
    keep_clips: bool = False,
    clips: list[ClipInput] | None = None,
) -> list[dict[str, Any]]:
    vcfg = load_viewer_config()
    blur = bool(vcfg["blur_faces"]) if blur is None else blur
    if clips is None:
        clips, used_synthetic = (synthetic_clips(), True) if synthetic else discover()
    else:
        used_synthetic = all(c.source == "synthetic" for c in clips)
    out_root.mkdir(parents=True, exist_ok=True)
    shared = Shared(vcfg)
    entries = []
    for clip in clips:  # one clip at a time (memory)
        done = out_root / clip.clip_id / "stages.json"
        if done.is_file() and not force:
            prev = json.loads(done.read_text())
            if prev.get("faces_blurred") == blur:
                log.info("%s: already done (use --force to redo)", clip.clip_id)
                entries.append({"id": clip.clip_id, "title": clip.title, "source": clip.source, "ok": True})
                continue
        try:
            precompute_clip(clip, shared, out_root, blur, keep_clips)
            entries.append({"id": clip.clip_id, "title": clip.title, "source": clip.source, "ok": True})
        except Exception as exc:  # one bad phone clip must not stop the demo
            log.exception("%s failed", clip.clip_id)
            entries.append(
                {
                    "id": clip.clip_id,
                    "title": clip.title,
                    "source": clip.source,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    write_index(out_root, entries, used_synthetic, vcfg)
    return entries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-blur", action="store_true", help="do not blur faces in the displayed images")
    ap.add_argument("--force", action="store_true", help="recompute clips that are already done")
    ap.add_argument(
        "--synthetic", action="store_true", help="use the synthetic scenes even if samples/ has clips"
    )
    ap.add_argument(
        "--keep-clips", action="store_true", help="keep the cut (unblurred) clip videos in outputs/"
    )
    args = ap.parse_args()
    entries = run(
        blur=False if args.no_blur else None,
        force=args.force,
        synthetic=args.synthetic,
        keep_clips=args.keep_clips,
    )
    for e in entries:
        print(f"{'ok    ' if e['ok'] else 'FAILED'} {e['id']}" + ("" if e["ok"] else f"  {e['error']}"))
    print(f"\n{BANNER}\nOutputs in {OUTPUT_DIR}. Serve with: uv run python -m pipeline_viewer.serve")


if __name__ == "__main__":
    main()
