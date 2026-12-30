# Pipeline viewer (demo only)

A step-by-step web page that shows what the project's preprocessing does to a clip, for teaching
and demonstration. **It is not part of the research pipeline.** It produces no results and shows no
accuracy numbers. Every screen carries the banner `PIPELINE TEST — NOT RESEARCH RESULTS / demo`.

It **imports the real `triage` code read-only** (motion gate, detector, tracker, clipper, letterbox and
crop, frame sampler, pose backend, pose normalisation and features, inference engine). Nothing in
`triage/`, `configs/`, `scripts/`, `tests/`, `dashboard/` or `docs/` is changed. It needs no extra
package. It runs on its own port (8001), next to the nurse dashboard (8000).

## Quick start
```bash
# 1. (optional) put 3-4 short phone clips in pipeline_viewer/samples/  (.mp4 / .mov)
# 2. (optional) draw each clip's doorway area
uv run python -m pipeline_viewer.draw_zone pipeline_viewer/samples/01_walk.mp4
# 3. precompute the stages, then serve
uv run python -m pipeline_viewer.precompute
uv run python -m pipeline_viewer.serve            # → http://127.0.0.1:8001
# or both at once:
bash pipeline_viewer/run.sh
```
If `samples/` is empty, three **synthetic** scenes are generated with the project's own generators
instead. Those scenes are pipeline tests, not footage.

Precompute options: `--no-blur` (no face blur), `--force` (redo finished clips), `--synthetic` (use
the synthetic scenes even when samples exist), `--keep-clips` (keep the cut clip videos).

## On the page
Use the clip selector, **◀ Previous / Next ▶** (or ← / →), **Play** (auto-advance, space) and
**Full screen** (F) for a projector. Deep link: `http://127.0.0.1:8001/?clip=<id>&stage=6`.

| # | Stage | Real code used |
|---|---|---|
| 1 | raw frames | `capture.FileSource` / `ArraySource` |
| 2 | MOG2 motion mask, gate open/closed | `segmentation.MotionGate` |
| 3 | person boxes | `segmentation.build_detector` (YOLOv8n-pose; motion blobs on synthetic scenes) |
| 4 | track IDs, entrance zone, arrival trigger | `ByteTracker`, `EntryZone` |
| 5 | 5 s clip window with 1 s pre-roll | `segmentation.Segmenter` → `ClipSegment` |
| 6 | person crop vs letterbox vs stretched resize, 224² | `preprocess.spatial` |
| 7 | the 8 sampled frames | `preprocess.temporal.build_sampler` |
| 8 | 17-keypoint skeleton | `InferenceEngine.prepare` (pose backend + `select_subject`) |
| 9 | hip-centred, torso-scaled skeleton; lean, speed, sway, cadence | `pose.features.sequence_features` |
| 10 | model inputs (shapes, normalisation) and the suggestion | `build_video_preprocessor`, `PoseModelInput`, `InferenceEngine.predict` |

The GREEN/YELLOW/RED suggestion comes from the **synthetic posture model** (`posture_bundle()`, the
same model the dashboard's `--demo` uses). It reacts to trunk angle only and was trained on synthetic
data. It is a suggestion a nurse must confirm, not a clinical result.

## Recording good phone clips
- Landscape, phone held still (on a shelf or tripod): the motion gate assumes a fixed camera.
- Start recording **2 s before** anyone walks in, so the 1 s pre-roll is real (otherwise the clip is
  flagged `short_pre_roll`). Then walk in from one side, and keep going or sit for ≥ 5 s.
- 6-20 s per clip. Longer clips are cut at 30 s (`config.yaml: max_seconds`).
- Lying down or slumping should change the demo model's suggestion. Walking upright should stay GREEN.

## Entrance zone
A person counts as an **arrival** when their feet are first seen inside the zone. The page says which
zone was used:
1. **Drawn by you**: `samples/<name>.yaml`, written by `draw_zone` (left-click corners,
   right-click/Backspace undo, R reset, Enter save, Esc quit). Re-run precompute with `--force` after drawing.
2. **Project config** (synthetic scenes): `configs/segmentation/synthetic.yaml`.
3. **Default**: a band (30 %) along the frame edge nearest to where the first tracked person appeared.

If nobody is first seen inside the zone, the system would not cut a clip. The viewer then still shows
stages 6-10 from a clip cut with the whole-frame zone, and labels it as a viewer fallback.

## How the original code stays untouched
`Segmenter.run` keeps its gate, tracker and arrival decisions internal, so the viewer watches it from
outside:
- **Pass 1** runs the real `Segmenter` with the real detector wrapped in a recorder, and keeps only
  the detections. Its clips go to a scratch folder that is deleted.
- **Pass 2** runs the real `Segmenter` again with the chosen zone. The project's `ScriptedDetector`
  replays the detections, so YOLO runs once. A second `MotionGate` with the same config gives the
  masks (MOG2 is deterministic).
- Track IDs for drawing come from replaying the detections through the real `ByteTracker` and
  `EntryZone`. Each clip's `stages.json` records the check that the replay found the same arrival frame
  as the real segmenter (`checks.replay_matches_segmenter`). The tests check it too.

## Privacy
- Phone clips are labelled data source `mock_ed` (team members acting), never `pahs`.
  `samples/` and `outputs/` are git-ignored (`pipeline_viewer/.gitignore`), so clips cannot be committed.
- Everything runs locally. The server binds to `127.0.0.1` only and serves just `web/` and `outputs/`.
  Weights are never downloaded during a run.
- **Face blur is on by default.** On every displayed image, each person's head box (from pose
  keypoints) is blurred with the project's `anonymize_frames`. A frame where no head is found is blurred
  whole. Unblurred display frames never reach the disk. The model still receives unblurred frames, as
  in the real system (ADR-014), and the page says so. The cut clip videos, which are unblurred model
  input, are deleted after precompute unless you pass `--keep-clips`.
- **Limit of the blur:** it can only blur people the pose model finds. A frame where nobody is found is
  blurred whole, but if one person is found and another is missed, the missed person's face is not
  blurred. The blur detector therefore uses a low threshold (0.1). Still, check every page before
  showing it to anyone outside the team. On the synthetic scenes you can see this with the green figure,
  which the synthetic pose backend does not detect.

## Memory
One clip at a time, decoded frame by frame. Frames are shrunk to a 960 px long side, about 14 display
frames are kept, and pose runs in batches of 4. A 6 s phone-style test clip took about 40 s and peaked
below 1 GB on the M2 (torch + YOLO). The synthetic scenes take a few seconds.

## Tests
```bash
uv run pytest pipeline_viewer/tests       # separate from `make check` (testpaths = tests/)
```
They use tiny synthetic scenes and need no YOLO weights.

## Files
`precompute.py` (passes, zone choice, outputs) · `stages.py` (the ten stages) · `observe.py`
(recorder, observing source, tracker replay) · `zones.py` · `sources.py` (samples / synthetic) ·
`render.py` (drawing, display-only blur) · `serve.py` · `draw_zone.py` · `web/` · `config.yaml`.
