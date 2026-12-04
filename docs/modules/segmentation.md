# Modules: `triage.capture` and `triage.segmentation`

Turn a continuous entrance-camera stream (live, or a recorded export) into **one 5 s clip per
arrival**. Each clip comes with the arriving person's box in every frame, so pose extraction
follows the same person. Neither package imports torch; only the `yolo_pose` detector loads it when
it is built (tested).

```
Frame ─► FrameBuffer (pre-roll, 3 s)
  ├─► MotionGate (MOG2) ── closed and nobody tracked? → skip the detector
  └─► every `stride`-th frame: detector (YOLOv8n-pose, conf 0.1) ─► ByteTracker ─► confirmed tracks
         EntryZone: first seen in the doorway and matched in ≥ 3 frames? ─► ClipRecorder.start
         ClipRecorder.push(frame, boxes) ─► clips/<id>.mp4 + <id>.boxes.npz ─► segments.csv
```

| File | Responsibility |
|---|---|
| `capture/sources.py` | `Frame` (index, t, RGB image, wall time); `CAPTURE_SOURCES`: `file` (mp4/avi/npy), `stream` (RTSP / HTTP / webcam, reconnects), `array` (tests) |
| `capture/buffer.py` | `FrameBuffer`: bounded ring buffer of recent frames, for clip pre-roll |
| `segmentation/motion.py` | `MotionGate`: MOG2 background subtraction on a downscaled grey ROI, gate state machine |
| `segmentation/detectors.py` | `DETECTORS`: `yolo_pose` (default), `motion_blobs` and `scripted` (pipeline test only) |
| `segmentation/kalman.py` | constant-velocity Kalman filter on (x, y, aspect, height), as in SORT/ByteTrack |
| `segmentation/tracker.py` | `ByteTracker` (`TRACKERS["bytetrack"]`): two-stage association, Hungarian matching via scipy |
| `segmentation/entry.py` | `EntryZone`: which new tracks are arrivals |
| `segmentation/clipper.py` | `ClipRecorder`: streams each clip to disk; box sidecar; `load_clip_boxes` |
| `segmentation/pipeline.py` | `Segmenter`: runs the steps above; `segments.csv`, `segmentation.json`; source-location guard |
| `segmentation/synthetic_scene.py` | synthetic entrance scenes with known truth (**pipeline tests only**) |

Config: `configs/segmentation/default.yaml` (real cameras), `synthetic.yaml` (demo, no weights).
Commands:

```bash
uv run python scripts/segment.py --input rec.mp4 --source mock_ed --out data/mock_ed/interim/seg_cam1 \
    --start-time 2027-01-10T08:00:00+05:45 [stride=2 entry.polygon=...]
uv run python scripts/segment.py --input rtsp://<camera> --stream --source pahs --out data/pahs/interim/live
uv run python scripts/segment.py --demo                         # synthetic scene, ~1 s, no weights
uv run python scripts/check_bytetrack_reference.py              # needs `uv pip install lap` (check only)
```

## Output contract
`ClipSegment` (`core/types.py`), one row per clip in `segments.csv`:

| Field | Meaning |
|---|---|
| `clip_id` | `<camera>_<run tag>_f<start frame>_tr<track id>` |
| `frame_start`, `frame_end` | stream frame range (end exclusive); `t_start`, `t_end` the same in seconds → manifest `t_start` / `t_end` |
| `entry_frame` | stream frame of the track's first detection (the arrival moment) |
| `wall_start` | clock time of the first clip frame (live clock, or `--start-time` + t) → basis for `arrival_ts` |
| `video_path`, `boxes_path` | the clip, and its box sidecar |
| `track_coverage` | share of clip frames with a box for this person (≤ 0.8 by design: the 1 s pre-roll comes before the first detection) |
| `flags` | `short_pre_roll` (buffer no longer had the planned start), `truncated` (stream ended), `low_coverage` (< 0.5) |

**A `ClipSegment` is not a manifest row.** It has no patient id and no label. The data adapter
(`sources/pahs.py`, `sources/mock_ed.py`) links clips to patients through the EMR, by camera and
time, and only then writes manifest rows (`docs/data_contract.md`).

Box sidecar `<clip_id>.boxes.npz`: `boxes` (T, 4) pixels, NaN where unknown; `frame_indices` (stream);
`frame_hw`; `track_id`; `fps`. Index `boxes` with the pose sampler's frame indices and pass them as
`target_box` to `triage.pose.select_subject` (tested: with two people in view, the tracked one is
chosen).

`segmentation.json` records the data source, camera, capture description (camera credentials masked),
every setting, the detector (with weights hash for YOLO), the tracker, git revision, and counts:
frames, frames processed, detector calls, arrivals, tracks that were not arrivals, clips, flagged
clips, gate states (`warmup`, `motion`, `hold`, `tracks`, `closed`, `global_change`).

## Re-score clips and the live callback (M10, ADR-044)
With `rescore.every_s` set (default `null` = off; `scripts/live.py` sets 300 s), every arrived track
that is matched in the current frame gets a new clip once `every_s` has passed since its previous clip
started: `reason="rescore"`, no pre-roll, same `track_id` and `entry_frame`, clip id with the new start
frame. `every_s` must be at least the clip length. `Segmenter.run(..., on_segment=fn)` passes each
finished clip to `fn` at once (the live loop scores it), and still writes `segments.csv` at the end.
`segmentation.json` counts `rescore_clips`.

## How each step works, and why

### Capture
Every source yields RGB frames (OpenCV's BGR is converted once). `t = index / fps` is reproducible,
so a clip can be found again in the recording. `wall_time` is the real clock: needed because the
temporal split and the EMR linkage use arrival times. Live streams reconnect after a drop (default
5 tries, 2 s apart); the frame index keeps counting, so time stays monotonic. Memory: a 1080p frame
is about 6 MB, so the 3 s buffer at 30 fps holds about 540 MB. `capture.max_side` shrinks frames at
capture when that is too much.

### Motion gate (MOG2), ADR-039
MOG2 learns a per-pixel mixture of Gaussians for the background and marks pixels that fit none of
them as foreground. Shadows (value 127) count as background. It runs on a grey image 320 px wide,
which costs far less than the detector. The gate:
* is open during **warm-up** (30 frames; someone may already be in view at start-up);
* **opens** when at least `min_fg_frac` of the ROI moves for `open_frames` = 2 frames in a row;
* stays open for `hold_s` after motion, and **as long as anyone is tracked or lost**. A patient who
  stops moving must stay tracked; otherwise their track would end, restart later and could count
  as a new arrival.

So the gate only saves work while the doorway is **empty**, which is its purpose. A sudden lighting
change opens it for a moment and is counted as `global_change`. With the real detector it costs
only some wasted detector calls; with no person present no track starts (tested).

### Detector, ADR-041
`yolo_pose` reuses the YOLOv8n-pose backend from M4: one network gives boxes for tracking and
keypoints for pose (ADR-002). It runs at **confidence 0.1**, not the pose config's 0.25, because
ByteTrack's second step needs low-score boxes (see below). `motion_blobs` treats MOG2 foreground
blobs as people. It runs the whole path on synthetic video without weights, but it is a pipeline test
only: it merges touching people and cannot tell a person from a trolley.

### ByteTrack, ADR-040
Each processed frame:
1. Split detections into high (≥ 0.5) and low (0.1–0.5) scores.
2. Predict every track one frame ahead with the Kalman filter.
3. Match tracks ↔ high boxes by IoU × score (Hungarian, cost limit 0.8). A lost track that is
   matched gets its old ID back.
4. Match the remaining tracked tracks ↔ **low** boxes by IoU (limit 0.5). A partly hidden person is
   often detected with a low score; this step keeps their ID. Low boxes never start tracks, so their
   false positives are harmless.
5. Tentative tracks (born in the previous frame) ↔ leftover high boxes. Matched → **confirmed**
   and given an ID; unmatched → dropped.
6. Leftover high boxes with score ≥ 0.6 start tentative tracks.
7. Lost tracks expire after `track_buffer_s` (2 s).

Matching follows the reference code's `lap.lapjv(extend_cost=True, cost_limit)`: leaving a track
and a detection both unmatched costs the limit. We build that extended matrix for
`scipy.optimize.linear_sum_assignment`, so the same assignment needs no `lap`.

**Checked against the reference.** `scripts/check_bytetrack_reference.py` gives our tracker and
ultralytics 8.4.226's `BYTETracker` identical detections: 4 people with two crossings, 5 seeds × miss
rate {0, 0.1} × low-score windows {off, on}. Result (`outputs/segmentation_checks/20261204-122800/`):
both trackers output the same 6,531 detections, and their track IDs map one-to-one in all 20
scenarios. In 8 of the 20 scenarios **both** produce more IDs than people: when people with no
appearance difference overlap closely, IoU-only tracking switches or splits IDs. This is a limit
of ByteTrack, not of our implementation (see "Limits").

### Arrivals, ADR-042
A confirmed track is an **arrival** if (a) it was matched in ≥ `min_track_frames` = 3 processed
frames (flicker is not an arrival) and (b) its **first** box's bottom centre (the feet) lies inside the
entrance polygon. People first seen inside the room (staff, relatives, someone re-detected after a
long occlusion) do not trigger clips. Each track is judged once.

### Clips, ADR-042
An arrival starts a recording at `entry_frame − pre_roll` (1 s). The frames already seen come from
the buffer; later frames are streamed to an mp4 as they arrive. A clip has a fixed **5 s** (the
proposal's unit, which the samplers expect). The person's detected boxes are recorded per frame.
Frames skipped by `stride` are linearly interpolated over gaps of at most `interp_max_gap`; the rest
are NaN. Two people arriving together give two overlapping clips, each with its own boxes. Clips are
raw footage in the access-controlled store; face blur applies on export (ADR-014).

### Keeping data sources apart, ADR-039
`--source` is required and recorded in `segmentation.json` and in every `ClipSegment`. If the output
folder is under `data/`, it must be under `data/<source>/`. A folder that already holds another
source's segments is refused (`SourceLocationError`). This is the clip-level counterpart of the
manifest provenance guard (ADR-004).

## Tests (`tests/unit/test_segmentation.py`, `tests/unit/test_capture.py`)
* **M9 gate fixture** (synthetic, 120 × 160, 10 fps, 200 frames). A enters through the door at
  frame 20, B appears inside the room and crosses A (truth-box IoU > 0.6), C enters at frame 95,
  and the lights switch on at frame 150. With jittered detections and 5 % misses: exactly 2
  arrivals (B is not one); clips start at entry − 10 frames; each clip has 50 frames at 10 fps;
  `entry_frame` is within 2 frames of the truth; every box in each clip overlaps that person's truth
  (IoU > 0.5, so no ID switch); coverage ≥ 0.75; the lighting change is counted and causes no
  arrival; `segments.csv` round-trips.
* Tracker: one ID per person through the crossing with 10 % misses. The low-score step keeps an
  occluded person's ID, which is lost when low boxes are ignored. A one-frame false positive gets
  no ID. Re-found within the buffer: same ID; after it: new ID. Hungarian with cost limit (global
  optimum, limit respected). The Kalman filter learns constant velocity.
* Gate states (warm-up, closed on noise, opens within 2 frames of motion, held by tracks),
  lighting change, entry polygon (edges, anchors), interpolation, `stride` = 2, truncated clips,
  buffer-length check, gate skips the detector on an empty doorway (synthetic, one arrival at frame
  120 of 200: detector on 38 % of frames; the test requires < 60 %), source-location guard.
* End to end with real MOG2 (`motion_blobs`), mp4 in and mp4 out: 2 arrivals → 2 clips of 50 frames.
* Hand-over to pose: sidecar boxes as `target_box` select the tracked person.
* Real YOLOv8n-pose at confidence 0.1 on `bus.jpg` (skipped if the weights are missing).
* Capture: array, file (mp4 and npy) and stream (fake camera: reconnects, index continuity,
  BGR → RGB, credentials masked), ring buffer.

## Limits and open items
* **Nothing has been measured on real footage.** Detection rate, ID switches, arrival recall and
  the gate's compute saving on the PAHS or mock-ED entrance are **not yet measured**. The entrance
  polygon, `min_fg_frac`, `track_buffer_s` and the ROI must be set per camera from mock-ED
  recordings.
* Crowded doorways: ByteTrack has no appearance model, so closely overlapping people can swap or
  split IDs (8 / 20 synthetic scenarios above). A split only creates a false arrival if the new
  track is born inside the entrance zone. A re-ID model is possible future work.
* Arrivals include anyone who walks in: relatives and staff too. The EMR linkage, or the nurse,
  decides which clip belongs to a patient.
* Direction is not checked. Someone first seen in the doorway who walks out is still counted.
* Latency of the scoring path is measured in M10 (`docs/modules/inference.md`). The tracking path's own
  per-frame cost on the deployment machine is not yet measured.
