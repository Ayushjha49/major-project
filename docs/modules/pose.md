# Module: `triage.pose`

Turns raw frames into one patient's skeleton over time (`PoseSequence`), and turns that skeleton
into features. This is the auxiliary pose stream of the proposal (lean, gait, sway, collapse).

| File | Responsibility |
|---|---|
| `base.py` | `Detection` (box, score, 17×3 keypoints in pixels), the `PoseBackend` protocol, the `POSE_BACKENDS` registry, `build_backend(cfg)` |
| `yolo.py` | `YoloPoseBackend` (YOLOv8n-pose via ultralytics), registered as `"yolo"` |
| `select.py` | Picks **one** person per frame from many detections and returns a `PoseSequence`; `link_tracks` (IoU tracking) |
| `features.py` | Gap filling, body normalisation, horizontal flip, flattening to 51-d, named clip-level features |
| `cache.py` | `extract_clip`, `extract_manifest`, `save_pose` / `load_pose_sequence`, `cache_tag` (provenance) |

Config: `configs/pose/yolov8n.yaml`. CLI: `scripts/extract_pose.py`, `scripts/check_head_boxes.py`.

## Data contract: `PoseSequence` (`triage/core/types.py`)
| Field | Shape | Meaning |
|---|---|---|
| `keypoints` | (T, 17, 3) float32 | COCO-17 order; x / W and y / H (**frame-normalised**, 0–1); conf. Missing frame or joint → conf = 0 |
| `boxes` | (T, 4) float32 | Subject box in **pixels** (x1, y1, x2, y2); NaN where no subject was found |
| `box_conf` | (T,) | Detector score of the chosen box (0 if missing) |
| `frame_hw` | (H, W) | Needed to go back to pixels: `seq.keypoints_px()` |

Storage is frame-normalised so the files do not depend on the camera resolution. **All geometry is
computed in pixels** (`to_pixels` first): angles computed on x / W, y / H are wrong for a 16:9
frame, because one unit of x is 1.78× longer than one unit of y (ADR-017).

## Backend (`yolo.py`)
* One model gives person boxes and 17 keypoints, so no separate detector is needed (proposal
  issue #2: MediaPipe gives 33 points, not 17).
* Frames inside the project are **RGB**; ultralytics treats numpy input as **BGR** (OpenCV).
  The backend converts. Measured on `bus.jpg`: mean keypoint confidence 0.616 with conversion and
  0.586 without, so the swap is not cosmetic.
* Weights are a local file (`weights/yolov8n-pose.pt`, gitignored). `allow_download: false` by
  default, so a run never fetches different weights silently. `describe()` records the
  weights' sha256 and the ultralytics and torch versions, and they go into the cache provenance.
* Ultralytics telemetry (`sync`) is switched off before the model loads, so no usage data leaves
  the machine.
* Device `auto` = CUDA > MPS > CPU. The device is *not* part of the cache tag: the same weights
  give the same keypoints up to float noise.

Install: `make install` (extras `pose` = ultralytics, `vision` = opencv-python + av). Put the
weights file from the Ultralytics assets release in `weights/` and check its sha256 against the
value in `configs/pose/yolov8n.yaml`.

## Subject selection (`select.py`)
A clip from the ED contains several people (patient, relatives, staff). The model must see one.

| Strategy | Rule | When |
|---|---|---|
| `iou_track` (default) | Link detections into tracks, keep the track present in most frames (ties → larger mean area) | Offline clips with no tracker ID |
| `target_box` | Per frame, the detection with highest IoU to a given box | M9 onwards: the ByteTrack box of the patient, from the clip's `<clip_id>.boxes.npz` (`segmentation.load_clip_boxes`) |
| `largest` | Largest box per frame | Baseline / debugging |
| `most_confident` | Highest score per frame | Baseline |
| `center` | Closest to the frame centre | Fixed close-up cameras |

**Tracking algorithm.** Greedy IoU matching (threshold 0.3), frame by frame. Each track predicts
its box with constant velocity: `pred = last_box + v · (t − t_last)`. Without the prediction a
walking patient missed for two frames had moved far enough that the stale box had zero IoU and
the track broke in two (found by a unit test). Tracks not matched for more than `max_gap` = 5
frames end. Per-frame strategies switch between people when they cross; tracking does not.

## Features (`features.py`)
* **`fill_gaps`**: linear interpolation per joint over gaps ≤ `max_gap` frames. Filled points get
  conf = `min_conf`, so they never look more certain than real ones. Returns a mask of what was filled.
* **`body_normalize`**: centre on the hip midpoint (shoulder midpoint if hips are hidden) and
  divide by the clip-median torso length (shoulder-mid to hip-mid). The output is invariant to
  where the person stands and how far from the camera they are (tested). One scale per clip, not
  per frame: per-frame scaling would hide a collapse, when the torso shortens in the image.
* **`flatten`**: (T, 51) = x, y, conf × 17, the proposal's 51-d per-frame vector.
* **`flip_horizontal`**: mirrors x *and* swaps left/right joints (`FLIP_PERMUTATION`).
  Mirroring alone would leave a "left knee" on the right side of the body.
* **`clip_features`**: named, interpretable features for the classical baselines (M5) and for
  explaining errors.

All distances are in pixels divided by the clip-median torso length; angles are degrees.

| Feature | Definition |
|---|---|
| `detected_frac`, `visibility` | Fraction of frames with any visible keypoint; mean keypoint visibility |
| `trunk_angle_mean/max` | Angle of the hip→shoulder vector from vertical (0° upright, 90° horizontal) |
| `lying_frac` | Fraction of frames with trunk angle > `lying_deg` (60°) |
| `collapse_angle_rise` | Largest trunk-angle increase within any 1 s window (falling over) |
| `hip_drop` | Largest downward hip movement within any 1 s window |
| `speed` | Median hip-midpoint speed, torso lengths / s |
| `sway` | Std of hip x around its linear trend (side-to-side wobble while walking) |
| `jitter` | Median magnitude of the hip's second difference (unsteadiness) |
| `cadence_hz` | Dominant frequency of the left−right ankle distance, 0.3–3 Hz (detrended, Hann window, zero-padded FFT) |
| `stride_amp`, `arm_swing` | Std of the left−right ankle / wrist distance |

A feature that cannot be computed (e.g. no ankles visible) is **NaN, not 0**: 0 would claim
"no movement". The classical models in M5 must impute explicitly.

## Cache (`cache.py`)
`extract_manifest` runs the backend over every clip and writes
`data/<source>/pose_cache/<tag>/<clip_id>.npz` (keypoints, boxes, box_conf, frame_idx, fps,
frame_hw; `fps` is the **video's** rate: the keypoint rate is `keypoint_rate(fps, frame_idx)`, which
`feature_table` uses since M10, ADR-043), inside the source's own tree (sources never share a cache; not in git), plus
`extraction.json` with the backend description (weights hash, versions), the selection settings
and the sampler. `tag` is a hash of those settings. If the folder exists with different
settings, extraction stops with an error rather than mixing two extractions; matching files are
reused unless `--overwrite`. Frames are decoded once per clip (`video_io.iter_frames`), so a
1080p clip never sits fully in memory.

```bash
uv run python scripts/extract_pose.py --data synthetic --pose yolov8n   # writes pose_cache/<tag>/manifest.csv
uv run python scripts/extract_pose.py --data mock_ed --pose yolov8n backend.device=cuda
```
The source's own manifest is changed only with `--update-manifest`.

## Head-box check (follow-up from M3)
`scripts/check_head_boxes.py <images/videos> | --ultralytics-samples` runs the real backend,
draws the de-identification head boxes (`preprocess.privacy`) next to the blurred result, and
writes `outputs/head_box_check/<timestamp>/{sheet.png, people.csv, summary.json}`. There is no
ground truth for head extent, so a person must look at `sheet.png`.

**Run 2026-12-03** (`outputs/head_box_check/20261203-232057/`), on the two photos bundled with
ultralytics (`bus.jpg`, `zidane.jpg`). These are real people seen by the real detector, but **not
CCTV and not mock-ED footage**:
* 5 people with a head box; visually every head was inside its box and blurred, including a
  person cut off by the image edge (1 head keypoint visible).
* Box side / person height for the 3 full-body people: 0.191–0.211 (median 0.21). An adult head
  is roughly 1/7–1/8 of body height (≈0.13–0.14), so the box is ~1.5× the head, the intended margin.
* **Still open:** the check on mock-ED footage (overhead angle, low resolution, motion blur).
  `data/mock_ed/` is empty, so it has not been done. Run the same script on the first mock-ED clips.

## Tests
`tests/unit/test_pose.py` (fast, uses a registered fake backend that "detects" synthetic
walkers): tracking through a 2-frame miss, no bridging of long gaps, `largest` vs `target_box`,
normalisation invariance to translation and scale, pixel-space angles on a 16:9 frame,
zeroed missing joints and centre fallbacks, gap filling, flip, upright vs lying vs collapse
features, NaN when nothing is visible, cadence recovering the synthetic gait frequency, the
class-direction check on synthetic walkers, cache provenance and reuse, cache tag, repeated
sampler indices.
`tests/unit/test_pose_yolo.py` (marked `slow`, skipped without weights): real detection on
`bus.jpg`, RGB handling, video extraction, weights hash in `describe()`, missing-weights error.

## Limitations
* License: ultralytics and its weights are AGPL-3.0; see ADR-023 before any deployment.
* YOLOv8n is the smallest model; accuracy on overhead CCTV is unknown until mock-ED footage
  exists. Larger variants (`yolov8s/m-pose`) are a config change.
* `iou_track` is a simple tracker for offline clips. Live identity over 5-minute re-scoring needs
  ByteTrack (M9).
* Stick-figure synthetic video is not detected reliably by a real detector, so synthetic
  experiments use the generator's pose files, not YOLO output (no detection rate is claimed).
