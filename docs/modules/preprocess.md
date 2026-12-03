# Module: `triage.preprocess` (M3)

**Purpose.** Turn decoded clip frames into model input, and de-identify footage that leaves
secure storage.

```
manifest row ──► ClipDataset ──► read only the sampled frames ──► VideoPreprocessor ──► model
                     │  frame_sampler(num_frames, fps)                │
                     │                                                 ├─ [face blur]  (off for model input)
                     │                                                 ├─ resize: letterbox | center_crop | squash | person_crop
                     │                                                 └─ normalise + layout: uint8 THWC → float32 TCHW
```

| File | Responsibility |
|---|---|
| `temporal.py` | `FrameSampler` protocol `(num_frames, fps) → indices`; `UniformSampler`, `RandomSegmentSampler`, `FixedRateSampler`; `SAMPLERS` registry; `build_sampler`; `uniform_indices` |
| `spatial.py` | `letterbox`, `center_crop`, `squash`, `person_crop`, `square_crop_window`, `union_box`, `resize_frames` (dispatch) |
| `normalize.py` | `NORM_PRESETS` (`unit`, `imagenet`, `kinetics`), `resolve_stats`, `to_model_input`, `from_model_input` |
| `privacy.py` | `head_boxes_from_pose`, `fill_missing_boxes`, `obscure_region` (gaussian / pixelate / solid), `anonymize_frames` |
| `pipeline.py` | `PreprocessConfig`, `VideoPreprocessor`, `build_video_preprocessor` |

Config: `configs/preprocess/default.yaml` (`video.sampler`, `video.train_sampler`,
`video.transform`, `pose.sampler`, `export`).

## Temporal sampling (which frames)
* **Uniform** (val / test / inference): split the clip into N equal segments and take each
  centre frame. For 150 frames and N = 8 that is frames 9, 28, 46, 65, 84, 103, 121, 140. It is
  deterministic, so the same clip always gives the same prediction.
* **Random segment** (training): one random frame per segment. Each epoch shows the model slightly
  different moments of the same clip, a cheap augmentation that keeps coverage of the whole 5 s
  (TSN, Wang et al. 2016).
* **Fixed rate** (pose stream): every k-th frame so that the rate ≈ 15 fps (150 frames at 30 fps → 75).
  It needs the source fps, taken from the manifest's `fps` column, else the video header, else
  `default_fps`. If none is known it raises an error instead of guessing.
* Why 8 frames for the video model: ADR-003. Why sampling lives here and not in `data`: which
  frames to use is a model decision. `ClipDataset` reads all frames unless a sampler is injected.

## Spatial resizing (ADR-012)
CCTV is 16:9 and the model input is 224×224.
* `letterbox` (default until person boxes exist) keeps the whole view undistorted. Cost: the
  patient is small (≈1 % of pixels in the unit test).
* `center_crop` is the usual video-model recipe, but it removes the left and right ~22 % of a
  16:9 view. A test shows a patient near the edge disappearing completely.
* `squash` (the proposal's literal "resize to 224×224") stretches people horizontally by 1.78×,
  which corrupts lean angle and stride: exactly the features we want.
* `person_crop` (target mode after M4) crops one square window around the union of the person's
  per-frame boxes plus a margin, shifted to stay inside the frame. The patient then fills about
  12 % or more of the input in the test. One window per clip, so walking stays visible as motion.

## Normalisation (ADR-013)
`x = (pixel/255 − mean)/std`, then (T,H,W,C) → (T,C,H,W). The `unit` preset reproduces the
proposal's [0,1]. Pretrained backbones expect the statistics of their own pretraining. Those are
not assumed here: M5 reads them from the checkpoint's preprocessor configuration and passes them
as explicit `mean`/`std`. `from_model_input` inverts the transform exactly (tested), for
visualising inputs and GradCAM overlays.

## Privacy (ADR-014)
* Applies to footage that leaves secure storage. It is off for model input, because pallor and
  cyanosis cues are in the face.
* Head location comes from pose keypoints, not a face detector: CCTV faces are small and often
  in profile.
* Box side = max(face-keypoint spread × 2, 0.6 × torso length, 0.6 × shoulder width,
  3 % of frame height) + 4 px padding.
* Missing frames are filled from the nearest box (≤ 15 frames). If still unknown, the whole frame
  is blurred by default. A missed face is a leak; an over-blurred frame is only a nuisance.
* Measured on synthetic data (3,600 frames, 300 clips): every frame had a head box and every
  rendered head was fully covered. Boxes were a median 3.6× the drawn head, because synthetic
  heads are small relative to the torso. **Re-check coverage and box size on real mock-ED footage
  once the pose backend exists (M4).**
* Gaussian blur can leave a recognisable silhouette, and pixelation keeps coarse colour. `solid`
  is the strongest option and should be used for anything published.

## Not in M3 (deliberately)
Augmentations that must change video and pose together (horizontal flip mirrors left and right
keypoints; crops shift coordinates) belong in M6 training, where both streams are available.
Colour/hue jitter is not planned: it would destroy the pallor/cyanosis signal.

## Tests — `tests/unit/test_preprocess.py` (30 tests)
* **Samplers:** known indices, determinism, random-segment bounds, seeding and jitter,
  fixed-rate spacing and fps fallback, max-frames cap, bad parameters.
* **Resizing:**
  - letterbox geometry (126×224 content, padding)
  - patient lost by `center_crop` but kept by letterbox
  - crop window contains the box and stays in frame
  - person crop fills the input
  - dispatch and fallback errors, `union_box`
* **Normalisation:** unit range, ImageNet values, exact round-trip, override rules.
* **Privacy:**
  - head box position and shoulder-based size, NaN at low confidence
  - **every rendered head inside its box** over 90 clips
  - gap filling; blur, pixelate and solid change only the box
  - full-frame blur policy and `keep` policy
* **Pipeline:** output shape and dtype, person crop + face blur, config validation, building from
  the repo YAML, dataset integration giving (8, 3, 224, 224) float32 video and (30, 17, 3) pose.
