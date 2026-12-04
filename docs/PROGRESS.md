# Progress Log

Status of each milestone. Update it at the end of every milestone; numbers come from the gate
run (`make check`).

**Data status:** no real PAHS data yet (ethics approval pending). Every result so far comes
from synthetic data and is a pipeline test only.

## Milestones
| M | Module(s) | Status | Gate result | Docs |
|---|---|---|---|---|
| 0 | Scaffold + `triage/core` (types, registry, config, paths, seed, logging) | ✅ done | 18 tests; ruff + mypy clean | `modules/core.md`, ADR-001…005 |
| 1 | `triage/data` (manifest schema, labels, splits, video I/O, dataset, synthetic source) | ✅ done | +34 tests (52 total) | `modules/data.md`, `data_contract.md`, ADR-006, 007 |
| 2 | `triage/evaluation` (metrics, CIs, calibration, clinical, subgroups, errors, compare, plots, report) | ✅ done | +20 tests (72 total) | `modules/evaluation.md`, `evaluation_protocol.md`, ADR-008, 009 |
| 3 | `triage/preprocess` (temporal sampling, resize, normalise, face blur) | ✅ done | +30 tests (102 total) | `modules/preprocess.md`, ADR-011…015, `defence_guide.md` |
| 4 | `triage/pose` (YOLOv8n-pose backend, subject selection, features, cache) | ✅ done | +25 tests (127 total) | `modules/pose.md`, ADR-016…023, `defence_guide.md` |
| 5 | `triage/models` + `triage/losses` (pose encoder, TimeSformer, fusion, S3D/R(2+1)D, classical baselines, focal/composite losses) | ✅ done | +37 tests (164 total) | `modules/models.md`, `modules/losses.md`, ADR-024…030, `defence_guide.md` |
| 6 | `triage/training` + `triage/calibration` (phased training, checkpoints/resume, imbalance guard, temperature scaling, RED threshold τ) | ✅ done | +19 tests (183 total) | `modules/training.md`, `modules/calibration.md`, ADR-031…034, `defence_guide.md` |
| 7 | `triage/experiments`: end-to-end synthetic run (`make smoke`), one-time test evaluation (ledger), model comparison | ✅ done | +6 tests (189 total) | `modules/experiments.md`, ADR-035, 036, `defence_guide.md` |
| 8 | `triage/xai` (Grad-CAM, attention rollout, gradient-weighted rollout, pose IG / occlusion, permutation importance, sanity checks) + `explain_run` | ✅ done | +21 tests (210 total) | `modules/xai.md`, ADR-037, 038, `defence_guide.md` |
| 9 | `triage/capture` + `triage/segmentation` (MOG2 gate, ByteTrack, arrivals, 5 s clipper) | ✅ done — awaiting review | +23 tests (233 total) | `modules/segmentation.md`, ADR-039…042, `defence_guide.md` |
| 10 | `triage/inference` (engine, re-scoring, alerts that need a nurse, live loop) + latency benchmark | ✅ done — awaiting review | +23 tests (256 total) | `modules/inference.md`, ADR-043…046, `defence_guide.md` |
| 11 | `triage/serve` (FastAPI, SQLite audit log, WebSocket, overdue timer) | ✅ done — awaiting review | +10 tests (266 total) | `modules/serve.md`, ADR-047…049, `defence_guide.md` |
| 12 | `dashboard/` (React + TypeScript: queue, alerts with nurse confirm/dismiss, overdue, watermark); redesign 2026-12-04 | ✅ done — redesign awaiting review | +3 Python tests (269 total); 20 dashboard tests (vitest), tsc strict clean | `modules/dashboard.md`, ADR-050…052, 060, `defence_guide.md` |
| 13 | GPU server runbook, Docker, phase 1–3 training configs, CVAT import | 🟡 setup done — awaiting review; **gate run pending** (needs mock-ED clips + lab GPU) | +26 tests (295 total); ruff + mypy clean | `modules/gpu_server.md`, `sops/gpu_server_runbook.md`, `sops/mock_ed_annotation.md`, ADR-053…057, `defence_guide.md` |
| 14 | Docs completion, defence guide, LaTeX report structure + exporter | ✅ done — awaiting review; **PDF build not run** (no TeX on the Mac) | +19 tests (314 total); ruff + mypy clean | `modules/report.md`, `deployment.md`, `sops/data_handling.md`, `sops/model_maintenance.md`, ADR-058, 059, `defence_guide.md` (M0–M2 backfilled, M14, big picture) |

## Log
### 2026-12-03 — M0–M2
- Set up the environment with uv and Python 3.11. Installed extras: `eval`, `vision`.
- Corrected the proposal (recorded as ADRs):
  - class order by severity
  - patient-level and temporal splits
  - provenance guard
  - RED-threshold decision rule
  - evaluation built before any model
- Synthetic generator: 300 patients ≈ 38 MB (mp4). Split (patients): train 210 / val 45 /
  test 45, of which RED 13 / 3 / 2.
- Sample evaluation report (random demo predictions, watermarked), kept locally in
  `outputs/demo_report_pipeline_test/` (not in git). Figures were inspected and three layout
  issues fixed.
- Initial commit `38f3f3d`.

### 2026-12-03 — literature references corrected (ADR-010)
- Ip et al. 2024 verified by the team (doi:10.1038/s41746-024-01375-3, Stanford, admission
  target, video-only AUROC 0.693 [0.689–0.696], triage clinical data 0.678). Source recorded.
- Proposal's "nurse ≈0.67" marked uncited and not a nurse benchmark.
- Literature values moved out of the `macro_auc` column into `reported_metric` / `reported_value`.

### 2026-12-03 — M3 frame preparation
- Built `triage/preprocess`: samplers (uniform / random-segment / fixed-rate, registry),
  resizing (letterbox default, person crop, centre crop, squash), normalisation (`unit` = the
  proposal's [0,1], plus mean/std presets), face de-identification from pose keypoints, and the
  composed `VideoPreprocessor`. Config: `configs/preprocess/default.yaml`.
- Gate: ruff + mypy clean, **102 tests pass** (30 new in `test_preprocess.py`; 1 sampler test
  moved from data; 1 new synthetic-truth test).
- Interface change: `ClipDataset` samplers now take `(num_frames, fps)`, and no sampler means all
  frames (ADR-011).
- **Bug found by visual check:** head boxes were too small and left the head's edge visible.
  Fixed by sizing from torso length + padding; a regression test asserts full coverage. On 3,600
  synthetic frames: head box in every frame, all heads covered, box median 3.6× the drawn head.
- **Synthetic generator fix (ADR-015):** video is now rendered from the true skeleton, with
  observation noise and occlusions only in pose files. The synthetic dataset was regenerated;
  patient split is now train 210 / val 45 / test 45, RED 14 / 3 / 3 (synthetic, pipeline test only).
- Started `docs/defence_guide.md` with M3 questions.

### 2026-12-03 — M4 pose extraction
- Installed with uv: `pose` extra (ultralytics 8.4.226, torch 2.15.0); `vision` extra now uses
  `opencv-python` instead of `-headless`, because ultralytics needs it (ADR-016).
- Weights: `weights/yolov8n-pose.pt` (not in git), sha256 `c6fa93dd…b641d212` (full hash in
  `configs/pose/yolov8n.yaml`).
- Built `triage/pose`: `PoseSequence` contract in `core.types` (ADR-017), YOLO backend with
  RGB→BGR conversion and telemetry off, subject selection by velocity-predicted IoU tracking
  (ADR-018), body normalisation with clip-level torso scale (ADR-019), named clip features
  (ADR-020), and a pose cache with settings provenance (ADR-021). Scripts: `extract_pose.py`,
  `check_head_boxes.py`. `data.video_io.iter_frames` (single-pass decode) and `.npz` pose loading
  added to `data`.
- Measured on `bus.jpg`: mean keypoint confidence 0.616 with RGB→BGR conversion vs 0.586 without.
- Bugs found by tests and fixed: the tracker split a person after a 2-frame miss (fixed with
  velocity prediction); repeated sampler indices could misalign detections.
- **Head-box re-check (M3 follow-up):** run on the two real ultralytics sample photos,
  `outputs/head_box_check/20261203-232057/`. 5 people, all heads visually inside the box; box side
  0.191–0.211 of person height for the 3 full-body people. **The mock-ED check could not be done:
  `data/mock_ed/` is empty** (ADR-022).
- Gate: ruff + mypy clean, **127 tests pass** (25 new; 4 of them use the real weights and are
  skipped automatically when the weights are missing).
- Not measured: pose accuracy or detection rate on ED / mock-ED footage (no footage exists).

### 2026-12-04 — M4 review
- Head-box sheet (`outputs/head_box_check/20261203-232057/`) reviewed by the team: all faces covered.
- ADR-023 added: Ultralytics AGPL-3.0, academic use vs hospital deployment.

### 2026-12-04 — M5 models and losses
- Installed with uv: `ml` extra (torchvision 0.29.2, transformers 5.25.1; torch 2.15.0 already
  present). XGBoost 3.2.0 was installed, then removed (ADR-030).
- Weights fetched with `scripts/fetch_weights.py` (recorded in `weights/video_weights.json`, not in git):
  TimeSformer-K400 at revision `8aaf40ea…` (pinned in `configs/model/timesformer*.yaml`;
  `pytorch_model.bin` sha256 `bdb26446…`), S3D (`s3d-d76dad2f.pth`), R(2+1)D-18
  (`r2plus1d_18-91a641e6.pth`).
- Built:
  - Contracts in `core.types`: `ModelBatch`, `ModelOutput`, `VideoInputSpec`.
  - `triage/models`: pose encoder, TimeSformer and torchvision 3D-CNN backbones, `TriageNet`
    (pose / video / fusion), freezing schedule, classical baselines (prevalence, logistic
    regression, gradient boosting).
  - `triage/losses`: CE, focal, composite (the proposal's loss with a defined consistency term),
    class-weight schemes.
  - `PoseModelInput` and `feature_table` in `pose.features`; `ClipDataset(pose_units="pixels")`.
- Checked against the real checkpoints: TimeSformer input spec (8 × 224², mean/std) equals the
  checkpoint's own processor. Only the K400 classifier weights are unused when loading the
  backbone. Phase-2 freezing leaves exactly the last 4 of 12 blocks trainable.
- Problems found and fixed:
  - XGBoost + PyTorch in one process crashed or hung (two OpenMP runtimes) → scikit-learn gradient
    boosting (ADR-030).
  - All-NaN features broke gradient-boosting binning → such features are dropped and logged.
  - Focal-loss precision upcast broke the float64 gradient check → only half precision is upcast.
  - transformers 5 no longer exposes the commit hash → the revision is resolved from the cache.
- Gate: ruff + mypy clean, **164 tests pass** (37 new; 3 use the real pretrained checkpoints and
  skip automatically when they are not cached).
- No model has been trained; there are no performance numbers (M6–M7).

### 2026-12-04 — M6 training and calibration
- No new packages.
- Built:
  - `triage/calibration` (no torch): temperature scaling, RED threshold τ with stability flags,
    a split guard (`SplitError`) and `calibration.json`.
  - `triage/training`: phased AdamW training with two learning rates, warmup + cosine, AMP on
    CUDA, gradient accumulation and clipping, validation-only early stopping, atomic checkpoints
    with exact resume, oversampling, and the **imbalance guard (M5 open item, ADR-031)**.
  - `run_experiment`, `scripts/train.py`; configs `train/default`, `train/timesformer_phases`,
    experiments `smoke_synthetic` (updated) and `timesformer_pose`.
- `core.registry` now skips `_`-prefixed config keys (`_source` added by `load_config`).
- Bugs found by tests and fixed:
  - the imbalance guard read `{RED: 5}` as uniform and let the proposal's stacked combination
    through;
  - a temperature fit on perfectly separated validation data returned an arbitrary T, now flagged
    `degenerate`.
- Pipeline checks on synthetic data (watermarked, not results), in `outputs/runs/`:
  - `smoke_synthetic/20261204-105900`: pose model, 3 epochs, MPS.
  - `timesformer_pose/20261204-105905`: the real TimeSformer-K400 fusion model through all three
    phases, 2 steps each. Trainable parameters 259,846 → 40,430,854 → 121,518,598.
  - Both flag τ as unstable: 3 RED clips in synthetic validation.
- Gate: ruff + mypy clean, **183 tests pass** (19 new).
- Not measured: training memory and speed on the lab GPU; any performance.

### 2026-12-04 — M7 end-to-end synthetic run
- No new packages.
- Built:
  - `triage/experiments/final_eval.py`: load a run, predict the test split, apply the run's own
    T and τ, write a full report per model plus a model comparison. **Test-access ledger**
    (`test_access.json`, `TestReuseError`, `--force` recorded and shown in the report; ADR-035).
  - `triage/experiments/smoke.py` + `scripts/smoke.py` + `make smoke`: synthetic data →
    5 models trained and calibrated on validation → one test evaluation → watermarked
    `SUMMARY.md`. Refuses non-synthetic data.
  - `scripts/evaluate.py` (CLI for final evaluation; `--research` checks provenance before the
    ledger is claimed).
  - `configs/smoke/default.yaml`, `configs/model/fusion_tiny.yaml` (random-init tiny fusion model,
    pipeline test only), `configs/train/smoke_phases.yaml`.
  - `synthetic.prepare` (shared by `make_synthetic.py` and the smoke run); module-level
    `predict_logits` in the trainer.
- Bugs found by the smoke run and fixed (ADR-036):
  - with 3/3 RED test cases detected, the bootstrap CI was [1, 1] and the report said the RED
    sensitivity target was "met (whole CI)". The status now uses the wider of the bootstrap and
    Wilson CIs (3/3 → [0.44, 1], "point estimate only"); regression test added.
  - `compare_models` used one τ for every model; it now uses each model's own validation τ.
  - the summary showed only sensitivity, which made the prevalence model (alerts on everyone)
    look perfect; specificity and alert rate were added.
- `make smoke` measured on the Mac M2 (CPU): **127 s** total (training 20 s, evaluation 107 s),
  `outputs/smoke/20261204-112246/` (watermarked; not results). It matches the earlier run
  `20261204-111812` exactly. Test set: 45 clips, 3 RED; every τ is flagged unstable; tier
  "insufficient RED cases". Gate target "< 10 min" met.
- Gate: ruff + mypy clean, **189 tests pass** (6 new, 4 of them in the slow integration test).
- Not measured: any performance on patient data.

### 2026-12-04 — M8 explainability
- No new packages.
- Built:
  - `Explanation` contract in `core.types`.
  - `triage/xai`: Grad-CAM (TimeSformer tokens at the last block's input; 3D-CNN feature maps),
    attention rollout through divided space-time attention, gradient-weighted rollout (Chefer et
    al. 2021, the primary map), pose integrated gradients, joint and modality occlusion,
    permutation importance for the classical baselines, the Adebayo randomisation check,
    watermarked sheets.
  - `triage/experiments/explain.py` + `scripts/explain.py`; the `make smoke` explanation step;
    `scripts/check_xai_localisation.py`; `configs/xai/default.yaml`.
- **M5 bug found and fixed (ADR-037):** a TimeSformer used with a frame count different from its
  checkpoint ran without error but split tokens with the old count (wrong attention). Fixed by
  setting the shared config's `num_frames`; a regression test compares against a native model.
  The smoke metrics are unchanged (`fusion_tiny` uses its native count).
- **Method check, measured** (`outputs/xai_checks/20261204-115654/pointing.json`, toy task with
  planted evidence, 5 seeds, chance 1/16): pointing accuracy
  - Grad-CAM 0.741 (min 0.015);
  - gradient-weighted rollout 1.000;
  - rollout 1.000;
  - with a distractor: 0.596 / 0.991 / 1.000.

  So the primary map is gradient-weighted rollout. These figures check the methods, not the model.
- Other decisions (ADR-038): the IG baseline is joints at the body centre (the all-zero baseline
  breaks completeness); test clips may be explained only after the final evaluation; frames
  of non-synthetic data are obscured on sheets.
- `make smoke` (`outputs/smoke/20261204-115843/`): 130 s total, explanations 4.2 s; metrics
  identical to M7. The random-init `fusion_tiny` rollout maps are flagged nearly flat, as expected.
- Gate: ruff + mypy clean, **210 tests pass** (21 new: 18 xai, 1 TimeSformer frame-count
  regression, 2 integration).
- Not measured: explanation behaviour on the pretrained TimeSformer and on real footage; face
  blur placed exactly in the letterboxed frames (M10).

### 2026-12-04 — M9 entrance segmentation
- No new project packages (uses OpenCV and scipy, already installed). **Environment incident:** importing
  `ultralytics.trackers` made ultralytics auto-install `lap` 0.5.14 into `.venv` without asking.
  It was used once for the reference check below, then removed (`uv pip uninstall lap`). The pose
  backend now sets `YOLO_AUTOINSTALL=false` (ADR-040).
- Built:
  - `ClipSegment` contract in `core.types`.
  - `triage/capture`: `Frame`, sources `file` / `stream` (RTSP / webcam, reconnects, credentials
    masked in provenance) / `array`, `FrameBuffer`.
  - `triage/segmentation`:
    - `MotionGate` (MOG2; skips the detector only when nobody is tracked, ADR-039);
    - detectors `yolo_pose` (confidence 0.1, ADR-041), `motion_blobs` and `scripted` (pipeline test);
    - our own ByteTrack (Kalman filter, two-stage association, scipy matching, ADR-040);
    - `EntryZone` and `ClipRecorder` (5 s clip, 1 s pre-roll, streamed mp4 and box sidecar, ADR-042);
    - `Segmenter` with `segments.csv`, `segmentation.json` and the source-location guard;
    - synthetic entrance scenes with truth.
  - `scripts/segment.py` (file / stream / `--demo`), `scripts/check_bytetrack_reference.py`;
    `configs/segmentation/{default,synthetic}.yaml`.
- **M9 gate (synthetic fixture, test `test_gate_fixture_entries_clips_and_stable_ids`):** 2 people
  walk in, 1 appears inside and crosses one of them, then the lights switch on. Result: exactly 2
  arrivals → 2 clips of 50 frames (5 s at 10 fps); entry within 2 frames of the truth; every clip box
  on the correct person (no ID switch through the crossing); the lighting change caused no arrival.
- **Reference check, measured** (`outputs/segmentation_checks/20261204-122800/`, synthetic detections,
  20 scenarios): our ByteTrack and ultralytics 8.4.226's `BYTETracker` output the same 6,531
  detections, and their IDs map one-to-one in every scenario. In 8 of 20 scenarios both give more IDs
  than people (crossings, no appearance model).
- Bugs found and fixed:
  - the test-only blob detector absorbed people into the background (OpenCV's automatic learning
    rate is high in the first frames) → fixed slow rate;
  - mypy found `cv2.resize(..., cv2.INTER_AREA)` passed positionally into `dst`, so the gate's
    interpolation setting was ignored → keyword argument.
- Demo `scripts/segment.py --demo` (`outputs/segmentation_demo/20261204-122808/`): 2 synthetic
  arrivals → 2 clips; contact sheet checked visually (pre-roll empty, boxes on the arriving person).
- Gate: ruff + mypy clean, **233 tests pass** (23 new: 19 segmentation including 1 with the real
  YOLO weights, 4 capture).
- Not measured: detection rate, ID switches, arrival recall/precision, the gate's compute saving
  and latency on real or mock-ED entrance footage.

### 2026-12-04 — M10 live inference, re-scoring, alerts, latency
- No new packages. The work was interrupted once by a usage limit; it was resumed from the files on
  disk and checked again by the full gate.
- Built:
  - Contracts in `core.types`: `Alert`, `AlertStatus`, `TriageEvent`. The `Prediction` docstring was
    corrected to `p_RED >= τ` (the evaluation's rule).
  - `triage/inference`:
    - `load_bundle`, plus a deployment guard (`DeploymentError`: no non-PAHS model on a PAHS stream);
    - `InferenceEngine`: one streaming decode; pose with segmentation's tracked box; per-stage timing;
      pose-settings check against the training cache; quality flags;
    - `Rescorer`: bounded history, trend, overdue;
    - `AlertManager`: two rules, one card per patient, escalation, cooldown, acknowledgement by a
      named nurse only, every decision logged;
    - `LiveTriage`: worker thread with a blocking bounded queue; `predictions.csv`, `events.jsonl`,
      `live.json`;
    - pipeline-test tools in `synthetic.py`.
  - Segmentation: periodic `rescore` clips and an `on_segment` callback (off by default, ADR-044).
  - Shared train/serve preparation: `training.data.video_pipeline` / `pose_pipeline`,
    `pose.features.clip_feature_row` (ADR-045).
  - `preprocess.spatial.resize_geometry`, `core.config.load_group_config`.
  - `scripts/live.py` (`--demo`), `scripts/benchmark_latency.py`; `configs/inference/{default,synthetic}.yaml`.
- **M4 bug found and fixed (ADR-043):** pose-cache features used the video fps (30) for 15 Hz
  keypoints, so speeds were doubled and cadence halved. It was confirmed by a check and covered by a
  regression test. No existing number changes (synthetic runs use full-rate `.npy` pose).
- **M10 gate (test `test_gate_deteriorating_track_triggers_rescore_alert_that_waits_for_a_nurse`):**
  synthetic scene, 330 frames at 10 fps; a person walks in, stands, and slumps to lying between frames
  100 and 220. Results:
  - 1 arrival clip and re-score clips every 3 s of the same track, all scored on the worker thread
    with none dropped;
  - p_RED < 0.05 at first and ≥ τ at the end;
  - one alert card, still PENDING at the end of the stream; an empty nurse id is refused;
    confirmation by `N07` is logged;
  - latency recorded for every clip.

  Control scene: no alert. Demo `outputs/live_demo/20261204-125416/`: 11 clips; p_RED 0.003 at
  t = 18 s, 0.989 at t = 21 s (τ 0.965); one `red_threshold` alert raised by a re-score clip.
  The trend → escalation path is covered by a unit test with controlled scores: the calibrated
  synthetic posture model is too sharp to give an intermediate score in the scene. Synthetic
  pipeline test, not results.
- **Latency, measured on the Mac M2** (`outputs/latency/`; synthetic 1080p30 5 s clips with painted
  boxes, 10 timed clips; **not the deployment GPU**):

  | Run | Model, device, pose batch | p50 | p95 | Peak RSS |
  |---|---|---|---|---|
  | `20261204-125429` | fusion_tiny, CPU, batch 16 | 2.75 s | 2.84 s | 1664 MB |
  | `20261204-125521` | fusion_tiny, CPU, batch 4 | 2.79 s | 2.91 s | 929 MB |
  | `20261204-125644` | TimeSformer-K400 fusion, CPU, batch 4 | 3.48 s | 3.79 s | 1537 MB |
  | `20261204-125742` | TimeSformer-K400 fusion, MPS, batch 4 | 1.64 s | 1.67 s | 1407 MB |

  Pose detection is the largest stage: 2.5–2.6 s on CPU, 1.07 s on MPS. On MPS the TimeSformer
  model takes 0.27 s. `pose_batch: 4` became the live default because it uses 44 % less memory for
  +1.3 % latency.
- Gate: ruff + mypy clean, **256 tests pass** (23 new: 17 inference, 1 pose regression, 4 resize
  geometry, 1 segmentation re-score).
- Not measured: latency on the lab RTX 3060 (2 s target); the trend rule's and cooldown's
  sensitivity and alert burden (no labelled serial data); anything on real or mock-ED footage.

### 2026-12-04 — M11 server, audit log, WebSocket
- No new packages (FastAPI, uvicorn, httpx and websockets were already installed with the `serve` extra).
  `sqlmodel` in that extra is unused: the store uses the standard library `sqlite3` (ADR-048).
- Built:
  - `triage/serve`:
    - `AuditStore`: SQLite; `events` append-only by trigger and hash-chained; `sessions`; `alerts` card
      state; one data source per file;
    - `StreamClock` / `ClockedSource`;
    - WebSocket `Hub` with bounded per-client queues and `gap` messages;
    - `TriageService`: store before publish, pipeline thread, overdue timer, acknowledgements including
      alerts from an earlier session;
    - `create_app`: `/health`, `/queue`, `/alerts`, `/alerts/{id}`, `POST /alerts/{id}/ack`,
      `/predictions`, `/events`, `/sessions`, `/audit/verify`, `/ws`.
  - `scripts/serve.py` (`--demo`); `configs/serve/{default,synthetic}.yaml`.
- **M10 open item closed (ADR-047):** `check_overdue` now runs on a timer (30 s) driven by stream time.
- **M10 bug found by the M11 gate and fixed (ADR-047):** on a fast replay a track was reported
  `rescore_overdue` while its next re-score clip waited in the inference queue. `LiveTriage` now caps
  "now" at the oldest cut-but-unscored clip. The gate fails without the fix and passes with it.
- **M11 gate (test `test_gate_live_scene_over_websocket_rest_and_audit_log`):** the M10 deterioration scene
  runs behind the server. Over the WebSocket the client receives:
  - every prediction;
  - the `red_threshold` alert, pending;
  - the REST confirmation by `N07`;
  - after the stream ends, exactly one `rescore_overdue` from the timer.
  
  `seq`s are ordered and unique, and every message is watermarked. The audit log holds exactly the live
  loop's events, and its chain verifies.
- Demo under uvicorn (`outputs/serve_demo/20261204-142513/`, synthetic, real-time replay):
  - 11 clips scored; alert created at t = 21.0 s ("p_RED 0.99 ≥ τ 0.96"), updated at 24–33 s;
    `rescore_overdue` at t = 38.1 s;
  - a blank nurse id gave 422, confirmation by N07 gave 200, a second decision gave 409;
  - `/audit/verify`: ok, 18 events checked; peak RSS 244.7 MB on the Mac M2.
  
  Pipeline test, not results.
- Gate: ruff + mypy clean, **266 tests pass** (10 new in `test_serve.py`; 9.0 s on the Mac M2).
- Not measured: server load with several cameras or dashboards; behaviour on real or mock-ED streams.

### 2026-12-04 — M12 nurse dashboard
- New packages (dashboard only, `dashboard/package.json`, pinned with `package-lock.json`): react 19.3.1, react-dom
  19.3.1; build/test only: vite 8.4.1, @vitejs/plugin-react 6.3.1, typescript 7.0.2, vitest 5.1.2, happy-dom 21.0.4,
  @testing-library/react 16.3.3, @types/react(-dom). No Python packages.
- Built:
  - `dashboard/`:
    - `api/`: `contract.json`, types, REST client;
    - `state/`: pure reducer + `useTriage` hook (WebSocket with back-off, REST re-reads, throttled queue,
      health poll);
    - components: status bar and problems banner, watermark, alert cards with a two-step named-nurse
      decision, queue, not-re-assessed panel, recent decisions.
  - Server side:
    - `create_app(dashboard_dir=...)` serves the build at `/ui/` (same origin, no CORS, ADR-050);
      `scripts/serve.py` mounts `dashboard/dist` when built;
    - queue rows carry `suggested` and calibrated `probs`.
  - `make dashboard-install / dashboard-check / dashboard-build`.
- **M10 bug found while building the queue and fixed (ADR-051):** the engine's `suggested` class was the argmax,
  not the evaluation's rule at τ. It could show RED for an unflagged clip, or GREEN for a flagged one. It now uses
  `predict_labels` (`suggested_class`); the argmax is kept in `meta["argmax"]`. Regression test covers both
  directions. No reported number changes (the evaluation already used the rule).
- **Bug found by the dashboard tests and fixed:** the "last update … s ago" text was dropped when the last-sync
  time was 0 (falsy check).
- Live check under uvicorn, synthetic demo (pipeline test, not results):
  - `outputs/serve_demo/20261204-144232/`: recorded session `dashboard_recording.json` (16 WebSocket messages,
    `hello` → `rescore_overdue`). N07's confirmation returned 200; a second decision returned 409 "already
    confirmed by N07". `/ui/` returned 200 and `/` returned 307 → `/ui/`. `dashboard_end.png`: patient RED at τ 0.96,
    "not re-assessed", decision listed. Server peak RSS 236.9 MB.
  - `outputs/serve_demo/20261204-144339/dashboard_pending.png`: the pending alert card at stream time 00:21.

  Screenshots from headless Chrome, inspected; two layout issues fixed.
- Gates:
  - `make check`: ruff + mypy clean, **269 tests pass** (3 new: dashboard contract, `/ui` serving, suggested-class
    rule), 63 s.
  - `make dashboard-check`: tsc strict clean, **20 vitest tests pass**, 1.8 s, largest process 215 MB.
  - `make dashboard-build`: bundle 237.8 kB JS (74.5 kB gzip) + 4.1 kB CSS, 219 MB.
- Not measured: browser tab memory; behaviour with several dashboards or cameras; usability with nurses; any
  browser other than headless Chrome.

### 2026-12-04 — M13 GPU server, Docker, phase configs, CVAT import (setup only)
- No new packages. CVAT XML is read with the standard library.
- **What could be done on the Mac is done. The plan's M13 gate (phase 1 on mock-ED clips on the lab GPU)
  has not run.** No mock-ED recording exists, and the GPU server was not used.
- Built:
  - `triage/data/cvat.py`: "CVAT for video 1.1" reader. It checks the format against CVAT's documentation
    (read 2026-12-04) and refuses what the documentation leaves open: a start frame, a frame filter, a
    non-video mode, a version other than 1.1, a changing patient attribute (ADR-054).
  - `triage/data/sources/mock_ed.py` (`SOURCES["mock_ed"]`):
    - import checks against the video (frame count, size, required attributes, one acuity per
      encounter; warnings for entry at frame 0 and for actors in several encounters);
    - one 5 s clip per patient track, with the segmenter's window (1 s pre-roll; a test keeps the configs
      equal) and its box sidecar;
    - one decoding pass per recording; refuses inputs from outside `data/mock_ed/`; `build_info.json`
      with input hashes (ADR-055).
  - `triage/data/build.py` + `scripts/build_manifest.py`: generic adapter → label map → split → leakage
    → manifest. `scripts/annotate_cvat_import.py`. `video_io.Mp4Writer`.
  - `triage/training/gpu.py`:
    - `collect_env`: versions, GPU, `nvidia-smi`, OpenCV, stale-image check, one matmul;
    - `check_weights`: re-hashes every recorded weight file;
    - `probe_memory`: peak memory and step time per phase × batch size with the real model, loss, AMP and
      freezing (ADR-056).

    Scripts: `scripts/check_gpu_env.py`, `scripts/probe_gpu_memory.py`.
  - Configs (ADR-057):
    - `train/timesformer_phase1.yaml` (identical to phase 1 of the 3-phase schedule; tested);
    - `train/gpu_smoke.yaml`;
    - experiments `gpu_smoke_synthetic`, `mock_ed_phase1`, `mock_ed_phases`, `pahs_phases` (config only;
      the PAHS adapter waits for the export);
    - `configs/data/mock_ed.yaml` rewritten for the adapter.
  - Docker (ADR-053):
    - `docker/Dockerfile`: environment only, `uv sync --locked`, lock hash stored;
    - `docker/compose.yaml`: checkout bind-mounted, host user, one NVIDIA GPU;
    - an allow-list `.dockerignore`;
    - `make gpu-image / gpu-env / gpu-smoke`.

    The locked torch 2.15.0 Linux wheel depends on `nvidia-*-cu13`, so the server driver must support
    CUDA 13.
  - `scripts/fetch_weights.py --pinned`: the server downloads the revision pinned in the configs and
    never re-pins it. Without the flag, the script would take the hub's current `main` and rewrite the
    configs, which risked different weights on the server.
  - Docs:
    - `docs/sops/gpu_server_runbook.md`, `docs/sops/mock_ed_annotation.md`, `docs/modules/gpu_server.md`;
    - ADR-053…057;
    - M13 defence-guide questions;
    - architecture, data contract, data and training module docs, README.
- **Checked on the Mac M2:**
  - `scripts/check_gpu_env.py` (`outputs/env_check/20261204-152009/env.json`): all 6 recorded weight files
    hash `ok` (YOLOv8n-pose, TimeSformer config / preprocessor / weights, S3D, R(2+1)D); CUDA not
    available; device MPS;
  - `scripts/annotate_cvat_import.py` stops with "no recordings.csv" (exit 1), as intended while
    `data/mock_ed/` is empty.
- **Not run, by choice (low memory):**
  - the Docker daemon: **the image has not been built**; the Docker files are covered by static tests only;
  - the memory probe and `gpu_smoke_synthetic` with the real TimeSformer. M6 already ran that model through
    all three phases on MPS; the probe's code path is tested on `fusion_tiny`.
- Gate: ruff + mypy clean, **295 tests pass** (26 new: 14 CVAT / mock-ED, 12 GPU setup), 65.7 s on the
  Mac M2.
- Not measured: anything on the GPU server (memory per phase, batch size, epoch time, latency); the importer
  on a real CVAT export; anything on mock-ED footage.
- Next: on the lab server, follow the runbook steps 0–6 (build, env check, acceptance test, memory probe).
  Record mock-ED and annotate it (SOP). Then run the M13 gate, `mock_ed_phase1`.

### 2026-12-04 — M14 documentation, defence guide, LaTeX report (structure; no results)
- No new packages. **No result was written into the report.** Real PAHS data does not exist, so every
  result position prints a red "[not yet measured]".
- Built:
  - `triage/evaluation/latex_export.py` + `scripts/export_report.py` (ADR-058). It reads one
    `scripts/evaluate.py` output folder and writes `report/generated/` (gitignored):
    - `results.tex` with `\setresult{<model>/<key>}` for the keys in `RESULT_KEYS`; the reference
      model is aliased `ref/`;
    - booktabs tables: model comparison, per-class, confusion, targets, triage errors, subgroups,
      errors by activity, and latency with its device;
    - copied evaluation figures;
    - `export.json` with the SHA-256 of every `metrics.json`.

    Provenance: `--research` refuses non-PAHS data, a plain export refuses PAHS, and mixed sources are
    refused, all before anything is written. A non-PAHS export prints the watermark in every page
    header. The exporter replaces only its own earlier output.
  - `report/`:
    - `main.tex`, `preamble.tex` (result macros, placeholders, watermark, targets);
    - front matter;
    - chapters 1–8 (introduction, literature, theory, methodology, system design, results, discussion,
      conclusion);
    - appendices: A (ADRs, generated by `scripts/make_adr_appendix.py`), B (reproducibility),
      C (ethics and privacy);
    - `references.bib`, `README.md`.

    Methodology, theory and system design are written from the docs and ADRs. The results chapter
    contains only macros. Content only the team can write is marked `\teamtodo{}` (blue): names,
    supervisors, ethics approval, the proposal's literature review, interpretation of real results.
  - `make report` (latexmk), `make report-adr`, `make report-clean`.
  - Docs:
    - `docs/modules/report.md`;
    - `docs/deployment.md` (clinical-use blockers in one table);
    - `docs/sops/data_handling.md` (draft; ethics details are `[TEAM]` items);
    - `docs/sops/model_maintenance.md`;
    - defence guide: big-picture questions, M0–M2 backfilled (ADR-001…010), M14;
    - ADR-058, 059;
    - architecture, evaluation protocol §7, evaluation module doc, README.
- Checked:
  - the exporter on the existing smoke reports (`outputs/smoke/20261204-115843/reports`, synthetic) and
    the M10 latency file, written to the scratchpad only: watermark flag set, tables written;
  - `--research` on the same reports stops with `ProvenanceError`.

  `report/generated/` is empty in the repository.
- **Not run:** a LaTeX build. The Mac has no TeX distribution, and it was not installed (ADR-059). Instead,
  `tests/unit/test_report.py` checks:
  - inputs resolve and every file is used;
  - citations exist, and every `\ref` has a `\label`;
  - braces and environments balance;
  - only exported keys, tables and figures are used;
  - no decimal number in the results chapter;
  - targets equal `configs/eval/default.yaml`;
  - Appendix A matches the ADR file;
  - every package has a module doc, every cited ADR exists, and the defence guide covers M0–M14.
- Gate: ruff + mypy clean, **314 tests pass** (19 new), 68.7 s on the Mac M2.
- Next (needs the user or the team):
  - build the PDF once on a machine with TeX Live (or Overleaf) and fix what the static checks cannot
    see;
  - check every bibliography entry except Ip et al. against the publisher;
  - fill the `\teamtodo` items and the `[TEAM]` items of the data-handling SOP;
  - apply the department's official template.

  The M13 gate (phase 1 on mock-ED on the lab GPU) is still pending.

## Open items / risks
- TimeSformer fine-tuning memory on the lab GPU is not yet measured. Run `scripts/probe_gpu_memory.py` on the
  server and set `batch_size` / `grad_accum` / gradient checkpointing from it (ADR-056). The current values
  are placeholders.
- **M13 gate pending:** the image has not been built, and no step of `docs/sops/gpu_server_runbook.md` has run on
  the server. The phase-1 run on mock-ED needs recordings + CVAT annotation first. Record what had to change
  on the first server session.
- The server driver must support CUDA 13 (locked torch wheels). If it cannot, torch must be re-locked (ADR +
  rebuild).
- The CVAT importer is tested on hand-written XML only: check it on the first real export (ADR-054).
- Mock-ED splits group by encounter, not actor (appearance leakage, ADR-055). Add actor-disjoint splits
  before mock-ED is used for anything beyond engineering tests.
- Pose extraction does not yet read the box sidecar (`target_box`) for manifest clips. Mock-ED clips with
  several people may need it.
- The report must call the 3D-CNN baseline "S3D (I3D family, RGB only)" (ADR-028).
- Licensing (ADR-023): choose a project LICENSE compatible with AGPL-3.0, and decide AGPL
  release vs Enterprise License vs Apache-2.0 backend before any PAHS deployment.
- The PAHS export must include **nurse triage category** and **arrival timestamps**; the
  nurse comparison and the temporal split depend on them.
- Proposal text: cite a source for the nurse ≈0.67 figure or drop it; check that the 59 % nurse
  accuracy citation [20] (a paediatric hospital) fits an adult-only study.
- Unmapped EMR outcomes (LAMA, referral, transfer) need a decision from the clinical supervisors.
- Sample size: at ~110 patients/day, 2 months of collection gives roughly 330 RED patients.
  That is close to the 300 gate.
- Head-box coverage: checked on real photos (ADR-022), but **must be re-checked on the first
  mock-ED clips** (`scripts/check_head_boxes.py <clips>`) before any footage is exported.
- Pose quality on overhead CCTV is unknown; if YOLOv8n is weak on mock-ED, try `yolov8s/m-pose`
  (config change).
- `person_crop` vs `letterbox` is an ablation to run on real data (ADR-012).
- **Report PDF not yet built** (ADR-059): run `make report` on a machine with TeX Live / Overleaf once and fix
  any error the static checks cannot catch (undefined macro, missing package).
- Bibliography: only Ip et al. 2024 is verified. Check all other `report/references.bib` entries against the
  publisher, and add the proposal's references after checking each one.
- Report: fill the `\teamtodo{}` items. Apply the department's official template (margins, fonts, title page);
  `preamble.tex` holds defaults only.
- Data-handling SOP: fill the `[TEAM]` items (approval number, consent model, retention, access list) from the
  ethics approval before any PAHS data is touched.
- Explanation figures and the error gallery are not exported to the report; they need face-blurred PAHS frames
  first (ADR-038).
- Segmentation (M9) settings are not tuned for any real camera. On the first mock-ED recordings:
  draw the entrance polygon and ROI for each camera; check `min_fg_frac`, `track_buffer_s` and
  `stride`; then measure arrival recall/precision, ID switches and `detector_call_share` against
  hand-marked arrivals.
- XAI sheets obscure whole frames for non-synthetic data. M10 now provides frame indices and
  `video_geometry` in `Prediction.meta` (`resize_geometry`); using them for exact face blur on sheets is
  still to do (ADR-038).
- Latency on the lab RTX 3060 is not yet measured: `scripts/benchmark_latency.py --run <run> --device cuda`.
  If the 2 s target is missed, start with pose (largest stage; ADR-045).
- Alert settings (trend δ 0.15, 30 min cooldown, margin 0.10) are unvalidated. Agree them with the
  clinical supervisors and measure alert burden on mock-ED (ADR-046).
- **Deployment blocker (ADR-049):** the server has no authentication or TLS (localhost only; the nurse id
  is self-declared). Per-nurse login through the hospital's system, TLS and an audit-log retention
  policy are needed before any PAHS use.
- Audit hash chain is not anchored outside the server (ADR-048): decide on a daily export or printout of
  the last hash.
- Serving is one camera pipeline per process, so one dashboard tab per camera. Decide how several entrance cameras
  are served. This was listed for M13 and is still open: it needs the PAHS camera layout.
- `sqlmodel` in the `serve` extra is unused; drop it at the next dependency change.
- ultralytics 8.4 logs a "'half' is deprecated" warning on every pose call (from the M4 backend passing
  `half=`). It is harmless but noisy in live logs; pass `half` only when true.
- Dashboard (ADR-050): the live camera overlay, XAI views and per-patient score history are deferred. They need a
  server endpoint for frames/explanations with face blur first (ADR-038).
- Dashboard wording, layout and alert burden: review with the clinical supervisors, then a usability session on
  mock-ED before any use.
- Alert cards and `predictions.csv` written before M12 hold argmax suggestions (ADR-051); regenerate any demo
  output that is shown.

### 2026-12-04 — M12 dashboard redesign (look only, ADR-060)
- Display layer only. `api/`, `state/`, `contract.json` and the tests are unchanged:
  - `components/*` and `styles.css` rewritten;
  - `lib/format.ts` has plain alert labels and a p_RED tooltip helper.
- Layout:
  - the pending alerts come first, across the full width;
  - large solid RED / YELLOW / GREEN badges, always with their text;
  - alert cards read "RED · Patient #1 · arrived 00:01", with the numbers in a collapsed *Details*;
  - "RED risk" and "RED alert level" on screen; p_RED, τ and the temperature in tooltips and *Model details*;
  - the queue does not wrap;
  - local font stack and a 4-px spacing scale.
- The diagonal watermark overlay is removed. The fixed PIPELINE TEST banner stays (ADR-060; defence
  guide entry added).
- Gate:
  - `make dashboard-check`: tsc strict clean, **20 vitest tests pass** (unchanged), 1.4 s, 220 MB;
  - `make dashboard-build`: 241.1 kB JS (75.3 kB gzip) + 10.4 kB CSS (2.8 kB gzip), 214 MB.
- Live check under uvicorn (synthetic demo, pipeline test): `outputs/serve_demo/20261204-155206/`
  (`dashboard_redesign_end.png` after N07's confirmation).
- Before/after screenshots: `outputs/dashboard_redesign/20261204/{before,after,after_narrow_900px}/`. Both sets
  show the same states of the recorded M12 session (`4_busy` adds copies of its queue row, for layout
  only). They are a design review, not results.
- Not done: wording review with the clinical supervisors and a usability check with nurses (open item,
  unchanged). Not tested in browsers other than headless Chrome.

### 2026-12-04 — M12 dashboard polish (ADR-060)
- The separator dot between the badge and "Patient #1" on alert cards is removed.
- Alert cards are more compact:
  - the plain line sits in the header row;
  - Confirm, Dismiss and *Details* share one row;
  - padding and button height are smaller;
  - queue rows are 10 px tighter.
- At 1440×900, with two alerts pending, the six-row layout queue fits without scrolling.
- "Not re-assessed" now names patients "Patient #N" (camera in small text), like the rest of the screen.
  - Test updated: `dashboard.test.tsx` looks for "Patient #1" in that panel instead of "entry · #1".
- Gate:
  - `make dashboard-check`: tsc strict clean, **20 vitest tests pass**;
  - `make dashboard-build`: 241.1 kB JS (75.3 kB gzip) + 10.7 kB CSS (2.9 kB gzip).
- Screenshots: `outputs/dashboard_redesign/20261204/after_polish_1440x900/`.
