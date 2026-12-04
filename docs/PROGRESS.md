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
| 5 | `triage/models` + `triage/losses` (pose MLP, classical baselines, TimeSformer, fusion, I3D) | ⏭ next (after review) | — | — |
| 6 | `triage/training` + `triage/calibration` | pending | — | — |
| 7 | End-to-end synthetic experiment (`make smoke`) | pending | — | — |
| 8 | `triage/xai` (GradCAM-ViT, attention rollout, pose attribution) | pending | — | — |
| 9 | `triage/segmentation` + `triage/capture` (MOG2, ByteTrack, clipper) | pending | — | — |
| 10 | `triage/inference` (engine, re-scoring, alerts) + latency benchmark | pending | — | — |
| 11 | `triage/serve` (FastAPI, SQLite audit log, WebSocket) | pending | — | — |
| 12 | `dashboard/` (React + TypeScript) | pending | — | — |
| 13 | GPU server runbook, Docker, phase 1–3 training configs, CVAT import | pending | — | — |
| 14 | Docs completion, defence guide, LaTeX report | pending | — | — |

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

## Open items / risks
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
- The `ml` extra (transformers, xgboost) is not installed yet; install it at M5 and check it resolves with ultralytics' torch.
- Defence guide: backfill questions for ADR-001…010 (still open).
