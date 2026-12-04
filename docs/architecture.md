# System Architecture

## 1. Pipeline (runtime view)

```
 CCTV (entry + overhead, 1080p30)
   │  capture/      Frame iterator (RGB, t, wall time) from file / RTSP / webcam; rolling 3 s buffer
   ▼
 segmentation/      MOG2 gate (skip detector on an empty scene) → YOLOv8n-pose boxes (conf 0.1) → ByteTrack IDs
                    → arrival = new track first seen in the entrance zone → 5 s clip (1 s pre-roll) + box sidecar
   ▼
 preprocess/        sample frames (8 uniform/random-segment for video, 15 fps for pose); letterbox or person-crop
                    to 224²; normalise → float32 T×C×H×W (numpy); face blur only for exported footage
   ▼
 pose/              YOLOv8n-pose → one subject per clip (IoU tracking) → PoseSequence (17 COCO kps) → body-normalised features
   ▼
 models/            TimeSformer (video CLS 768-d)  ⊕  pose encoder (64-d)  → fusion head → 3 logits (+ pose aux head)
                    baselines: pose-only, video-only, S3D / R(2+1)D, pose features + LR / gradient boosting, prevalence
   ▼
 calibration/       temperature scaling → calibrated probs;  τ chosen for target RED sensitivity
   ▼
 inference/         Prediction per clip; per-track rolling re-score every 5 min; alert rules + cooldown
   ▼
 serve/             FastAPI (REST + WebSocket); every event stored first in a SQLite audit log (append-only,
                    hash-chained), then pushed; overdue re-score check on a timer; acks need a named nurse
   ▼
 dashboard/         React + TypeScript, served by the API server at /ui/ (same origin): patient queue (class at τ),
                    pending alerts (a named nurse confirms/dismisses), not-re-assessed list, PIPELINE TEST watermark
                    deferred (ADR-050): live overlay and XAI views. xai/ supplies gradient-weighted rollout (primary),
                    Grad-CAM, rollout and pose attribution offline; serving them needs face-blurred frames first
```

## 2. Research view (offline)

```
 data/sources/<adapter>  →  manifest (validated schema)  →  splits (patient-level, temporal)
        │                                                        │
        ▼                                                        ▼
 extract_pose (cached)  →  ClipDataset  →  training/ (phase 1-3)  →  checkpoints
                                                                     │
                                       calibration/ (on validation) ◄┘
                                                                     │
                                       evaluation/ (on test only)  ◄─┘  → metrics.json, figures, report
                                                                     │
                                       evaluation.latex_export  ◄────┘  → report/generated/ → LaTeX report (M14)
```
`experiments/` drives the last step: `evaluate_runs` evaluates each run's test split once
(ledger, ADR-035). `make smoke` runs the whole research view on synthetic data in one command
(`docs/modules/experiments.md`).

## 3. Module contracts
| Module | Input | Output | Depends on |
|---|---|---|---|
| `core` | — | types, registry, config, paths, seeding | numpy, omegaconf |
| `data` | source-specific files (mock-ED: recordings + CVAT XML, M13) | manifest DataFrame → `Sample`; mock-ED clips + box sidecars; `build_source` writes split manifests | core; OpenCV for video I/O |
| `evaluation` | `y_true`, `probs`, `meta` DataFrame; for the LaTeX export, an evaluation folder | metrics dict, figures, report; `report/generated/` for the LaTeX report (M14, ADR-058) | core (no torch) |
| `preprocess` | raw frames (T×H×W×3 uint8), fps, optional person box / pose | float32 numpy T×C×H×W; frame indices (samplers); de-identified frames | core |
| `pose` | raw frames (via `data.video_io`), sampler, optional target box | `PoseSequence` (T×17×3 frame-normalised + subject boxes); clip features; `pose_cache/<tag>/*.npz` | core, data (video I/O), ultralytics |
| `models` | `ModelBatch` (collated `Sample`s) | `ModelOutput` (logits B×3, aux logits, embedding); `VideoInputSpec`. Classical baselines: feature DataFrame → probs (n×3), no torch | core, torch, transformers, torchvision; scikit-learn (classical) |
| `losses` | `ModelOutput`, targets | `LossOutput` (total + logged parts) | core, torch |
| `training` | config, manifest (train + val only), model, loss | run folder: checkpoints, history, validation logits, `run.json`; never loads test. `gpu.py` (M13): environment / weight check, per-phase memory probe | core, data, preprocess, pose, models, losses, evaluation (metrics), calibration |
| `calibration` | validation logits, labels, split labels (must all be `val`) | `CalibrationResult`: temperature T, RED threshold τ (+ stability info), `calibration.json` | core, evaluation (no torch) |
| `xai` | model, `ModelBatch` (+ temperature) | `Explanation` per clip: video maps (Grad-CAM, gradient-weighted rollout, rollout), pose attribution (IG, occlusion), modality occlusion; permutation importance for classical; sanity check; sheets | models, core; evaluation (figure style), preprocess (frame obscuring) |
| `experiments` | finished run folders; smoke config | test-split reports (once per run, ledger), model comparison, `SUMMARY.md`; explanations of a run (`explain_run`); `make smoke` runs data → training → calibration → evaluation → explanations in one command | core, data, training, calibration, evaluation, models, pose, xai |
| `capture` | video file / live stream | `Frame` iterator (RGB, t, wall time); `FrameBuffer` | core, data (video I/O), OpenCV |
| `segmentation` | `Frame`s | one 5 s clip per arrival + box sidecar; `ClipSegment`s (`segments.csv`), `segmentation.json` | core, capture, pose (detector backend; torch only when `yolo_pose` is built), scipy, OpenCV |
| `inference` | `ClipSegment`s (live via `Segmenter` `on_segment`) + a run folder (model, T, τ) | `Prediction` per clip (calibrated, p_RED ≥ τ flag, stage latency); per-track history and trend; `Alert`s needing nurse acknowledgement; `TriageEvent` audit trail; latency benchmark | core, data (video I/O), calibration, models, pose, preprocess, training (shared clip preparation; neural models only), segmentation (live loop) |
| `serve` | `LiveTriage` (+ frame source, run folder via `inference`) | REST + WebSocket (`TriageEvent`s with `seq`, `Alert` cards, patient queue); SQLite audit log (append-only, hash-chained, one data source per file); overdue timer | core, capture (stream clock wrapper), segmentation (output-location check), inference; FastAPI only in `serve.app` |
| `dashboard/` (TypeScript, not Python) | `serve` REST + WebSocket only, through `dashboard/src/api/contract.json` | the nurse's screen; acknowledgements as `POST /alerts/{id}/ack` | `serve` over HTTP; react, react-dom |

`calibration` sits below `training` in the pipeline but has no torch dependency, so `training`
calls it and the inference engine (M10) reuses it.

The inference engine prepares clips with the same functions as training (`training.data.video_pipeline`,
`pose_pipeline`, `pose.features.clip_feature_row`), so training and live inputs cannot drift apart
(ADR-045). Classical models run live without torch (tested).

`segmentation` writes `ClipSegment`s, not manifest rows. A data adapter links them to patients
through the EMR. The box sidecar is pose's `target_box` (ADR-018, ADR-042).

Frame samplers are built by `preprocess` and injected into `data.ClipDataset`; `data` never
imports `preprocess` (ADR-011).

Rule: a module may depend only on modules above it in this table, and only through the types in
`triage/core/types.py`. Components are chosen from config through `Registry` objects, so they can
be replaced without editing their callers.

## 4. Where it runs (M13)
| Machine | Role | How |
|---|---|---|
| Mac M2 | development, tests, smoke runs, dashboard | `uv` + `.venv` (`make check`, `make smoke`) |
| Lab CUDA server | pose extraction, training phases 1-3, latency on the deployment-class GPU | Docker image with the locked environment only; the git checkout, data, weights and outputs are bind-mounted (ADR-053). Procedure: `docs/sops/gpu_server_runbook.md` |

Mock-ED data enters through CVAT: recordings + "CVAT for video 1.1" XML → `data.sources.mock_ed` → clips
cut with the segmenter's window + box sidecars → manifest (ADR-054, ADR-055;
`docs/sops/mock_ed_annotation.md`).

## 5. Class-index convention
`0 = GREEN, 1 = YELLOW, 2 = RED` (ascending severity; see ADR-001).
