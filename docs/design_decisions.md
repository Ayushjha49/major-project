# Architecture Decision Records (ADRs)

Each record covers: **context → decision → consequences**. Several records correct or refine the
original proposal; these are likely examiner questions, so each one is also covered in
`defence_guide.md`.

---
## ADR-001 Class indices ordered by severity
**Context.** The proposal writes the output as [p_RED, p_YEL, p_GRN]. The labels are ordinal.
**Decision.** In code, index 0 = GREEN, 1 = YELLOW, 2 = RED.
**Consequences.** Under-triage is simply `pred < true` and over-triage is `pred > true`.
Quadratic-weighted κ applies directly. Display code may reorder the classes.

## ADR-002 YOLOv8-pose (17 COCO keypoints) instead of MediaPipe
**Context.** The proposal says "MediaPipe 17-keypoint", but MediaPipe Pose outputs 33 landmarks
and handles only a single person. The proposal also gives the pose vector as both 51-d and 34-d.
**Decision.** Use YOLOv8n-pose: one network gives multi-person boxes and the 17 COCO keypoints.
Per frame the vector is (x, y, conf) × 17 = 51-d, with x and y normalised to the person bbox.
MediaPipe is an optional backend that maps 33→17.
**Consequences.** One model does detection and pose (lower latency), and it plugs directly into
ByteTrack tracking.

## ADR-003 Sample 8 frames for TimeSformer, not 150
**Context.** The proposal feeds T=150 frames at 224². TimeSformer-base (K400) is pretrained on
8 frames. Each frame adds 196 tokens, and attention memory grows with sequence length.
**Decision.** Sample 8 frames (16 configurable) uniformly over the 5 s clip. The pose stream uses
the denser sequence (15 fps) because it is cheap.
**Consequences.** This matches the pretrained positional/time embeddings, fits a 12 GB RTX 3060
for inference, and leaves fine motion to the pose stream.

## ADR-004 Data provenance guard
**Decision.** Every manifest row carries `source`. Only `pahs` counts as research data.
Evaluation reports on any other source are watermarked "PIPELINE TEST — NOT RESEARCH RESULTS",
and `--research` mode refuses to run unless the whole test set is PAHS.
**Consequences.** Synthetic or mock numbers cannot be presented as results by mistake.

## ADR-005 Composable configs without full Hydra
**Decision.** `triage/core/config.py` implements group defaults, group swaps and dotted overrides
on top of OmegaConf (about 100 lines).
**Consequences.** The behaviour is easy to explain and debug, and scripts keep a normal `main()`.

## ADR-006 Patient-level, temporal splits
**Context.** The proposal says "70/15/15" without stating the unit. Re-scoring gives several
clips per patient, and appearance (clothes, stretcher, companions) is identical within an
encounter. A clip-level random split would therefore inflate test metrics.
**Decision.** Always split at patient level. For PAHS data the default is a **temporal** split
(train on earlier arrivals, test on later ones); stratified-group split and group k-fold are
available for small or mock data. `check_leakage` runs in every script and the validator
rejects manifests that leak.
**Consequences.** Estimates are honest and deployment-like. A temporal split can leave fewer
RED cases in test, which the sufficiency gate reports.

## ADR-007 Synthetic data design
**Decision.** Procedural stick figures whose class signal is explicit and controllable
(`difficulty`), stored in `data/synthetic/` only, with `source=synthetic`.
**Why not just random noise?** With random data every model scores AUC ≈ 0.5, so bugs that
break learning go unnoticed. A learnable signal lets tests check that the pipeline learns
(the overfit test, and AUC > chance on synthetic data) without making any claim about patients.
**Storage.** mp4 by default (~0.1 MB/clip); `.npy` (lossless, ~11 MB/clip) is used in unit tests.

## ADR-008 RED-threshold decision rule
**Context.** The proposal alerts when p̂_RED > τ but leaves the class prediction otherwise
unspecified. Argmax on a 5 %-prevalence class under-calls RED.
**Decision.** RED if p_RED ≥ τ, else argmax(GREEN, YELLOW). τ is chosen on **validation** as the
largest threshold with RED sensitivity ≥ 0.85, after temperature scaling.
**Consequences.** The safety target is met by construction on validation and *tested* honestly
on test. Specificity and alert burden are the price, and they are reported (alert burden,
decision curve).

## ADR-009 Evaluation built before models
**Decision.** Milestone 2 implements every metric, CI, plot and report before any model exists,
and tests them against sklearn and known closed-form values.
**Consequences.** All models and baselines share one audited code path, so differences between
numbers come from the models, not from the metric code.

## ADR-010 Literature reference values: provenance and presentation
**Context.** The proposal compares against two external numbers. One was checked by the team;
the other has no source. The first version of `LITERATURE` (`triage/evaluation/report.py`) also
held details that had not been checked, and wrote literature values into the `macro_auc`
column of the comparison table.
**Verified (by the team, against the paper).** Ip W. et al., "Hospitalization prediction from
the emergency department using computer vision AI with short patient video clips", *npj Digital
Medicine* 7:371 (2024), **doi:10.1038/s41746-024-01375-3**: a Stanford (US) ED study. Its
target is **hospital admission** (binary). Video-only AUROC **0.693 [0.689–0.696]**; triage
clinical data AUROC **0.678**. (The proposal also quotes 0.714 for video + clinical data; it is
not used as a reference row.)
**Not verified.** The proposal's "traditional nurse triage AUC (≈0.67)" (objective 4,
outcome 8) has **no citation**. It may be a rounding of Ip et al.'s 0.678, which is a
*triage clinical data* model, not nurse triage.
**Decision.**
1. Every literature row carries a `source` (the DOI for Ip et al.; "uncited in proposal" for
   ≈0.67) and its own metric description.
2. The ≈0.67 row is labelled **"uncited in proposal, not a nurse benchmark"**. A real nurse
   comparison comes only from the `nurse_triage` column on the same patients (`nurse_baseline`).
3. Literature values go in separate `reported_metric` / `reported_value` columns, never in
   `macro_auc`. Ip et al.'s binary admission AUROC is not comparable to our 3-class macro AUC.
   The nearest analogue is our RED-vs-rest or admitted-vs-discharged AUC, and even that differs
   in cohort, camera, timing (before vs after triage) and label.
**Consequences.** The report cannot suggest our model "beats" a literature number on the same
footing. The proposal text for objective 4 and outcome 8 should be revised to cite a source for
the nurse figure, or to drop it in favour of the same-cohort nurse comparison. A related open
item: the proposal's 59 % nurse-accuracy figure cites [20], a study at a *paediatric* hospital
(Kanti Children's), while this study excludes patients under 18. The citation should be checked.

## ADR-011 Preprocessing outputs numpy; frame sampling moved out of `data`
**Decision.** `triage.preprocess` returns float32 numpy (T, C, H, W). Torch conversion happens in
the training/inference collate step. Frame sampling (`FrameSampler(num_frames, fps)`) lives in
`preprocess` and is injected into `ClipDataset`; without a sampler the dataset reads every frame.
**Why.** Preprocessing is then usable and testable without the ML stack (e.g. on the serving
machine or in data-QC scripts). Which frames to use is a model decision, so `data` makes none.
**Consequences.** `data.datasets.uniform_indices` moved to `preprocess.temporal`. The sampler
takes the clip's fps (manifest `fps`, else the video header), which the pose stream needs.

## ADR-012 Letterbox (then person crop) instead of plain resize or centre crop
**Context.** The proposal says "resize to 224×224". CCTV frames are 16:9.
**Decision.** The default is `letterbox`. Once person boxes exist (M4) the target is
`person_crop` (one square window per clip around the union of the person's boxes). `squash` and
`center_crop` remain available for ablations.
**Why.** Squashing distorts body proportions by 1.78× horizontally (lean angle, stride width).
Centre cropping drops ~22 % of the view on each side, and patients walk in at the edges; a unit
test shows such a patient disappearing. Letterbox loses nothing but makes the patient small, which
is why person crop is the goal.
**Consequences.** Person crop makes M4's boxes an input to video preprocessing. The choice is an
ablation to run on real data, not a settled fact.

## ADR-013 Normalisation statistics come from the backbone's checkpoint
**Context.** The proposal normalises to [0, 1] only.
**Decision.** Support [0, 1] (`unit` preset) plus mean/std standardisation. The statistics for a
pretrained backbone are read from that checkpoint's preprocessor configuration in M5 and passed
explicitly, not typed from memory.
**Why.** A network sees inputs on the scale it was pretrained on. Feeding a differently
normalised input shifts every activation and wastes pretraining.

## ADR-014 Face de-identification for exports, from pose keypoints; not on model input
**Decision.**
* Blur heads in anything that leaves secure storage: dashboard history, error galleries, report
  figures, exports.
* Head boxes come from COCO face keypoints and are sized from body scale (torso length).
* Gaps are filled from the nearest box; if still unknown, the whole frame is blurred.
* Model input stays unblurred by default.
**Why.**
* Pallor and cyanosis (named in the proposal) are facial cues, and raw training data stays in
  approved, access-controlled storage.
* Frontal face detectors miss small, profile CCTV faces; pose still finds the head.
* Fail-closed: a missed face is a privacy leak.
**Found during M3.** The first version sized the box from face-keypoint spread only, and a visual
check showed the head's edge left visible. Sizing from torso length, plus 4 px padding, fixed it.
A regression test now asserts full coverage of every rendered head.
**Open.** Box size on real proportions and real detector noise must be checked on mock-ED
footage in M4. *Update:* checked on real photos in M4 (ADR-022); the mock-ED check is still open.

## ADR-015 Synthetic video is rendered from the true skeleton (fix to ADR-007)
**Context.** Found while testing M3. The synthetic generator drew the video from the *observed*
keypoints, so a simulated occlusion (displaced, low-confidence keypoint) moved the drawn body part.
**Decision.** `generate_pose_with_truth` returns the true motion (including tremor) and the
observed keypoints (true + detector noise + occlusions). Video comes from the truth; pose files
hold the observations.
**Consequences.** More realistic pipeline tests: the pose stream sees detector-like noise that
the video does not. The synthetic dataset was regenerated; its class counts changed because the
random stream changed (synthetic only, no results affected).

## ADR-016 Pose backend: YOLOv8n-pose with local, hashed weights
**Context.** The proposal mixes MediaPipe (33 keypoints) with a 17-keypoint, 51-d feature. It needs
a person detector for the ED anyway, and the pose files must be reproducible.
**Decision.** Use ultralytics YOLOv8n-pose (box + COCO-17 in one pass) behind a `PoseBackend`
protocol and registry. Weights come from a local file (`allow_download: false`) and their sha256
goes into the cache provenance with the ultralytics and torch versions. Telemetry is turned off.
Project frames are RGB; the backend converts to BGR, which is ultralytics' numpy convention
(measured on `bus.jpg`: mean keypoint confidence 0.616 converted vs 0.586 unconverted).
`opencv-python` replaces `opencv-python-headless`, because ultralytics depends on it and two cv2
builds in one environment overwrite each other.
**Consequences.** MediaPipe or a larger YOLO is a new backend or a config change. Weights are
not in git; the hash in `configs/pose/yolov8n.yaml` says which file is expected.

## ADR-017 `PoseSequence`: one subject, frame-normalised storage, pixel geometry
**Decision.** The pose stream is a `PoseSequence` in `core.types`: (T, 17, 3) keypoints with x / W
and y / H, conf = 0 for missing points, subject boxes in pixels (NaN when missing) and
`frame_hw`. Every geometric feature first converts back to pixels.
**Why.** Normalised files do not depend on resolution. Geometry in normalised units is distorted
on non-square frames (a 45° lean on 16:9 reads as about 29°; the test checks this).
**Consequences.** `ClipDataset` loads `.npz` caches as well as the older `.npy` arrays.

## ADR-018 Subject selection by velocity-predicted IoU tracking
**Context.** ED clips contain several people. Picking the largest or most confident person per
frame switches identity when people cross, and mixes two bodies into one sequence.
**Decision.** Default `iou_track`: greedy IoU linking with a constant-velocity box prediction,
gaps ≤ 5 frames bridged; keep the track seen in most frames. `target_box` takes an external box
(the ByteTrack patient box from M9). The others stay available for ablation.
**Why the prediction.** Without it, a walking patient missed for 2 frames had zero IoU with the
stale box and the track split (failing unit test, now fixed).
**Consequences.** Good enough for 5 s offline clips. Live re-scoring needs ByteTrack (M9).

## ADR-019 Body normalisation with one torso scale per clip
**Decision.** Hip-centred, divided by the **clip-median** torso length. Missing hips fall back to
the shoulder midpoint; the source used is logged.
**Why.** Removes where the patient is and how far they are from the camera. One scale per clip
(not per frame) keeps the shrinking of the torso during a fall visible to the model.
**Consequences.** Per-frame scale is not offered; it would remove the collapse signal.

## ADR-020 Named clip features and NaN for "cannot compute"
**Decision.** Alongside the 51-d per-frame vector, compute named clip features (trunk angle,
lying fraction, collapse rise, hip drop, speed, sway, jitter, cadence, stride, arm swing). These
feed the classical baselines (pose + logistic regression / XGBoost) and error analysis.
Uncomputable values are NaN, never 0.
**Why.** An interpretable baseline is needed to show what the video model adds. 0 would mean
"no movement", which is a clinical statement, not a missing value.
**Consequences.** Baselines must impute explicitly (M5).

## ADR-021 Pose cache keyed by settings, with provenance
**Decision.** `pose_cache/<tag>/` where `tag` hashes the backend description (weights hash,
versions, thresholds), selection and sampler; the device is excluded. `extraction.json` stores
those settings. Writing into a folder with different settings is an error. The source manifest
changes only with `--update-manifest`.
**Why.** Pose extraction is the slowest offline step. It must be reused, but two extractions
must never be mixed in one dataset.

## ADR-022 Head-box size check on real detector output (follow-up to ADR-014)
**Context.** ADR-014 left open whether the head boxes cover real heads.
**Done.** `scripts/check_head_boxes.py` measures box size and draws a review sheet. On the two
ultralytics sample photos (real people, real detector; not CCTV): 5 people, all heads visually
covered, box side 0.19–0.21 of person height for the 3 full-body people, about 1.5× a typical
head (`outputs/head_box_check/20261203-232057/`). The box parameters stay unchanged.
**Still open.** No mock-ED footage exists (`data/mock_ed/` is empty). The check must be repeated
on the first mock-ED clips (overhead view, low resolution) before any footage is exported.

## ADR-023 Ultralytics (YOLOv8) is AGPL-3.0: fine for the study, a decision for deployment
**Context.** The installed `ultralytics` package declares AGPL-3.0 (package metadata), and
Ultralytics applies the same license to its pretrained weights. M9 also plans to use its ByteTrack
wrapper. AGPL-3.0 is copyleft with a network clause: anyone who distributes the software, or lets
users interact with a modified version over a network, must offer the complete corresponding
source under AGPL-3.0. Ultralytics sells an Enterprise License for use without these terms.
**Decision.**
* **Academic project (now):** keep YOLOv8n-pose. Research and a university project are allowed;
  we keep the code ready to publish under AGPL-3.0 if needed, and we credit Ultralytics.
* **Hospital deployment (later, not in project scope):** before the system runs at PAHS as a
  service, the team, the university and the hospital must choose one of: (a) release the whole
  application under AGPL-3.0, (b) buy an Ultralytics Enterprise License, or (c) switch to a
  permissively licensed backend (e.g. MediaPipe or RTMPose/MMPose, Apache-2.0) and retrain.
* The backend sits behind the `PoseBackend` registry (ADR-016), so (c) is a new adapter plus
  retraining, not a redesign.
**Consequences.** No project LICENSE has been chosen yet; it must be compatible with AGPL-3.0
while ultralytics is a dependency. This ADR is an engineering note, not legal advice; the
university and PAHS should confirm before deployment.
