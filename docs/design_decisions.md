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
Per frame the vector is (x, y, conf) × 17 = 51-d. *Update (M4/M5):* x and y are stored as
fractions of the frame (ADR-017) and body-normalised (hip-centred, torso-scaled) for the model
(ADR-019, ADR-025), rather than normalised to the person bbox.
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
*Update (M5):* implemented through `VideoInputSpec` (ADR-024).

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
feed the classical baselines (pose + logistic regression / gradient boosting; XGBoost replaced in
ADR-030) and error analysis.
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

## ADR-024 The backbone defines its input; pretrained weights are local, pinned and hashed
**Context.** ADR-013 left the TimeSformer normalisation statistics to M5. A preprocessing config
typed by hand can silently disagree with the checkpoint (frames, size, mean/std), which degrades a
pretrained model without any error.
**Decision.** Each video backbone exposes a `VideoInputSpec` (frames, image size, mean, std,
minimum frames) read from the checkpoint itself: TimeSformer from its `preprocessor_config.json`,
torchvision models from their weight transforms. Preprocessing is built from `model.input_spec`.
Weights are loaded from the local cache only (`allow_download: false`); `scripts/fetch_weights.py`
is the one place that downloads. It pins the HuggingFace commit in the model configs and writes
SHA-256 hashes to `weights/video_weights.json`. HF telemetry is off.
**Consequences.** A slow test checks the spec against the checkpoint's own processor. Changing
the checkpoint changes the spec automatically. Randomly initialised backbones (tests only) use
plain [0, 1] input, because no pretraining statistics exist.

## ADR-025 Pose encoder: per-frame MLP with velocities, masked pooling; time never resampled
**Context.** The proposal says only "a small MLP encodes the pose sequence" (64-d).
**Decision.** Per frame, the 51 values plus 34 velocities go through a 2-layer MLP. Masked mean ⊕
max pooling over valid frames (default) or a bidirectional GRU, then 64-d with LayerNorm. Input
comes from `PoseModelInput`: gap fill, body normalisation in pixels (`ClipDataset(pose_units=
"pixels")`, ADR-017/019), and crop or zero-pad to 75 frames.
**Why.** Pooling alone is order-blind: it cannot distinguish standing up from collapsing.
Velocities restore motion at almost no cost. Resampling a clip to a fixed length would change
apparent speed, a triage signal, so clips are cropped or padded instead.
**Consequences.** `pose_gru` is the ablation for temporal modelling. Pose files must be extracted
at the fixed rate (15 fps; the pose cache does this).

## ADR-026 One imbalance correction by default; the threshold sets the operating point
**Context.** The proposal stacks focal loss, class weights RED 5 / YELLOW 1.5 / GREEN 1, and 5× RED
oversampling (phase 3). Each one alone shifts predictions towards RED; together they
over-correct and damage calibration.
**Decision.** Default: focal γ = 2 with the proposal's α (1, 1.5, 5 in index order), no
oversampling. The RED operating point comes from τ on validation (ADR-008) and probabilities from
temperature scaling (M6). Classical baselines use no reweighting by default: for a linear or tree
model on 13 features, reweighting mostly moves the intercept, which τ already does.
**Consequences.** Oversampling, other weight schemes (`class_weights`) and `class_weight:
balanced` remain available as ablations. M6 should refuse configs that stack corrections
without an explicit flag. The α values are the proposal's and are treated as a hyperparameter,
not a fact.

## ADR-027 Composite loss: multi-class pose term and a defined consistency term
**Context.** The proposal's L = α·L_focal + β·L_BCE(pose) + γ·L_consistency (1.0, 0.3, 0.2) uses BCE
for a 3-class pose head and does not define L_consistency.
**Decision.** Keep the weights, renamed `w_main`, `w_pose`, `w_consistency`. The pose term is CE.
The consistency term is distillation from the fused head to the pose head:
T²·KL(softmax(z_fused/T) ‖ softmax(z_pose/T)) with T = 2, fused side detached.
**Why.** The pose stream is pushed to agree with the stronger fused prediction, which makes the pose
head a usable fallback when video quality is poor, without pulling the fused output towards the
weaker one. Detaching makes the direction explicit.
**Consequences.** Whether the auxiliary terms help is an ablation on real data (not yet measured).
The loss fails loudly if a model without a pose head is paired with non-zero aux weights.

## ADR-028 3D-CNN baseline: S3D (I3D family, RGB only) instead of two-stream I3D
**Context.** The proposal names I3D (RGB + optical flow) as the baseline and SlowFast as an edge
model. Neither is in torchvision. pytorchvideo, which has them, is no longer maintained, and
optical flow (e.g. TV-L1) is expensive to compute for every clip.
**Decision.** Use torchvision's S3D (Kinetics-400). S3D is I3D's Inception-v1 network inflated to
3D, with separable space/time convolutions; it is the closest maintained relative. RGB only. Offer
R(2+1)D-18 (16 × 112²) as a cheaper option. SlowFast is not implemented.
**Consequences.** The report must say "S3D (I3D family, RGB only)", not "I3D". A flow stream can
be added later as another backbone if time allows.

## ADR-029 One `TriageNet` for fusion and its ablations
**Decision.** Pose-only, video-only and fused models are the same class with streams switched on
or off by config. Late fusion by concatenation, LayerNorm on video features, optional class-prior
bias in the head. Frozen BatchNorm layers stay in eval mode during training.
**Why.** Ablations ("what does pose add?") then differ only in the config, not in code paths.
Keeping frozen BatchNorm in eval prevents small clinical batches from overwriting pretrained
statistics, a common silent failure in partial fine-tuning.
**Consequences.** More elaborate fusion (cross-attention, gating) would be a new module behind the
same `ModelOutput`; not planned unless the ablations show a need.

## ADR-030 Gradient-boosting baseline: scikit-learn instead of XGBoost
**Context.** The plan named XGBoost for the non-linear pose-feature baseline. On the development
Mac, XGBoost and PyTorch load two different OpenMP runtimes. With both in one process, an XGBoost
fit crashed the test run (segmentation fault) or never finished, whichever library was imported
first. The training and evaluation scripts will import both.
**Decision.** Use scikit-learn's `HistGradientBoostingClassifier` (`pose_gbm`). It is the same
family of model (histogram-based gradient-boosted trees, as in LightGBM), handles NaN natively,
and ran without problems alongside PyTorch in 3 of 3 runs. XGBoost was removed from the `ml` extra.
**Consequences.** One dependency fewer. The baseline is reported as "gradient-boosted trees
(scikit-learn)". All-NaN training features are dropped because the binning step cannot handle them.

## ADR-031 Imbalance guard: class-level corrections may not be stacked without an explicit flag
**Context.** ADR-026 chose one imbalance correction by default and left enforcement to M6. The
proposal's phase 3 combines class weights (RED 5) with 5× RED oversampling.
**Decision.** Training counts two class-level corrections: non-uniform loss class weights (focal
`alpha`, CE `weight`, including the composite loss's terms) and non-uniform oversampling (classes
not listed count as 1, so `{RED: 5}` is non-uniform). If both are present the run stops with
`ImbalanceConfigError` before anything is built, unless `train.allow_stacked_imbalance: true`, in
which case it is logged and recorded in `run.json`. Focal γ is recorded but not counted.
**Why focal γ is not counted.** α and oversampling multiply RED's weight by a fixed class factor
(5 × 5 ≈ 25). γ weights each example by how badly it is predicted, whatever its class, and its
effect shrinks as the model improves.
**Found by test.** The first version treated `{RED: 5}` as uniform (one value) and let the
proposal's own combination through; the guard now compares all three class factors.

## ADR-032 Staged fine-tuning details
**Decision.**
* Phases come from config (`video_blocks`, `lr`, `head_lr`). The proposal's Table 3 is
  `train/timesformer_phases.yaml`: 0 / 4 / all blocks at LR 1e-3 / 1e-5 / 1e-6.
* New layers (pose encoder, heads) get their own, larger learning rate.
* Early stopping and the best checkpoint use the validation monitor only. At the end of each
  phase the best weights so far are restored, so the next phase starts from the best model.
* The pose stream trains from phase 1. The proposal adds it only in phase 3; "pose added late" is
  kept as an ablation (a pose-free model in phases 1–2 is `video_net`).
* The epoch counts are placeholders; the proposal does not give any.

**Why.** Training the pose stream throughout gives the fused head time to learn to use it.
Restoring the best weights stops an over-fitted end of phase 1 from being the starting point of
phase 2.

## ADR-033 Calibration: one temperature, then τ, on validation only, with stability flags
**Decision.** Temperature scaling (1 parameter, NLL on validation), then τ on the *calibrated*
probabilities (ADR-008). `fit_calibration` refuses any non-validation row (`SplitError`).
Degenerate temperature fits (validation perfectly separated, or an optimum on the search bound)
are flagged. τ carries its validation RED count, a Wilson CI and `stable: false` below 20 RED
clips. Classical models are calibrated the same way, using log-probabilities as logits.
**Why.** One parameter cannot overfit a small validation set; NLL is a proper scoring rule;
argmax is unchanged. τ must be chosen after scaling because scaling changes p_RED differently from
clip to clip. With few RED cases, τ is a coarse estimate and the report must say so.
**Consequences.** Class- or subgroup-specific miscalibration is not corrected; it is reported.

## ADR-034 Checkpoints reproduce an uninterrupted run exactly
**Decision.** `last.pt` stores model, optimiser, scheduler, scaler, history, early-stopping state
and all RNG states (torch, CUDA, numpy, python, loader generator, frame sampler). It is written
atomically. `stop_after` allows time-limited jobs. `best.pt` holds weights only.
**Why.** The lab GPU is shared; jobs will be interrupted. If a resumed run differed from an
uninterrupted one, results would depend on scheduling accidents. A unit test checks equality on
CPU. (GPU kernels can still be non-deterministic unless `deterministic: true`.)

## ADR-035 The test split is evaluated once, enforced by a per-run ledger
**Decision.** `evaluate_runs` writes `test_access.json` into each run folder the first time that
run's test split is evaluated. A second evaluation raises `TestReuseError`. `--force` permits it
but appends `forced: true`, and every report shows the full ledger as a table. With `--research`,
provenance is checked *before* the ledger is claimed, so a refused call does not use up the run's
one evaluation. Runs evaluated together must have identical test clip ids.
**Why.** "The test set is used once" (PROJECT_RULES.md) was a rule only people could follow. Looking at
test metrics, changing something and re-evaluating turns the test set into a second validation
set and makes the reported numbers optimistic. Refusing to repeat is a mechanical guard, and
`--force` keeps an escape hatch for real accidents (a crashed report) while making each repeat
visible to the examiner.
**Consequences.** A bug found after the final evaluation requires a forced re-run, which the report
shows. That is intended.

## ADR-036 Smoke composition, per-model τ in comparisons, Wilson-widened RED target status
**Decision.**
1. `make smoke` trains `fusion_tiny` (the TimeSformer + pose fusion architecture, randomly
   initialised, 64², 4 frames, 2 layers), `pose_mlp`, `pose_logreg`, `pose_gbm` and `prevalence`
   on synthetic data, calibrates each on validation and evaluates the test split once. It refuses
   any non-synthetic data source. `fusion_tiny` is marked *pipeline test only* in its config.
2. `compare_models` applies **each model's own validation τ**. It previously used a single τ for
   all models.
3. The RED-sensitivity target status uses the **wider of** the patient bootstrap CI and the Wilson
   CI. "Met" requires the lower bound ≥ 0.85.
**Why.** (1) The real K400 TimeSformer needs about 0.5 GB of weights and is too slow on CPU for a
command that runs before every commit. The tiny model runs exactly the same code: video decoding,
the input spec, divided attention, fusion, aux head, composite loss and phase freezing. That is
the part that can break. (2) Every model is deployed at its own operating point, so comparing
them at one shared τ would be unfair to all but one. (3) Found by the smoke run: with 3 RED test
cases, all detected, every bootstrap resample also gives 3/3, so the bootstrap CI was [1, 1] and
the report said "met (whole CI)". The percentile bootstrap cannot express uncertainty when the
observed proportion is 0 or 1. Wilson can (3/3 → [0.44, 1]).
**Consequences.** Smoke numbers are never results (watermarked). The M2 evaluation output changed
for small RED counts. Tests cover both fixes.

## ADR-037 Video explanations: gradient-weighted rollout is primary; Grad-CAM kept and measured
**Decision.** Three video maps are computed for TimeSformer:
* Grad-CAM on the patch tokens at the **input** of the last block (the proposal's method);
* attention rollout through divided space-time attention (class-agnostic);
* gradient-weighted attention rollout (Chefer et al. 2021, class-specific).

The last one is the `primary_video_method` that a dashboard shows first. Each method is checked on
planted evidence with known ground truth (`scripts/check_xai_localisation.py`). Fixed with this
work: an M5 bug where a TimeSformer used with a frame count different from its checkpoint
silently split tokens with the old count.
**Why.** The proposal says "GradCAM", which is defined for convolutional feature maps. On a ViT
the tokens play that role, but:
* the final block's patch outputs get zero gradient, because only CLS reaches the head (tested);
* with one channel weight per clip, Grad-CAM missed the evidence often. Measured pointing accuracy
  over 5 seeds (`outputs/xai_checks/20261204-115654/`): 0.741 mean, 0.015 worst, against 1.000
  for gradient-weighted rollout.

Plain rollout also localised (1.000), but it is identical for every class, so it cannot say what
drives RED. The M5 bug was found because the token layout matters here: transformers' layers
reshape with `config.num_frames`. A regression test compares against a native model.
**Consequences.** Sheets show all three maps, labelled class-specific or class-agnostic. The
examiner question "why not just GradCAM?" has a measured answer. The localisation numbers concern
the methods on a toy task, not the real model.

## ADR-038 Pose attribution baseline, test-split access and privacy of explanation sheets
**Decision.**
1. Integrated gradients on pose uses the baseline "same detections, every joint at the body
   centre" and attributes x and y only. Completeness is checked for every clip.
2. Explanations default to the validation split. The test split may be explained only after the
   run's final evaluation is in its ledger (`TestNotEvaluatedError` otherwise).
3. Sheets show frames only for synthetic data. Any other source is fully obscured unless
   `show_frames: true` is set, and that is recorded.

**Why.**
1. An all-zero pose turns off every frame mask at α = 0 only, so the model output jumps there and
   IG's completeness fails. The body-centre baseline keeps the masks fixed along the path and has a
   clear meaning: "no posture, no movement".
2. Looking at test-clip explanations before the final evaluation is a way of tuning on test.
3. Sheets are exported images and may end up in the report. Exact face blur in the letterboxed
   frames needs frame indices and the letterbox geometry, which arrive with the inference engine
   (M10); until then, the whole frame is obscured.

**Consequences.** Sheets of mock-ED or PAHS clips are less readable (heatmaps over a blurred
frame). Revisit in M10 with face boxes.

## ADR-039 Motion gate saves compute only on an empty scene; clips keep their data source
**Context.** The proposal puts MOG2 at the entrance to detect arrivals. Background subtraction
alone cannot follow one person, and a person who stops moving fades into the MOG2 background.
**Decision.**
1. MOG2 is a **gate for the detector**, not the arrival detector. The gate is open during warm-up,
   opens on motion (≥ `min_fg_frac` of the ROI for 2 frames), stays open `hold_s` after motion,
   and stays open while any track is tracked or lost. Arrivals come from the tracker (ADR-042).
2. Shadows count as background. Lighting changes are counted (`global_change`) but have no other
   effect.
3. Segmentation output carries its data source. Writing clips of one source into
   `data/<other source>/`, or into a folder that holds another source's segments, raises
   `SourceLocationError`.

**Why.** If the gate closed while someone stood still, their track would end and restart, which
could count as a second arrival. Keeping it open while anyone is tracked means it saves work only
when the doorway is empty, which is where most of the saving is (nights, quiet hours). Source
separation must hold for clips as well as manifests (ADR-004).
**Consequences.** How much compute the gate saves on the real entrance is **not yet measured**
(`detector_call_share` in `segmentation.json` will show it on mock-ED).

## ADR-040 ByteTrack implemented in the project (numpy + scipy), checked against ultralytics
**Context.** The plan was to use the ByteTrack wrapper in ultralytics. Importing
`ultralytics.trackers` needs the `lap` package. Because ultralytics has `YOLO_AUTOINSTALL` on by
default, the import **silently ran pip and installed `lap` into the project environment** (seen in
M9; `lap` has since been removed). The wrapper also expects ultralytics' internal `Results` objects,
whose interface has changed between versions (`BYTETracker(args, frame_rate)` → `BYTETracker(args)`
in 8.4).
**Decision.** Our own ByteTrack (`segmentation/tracker.py`, about 200 lines): the paper's algorithm
and defaults (high 0.5, low 0.1, new 0.6, match 0.8). The reference's `lapjv` cost-limit matching
is reproduced with `scipy.optimize.linear_sum_assignment` on the extended cost matrix. On purpose,
it differs in three places:
(a) an ID is given when a track is confirmed, not when it is born, so IDs are consecutive and
one-frame false positives use none;
(b) the lost-track buffer is in seconds, so it is independent of fps and stride;
(c) each track keeps the stream index of every matched box, which the clipper needs.
The pose backend now sets `YOLO_AUTOINSTALL=false` (if not already set), so a missing package fails
loudly instead of changing the environment.
**Check.** `scripts/check_bytetrack_reference.py` (lap installed temporarily) runs 20 synthetic
scenarios (`outputs/segmentation_checks/20261204-122800/`). The same 6,531 detections were output by
both trackers, and their IDs mapped one-to-one in every scenario.
**Why.** The tracker is a core component, so it should be testable, stable across library updates
and free of hidden installs. It also removes one AGPL component from a future deployment
(ADR-023), although YOLO itself still is one.
**Consequences.** We maintain the tracker ourselves. The reference check is the guard: re-run it if
the tracker changes.

## ADR-041 The detector runs at confidence 0.1 when it feeds the tracker
**Context.** The pose config uses YOLO confidence 0.25. ByteTrack's second association step
matches tracks to boxes scoring between 0.1 and 0.5.
**Decision.** The `yolo_pose` detector in segmentation sets `conf` = `track_low_thresh` = 0.1. The
pose extraction config keeps 0.25.
**Why.** At 0.25 the detector would drop exactly the boxes the second step exists for (partly hidden
people), and ByteTrack would silently reduce to a one-stage tracker. A unit test shows the effect:
an occluded person keeps their ID with low-score matching and gets a new ID without it.
**Consequences.** More low-score boxes reach the tracker. They cannot start tracks (new tracks need
≥ 0.6), so no false arrivals come from them.

## ADR-042 Arrival = new track first seen in the entrance zone; one fixed 5 s clip with 1 s pre-roll
**Decision.**
1. A confirmed track that was matched in ≥ 3 processed frames, and whose first box's bottom centre
   lies in the entrance polygon (per camera, normalised), is an arrival. It is judged once.
2. Its clip starts 1 s before the first detection (from a 3 s rolling buffer) and lasts exactly
   5 s. It is streamed to disk with a box sidecar (the person's detected boxes, NaN where unknown,
   interpolated only across `stride` gaps).
3. Segmentation writes `ClipSegment`s (`segments.csv`), not manifest rows. The data adapter adds the
   patient and label through the EMR.

**Why.**
1. The first position separates people walking in from people already inside. The feet stay in
   the doorway even when the body is cut off by the frame edge. Three frames reject flicker.
2. The pre-roll covers the confirmation delay and shows the person walking in. A fixed length keeps
   clips comparable and matches the proposal's 5 s unit. The sidecar lets pose follow the tracked
   person (`target_box`, ADR-018) instead of guessing.
3. Segmentation cannot know who the patient is or what happened to them. Writing labels there would
   mix two jobs and invite guessing.

**Consequences.** Relatives and staff who walk in also get clips; linkage filters them. Track
coverage is at most 0.8 by design, because the pre-roll comes before the first detection. Arrival
recall and precision on real footage are **not yet measured**.

## ADR-043 Pose-cache features use the keypoint rate, not the video rate (M4 bug fixed in M10)
**Context.** `extract_clip` stores the video's fps in each pose-cache `.npz`, together with the sampled
`frame_idx`. With the default `fixed_rate` 15 fps sampler on a 30 fps video, the keypoints are 15 Hz.
`feature_table` used the stored 30 fps as the keypoint rate, so speeds doubled, cadence halved and
the "1 s" windows (collapse, hip drop) covered 2 s. It was confirmed with a check: 30 keypoints
over 2 s were labelled 30 fps.
**Decision.** `keypoint_rate(fps, frame_idx)` = video fps ÷ median sampling step. `feature_table` and the
live engine both compute features through `clip_feature_row` with that rate. The cache format is
unchanged (it already stores `frame_idx`).
**Impact.** No existing number changes: synthetic data uses full-rate `.npy` pose files, and no
YOLO-cache features had been used for a run. A regression test compares speed at full and at half rate.

## ADR-044 Re-scoring: segmentation cuts a clip per visible track every 5 min; inference tracks history
**Context.** The proposal re-scores waiting patients every 5 minutes. M9 cut only one clip per arrival.
**Decision.**
1. `Segmenter` option `rescore.every_s` (default off; the live loop sets it from `rescore.interval_s`).
   Every arrived track that is matched in the current frame gets a new clip (`reason="rescore"`, no
   pre-roll, `entry_frame` kept) once `every_s` has passed since its last clip started. It must be at
   least the clip length. Each finished clip is passed to `on_segment` immediately.
2. `inference.Rescorer` keeps a bounded history per (camera, track). The trend is the newest p_RED
   minus the lowest earlier one in a 30 min window. Tracks not scored for 1.5 × the interval are
   reported once as `rescore_overdue`.

**Why.** Only segmentation has the frames and the track, so it cuts the clips. Scoring and judging
belong to inference. One setting drives both, so the overdue check matches the cutting. Using the
lowest earlier value catches a worsening after an improvement. "Overdue" makes a lost patient visible
instead of leaving an old score on screen.
**Consequences.** Re-scoring works only while the same camera keeps the same track. ID switches and
people leaving view end it (reported as overdue). Cross-camera re-identification is future work.

## ADR-045 Train/serve parity: one code path for preparation, the evaluation's decision rule, a second pose pass
**Decision.**
1. The engine prepares clips with the functions training uses (`training.data.video_pipeline`,
   `pose_pipeline`, `pose.features.clip_feature_row`; `build_dataset` was refactored to call them).
   Tests compare the engine's model input with the training dataset's for the same clip.
2. The flag is `calibrated p_RED >= τ`, as in `choose_red_threshold` and the evaluation (the
   `Prediction` docstring said `>` and was corrected).
3. Pose is extracted again per clip with the **training** pose settings (configs/pose: confidence 0.25,
   15 fps). Segmentation's tracking detections (confidence 0.1, every `stride`-th frame) are not reused.
   The engine compares its pose backend and sampler with the training cache's `extraction.json`, and
   flags `pose_settings_differ_from_training` on every prediction when they differ.
4. Detector batch size (`engine.pose_batch`, default 4) is a memory setting and does not change the
   result (it is not part of the pose provenance).

**Why.** A model is only as good as the match between its training inputs and its live inputs.
Silent differences (another sampler, a threshold, a fps label as in ADR-043) degrade performance
without any error. Reusing tracking detections would save about 75 % of the latency (pose is the
largest stage), but it would feed the model low-confidence poses at a different rate.
**Consequences.** Pose detection runs twice per frame region (tracking and scoring). Measured cost:
pose is 2.5–2.6 s of 2.7–3.5 s per clip on the Mac CPU, and 1.07 s of 1.64 s on MPS
(`outputs/latency/`). Batch 4 instead of 16: peak RSS 929 vs 1664 MB, +1.3 % latency.

## ADR-046 Alerts need a named nurse; one card per patient; trend alerts are unvalidated prompts
**Decision.**
1. Two rules: `red_threshold` (p_RED ≥ τ, the validated operating point) and `rising_trend` (rise ≥
   0.15 within 30 min, below τ).
2. Alerts are PENDING until `acknowledge(alert_id, nurse_id, confirm|dismiss)`. A nurse id is
   required and a second decision is refused. Nothing times out or resolves automatically, not even
   when p_RED falls or the patient leaves view.
3. One card per track. Later scores update it, and a stronger rule escalates it in place.
4. After a dismissal, the same or weaker rule waits 30 min unless p_RED ≥ the dismissed value + 0.10
   or a stronger rule fires. After a confirmation, only a stronger rule alerts again.
5. Every decision, including suppressions with their reason, goes to an append-only event log.
6. A model calibrated on non-PAHS data is refused on a PAHS stream (`DeploymentError`).

**Why.**
1. The project is decision support (PROJECT_RULES.md). The nurse decides, and the record shows who decided
   and when.
2. Auto-resolving would mean the software decides a patient is fine.
3. Several cards for one patient cause alert fatigue.
4. The cooldown respects the nurse's judgement but does not hide a clear deterioration.
5. Logged suppressions let a later audit see what was held back.
6. A synthetic model's alerts about real patients would be meaningless and harmful.

**Consequences.** The trend rule and the cooldown values have **no validation data** (no labelled
serial clips). Their sensitivity and alert burden are **not yet measured**. Agree them with the
clinical supervisors and measure them on mock-ED before any use.

## ADR-047 Re-score-overdue check on a stream-clock timer; a scoring backlog is not a missed re-score
**Context.** In M10, `LiveTriage.check_overdue` ran only when a clip was scored and at the end of a
stream. A camera that goes quiet produces no clips, and that is exactly when a patient is not being
re-assessed: they left view, the tracker lost them, or the stream stalled. M10 left this as an
open item.
**Decision.**
1. The M11 service runs a timer thread that calls `check_overdue` every `overdue_check_s` (default 30 s,
   a tenth of the 5 min interval).
2. "Now" is stream time from `StreamClock`: the newest frame's `t` plus the wall time since that frame
   arrived. `ClockedSource` ticks it on every frame.
3. `LiveTriage` records clips that have been cut but not yet scored. `check_overdue` caps "now" at the
   oldest such clip's end time.

**Why.**
1. A timer is the only way to notice the *absence* of clips.
2. Stream time keeps the M10 semantics and tests reproducible. Extrapolating with wall time keeps the
   clock running when frames stop: a stalled camera must not freeze the check.
3. The M11 gate showed that, on a fast replay, a track was reported overdue while its next re-score
   clip waited in the inference queue. A clip in the queue means re-assessment is under way, so
   reporting it as missed would be a false alarm. The gate now asserts a single overdue report, after
   the stream ends, and fails without the fix.

**Consequences.** Overdue reports can be up to `overdue_check_s` late (30 s against a 7.5 min limit).
The `Rescorer` already reports each track once until it is scored again, so the timer adds no
repeated events.

## ADR-048 Audit log: standard-library SQLite, append-only by trigger, hash-chained, one source per file
**Context.** M10 wrote `events.jsonl`. A clinical decision-support tool needs a record that can be
queried, that shows who decided what and when, and where later edits are detectable.
**Decision.**
1. `AuditStore` uses Python's `sqlite3` (no ORM; the `sqlmodel` dependency in the `serve` extra is
   unused).
2. Tables:
   - `events`: append-only, with triggers that abort UPDATE and DELETE;
   - `sessions`;
   - `alerts`: the latest state of each card, a view over the events;
   - `meta`: the file's data source.
3. Each event row stores `sha256(previous hash + canonical row)`. `/audit/verify` recomputes the
   chain.
4. Each event is committed (WAL, `synchronous=FULL`) **before** it is published. If the write fails,
   the inference worker stops.
5. One data source per file (`AuditSourceError`). The database sits in the live output folder, which
   segmentation already checks. `events.jsonl` is still written.

**Why.**
1. SQLite is one file with no server process and transactional writes; one site and a few events
   per minute need nothing more. An ORM would add a dependency and memory for six queries.
2. Triggers stop accidental edits.
3. The hash chain shows deliberate ones (tested by dropping the trigger and editing a row).
4. Publishing only what is stored means a nurse never sees an alert that is not on record.
5. Separate sources follow ADR-004.

**Consequences.**
- Tamper-*evident*, not tamper-proof: anyone with write access to the file can rebuild the whole
  chain. Anchoring the last hash outside the server is **not yet done**.
- One writer connection behind a lock is enough at this event rate. It has not been measured with
  several cameras.

## ADR-049 Serving: localhost without authentication in M11; bounded WebSocket queues; pending alerts survive restarts
**Decision.**
1. FastAPI with one `TriageService` per camera pipeline. The server binds to `127.0.0.1` by default.
   The nurse id comes from the acknowledgement request (no login yet).
2. WebSocket messages carry the audit `seq`. Each client has its own bounded queue. A client that
   falls behind gets one `gap` message and catches up with `/events?after=`.
3. Alert cards that were pending in an earlier session (after a restart or crash) are served with
   their `session_id`. A nurse acknowledges them in the same way, and the event records
   `previous_session`.
4. Acknowledgement errors map to HTTP: no or blank nurse id → 422, unknown → 404, already decided →
   409.

**Why.**
1. Authentication belongs to the hospital's identity system, which we cannot access before deployment
   talks. Binding to localhost prevents accidental exposure meanwhile.
2. A frozen browser tab must not grow server memory. Nothing is lost, because the log is the source
   of truth.
3. Losing a pending alert because the server restarted would mean the software decided that the
   patient was fine (ADR-046).
4. 409 makes "someone already decided" visible to the second nurse instead of silently overwriting
   the decision.

**Consequences.** **Not deployable on a hospital network as is.** Before any PAHS use it needs
per-nurse authentication, TLS and an agreed retention policy for the audit log. Multi-camera serving
is one process per camera for now.

## ADR-050 Dashboard: React + TypeScript with no UI libraries, served by the API server at `/ui/`; scope of M12
**Context.** The proposal names a React dashboard with a live overlay, queue, alerts and XAI. The user
asked M12 to be simple and clinically clear: queue, pending alerts with confirm/dismiss, overdue
re-scores and the pipeline-test watermark, with low memory use. The server binds to localhost and has
no authentication (ADR-049).
**Decision.**
1. Vite + React 19 + TypeScript (strict). Run-time dependencies are `react` and `react-dom` only: no
   UI kit, state library or chart library. Plain CSS.
2. The built files are served by FastAPI at `/ui/` (`configs/serve/default.yaml: dashboard_dir`), and `/`
   redirects there.
3. One list of the fields the dashboard reads (`dashboard/src/api/contract.json`). A Python test checks
   the server against it, and the browser checks every response against it.
4. M12 scope is the four panels above. The live camera overlay, XAI views and score-history charts are
   deferred.
**Why.**
1. Fewer dependencies mean less to audit and less memory: the bundle is 74.5 kB gzip. The screen has
   four lists, which a reducer handles without a state library.
2. Same origin needs no CORS configuration, and the dashboard inherits the server's bind address. Adding
   CORS for a separate dev server would be one more setting that could be left open on a hospital
   network.
3. The server's responses are untyped dictionaries (`dict[str, Any]`), so the OpenAPI schema cannot
   catch a renamed field. A shared list checked on both sides can. A field that disappears shows an
   error, not a default value. A missing `p_red` read as 0 would look like a GREEN patient.
4. The overlay and XAI need frames sent to the browser. Frames of real patients must be face-blurred
   first (ADR-038), and the server has no endpoint for frames or explanations yet. That is a privacy
   decision, not a UI task.
**Consequences.** Node 22+ is needed to build (not to run the server). The milestone gate is
`make check` **and** `make dashboard-check`. The deferred views are listed as open items.

## ADR-051 The class shown to nurses is the evaluation's decision rule at τ, not the argmax (M10 fix)
**Context.** Building the queue showed that the engine's `suggested` class was the argmax of the
calibrated probabilities. The evaluation, the flag and the RED threshold all use `predict_labels`: RED
if p_RED ≥ τ, otherwise the larger of GREEN and YELLOW. The two disagree whenever τ is not 0.5. With
τ = 0.80 and p = (0.10, 0.20, 0.70), the argmax says RED for a clip that is not flagged. With τ = 0.25
and p = (0.50, 0.20, 0.30), it says GREEN for a flagged clip.
**Decision.** `InferenceEngine` sets `suggested` with `suggested_class(probs, τ)`, which calls
`predict_labels`. The argmax is kept in `Prediction.meta["argmax"]` for audit. Queue rows carry
`suggested` and the calibrated `probs`.
**Why.** The colour a nurse sees must be the operating point that was validated, with the sensitivity
and alert rate the report states. Otherwise the dashboard would show a different classifier than the one
evaluated, and a flagged patient could appear GREEN.
**Consequences.** No reported number changes: the evaluation already used the rule, and `suggested` was
only displayed. A regression test covers both directions of disagreement. Earlier demo outputs
(`predictions.csv`, alert cards before M12) hold argmax suggestions.

## ADR-052 Dashboard state: the server is the source of truth; a decision is never undone by the screen
**Context.** A dashboard can miss WebSocket events (disconnect, slow tab, `gap`). It can also receive a
REST answer that was already stale when it arrived. Two nurses may decide the same alert.
**Decision.** A pure reducer with these rules:
* apply events in `seq` order and ignore duplicates;
* re-read over REST on connect, reconnect, `gap`, a skipped `seq` or a `hello` that is ahead;
* never replace a decided copy of an alert with a pending one;
* never drop a pending card because a snapshot omitted it: re-read it by id instead;
* show any connection, pipeline, timer or contract problem in a red banner;
* start with the watermark on.

The nurse's staff ID is kept in memory only. A decision needs it plus two clicks.
**Why.** The server's audit log already decides what happened. The screen must not invent states or
lose a pending alert, which would hide a patient. Showing too much (a card that turns out to be decided:
409 and a re-read) is the safe direction of error; hiding a pending alert is not. Keeping the ID in
memory stops a shared workstation from recording one nurse's name on another nurse's decision after a
reload.
**Consequences.** After a reconnect there are a few REST calls (bounded pages). Everything above is
unit-tested on a recorded real session, with no browser or server needed.

## ADR-053 GPU server image: the environment only, code bind-mounted, CUDA from the locked wheels (M13)
**Context.** Training runs on the lab CUDA server. Runs must be reproducible: same dependencies, and a
recorded git revision. The data must never leave the server's access-controlled disk. A Docker image
that copies the repository would:
- put whatever is in the folder into a layer (possibly `data/`);
- lose `.git`, so every run would record `nogit`;
- need a rebuild for every code change.

**Decision.**
* `docker/Dockerfile` installs only Python 3.11 and `uv sync --locked --all-extras --no-install-project`
  into `/opt/venv`. The build context is an allow-list (`.dockerignore`: `pyproject.toml`, `uv.lock`,
  `.python-version`).
* The server's git checkout is bind-mounted at `/app` (`docker/compose.yaml`), and the container runs as
  the host user.
* The image stores the hash of the `uv.lock` it was built from. `check_gpu_env.py` fails if the
  checkout's lock differs, which means the image is stale.
* No CUDA base image. The locked torch 2.15.0 Linux wheel depends on NVIDIA's CUDA 13 runtime wheels
  (`nvidia-*-cu13`). The host needs only a driver that supports CUDA 13, plus the NVIDIA Container
  Toolkit.
* The image sets `HF_HUB_OFFLINE=1` and `YOLO_AUTOINSTALL=false`. The weight caches are in the mounted
  `weights/`.

**Why.**
- *Revision.* `run.json` records the real commit (and `-dirty`), so every number traces to code.
- *Data.* No data can enter an image layer, because the context cannot contain it.
- *Rebuilds.* The image changes only when dependencies change.
- *One source of truth for versions.* The lock is the single record of package versions. A CUDA base
  image would add a second CUDA version that the wheels do not use.

**Consequences.** The server's driver must support CUDA 13; if it cannot, torch must be re-locked for
an older CUDA (ADR + rebuild). **The image was not built in M13.** The Docker daemon was not used on the
Mac, to keep memory low. The files are checked by static tests only. The first build on the server is
the real test.

## ADR-054 CVAT import: one strict interpretation, refuse what the documentation leaves open (M13)
**Context.** Mock-ED clips are annotated in CVAT and exported as "CVAT for video 1.1" XML. The CVAT
documentation (checked 2026-12-04) defines `<track>`, `<box frame outside occluded keyframe xtl ytl xbr
ybr>` and per-box `<attribute>`s. It says immutable attributes are cloned on every box.

It does **not** say:
- whether `frame` counts original video frames when the task has a start frame or a frame step;
- what `outside` means in prose;
- whether every frame or only keyframes are exported.

A wrong reading would shift every clip or box without any error.

**Decision.**
* Refuse exports with a non-zero `start_frame`, a non-empty `frame_filter`, a mode other than
  `interpolation`, or a version other than 1.1. The adapter refuses a task whose `<size>` or
  `<original_size>` differs from the video. The SOP requires tasks made from the whole video at step 1.
* Read `outside=1` as "not visible from this frame until the next visible box". Interpolate boxes
  linearly between consecutive visible boxes. This gives the same result for keyframe-only and
  all-frame exports.
* Patient attributes are declared immutable in CVAT. A change along a track is an error.
* Parse with `xml.etree`: no new dependency. The files come from our own CVAT.

**Why.** Refusing costs one re-export. A silent offset would corrupt every label-to-frame link, and
nothing downstream could detect it.

**Consequences.** The reading is tested only on hand-written XML that follows the documentation. It
must be checked on the first real export (SOP step 5). `<job>` meta (exports from a job) is accepted
like `<task>`, and the frame-count check still applies.

## ADR-055 Mock-ED clips: the segmenter's window from the annotated entry; split by encounter (M13)
**Context.** Mock-ED recordings are continuous. Training clips could be cut in two ways:
- by the live segmenter, then linked to annotations;
- from the annotated tracks directly.

Actors may play several encounters.

**Decision.**
* Cut one clip per annotated patient track: `clip_s` (5 s), starting `pre_roll_s` (1 s) before the first
  visible frame. That is the live segmenter's rule (ADR-042), and a test keeps the two configs equal.
* Write the annotated boxes as the segmenter's sidecar format.
* `patient_id` = the scripted `encounter_id`; `label` = the scripted acuity.
* The split groups by encounter. Actors in several encounters produce a warning, and `actor_id` is kept
  in the import table.
* Inputs from outside `data/mock_ed/` are refused.

**Why.**
- *Clean labels.* Annotated entries give clean labels for the engineering tests. The segmenter's own
  arrival recall is measured *against* these annotations, so it cannot also produce them.
- *Same input as live.* The same window and sidecar format give training the same kind of clip the live
  system scores (ADR-045).
- *Actor grouping not enforced.* A patient (encounter) must have one label (schema rule), and an actor
  plays several labels. Grouping by actor would need a second grouping key across `data` and
  `splits`. For acted engineering data, a warning is proportionate.

**Consequences.** Mock-ED metrics can be optimistic: appearance leakage across splits, and acted
presentations. They are never results (ADR-004). Pose extraction does not yet use the sidecar
(`target_box`). If mock-ED is ever used for more than engineering, add actor-disjoint splitting first.

## ADR-056 Batch size and memory settings come from a measurement on the server (M13)
**Context.** `timesformer_phases.yaml` has `batch_size 4 × grad_accum 4`, chosen in M6 for "a 12 GB GPU"
without a measurement. Memory differs by phase: phase 1 stores no backbone gradients; phase 3 stores
gradients and AdamW state for about 121 M parameters (M6 count).

**Decision.** `scripts/probe_gpu_memory.py` runs the real model, loss, AMP and per-phase freezing for a
few steps at several batch sizes and records peak memory and step time. Choose:
- the largest batch whose phase-3 peak leaves ≥ 10 % free;
- `grad_accum`, so that the effective batch stays 16;
- gradient checkpointing only if needed.

Commit the values with the probe folder recorded in `PROGRESS.md`.

**Why.** A guessed batch size either fails with out-of-memory hours into phase 3, or wastes the card.
The probe takes minutes and needs no data. Keeping the effective batch fixed keeps the learning rates
of the schedule meaningful.

**Consequences.** Until the probe has run, the batch settings are placeholders, and the docs say so. The
probe excludes data loading, hence the headroom.

## ADR-057 Lab GPU training: acceptance test, phase 1 as the M13 gate, no cross-source initialisation (M13)
**Context.** The proposal fine-tunes in three phases. The M13 gate is "phase 1 on mock-ED clips on the lab
GPU". A new server can fail in many ways (driver, container, AMP dtype, weights) that have nothing to do
with data. Mock-ED is tempting as pre-training for PAHS.

**Decision.**
* **Acceptance test first.** `gpu_smoke_synthetic` runs the real fusion model through all three phases,
  3 steps each, on CUDA, with synthetic data. It needs no mock-ED clips.
* **Phase-1 config.** `train/timesformer_phase1.yaml` holds phase 1 only, with values identical to the
  three-phase config (tested). A phase-1 run is exactly the first part of a full run.
* **CUDA required.** GPU configs say `device: cuda`, not `auto`, so a missing GPU fails at once.
* **No cross-source initialisation.** A PAHS model is never initialised from mock-ED or synthetic
  weights. Every run starts from the public pretrained checkpoints.

**Why.**
- *Separating faults.* The acceptance test separates "the server works" from "the data works".
- *No silent CPU training.* A silent fallback to CPU would waste days.
- *Provenance.* A PAHS model whose weights were shaped by acted footage would have mixed provenance
  (ADR-004). It would also make the deployment guard (`DeploymentError`, ADR-046) meaningless, because
  the guard checks the run's data source, not the weights' history.

**Consequences.** Epoch counts in `timesformer_phases.yaml` remain placeholders until mock-ED validation
curves exist. `pahs_phases` exists as a config, but cannot run before the PAHS adapter is written from
the real export.

## ADR-058 Report numbers come only from the exporter; missing values print "[not yet measured]" (M14)
**Context.** The LaTeX report will be read by examiners as the record of the study. PROJECT_RULES.md requires
every number in it to come from a run in `outputs/`. Numbers copied by hand from a report drift from the
run they came from, and a placeholder value typed "for layout" can survive into the final PDF. Real data
does not exist yet, so the report must be complete in structure while holding no results.

**Decision.**
* `scripts/export_report.py` (`triage.evaluation.latex_export`) reads the folder written by the one-time
  test evaluation (`scripts/evaluate.py`, ADR-035) and writes `report/generated/`: `results.tex`
  (`\setresult{<model>/<key>}{value}`), booktabs tables, copies of the evaluation figures, and
  `export.json` (sources, mode, git revision, SHA-256 of every `metrics.json`). `report/generated/` is
  gitignored.
* The report uses only `\result{key}`, `\resulttable{name}` and `\resultfigure{model/figure}`. A key
  that no export holds prints a red **[not yet measured]**; a missing table or figure prints a framed
  placeholder. The reference model is aliased as `ref/`, so chapters do not hard-code model names.
* Provenance: `--research` refuses unless every model's test data is PAHS only. A plain export refuses
  PAHS reports, so a real result is never printed under the pipeline-test watermark. Mixed sources are
  always refused. A pipeline-test export sets `\pipelinetesttrue`: the watermark goes on every page
  header, the title page and the start of the results chapter.
* The exporter replaces only a folder it wrote itself (`export.json` present).
* Tests: the results chapter may contain no typed decimal number; every key, table and figure name the
  report uses must be one the exporter can write; the report's target values must equal
  `configs/eval/default.yaml`.

**Why.** The same rule as the test ledger and the provenance guard: a rule that can be checked by code is
not left to memory. A value the evaluation did not produce stays visibly absent instead of being guessed.

**Consequences.** Narrative text that interprets results (discussion, abstract, conclusion) is marked
`\teamtodo{...}` and must quote numbers through `\result{...}`. Literature numbers (Ip et al., ADR-010)
are context and live in the literature chapter, not the results chapter. Subgroup, error-analysis and
latency tables are exported from the evaluation's own CSV / JSON files; explanation figures are not
exported yet (they need face-blurred PAHS frames, ADR-038).

## ADR-059 The report build is checked statically on the Mac; the PDF is built where TeX is installed (M14)
**Context.** The M14 gate in the plan is "every module has a doc page; report builds". The development Mac
has no TeX distribution (no `pdflatex`, `latexmk`, `tectonic`), and installing several GB of TeX Live on
it was not done (low-memory rule; it needs the user's decision).

**Decision.** `tests/unit/test_report.py` checks what a build would fail on and what matters for
integrity: every `\input` resolves; every `\cite` key is in `references.bib`; braces and
`\begin`/`\end` pairs balance in every file; result keys, tables and figures exist in the exporter;
every ADR in `docs/design_decisions.md` is listed in Appendix A; every `triage` package is named in a
module doc. `make report` runs `latexmk -pdf` and is the real build on a machine with TeX
(TeX Live with `latexmk`, or Overleaf with `report/` uploaded after an export).

**Consequences.** The static checks cannot catch every LaTeX error (an undefined control sequence, a
missing package). **A real PDF build has not been run yet.** It is an open item. The bibliography was
written from the references the docs already cite. Only Ip et al. 2024 has been verified against the
paper (ADR-010). The other entries must be checked against the publisher before submission
(`report/references.bib` header).

## ADR-060 Dashboard redesign: glanceable layout, plain labels, the pipeline-test banner without the diagonal overlay (M12 follow-up)
**Context.** The M12 screen showed everything, but it was hard to read quickly. The alerts shared a column
with other panels. Labels were technical (p_RED, τ, the server's rule text "p_RED 0.99 ≥ τ 0.96"). The
queue wrapped its cells. A faint diagonal "PIPELINE TEST" text was repeated over the whole screen. The
user asked for a design a busy nurse can read in about two seconds, without changing behaviour, the API
contract or the tests.
**Decision.**
1. Display only. `api/`, `state/`, `contract.json` and all 20 tests are unchanged. The components and
   `styles.css` change. `AlertsPanel` now also receives the queue, so a card can show when the patient
   arrived.
2. Order on the screen: the problems banner, the staff ID, then **pending alerts across the full width**,
   then the queue beside "Not re-assessed" and "Recent decisions".
3. Category badges are solid and large, and always carry their text (`RED` / `YELLOW` / `GREEN`).
4. An alert card is compact: the badge, then "Patient #1 · arrived 00:01", then one plain line ("Above
   the RED alert level"), then the two decision buttons with **Details** beside them. Details is collapsed
   and holds p_RED, τ, the server's reason, later scores, camera and times. On a 1440×900 screen, the
   queue (six rows, with two alerts pending) fits without scrolling. Every panel names patients as
   "Patient #N".
5. Plain labels on screen: "RED risk" for p_RED and "RED alert level" for τ. The technical names are in
   tooltips and in the header's **Model details** (model, τ, temperature, session). An unstable τ is
   still shown as a visible warning: "RED alert level unreliable (τ unstable)".
6. The **diagonal watermark overlay is removed**. The fixed top banner stays, with the same text and
   role (`note` "watermark"). It is shown whenever the server reports a pipeline test (ADR-004, ADR-052).
7. Local fonts only (Inter if installed, else Segoe UI, SF Pro or Roboto), a 4-px spacing scale, and
   tabular figures for times and scores.
**Why.**
1. A nurse's first question is "who needs me now?", so alerts come first and are scannable. The numbers
   are kept for the nurse who wants them, but a probability against a threshold is not what a nurse acts
   on in two seconds.
2. The overlay sat on top of every label and number, which lowered contrast exactly where a misread
   matters. The banner is fixed to the viewport, so it cannot scroll away and is in every screenshot of
   the window. The provenance guarantee (a pipeline-test screen always says so) stays.
3. No web-font download. A hospital network may block it, and it would add a request and a dependency.
**Consequences.** A cropped screenshot that leaves out the top of the window would no longer carry the
watermark. Before, the overlay was in every crop. Screenshots for the report must be taken of the full
window. The wording has not yet been reviewed by the clinical supervisors or tested with nurses (open
item, unchanged). CSS grew from 4.1 kB to 10.7 kB (2.9 kB gzip).
