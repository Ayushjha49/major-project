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
