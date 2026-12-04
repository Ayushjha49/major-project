# Defence Guide — likely examiner questions

Short, defensible answers with pointers to the full reasoning. Grouped by milestone.
## Big picture (any examiner, any milestone)
**Q: Is this system triaging patients?**
No. It is decision support. It suggests a category and raises alerts, and a named nurse confirms or
dismisses every alert. Nothing resolves on its own, not even when the score falls or the patient leaves
the view (ADR-046). The nurse's decision and identity are stored in an append-only audit log (ADR-048).

**Q: What are your results?**
Real PAHS footage is not available yet; ethics approval is pending. Every number produced so far comes
from synthetic or mock data. It tests the pipeline and is watermarked "PIPELINE TEST — NOT RESEARCH
RESULTS". The report prints "[not yet measured]" wherever a research result belongs (ADR-004, ADR-058).
Do not quote smoke-run numbers as results, even informally.

**Q: How do you know your numbers will be honest when the data arrives?**
Four mechanical guards, not good intentions:
1. patient-level, temporal splits with a leakage check (ADR-006);
2. calibration and τ fitted on validation only, and the calibration code refuses test rows (ADR-033);
3. a per-run ledger that refuses a second look at test (ADR-035);
4. a provenance guard that refuses to call non-PAHS data research (ADR-004).

The report then takes its numbers only from the exporter (ADR-058).

**Q: What happens if you capture fewer than 300 RED patients?**
The targets (macro AUC > 0.80, RED sensitivity ≥ 0.85, ECE < 0.05) are then not claimed. The evaluation
reports the RED count, states the tier ("baseline / protocol validation") and gives CIs. The Wilson
interval shows how wide the RED-sensitivity estimate is with the RED cases we have (`evaluation_protocol.md` §1).

**Q: What did you change from the proposal, and why?**
Each change is an ADR with its reason, and Appendix A of the report lists them all. The main ones:
* YOLOv8-pose instead of MediaPipe (ADR-002);
* 8 frames instead of 150 (ADR-003);
* letterbox instead of resize (ADR-012);
* one imbalance correction instead of three stacked (ADR-026, ADR-031);
* a defined consistency loss (ADR-027);
* S3D instead of two-stream I3D (ADR-028);
* pose trained from phase 1 (ADR-032);
* an explicit RED-threshold decision rule (ADR-008);
* no use of the uncited nurse figure (ADR-010).

## M0 — Scaffold and core
**Q: Why GREEN = 0, YELLOW = 1, RED = 2 when the proposal writes [p_RED, p_YEL, p_GRN]?**
The classes are ordinal. With indices ordered by severity, under-triage is simply `pred < true` and
over-triage is `pred > true`. Quadratic-weighted κ then applies directly, without a remapping that could
be done wrong in one place. Display code may reorder the classes for nurses. (ADR-001)

**Q: What stops someone presenting synthetic numbers as results?**
Every manifest row carries `source`, and only `pahs` is research data. Reports on anything else are
watermarked on every figure and table. `--research` refuses unless the whole test set is PAHS; the
exporter repeats the check for the LaTeX report. (ADR-004, ADR-058)

**Q: Why not Hydra for configuration?**
We need group defaults, group swaps and dotted overrides. That is about 100 lines on top of OmegaConf.
The behaviour is then easy to explain and to debug, and scripts keep a normal `main()` instead of
Hydra's wrapper. (ADR-005)

**Q: Why a registry instead of `if model == "timesformer"` in the code?**
Components are chosen by name from YAML. A new backbone, loss or data source then needs no edit in the
code that calls it. Ablations differ only in configuration, so a comparison cannot be confounded by a
different code path. (`docs/modules/core.md`)

## M1 — Data contract, splits, synthetic data
**Q: Why split by patient and by time, not randomly by clip?**
Re-scoring gives several clips per patient, and within an encounter the clothes, stretcher and
companions are identical. A random clip split would put the same person in train and test and
inflate every metric. A temporal split (train on earlier arrivals, test on later ones) is also how the
model would be deployed. The validator rejects manifests that leak. (ADR-006)

**Q: A temporal split may leave few RED cases in test. Is that a problem?**
Yes, and it is reported rather than hidden. The sufficiency gate counts RED patients in test, and the
Wilson CI shows the precision we actually have. Group k-fold is available for small or mock data,
but not for the research estimate. (ADR-006)

**Q: Why build synthetic data at all, and why not random noise?**
With random data every model scores AUC ≈ 0.5, so a bug that breaks learning looks the same as a
working pipeline. Synthetic clips have a controllable, learnable signal (gait speed, sway, posture,
collapse). Tests can then check that the pipeline learns. This says nothing about patients. Synthetic
clips stay in `data/synthetic/` with `source=synthetic`. (ADR-007, ADR-015)

**Q: What happens when the real data does not match your schema?**
That is expected. The PAHS adapter is written only after we have inspected the real export. A new
adapter plus a YAML file is the only change, because every module reads the validated manifest, not the
raw export. The label map (EMR outcome → class) is configuration, to be agreed with the clinical
supervisors. (`docs/data_contract.md`)

## M2 — Evaluation framework
**Q: Why did you build the evaluation before any model?**
All models, baselines and the nurse comparator go through one audited code path. A difference between
two numbers then comes from the models, not from metric code. Each metric was tested against sklearn
and closed-form values before anything depended on it: a perfect, a random and an inverted predictor
must give the known answers. (ADR-009)

**Q: Why not just argmax? Why a threshold τ?**
RED is rare. Argmax keeps specificity high and misses RED patients, which is the wrong trade-off for
triage. The rule is "RED if p_RED ≥ τ, else argmax(GREEN, YELLOW)". τ is the largest threshold that
reaches 0.85 RED sensitivity on validation, after temperature scaling. On test, that sensitivity is
measured, not assumed. Its cost is shown as specificity, alert burden and the decision curve.
(ADR-008)

**Q: Why patient-level bootstrap CIs?**
Clips of one patient are correlated. Resampling clips would treat them as independent and give CIs
that are too narrow. We resample patients. For RED sensitivity near 1 we also report the Wilson
interval, because the percentile bootstrap collapses to [1, 1] when every RED case is caught.
(`evaluation_protocol.md` §4, ADR-036)

**Q: Why so many metrics?**
Each answers a different question:
* AUC: ranking without a threshold;
* sensitivity, PPV and NPV at τ: what a nurse experiences;
* under- and over-triage and quadratic-weighted κ: errors are not equal, and RED→GREEN is the worst;
* calibration: a probability shown to a nurse must mean what it says;
* decision curve and alert burden: whether acting on alerts beats the defaults, and whether the
  workload is tolerable;
* subgroups: who it fails for.

(`evaluation_protocol.md` §3)

**Q: Your proposal says nurse triage has AUC ≈ 0.67. How do you compare with that?**
We don't. That figure has no citation in the proposal. It may be a rounding of Ip et al.'s 0.678,
which is a model on triage clinical data, not nurses. The real nurse comparison uses the nurse's own
triage category on the same test patients, with a DeLong test. (ADR-010)

**Q: And Ip et al. 2024 (AUROC 0.693)?**
Verified against the paper (doi:10.1038/s41746-024-01375-3). It is a US ED with a binary admission
target, and its clips were taken at a different point in the visit. It is context from another
cohort. It sits in a separate column and is never shown as a macro AUC, because a binary AUROC is not
comparable to our three-class macro AUC. (ADR-010)

## M3 — Frame preparation
**Q: The proposal feeds 150 frames. Why does the model see only 8?**
TimeSformer-base was pretrained on 8-frame clips, and its time embeddings and memory budget are
built around that. 8 frames spread evenly over 5 s still cover a full gait cycle. Fine motion is
handled by the pose stream at 15 fps, which is cheap. (ADR-003, `preprocess.temporal`)

**Q: Why not just resize the frame to 224×224 as the proposal says?**
A 16:9 frame squashed to a square stretches the patient horizontally by 1.78×, which corrupts
lean angle and stride, our key signals. A centre crop instead cuts off the sides, where patients
often enter; our test shows a patient vanishing. We letterbox now and will crop around the
person once pose boxes exist. (ADR-012)

**Q: Why random frames in training but fixed frames at test time?**
Random positions within each segment act as augmentation, since the model sees slightly different
moments each epoch. At test time the selection must be deterministic, so the same patient always
gets the same score. (TSN-style sampling)

**Q: Why normalise with mean/std when the proposal says [0,1]?**
A pretrained network expects inputs on the scale it was trained with. We keep [0,1] as an option
but take the backbone's own statistics from its checkpoint configuration rather than assuming
them. (ADR-013)

**Q: How do you protect patient privacy if the model needs to see faces?**
Training footage stays raw inside approved, access-controlled storage, because pallor and
cyanosis are facial cues. Anything that leaves it (dashboard history, report figures, exports)
has heads blurred, with head boxes found from pose keypoints. If the head can't be located, the
whole frame is blurred, so the tool fails safe. (ADR-014)

**Q: How do you know the blur actually covers the face?**
A test renders 90 synthetic clips and checks that every pixel of each drawn head lies inside its
box. Boxes are computed from noisy, partly occluded keypoints, as a detector would give. On 300
clips (3,600 frames) coverage was complete. An earlier version failed this check visually and was
fixed. Synthetic coverage is not proof for real footage. In M4 we ran the real detector on two
real photos: all 5 heads were covered, with boxes about 1.5× a typical head. That is still not
CCTV; the check is repeated on the first mock-ED clips before anything is exported. (ADR-022)

## M4 — Pose extraction
**Q: The proposal uses MediaPipe. Why YOLOv8-pose?**
MediaPipe Pose gives 33 landmarks for a single person, while the proposal's feature is 17 × 3 = 51.
YOLOv8-pose detects every person and returns the 17 COCO keypoints in one pass, so the same model
supplies the person box for tracking and cropping. MediaPipe could be added as another backend
behind the same interface. (ADR-016)

**Q: There are several people in an ED clip. Whose pose does the model see?**
One subject per clip. We link detections over time by box overlap, predicting where each box
moves, and keep the person present longest. Picking the largest person per frame would switch
between people when they cross; our test shows exactly that. Live, the tracker from M9 supplies
the patient's box. (ADR-018)

**Q: Why normalise the skeleton, and why one scale per clip?**
Centring on the hips and dividing by torso length removes where the patient stands and how far
they are from the camera; the test checks this invariance. The scale is fixed per clip, because
during a fall the torso looks shorter, and per-frame scaling would erase that signal. (ADR-019)

**Q: Why store keypoints as fractions of the frame but compute angles in pixels?**
Fractions make the files independent of camera resolution. But on a 16:9 frame one unit of x is
1.78× longer than one unit of y, so angles computed on fractions are wrong: a 45° lean reads as
29.4°. A test checks this. (ADR-017)

**Q: What happens when a joint is not detected?**
Its confidence is set to 0. Short gaps (≤ 5 frames) are interpolated, but the filled points get
low confidence. A feature that cannot be computed is NaN, not 0, because 0 would claim the
patient did not move. (ADR-020)

**Q: How do you know the RGB/BGR handling is right?**
We measured it: on a test image the mean keypoint confidence was 0.616 with the conversion and
0.586 without. Ultralytics expects OpenCV's BGR order for numpy input. (ADR-016)

**Q: How do you make pose extraction reproducible?**
The weights are a fixed local file whose SHA-256 is recorded, automatic downloads are off, and
each cache folder stores its exact settings (weights hash, library versions, thresholds,
sampler). Re-running with other settings goes to a new folder; mixing them raises an error.
(ADR-021)

**Q: YOLOv8 is AGPL-3.0. Can the hospital actually use this?**
For the study, yes: academic use is allowed, and we would publish our code under AGPL-3.0 if
required. Running it as a service at PAHS is a separate decision: release the whole application
under AGPL-3.0, buy an Ultralytics Enterprise License, or swap in an Apache-2.0 pose model. The
pose backend sits behind one interface, so swapping it means retraining, not redesigning. (ADR-023)

**Q: Do you have any accuracy figures for pose on ED footage?**
No. No ED or mock-ED footage exists yet, so pose accuracy on overhead CCTV is not yet measured.
The tests show the pipeline runs on real photos and that features behave correctly on synthetic
skeletons; neither says how well it will work in the ED.

## M5 — Models and losses
**Q: How are the video and pose streams fused, and why that way?**
By concatenation: the TimeSformer CLS token (768-d, layer-normalised) and the 64-d pose embedding
go into a small MLP head, as in the proposal. It is the simplest fusion to explain and to ablate:
pose-only, video-only and fused models are the same class with streams switched on or off in the
config, so "what does pose add?" is a fair comparison. (ADR-029)

**Q: Your pose encoder is "a small MLP". How does an MLP see motion?**
Pooling per-frame features over time throws away their order, so it cannot tell standing up from
collapsing. We add each joint's frame-to-frame velocity to every frame's input, so motion is
in the features; a test shows the encoder becomes order-aware. A GRU variant is the ablation.
Clips are cropped or padded, never resampled, because resampling would change apparent walking
speed. (ADR-025)

**Q: The proposal uses BCE for the pose head and a consistency loss. What exactly did you implement?**
The pose head predicts 3 classes, so its loss is cross-entropy, not binary cross-entropy. The
proposal does not define the consistency term; we made it knowledge distillation from the fused
prediction to the pose head (KL divergence at temperature 2, fused side held fixed). The weights
1.0 / 0.3 / 0.2 are the proposal's. Whether these extra terms help is an ablation on real data and
has not been measured yet. (ADR-027)

**Q: Why focal loss, and why not also class weights and 5× oversampling as proposed?**
Focal loss reduces the weight of easy examples (most GREEN patients), so rare and hard cases drive
learning. Each of the three corrections already pushes predictions towards RED; stacking all three
over-corrects, and the probabilities stop meaning anything. We use one correction (focal with
class weights), then choose the RED threshold on validation for the target sensitivity and
calibrate with temperature scaling. The other options remain for ablation. (ADR-026, ADR-008)

**Q: Why S3D and not I3D?**
I3D is not available in maintained libraries, and its optical-flow stream is expensive to compute.
S3D is the same Inception network inflated to 3D, with separable convolutions, from the same line
of work, and torchvision ships Kinetics-400 weights. We report it as "S3D (I3D family, RGB only)".
R(2+1)D-18 is a cheaper second 3D-CNN baseline. (ADR-028)

**Q: How do you make sure the frames you feed match what the pretrained model expects?**
The model reports its own input specification (8 frames, 224², mean/std), read from the
checkpoint files, and the preprocessing is built from it. A test compares it with the
checkpoint's official processor. Weights are loaded from a pinned revision with recorded hashes,
and nothing is downloaded during a run. (ADR-024, ADR-013)

**Q: What is frozen in each training phase?**
Phase 1: the whole backbone (only the pose encoder and heads learn). Phase 2: the last 4 of 12
transformer blocks are unfrozen. Phase 3: everything. For CNN baselines, frozen BatchNorm layers
are kept in evaluation mode; otherwise small batches would overwrite their pretrained statistics
even though the weights are frozen. (`models/freeze.py`, ADR-029)

**Q: Why include a "prevalence" baseline and logistic regression?**
Prevalence predicts the base rates for everyone; its AUC is exactly 0.5 and its accuracy is high
because most patients are GREEN, which shows why accuracy is not our metric. Logistic regression
on named pose features (lean, speed, sway, …) is interpretable and cheap; if the deep model does
not beat it, the deep model is not justified. Gradient-boosted trees add a non-linear classical baseline (scikit-learn's implementation; XGBoost
hung when loaded alongside PyTorch on our machines, ADR-030).

**Q: Without data, how do you know the models are implemented correctly?**
Tests check properties with known answers: focal loss with γ = 0 equals cross-entropy exactly;
gradients match finite differences; padding does not change the pose embedding; every model can
memorise a fixed batch, so gradients reach every part; freezing leaves exactly the intended blocks
trainable; the pretrained input spec matches the checkpoint. None of this says how well a model
will triage patients; that is not yet measured.

## M6 — Training, temperature scaling, RED threshold
**Q: What is temperature scaling and why did you choose it?**
After training, all logits are divided by one number T, chosen to minimise the negative
log-likelihood on the validation set. It fixes over- or under-confidence without changing which
class each clip ranks highest, so accuracy is unchanged. It has a single parameter, so it cannot
overfit a validation set with few RED patients, unlike binning or isotonic regression. It cannot
fix calibration that differs between classes or subgroups, so we still report those. (ADR-033)

**Q: How is the RED alert threshold chosen, and why after calibration?**
On validation, τ is the largest threshold at which at least 85 % of RED cases would be alerted:
the target is met with as few alerts as possible. It is chosen on calibrated probabilities,
because temperature scaling shifts p_RED by different amounts for different clips, so a threshold
on raw scores would not carry over. At test and in deployment the same T is applied first. (ADR-008)

**Q: Your validation set may have few RED patients. How reliable is τ?**
We report it with the number of RED cases and a confidence interval for the validation
sensitivity, and flag it as unstable below 20 RED cases. With 3 RED cases, sensitivity can only
be 0, ⅓, ⅔ or 1, so τ is a coarse estimate. On synthetic data that is exactly what our pipeline
reports. With the expected ~330 RED patients, about 50 would be in validation.

**Q: How do you guarantee the test set is not used for tuning?**
Three mechanisms. The training run loads only the train and validation splits, and a test checks,
by spying on every file read, that no test-split file is opened. The calibration function refuses
any row that is not from the validation split. Early stopping and model selection use validation
metrics only. The test split is evaluated once, at the end.

**Q: The proposal combines class weights, focal loss and 5× oversampling. What happens if someone configures that?**
Training refuses to start and explains why: class weights and oversampling multiply (5 × 5 ≈ 25×
weight for RED), which over-predicts RED and ruins calibration. A deliberate ablation can enable
it with an explicit flag, which is then recorded in the run. Focal loss's γ is allowed with
either: it weights examples by difficulty, not by class. Our first version of this check had a
bug (it treated "RED × 5" as uniform), which a test caught. (ADR-031)

**Q: How do the three training phases work in code?**
Each phase says how many backbone blocks to unfreeze (0, the last 4, all) and its learning
rates, as in the proposal's Table 3. New layers get a larger learning rate than pretrained ones.
After each phase the best validation weights are restored before the next phase begins. On the
real TimeSformer model the trainable parameters go from about 0.26 M to 40 M to all 121.5 M,
checked in a smoke run. We train the pose stream from phase 1; the proposal adds it in phase 3,
and that variant is an ablation. (ADR-032)

**Q: If a GPU job is interrupted, do you get a different model?**
No. The checkpoint stores every random-number state along with the model and optimiser, so a
resumed run continues the same sequence of batches. A test shows an interrupted-and-resumed run
ends with the same weights as an uninterrupted one. (ADR-034)

**Q: Do you have any training results?**
No research results. On synthetic data the pipeline runs end to end, writes watermarked run
folders, and the model can memorise 16 clips, which only shows the training loop works.
Performance on patients is not yet measured.

## M7 — End-to-end synthetic run (`make smoke`)
**Q: What does `make smoke` prove, and what does it not prove?**
It proves that one command takes data through training, validation-only calibration and a single
test evaluation to a complete, watermarked report, for five model types, in about two minutes on
a laptop. Run twice, it gives identical numbers. It proves nothing about clinical performance:
the data is synthetic, the test set has 3 RED clips, and the reference model is a tiny random
network. The report says so on every page.

**Q: How do you enforce that the test set is used only once?**
Each run folder gets a ledger file the first time its test split is evaluated. A second attempt
fails with an error. Forcing it is possible, but it is recorded and printed in the report, so a
reader can see any repeated look at the test set. Research mode refuses non-PAHS data before
writing the ledger, so a refused call does not use up the evaluation. (ADR-035)

**Q: Why is there a tiny random TimeSformer in the smoke run instead of the real one?**
The real one is 121 M parameters and too slow on a CPU for a check we run often. The tiny model
uses exactly the same classes and code paths (video loading, frame sampling, divided attention,
fusion with pose, auxiliary pose head, phased freezing). Its scores are meaningless and are never
reported as a model. The real TimeSformer was run through all three phases separately (M6).
(ADR-036)

**Q: Your report shows RED sensitivity 1.0 with a CI of [0.44, 1.0]. Why not the bootstrap CI?**
With 3 RED cases all detected, every bootstrap resample also detects all of them, so the
bootstrap interval is [1, 1]: it falsely suggests certainty. Our first smoke run printed "target
met" for exactly that reason; we caught it and changed the rule. We now take the wider of the
bootstrap and Wilson intervals. Wilson stays honest at 0 % and 100 %. With 3/3 the lower bound is
0.44, so the target is "not confirmed". (ADR-036)

**Q: The prevalence baseline has RED sensitivity 1.0. Is it a good model?**
No. It gives every clip the same p_RED, so at its threshold it alerts on everyone: sensitivity 1,
specificity 0, alert rate 100 %. That is why the summary table always shows specificity and alert
rate next to sensitivity, and why the decision curve and alert burden are part of the protocol.

**Q: Are models compared fairly?**
All models are evaluated on the same test clips (enforced). Each model is used at its own
threshold chosen on its own validation predictions, as it would be deployed. AUCs are compared
with DeLong's test and a paired patient bootstrap. Literature numbers appear only as context
rows. (ADR-036, ADR-010)

## M8 — Explainability
**Q: The proposal promises GradCAM. What do you actually show, and why?**
Three maps. The first is Grad-CAM on the transformer's patch tokens, as proposed. We tested it on
a toy task where we know the answer: a bright square decides the class. Grad-CAM found the square
on average 74 % of the time, and in one training seed only 1.5 %. Gradient-weighted attention
rollout (Chefer et al. 2021) found it every time, so it is the primary map. Plain attention
rollout is also shown, labelled class-agnostic. The numbers are in
`outputs/xai_checks/20261204-115654/`. (ADR-037)

**Q: Why does Grad-CAM fail on a transformer?**
Grad-CAM gives each feature channel one weight for the whole clip, then keeps only positive
evidence. In a transformer the evidence token can end up with a negative weighted sum, and the
ReLU deletes it: in failed cases the evidence was often ranked last. It also has to be applied at
the input of the last block, because the last block's patch outputs never reach the classifier
(their gradient is exactly zero; we test this).

**Q: How do you know your explanations explain the model and not just the image?**
The Adebayo sanity check: we randomise the network's weights from the top down and recompute the
maps. Class-specific maps must change, and they do (rank correlation falls below 0.5 in the test).
Rollout does not change when only the classifier head is randomised, as expected, because it never
reads the head. It does change once the attention blocks are randomised. The check runs in every
`make smoke` and every explanation run.

**Q: How is TimeSformer's divided attention handled in rollout?**
Each block has two attention steps. In the temporal step, each patch position attends over time.
In the spatial step, each frame's patches and a copy of CLS attend, and the CLS copies are
averaged. Both are modelled. Only CLS's row of the product is needed, so it is propagated as a
vector. A test checks it against the full matrix product.

**Q: How do you explain the pose stream?**
Integrated gradients per keypoint, summed per joint and per frame. The baseline is a body with no
posture and no movement. Attributions add up to the change in the model's score, which we check
for every clip. We also remove one joint at a time (like a detector miss) and remove whole input
streams to see how much the fused model relies on video versus pose. For the logistic regression
and gradient-boosting baselines we use permutation importance on validation. (ADR-038)

**Q: Can explanations of test clips leak into model choices?**
Not before the final evaluation: explaining test clips is refused until the run's test evaluation
is recorded. Afterwards they serve the error analysis only.

**Q: Do the sheets show patients' faces?**
Only synthetic frames are shown. For any real footage the frames are obscured unless someone
explicitly overrides it, and that choice is recorded. (ADR-038)

**Q: Do heatmaps tell a nurse why a patient is RED?**
No. They show what the model used, including its shortcuts and mistakes, which is why we use them
for error analysis. On the dashboard they are an aid to judge whether to trust an alert, never a
clinical reason. How the maps behave on the real model and patients is not yet measured.


## M9 — Entrance segmentation (MOG2, ByteTrack, 5 s clips)

**Q: The proposal says MOG2 detects arrivals. Why do you also need a detector and a tracker?**
MOG2 only says which pixels changed. It cannot tell one person from two, cannot follow a person,
and slowly absorbs someone who stands still into the background. We use it as a cheap gate that
decides whether to run the person detector. Arrivals come from tracks: a new person first seen in
the doorway. (ADR-039, ADR-042)

**Q: Doesn't a closed gate lose a patient who sits still in the waiting area?**
No. The gate stays open as long as anyone is tracked or recently lost. It closes only when the
scene is empty and still. If it closed on a still patient, their track would end and restart later
as a false "new arrival". (ADR-039)

**Q: How much compute does the gate save?**
On the real entrance: not yet measured. Every run records how often the detector ran
(`detector_call_share`), so the first mock-ED recordings will give the number. In a synthetic unit
test (200 frames at 10 fps, one person walking in at frame 120), the detector ran on 38 % of the
frames. That only shows that the mechanism works.

**Q: What does ByteTrack do differently from a simple IoU tracker?**
Two things. A Kalman filter predicts where each person will be in the next frame, so a walking person
is matched after being missed for a few frames. And it uses low-confidence detections in a second
matching step: a patient half-hidden behind a nurse is often detected with a low score. Using those
boxes for existing tracks keeps the ID, and since they never start new tracks, their false positives
do no harm. A unit test shows an occluded person keeping their ID only when this step is on.

**Q: Why did you write your own ByteTrack instead of using ultralytics'?**
Importing the ultralytics tracker silently installed a package (`lap`) into our environment through
its auto-install feature. Its interface has also changed between versions. Our version is about
200 lines, uses scipy, and has unit tests. We checked it against the ultralytics tracker on
identical detections in 20 synthetic scenarios: the same 6,531 detections were tracked and the IDs
matched one-to-one in all of them. We also switched ultralytics' auto-install off. (ADR-040)

**Q: Why does the tracker use YOLO confidence 0.1 when pose uses 0.25?**
ByteTrack's second step needs boxes scoring between 0.1 and 0.5. At 0.25 most of them would be
removed and ByteTrack would quietly become a one-stage tracker. Low-score boxes cannot start tracks
(that needs 0.6), so they cannot create false arrivals. (ADR-041)

**Q: How do you decide that someone is an arrival, and not a nurse walking past?**
A new track counts as an arrival if the feet of its first box are inside the entrance polygon
drawn for that camera, and it was seen in at least 3 frames. People first seen inside the room do
not count. A relative or staff member who walks in from outside *is* counted; the system cannot
know who the patient is. Linking the clip to a patient is done through the EMR or by the nurse.
(ADR-042)

**Q: What happens when two people cross?**
Without appearance features, IoU tracking can swap or split IDs when people overlap closely. In
our synthetic check, 8 of 20 scenarios had more IDs than people, identically in our tracker and
the reference. A split matters for clip cutting only if the new track starts inside the entrance
zone. In the gate test with a crossing, each clip's boxes stayed on the correct person. On real
footage the ID-switch rate is not yet measured.

**Q: Why does each clip start 1 s before the person is detected?**
A track is confirmed only after several frames, and the clip should show the person walking in.
A 3 s rolling buffer keeps the recent frames so the clip can start in the past. The clip is always
5 s long (the proposal's unit). If the buffer no longer holds the planned start, the clip is
flagged `short_pre_roll` rather than silently shortened. (ADR-042)

**Q: How does pose know which of several people in a clip is the patient?**
The clipper saves the tracked person's box for every clip frame. Pose extraction picks, per frame,
the detection overlapping that box most (`target_box`). It no longer has to guess the dominant
person. A unit test with two people in view checks that it picks the tracked one.

**Q: Can synthetic or mock clips end up in the PAHS data?**
No. Every segmentation run needs a `--source`, which is written into each clip record and into the
run's provenance file. Writing into another source's data folder, or into a folder that already
holds another source's segments, is refused. (ADR-039, ADR-004)

**Q: Are the clips de-identified?**
They are raw footage in the access-controlled store, like all training data. Face blur applies when
footage leaves that store (exports, figures). (ADR-014)

## M10 — Live inference, re-scoring every 5 minutes, alerts

**Q: How does a patient get re-scored every 5 minutes?**
Segmentation keeps tracking everyone who arrived. While a person stays in view, it cuts a new 5 s
clip of them every 5 minutes (`reason="rescore"`). Each clip is scored as soon as it is cut, and the
score is added to that track's history. If a track is not scored for 7.5 minutes (it left the camera
view, or the tracker gave the person a new ID), the system reports "re-score overdue" instead of
showing the old score as current. (ADR-044)

**Q: What exactly triggers an alert?**
Two rules. (1) Calibrated p_RED ≥ τ, the threshold chosen on validation for 85 % RED sensitivity. Its
clip-level performance is what we evaluate. (2) p_RED rising by 0.15 or more within 30 minutes while
still below τ. This is a prompt to look again. We have no labelled serial data, so its accuracy is
not yet measured, and we say so. (ADR-046)

**Q: Can the system change a patient's triage category by itself?**
No. Every alert is PENDING until a nurse, identified by ID, confirms or dismisses it. An alert stays
pending even if the score falls or the patient walks away. Every decision, including the alerts we
held back and why, is written to an append-only log. (ADR-046)

**Q: Won't nurses be flooded with alerts?**
Each patient has one card. New scores update it, and a stronger reason escalates the same card.
After a nurse dismisses an alert, the same reason is held back for 30 minutes, unless the patient
gets clearly worse (p_RED 0.10 higher, or crossing τ). The real alert burden is not yet measured;
we will measure alerts per hour on mock-ED with the decision-curve and alert-burden metrics.

**Q: How do you make sure the live system sees the same input as in training?**
The engine calls the same preparation functions as training (frame sampling, resizing, pose
normalisation, pose features), and the same decision rule as the evaluation (p_RED ≥ τ). A test
checks that, for the same clip, the engine's model input equals the training dataset's. We also found
and fixed a mismatch this way: pose-cache features used the video fps instead of the keypoint rate
(ADR-043). (ADR-045)

**Q: Why run pose twice, once for tracking and again for scoring?**
Tracking runs YOLO at confidence 0.1 on every processed frame (ByteTrack needs low-score boxes).
The model was trained on pose extracted at confidence 0.25 and 15 fps. Feeding it the tracking poses
would quietly change its input. The cost is real: pose is the largest stage of our latency, so it is
the first thing to optimise if the GPU misses the target. Any such change means rebuilding the
training pose cache with the same settings. (ADR-045)

**Q: Does it meet the 2-second target?**
Not yet measured on the target GPU. On the development Mac M2, the full TimeSformer + pose pipeline
on 1080p, 30 fps, 5 s clips took p50 3.48 s / p95 3.79 s on CPU and p50 1.64 s / p95 1.67 s on the
M2 GPU (MPS). Pose detection is the largest share (1.07 s of 1.64 s on MPS). The lab RTX 3060
measurement will be done with `scripts/benchmark_latency.py --device cuda`. (`outputs/latency/`)

**Q: Could a model trained on synthetic or mock data be used on real patients by mistake?**
No. Each model carries the data sources it was calibrated on. The live loop refuses (`DeploymentError`)
to run a non-PAHS model on a PAHS stream. Any prediction where either the model or the stream is
not PAHS carries the "PIPELINE TEST — NOT RESEARCH RESULTS" watermark. (ADR-046, ADR-004)

**Q: How was the re-scoring tested without patients?**
On a synthetic scene: a person walks in, stands, then slowly slumps to lying. Real segmentation
cuts the arrival clip and re-score clips, and the real engine scores them with a small posture
model fitted on synthetic data. The test checks four things: the score rises across re-scores, one
alert card appears, it stays pending to the end, and only a named nurse can close it. A control scene
without the slump raises nothing. This tests the software, not clinical skill.


## M11 — Server, audit log, WebSocket

**Q: What does the server add to the live loop?**
Three things. (1) An HTTP API and a WebSocket, so a dashboard can show the patient queue and alert
cards as they happen, and nurses can confirm or dismiss alerts. (2) A SQLite audit log of every
event: each score, each alert decision including suppressions, each acknowledgement, each overdue
re-score. (3) A timer that checks for overdue re-scores even when no clips arrive. The server
records and relays; it never closes an alert itself. (ADR-047…049)

**Q: Why was a timer needed for overdue re-scores?**
Before M11 the check ran only when a clip arrived. When a patient leaves the camera's view or the
camera stalls, no clip arrives, and that is exactly the situation the check is for. The timer runs
every 30 s on a stream clock. The clock keeps running when frames stop. (ADR-047)

**Q: Could the timer raise false "not re-assessed" warnings?**
Our gate test found one way: on a fast replay, clips waited in the scoring queue while the clock moved
on, and a patient was reported overdue although their re-score clip was already cut. Clips that are
cut but not yet scored now count as re-assessment in progress. The test asserts exactly one overdue
report, after the stream ends, and it fails without the fix. (ADR-047)

**Q: How do you know the audit log was not edited afterwards?**
The database refuses updates and deletions of events (SQLite triggers). Each row also carries a
SHA-256 hash of its content and of the previous row's hash. If someone removes the triggers and
changes a row, `/audit/verify` reports the first row that no longer matches. We tested exactly that.
The limit: someone with full write access could recompute the whole chain. To prevent that, the last
hash must be anchored outside the server, which is not yet done. (ADR-048)

**Q: Why SQLite and not PostgreSQL?**
One site, one or a few cameras, and a few events per minute. SQLite is a single file with
transactional writes and no server to run or secure. Every event is on disk before any dashboard sees
it. If several sites or many cameras are ever needed, the store's interface is small enough to move
to PostgreSQL. (ADR-048)

**Q: What happens to a pending alert if the server crashes?**
It stays pending. Each card's latest state is stored. After a restart the alert is still listed
(with the session it came from) and sent to every dashboard that connects. A nurse acknowledges it
as usual, and the record notes that it came from the previous session. A crash must not be the thing
that decides a patient is fine. (ADR-049)

**Q: Two nurses click "confirm" and "dismiss" at the same time. What is recorded?**
The first decision wins. Acknowledgements are serialised, and the second gets HTTP 409 "already
confirmed by N07", so the second nurse sees who decided. Only the decision that succeeded is logged;
the refused one changes nothing. (ADR-049)

**Q: Can a slow or frozen dashboard slow down or crash the server?**
No. Each WebSocket client has a bounded queue. If it fills, the backlog is dropped and the client
gets one "gap" message with the last event number it received. It then fetches the missing events
over REST. Nothing is lost, because every event is in the database before it is sent.

**Q: Who is allowed to acknowledge an alert?**
In M11, anyone who can reach the server, which by default listens only on the local machine. The
nurse ID is typed in, not verified. That is acceptable for pipeline tests and not acceptable in the
hospital. Before any PAHS use we need per-nurse login through the hospital's system, plus TLS. We
list this as a deployment blocker. (ADR-049)

**Q: Is any of this evidence that the system works clinically?**
No. M11 is software plumbing, tested on a synthetic scene with a pipeline-test model. Every response
carries the "PIPELINE TEST — NOT RESEARCH RESULTS" watermark, and the server refuses to run a non-PAHS
model on a PAHS stream.

## M12 — Nurse dashboard (React)

**Q: What does the dashboard show, and what does it decide?**
It shows four things:
* the pending alerts, which a named nurse confirms or dismisses;
* the patient queue, with the model's suggested category and p_RED;
* the patients who were not re-assessed on time;
* the last decisions.

It decides nothing. Every colour is labelled a model suggestion, and the triage category is the nurse's
decision. The screen displays what the server stored and sends the nurse's decision back.
(ADR-050, ADR-052)

**Q: Which category colour does a patient get, and why not simply the highest probability?**
The colour is the evaluation's decision rule: RED if the calibrated p_RED reaches τ, otherwise the
larger of GREEN and YELLOW. Building the dashboard showed that the engine was using the highest
probability, which can disagree with τ in both directions:
* a patient below τ could be shown RED;
* a flagged patient could be shown GREEN.

We fixed it so the screen shows the operating point we validated, with the sensitivity and alert rate in
the report. No reported number changed, because the evaluation already used the rule. (ADR-051)

**Q: What if the dashboard misses a message or loses the connection?**
Every event has a sequence number from the audit log. The dashboard ignores duplicates. It re-reads the
server's state if:
* a number is skipped;
* the server says it fell behind;
* it reconnects.

While disconnected it shows a red banner: "Not connected … this screen may be out of date", with the
time since the last update. (ADR-052)

**Q: Could a stale screen re-open an alert that a nurse already closed, or hide a new one?**
No to both, and both rules are tested.
* A copy of an alert that says *pending* never replaces one that says *confirmed* or *dismissed*.
* A pending card is never dropped because a snapshot omitted it. The dashboard asks the server about
  that card by id.

Showing a card too long is the safe error. The nurse gets "already decided by N07" and the screen
updates. Hiding an alert is not a safe error. (ADR-052)

**Q: How do you stop a stray click from closing an alert?**
A decision takes two steps (choose confirm or dismiss, then "Record as N07"). It also needs a staff ID.
The ID is kept only in memory, so after a reload a shared workstation does not record the previous
nurse's name. The nurse can add their own category, which later gives us a nurse comparator. The ID is
typed in, not verified: login is a deployment blocker. (ADR-049, ADR-052)

**Q: You removed the diagonal "PIPELINE TEST" watermark from the dashboard. Doesn't that weaken the provenance guard?**
The guarantee is the same: a pipeline-test screen always says so. The banner is fixed to the top of the
window, so it cannot scroll away, and it disappears only when the server reports research data. The
faint overlay covered every label and number, so it lowered contrast where a misread matters most. The
cost: a cropped screenshot without the top of the window would lose the watermark. Report screenshots
are therefore taken of the full window. (ADR-060)

**Q: Why does the screen say "RED risk" and "RED alert level" instead of p_RED and τ?**
A nurse acts on "who needs me now", not on a probability compared with a threshold. The labels are plain,
and the exact values are one click or hover away: in an alert's *Details*, in the tooltips and in *Model
details*. The values and the rule are unchanged. The colour is still the validated rule, RED if p_RED ≥ τ
(ADR-051). The wording has not been reviewed by the clinical supervisors yet. (ADR-060)

**Q: How do you make sure the dashboard and the server agree on the data format?**
The server returns untyped dictionaries, so the OpenAPI schema would not catch a renamed field. One file
lists every field the dashboard reads. A Python test checks the server against it, and the browser
checks every response against it. A missing field shows "Dashboard and server disagree … do not rely on
this screen". It is never replaced by a default, because a missing p_RED shown as 0 would look like a
GREEN patient. (ADR-050)

**Q: How did you test a user interface without nurses or real footage?**
In three layers:
* **Unit tests** replay a real session recorded from the synthetic demo server: the alert appears,
  stays pending, is confirmed by N07, and a second nurse is refused with 409.
* **Component tests** check the watermark, the two-step decision and the warnings.
* **Live check:** we ran the real server with the dashboard and took screenshots in headless Chrome.

That tests the software. It says nothing about usability or alert burden for nurses: that needs the
clinical supervisors and a mock-ED session.

**Q: Why is there no live video or heat map on the dashboard?**
Sending frames of real patients to a browser is a privacy decision before it is a UI task. Faces must
be blurred first (ADR-038), and the server has no endpoint for frames or explanations yet. M12 delivers
the clinically necessary part: queue, alerts, overdue patients and the watermark. The overlay and XAI
views are deferred and recorded. (ADR-050)

**Q: How heavy is it?**
* Run-time dependencies: React only, with no UI or chart libraries. The bundle is 74.5 kB gzipped.
* The browser keeps the pending cards, the last 20 decisions and the queue, but no event log: the audit
  log is on the server.
* On the Mac M2 the test run peaked at 215 MB and the demo server at 236.9 MB.
* The browser tab's own memory was not measured.

**Q: Is the watermark guaranteed?**
The dashboard starts with it on. It removes it only when the server reports research data, which the
server allows only for a PAHS model on a PAHS stream (ADR-004, ADR-046). It is a fixed banner plus a
faint overlay across the screen, so a cropped screenshot still carries it.

## M13 — GPU server, Docker, phase configs, CVAT import

**Q: Why Docker, and why doesn't your image contain your code?**
The image fixes the environment: Python 3.11 and exactly the package versions in `uv.lock`. The code is
the server's git checkout, mounted into the container. As a result:
* every run records the real commit in `run.json`, and the image needs no rebuild for each code change;
* the build context is an allow-list of three files (`pyproject.toml`, `uv.lock`,
  `.python-version`), so patient data cannot end up in an image layer by accident.

The image stores the hash of the lock it was built from. The environment check fails if the checkout's
lock has changed, which means the image is stale. (ADR-053)

**Q: Which CUDA version do you use, and why no CUDA base image?**
The locked torch 2.15.0 wheel for Linux depends on NVIDIA's CUDA 13 runtime packages, so the CUDA
libraries come with the Python environment. The host only provides the driver, which must support
CUDA 13. A CUDA base image would add a second CUDA installation that torch does not use. (ADR-053)

**Q: Did you test the Docker image?**
Not yet: the image has not been built. On the Mac, static tests check the build context, the copy
steps, the GPU reservation, and that the CUDA claim in the Dockerfile matches the lock. The first build
and the acceptance test (`make gpu-env`, `make gpu-smoke`) happen on the lab server, and the runbook
says so.

**Q: How did you choose batch size for TimeSformer on a 12 GB card?**
We have not chosen it yet. The current values are placeholders from M6. `probe_gpu_memory.py` runs the
real model, loss and freezing of each phase for a few steps at several batch sizes, and records peak
memory. We will choose:
* the largest batch that fits phase 3 (whole backbone) with 10 % headroom;
* gradient accumulation to keep the effective batch at 16, so the learning rates still mean the same
  thing.

(ADR-056)

**Q: Why train phase 1 on its own?**
It is the M13 gate: it shows the GPU pipeline works on real footage. Its config is identical to
phase 1 of the full schedule (a test checks this), so it is the first part of a full run, not a
different experiment. Before it, an acceptance test on synthetic data runs all three phases for a few
steps. That way "the server works" and "the data works" are tested separately. (ADR-057)

**Q: Will you pre-train on mock-ED and fine-tune on PAHS?**
No. A PAHS model always starts from the public pretrained checkpoints. Weights shaped by acted footage
would give the research model mixed provenance. The deployment guard checks the run's data source and
could not see that history. (ADR-057, ADR-004)

**Q: How do annotations get from CVAT into training clips?**
1. One CVAT task per recording. Each simulated patient is one box track with fixed attributes:
   encounter, actor, acuity, activity.
2. We export "CVAT for video 1.1" XML and check it against the video: frame count, size, required
   attributes, one acuity per encounter.
3. For each track we cut a 5 s clip starting 1 s before the patient first appears. That is the same
   window the live segmenter uses, so training clips look like live clips.
4. The annotated boxes go into the same sidecar format the segmenter writes.

(ADR-054, ADR-055)

**Q: Why does the importer refuse some CVAT exports?**
CVAT's documentation does not say how frame numbers are counted when a task starts later in the video
or skips frames. A wrong guess would shift every clip, and nothing downstream could notice. So the
importer accepts only whole-video tasks at step 1, and checks the frame count against the file. Refusing
costs one re-export. (ADR-054)

**Q: Can the same actor appear in training and test?**
Yes, in mock-ED. The split groups by encounter, and one actor can play several encounters. The
importer warns about it. This is acceptable for engineering tests on acted data, and it is one more
reason mock-ED numbers are never results. Real PAHS patients are grouped by encounter, which is the
right unit there. (ADR-055)

**Q: Is mock-ED data used for any result?**
No. Its labels are scripted, and it carries the pipeline-test watermark like synthetic data (ADR-004).
It tests the parts that synthetic data cannot:
* segmentation and pose on a real camera;
* face boxes;
* GPU training and latency;
* alert burden.

## M14 — Documentation, defence guide, LaTeX report
**Q: How do we know the numbers in your report are the numbers your code produced?**
No number is typed into the results chapter. `scripts/export_report.py` reads the one-time test
evaluation and writes LaTeX macros, tables and figures. The report prints `\result{ref/macro_auc}`
and similar macros. A value the evaluation did not produce prints "[not yet measured]" in red, never a
guess. A test fails if a decimal number is typed into the results chapter. `export.json` records the
SHA-256 of every `metrics.json` used and the git revision. (ADR-058)

**Q: Could a pipeline-test number end up in the final report?**
Only with a red watermark on every page. A synthetic or mock-ED export sets the pipeline-test flag,
which prints "PIPELINE TEST — NOT RESEARCH RESULTS" in every page header, on the title page and at the
start of the results chapter. `--research` refuses non-PAHS data. A plain export refuses PAHS reports,
and mixed sources are refused. (ADR-004, ADR-058)

**Q: Your design decisions are in Markdown, but the report has an appendix of them. Can they disagree?**
No. Appendix A is generated from `docs/design_decisions.md`, and a test fails while the committed
appendix differs from it. Another test checks that every ADR cited anywhere in the docs or the report
exists. (ADR-059)

**Q: Did the report compile?**
Not yet on the development Mac: it has no TeX installation (ADR-059). Tests check what a build
depends on (inputs, citations, balanced braces and environments, macro keys). `make report` builds the
PDF where TeX Live is installed. A first real build is an open item in `PROGRESS.md`.

**Q: Are your references checked?**
Ip et al. 2024 was verified against the paper (ADR-010). The other bibliography entries are standard
method papers that the docs cite. They are marked unchecked in `report/references.bib` and must be
checked against the publisher before submission.

