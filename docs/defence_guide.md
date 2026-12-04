# Defence Guide — likely examiner questions

Short, defensible answers with pointers to the full reasoning. Grouped by milestone.
*To do: backfill questions for ADR-001 to ADR-010 (M0–M2).*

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
