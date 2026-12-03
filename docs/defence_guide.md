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
fixed. Synthetic coverage is not proof for real footage: we re-check on mock-ED video in M4.
