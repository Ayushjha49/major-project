# Module: `triage.losses`

Training objectives, built by name from `configs/loss/*.yaml` with `build_loss(cfg)`. Training
calls every loss the same way: `compute_loss(loss, model_output, targets) → LossOutput(total,
parts)`, where `parts` holds each term for logging.

| Name | Formula | Config |
|---|---|---|
| `ce` | cross-entropy, optional class weights, label smoothing | `loss/ce.yaml` |
| `focal` | −α_y (1 − p_y)^γ log p_y, weighted mean | `loss/focal.yaml` |
| `composite` | w_main·L_main + w_pose·L_pose + w_cons·L_consistency | `loss/proposal.yaml` |

`class_weights(counts, scheme)` gives weights from training counts: `inverse`, `sqrt_inverse`,
`effective` (Cui et al. 2019), `fixed`, `none`. Weights are rescaled to mean 1, so the loss
scale stays comparable between schemes.

## Focal loss
Cross-entropy multiplied by (1 − p_y)^γ, where p_y is the predicted probability of the true
class. With γ = 2, an example predicted at p_y = 0.9 is down-weighted by 100×, while one at
p_y = 0.3 keeps half its weight. In the ED most patients are easy GREEN cases, so without focusing
they dominate the gradient. α_y adds a fixed per-class weight.

**Normalisation:** Σ α_y·l_i / Σ α_y, which is exactly how PyTorch normalises weighted
cross-entropy. So focal with γ = 0 *is* weighted CE (unit test), and γ changes only the focusing.
Half-precision logits are upcast to float32 so mixed-precision training does not lose the small
probabilities of rare classes.

## Composite loss (the proposal's equation 3, ADR-027)
    L = 1.0 · focal(fused, y) + 0.3 · CE(pose head, y) + 0.2 · L_consistency

* The weights 1.0 / 0.3 / 0.2 are the proposal's α, β, γ, renamed `w_main`, `w_pose` and
  `w_consistency`, because α and γ already name focal-loss parameters.
* **Pose term:** the proposal says BCE, but the pose head predicts 3 classes, so it is CE (or focal).
* **Consistency term:** not defined in the proposal. Defined here as knowledge distillation from
  the fused head to the pose head:
  `L_cons = T² · KL(softmax(z_fused/T) ‖ softmax(z_pose/T))`, with T = 2 and the fused side
  detached. The pose stream learns to agree with the fused prediction; the fused prediction is
  not dragged towards the weaker pose-only one. T² keeps the gradient scale independent of T
  (Hinton et al. 2015). `direction: pose_to_fused | symmetric` are available for ablation.
* With w_pose or w_consistency > 0 the model must have a pose aux head (`fusion_net`); otherwise
  the loss raises an error rather than silently dropping the terms.

Whether the auxiliary terms help is an ablation to run on real data (w_pose = w_cons = 0 vs the
proposal's values). Not yet measured.

## Class imbalance: one correction at a time (ADR-026)
The proposal stacks three corrections: focal loss, class weights 5 / 1.5 / 1, and 5× RED
oversampling in phase 3. Each one alone raises the weight of RED; stacked, RED's effective weight
is roughly multiplied (5 from weights × 5 from oversampling, plus focusing). The model then
over-predicts RED and its probabilities are badly calibrated. Default here: focal γ = 2 with the
proposal's α = (1, 1.5, 5), and **no oversampling**. The operating point is set afterwards by the
RED threshold τ on the validation set (ADR-008), and calibration by temperature scaling (M6).
Oversampling and other weight schemes remain available for ablation.

## Tests (`tests/unit/test_losses.py`)
* focal γ = 0 equals CE and weighted CE
* focal down-weights easy examples
* focal gradient matches finite differences (`gradcheck`)
* invalid weights are rejected
* weight schemes: mean 1, rarer class weighted more, inverse ratio, refusal when a class has no
  examples
* KL is zero for identical inputs, and the teacher side is detached
* composite: parts and weights add up, and its main term equals focal
* composite fails without a pose head unless its weights are 0
