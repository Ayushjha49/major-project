# Module: `triage.xai`

Answers "why did the model score this clip as it did?" for review and error analysis. An
explanation is **not** proof that the model is right, and it is never a clinical reason: the
nurse decides (PROJECT_RULES.md). Depends on `models` (torch), `core`, and `evaluation` / `preprocess`
for figure style and frame obscuring. `import triage.xai` does not import torch (tested).

| File | Responsibility |
|---|---|
| `registry.py` | `XAI_METHODS`: methods chosen by name from `configs/xai/default.yaml` |
| `layout.py` | where each TimeSformer token sits in (frame, row, col): `TokenGrid`, `tokens_to_grid` |
| `gradcam.py` | `gradcam`: Grad-CAM on TimeSformer tokens or 3D-CNN feature maps |
| `rollout.py` | `rollout` (class-agnostic) and `grad_rollout` (class-specific) for divided space-time attention |
| `pose_attribution.py` | `pose_ig` (integrated gradients), `joint_occlusion`, `modality_occlusion` |
| `permutation.py` | permutation importance of pose features for the classical baselines (no torch) |
| `explainer.py` | `Explainer`: model + config → one `Explanation` per clip (contract in `core/types.py`) |
| `sanity.py` | Adebayo randomisation test; planted-evidence data and pointing accuracy |
| `render.py` | clip sheets, sanity and permutation figures (watermarked; frames obscured unless synthetic) |

Orchestration is in `triage.experiments.explain` (it needs runs, data and calibration, which `xai`
must not depend on). Commands:

```bash
uv run python scripts/explain.py outputs/runs/<exp>/<ts>              # validation clips (default)
uv run python scripts/explain.py <run> --split test                     # only after its final evaluation
uv run python scripts/explain.py <run> select.mode=missed_red select.n_clips=10
uv run python scripts/check_xai_localisation.py                         # method check, ~40 s on CPU
make smoke                                                             # includes an explanation step
```

## The `Explanation` contract
Numpy only, so the report, dashboard (M12) and inference engine (M10) need no torch.

| Field | Content |
|---|---|
| `target`, `probs` | class explained (default RED) and the clip's **calibrated** probabilities (run's T) |
| `video_maps[method]` | (T, H, W) in [0, 1], aligned with the **model-input frames** (sampled, letterboxed) |
| `frame_importance[method]` | (T,) share of the map per frame |
| `pose_keypoint_attr` | (Tp, 17, 3) integrated-gradient attribution of every pose input value |
| `pose_joint_attr` | `ig` and `occlusion`, 17 values each |
| `pose_frame_attr` | (Tp,) IG per pose frame |
| `modality` | drop in p(target) when the video or the pose is removed |
| `meta` | per-method settings and checks (completeness gap, flatness, empty map), skipped methods and why, `primary_video_method` |

Methods that do not fit the model are skipped and the reason is recorded (for example, rollout on
an S3D baseline). A missing map is never silent.

## Video methods
TimeSformer keeps one token sequence per clip: CLS, then the patch tokens **patch-major,
frame-minor** (token `1 + p·T + t`). A test perturbs one patch of one frame and checks that exactly
that token changes.

### Grad-CAM (`gradcam`): the proposal's method
`cam = ReLU(Σ_d α_d A_d)`, where α_d is the clip-mean gradient of the target logit for channel d.
On TimeSformer, A is the patch tokens at the **input** of a block (default: the last block). The
output patch tokens of the last block never reach the classifier: only CLS does. Their gradient
is therefore exactly zero, which a test checks. On S3D / R(2+1)D, A is the output of the last
block, and its shorter time axis is interpolated back.

### Attention rollout (`rollout`): class-agnostic
Each attention step with its residual is a mixing matrix ½I + ½Ā (heads averaged). Multiplying
them gives how much of the final CLS comes from each input patch. TimeSformer has **two** steps
per block:
* temporal: each patch position attends over its T frames;
* spatial: per frame, [CLS, patches] attend, and CLS's T copies are averaged.

Only the CLS row is propagated, top-down, as a vector. A test compares it with the explicit
(1 + P·T)² matrix product. Rollout ignores the head and the target class. It is identical for
GREEN and RED (tested), so it shows where the backbone gathers information, not what drives RED.
Its maps are never zero and often nearly flat, so they are shown min–max scaled, with the max/min
ratio on the sheet. Below 1.5 the sheet says "NEARLY FLAT: pattern is noise".

### Gradient-weighted rollout (`grad_rollout`): class-specific, the primary map
Chefer, Gur & Wolf 2021: weight every attention entry by its gradient for the target logit, keep
the positive part, average over heads (`Ā = mean_h (A ⊙ ∂z/∂A)⁺`) and propagate with `R ← R + R·Ā`.
The attention tensors are the model's own: each self-attention forward is temporarily replaced by
an identical one that keeps its probabilities. A test checks that the outputs are unchanged and
that they match the attentions transformers returns.

### Which video method to trust: measured (ADR-037)
`scripts/check_xai_localisation.py` (`outputs/xai_checks/20261204-115654/pointing.json`) trains a
tiny TimeSformer on clips whose class is decided by a bright square in one of 16 patch cells. It
then counts how often each RED map is hottest in that cell (chance 1/16). There are 5 seeds per
condition, and the model reached accuracy 1.0 in every run.

| Pointing accuracy, mean (min–max) over 5 seeds | Grad-CAM | gradient-weighted rollout | rollout |
|---|---|---|---|
| evidence only | 0.741 (0.015–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| plus a brighter distractor in every clip | 0.596 (0.000–1.000) | 0.991 (0.953–1.000) | 1.000 (1.000–1.000) |

* Grad-CAM on tokens is unstable. When it misses, the evidence cell is often ranked **last**:
  with one weight per channel for the whole clip, the gradient-weighted sum at the evidence token
  can be negative, and the ReLU deletes it.
* The distractor did not fool plain rollout in this check, so the table does not show rollout
  being misled. Its weakness is that it cannot tell the target class apart (it is the same for
  every class).
* Hence `primary_video_method: grad_rollout`. Grad-CAM is still computed for comparison with the
  proposal.

These numbers check the **methods** on a toy task with known ground truth. They say nothing about
what the real model attends to on patients: not yet measured.

## Pose methods
* **Integrated gradients** (`pose_ig`, 32 steps). The baseline is the same detections with every
  joint at the body centre (x = y = 0 in body-normalised coordinates: hip-centred,
  torso-scaled), i.e. "a person with no posture and no movement". The confidences are kept. The
  all-zeros baseline ("nobody detected") was rejected: it switches every frame mask off at α = 0
  only, so f jumps there and completeness fails (ADR-038). Completeness, Σ attributions = f(x) −
  f(baseline), is computed for every clip (`completeness_gap`), and the sheet warns above 5 %.
  Tests: gap < 2 % on the pose encoder (pool and GRU). On a model that reads only the left wrist,
  only that joint gets attribution.
* **Joint occlusion**: drop in calibrated p(target) when a joint is removed in every frame, the
  same input as a detector miss.
* **Modality occlusion** (fused model): drop when the pose is removed (no person) or the video is
  replaced by its normalisation mean.
* **Classical baselines**: permutation importance (drop in RED AUC by default, 10 repeats) on the
  **validation** split. Correlated features share importance, so a low value does not prove a
  feature is useless. If RED is absent from the split, the step is skipped with the reason
  recorded.

## Sanity check (Adebayo et al. 2018)
Weights are re-initialised from the top down (head, then the last block, the last 2 blocks, …).
After each stage the maps are recomputed and compared with the originals by Spearman ρ. A method
whose map survives randomisation shows the input, not the model. `make smoke` and
`scripts/explain.py` save `sanity.csv` / `sanity.png`. Unit test on the planted-evidence model:
* rollout ρ = 1 after randomising only the head (it never reads the head);
* rollout ρ < 0.9 after randomising the blocks;
* Grad-CAM and gradient-weighted rollout ρ < 0.5 after the deepest stage.

## Clip selection and outputs
Clips come from the run's own calibrated predictions and τ. In `auto` mode the selection takes
turns: missed RED (lowest p_RED first), false alerts (highest first), detected RED (highest
first), then fills up with the highest remaining p_RED. Output `<run>/xai/<split>-<ts>/` holds:
* `clip_<id>.png` sheets;
* `maps.npz` (maps in float16, IG arrays);
* `explanations.json` (all numbers);
* `xai.json` (provenance, selection, skipped methods, timings);
* `sanity.*`; for classical runs, `permutation.*`.

**Test split (ADR-038):** allowed only after the run's final evaluation is recorded
(`test_access.json`). Otherwise `TestNotEvaluatedError` is raised before anything is written.
Explanations of test errors may feed the error analysis, but never a choice made before the test
evaluation.

**Privacy (ADR-038):** sheets are exported images. Frames are shown only for synthetic data;
everything else (mock-ED volunteers, PAHS patients) is fully obscured unless `show_frames: true`
is set, and that choice is recorded in `xai.json`. The maps are computed on the real frames either
way. Placing the face blur exactly in the letterboxed frames needs the frame indices and letterbox
geometry. Since M10 the engine records both in `Prediction.meta` (`video_frame_indices`,
`video_geometry` from `preprocess.spatial.resize_geometry`). The sheets do not use them yet, so frames
stay fully obscured (open item).

## Measured (synthetic, pipeline test, not results)
`make smoke` (`outputs/smoke/20261204-115843/`) explains 4 validation clips each for `fusion_tiny`
and `pose_mlp`, plus permutation importance for `pose_logreg`. The explanation step takes 4.2 s of
the 130 s total. For the random-init `fusion_tiny`, the rollout maps are flagged nearly flat
(max/min ≈ 1.00), the honest result for an untrained attention stack. Sanity check: ρ after
randomising the head + last 2 blocks is
* Grad-CAM −0.04,
* gradient-weighted rollout −0.27,
* rollout 0.01 (1.00 after randomising the head only).

## Tests (`tests/unit/test_xai.py`, 18; integration 2 in `tests/integration/test_smoke.py`)
* token layout;
* zero gradient at the last block's output;
* map shapes and ranges;
* pointing game;
* class specificity;
* recorded attention equals the model's;
* propagation equals the dense product (both weightings);
* IG completeness and known-joint ground truth;
* occlusion;
* skipped methods and targets;
* Grad-CAM on a 3D CNN;
* the randomisation check;
* permutation importance;
* clip selection;
* rendering and obscuring;
* torch-free import;
* integration: watermarked explanation outputs in the smoke run; test clips refused before the
  final evaluation, allowed after.

## Limitations
* Maps are at token resolution (14 × 14 per frame for the base model) and in model-input
  coordinates; `resize_geometry` (M10) maps between them and the raw camera frame (not yet applied to sheets).
* All methods explain the **model**, including its mistakes and shortcuts (e.g. a background
  object that correlates with RED in one camera). That is their use in error analysis. Agreement
  between methods is not ground truth.
* How the methods behave on the pretrained 121 M-parameter model and on real footage is not yet
  measured.
