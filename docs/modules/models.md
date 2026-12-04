# Module: `triage.models`

The classifiers: the proposal's TimeSformer + pose fusion model, its ablations, and the baselines
it has to beat. Every model is built by name from `configs/model/*.yaml` with
`triage.models.build_model(cfg)`.

| File | Responsibility |
|---|---|
| `registry.py` | `MODELS` (neural), `VIDEO_BACKBONES`, `CLASSICAL` registries; `build_model`. Imports no torch |
| `batch.py` | `collate(samples) → ModelBatch` (the DataLoader collate function) |
| `pose_encoder.py` | `PoseEncoder`: (B, T, 17, 3) → 64-d |
| `video.py` | Backbones `timesformer` and `video_cnn` (S3D, R(2+1)D-18, R3D-18, MC3-18) |
| `heads.py` | `ClassifierHead` (optional hidden layer, optional class-prior bias) |
| `net.py` | `TriageNet` and the builders `pose_net`, `video_net`, `fusion_net` |
| `freeze.py` | `set_trainable` (staged fine-tuning), `count_parameters` |
| `classical.py` | `prevalence`, `pose_logreg`, `pose_gbm` (no torch) |

## Contracts (`core/types.py`)
* `ModelBatch(clip_ids, video (B,T,C,H,W) | None, pose (B,Tp,17,3) | None, labels (B,) | None)`
* `ModelOutput(logits (B,3), aux_logits {"pose": (B,3)}, embedding (B,D))`. Class order is
  GREEN, YELLOW, RED (ADR-001). Probabilities are `softmax(logits)`; calibration (M6) applies a
  temperature on top.
* `VideoInputSpec(num_frames, image_size, mean, std, min_frames)`: what the backbone expects.
  Build the video preprocessing **from `model.input_spec`**, not by hand (ADR-024):

```python
spec = model.input_spec
sampler = build_sampler({"name": "uniform", "num_frames": spec.num_frames})
prep = VideoPreprocessor(PreprocessConfig(size=spec.image_size, mean=spec.mean, std=spec.std))
ds = ClipDataset(df, root, frame_sampler=sampler, video_transform=prep,
                 pose_units="pixels", pose_transform=PoseModelInput(**cfg.pose_input))
batch = collate([ds[i] for i in range(8)])
out = model(batch)
```

## Models
| Config | Model | Embedding | Role |
|---|---|---|---|
| `timesformer_pose` | `fusion_net`: TimeSformer-K400 CLS ⊕ pose → head, + pose aux head | 768 + 64 | **Primary** (the proposal's model) |
| `timesformer` | `video_net`: TimeSformer only | 768 | Ablation: what does pose add? |
| `pose_mlp` / `pose_gru` | `pose_net`: pose only | 64 | Ablation: what does video add? Cheap |
| `s3d` | `video_net`: S3D (I3D family), Kinetics-400, 16 × 224² | 1024 | 3D-CNN baseline (in place of I3D, ADR-028) |
| `r2plus1d` | `video_net`: R(2+1)D-18, Kinetics-400, 16 × 112² | 512 | Cheaper 3D-CNN baseline |
| `pose_logreg` | clip features → logistic regression | — | Interpretable baseline |
| `pose_gbm` | clip features → gradient-boosted trees (scikit-learn) | — | Non-linear classical baseline |
| `prevalence` | training class frequencies for everyone | — | Floor (AUC = 0.5) |

### Fusion (`net.py`)
```
video (B,T,3,H,W) → backbone → LayerNorm ──┐
                                            ├─ concat → [Linear 256 → GELU → Dropout] → Linear 3 → logits
pose (B,T,17,3) → PoseEncoder → 64-d ──────┘
                        └→ Linear 3 → aux_logits["pose"]      (for the composite loss, ADR-027)
```
* **Concatenation (late fusion)** is the proposal's design and the simplest that can be
  explained and ablated: dropping a stream is a config change (`video_net`, `pose_net`).
* **LayerNorm on the video features** puts both streams on a similar scale before concatenation.
  CNN features are unnormalised and can otherwise swamp the 64 pose values. The pose encoder ends
  in its own LayerNorm.
* **Class-prior bias** (`head.prior`): optional; sets the output bias to log(prior) so that the
  untrained model predicts the base rates.

### Pose encoder (`pose_encoder.py`, ADR-025)
Input: body-normalised keypoints from `PoseModelInput` (gap-filled, hip-centred, torso-scaled,
cropped or zero-padded to 75 frames, never resampled).
1. Per frame: 51 values (x, y, conf) + 34 velocities (Δx, Δy; 0 where a joint is not visible in
   both frames) → MLP (2 layers, 128) → frame features.
2. Over time: `pool` = masked mean ⊕ masked max, or `gru` = bidirectional GRU (trailing padding
   packed away) then the same pooling.
3. Linear → LayerNorm → 64-d.

Why velocity: mean/max pooling is blind to frame order, so a pose-only model without velocity
cannot tell walking from walking backwards, or standing up from collapsing. A unit test shows the
difference (`test_velocity_makes_pooling_order_sensitive`). Missing frames (confidence 0) and
padding are masked; a clip with no pose gives a zero summary, not NaN.

### Video backbones (`video.py`)
| | TimeSformer | S3D | R(2+1)D-18 |
|---|---|---|---|
| Source | HF `facebook/timesformer-base-finetuned-k400` | torchvision, Kinetics-400 | torchvision, Kinetics-400 |
| Input | 8 × 224² | 16 × 224² (≥ 14) | 16 × 112² |
| Normalisation | from the checkpoint's `preprocessor_config.json` | from torchvision's weight transforms | same |
| Embedding | CLS token after final LayerNorm, 768 | global average pool, 1024 | global average pool, 512 |
| Blocks (freezing) | 12 transformer layers + final norm | 16 feature stages | layer1–4 |

Pretrained weights are read from the local cache only (`allow_download: false`). Fetch them once:
```bash
uv run python scripts/fetch_weights.py timesformer s3d r2plus1d_18
```
This records the files' SHA-256 in `weights/video_weights.json` and pins the HuggingFace commit
in `configs/model/timesformer*.yaml` (`revision:`). Every model's `describe()` reports the
checkpoint, revision or file, and library versions; training (M6) stores it with each run.

### Staged fine-tuning (`freeze.py`)
The proposal's three phases map to `set_trainable(model, video_blocks=…)`:

| Phase (proposal) | `video_blocks` | Trainable |
|---|---|---|
| 1: frozen backbone, LR 1e-3 | 0 | pose encoder, video LayerNorm, heads |
| 2: unfreeze last 4 blocks, LR 1e-5 | 4 | + last 4 transformer blocks + final norm |
| 3: full fine-tune, LR 1e-6 | -1 | everything |

The learning rates and the phase sequence belong to the training config (M6). **Frozen BatchNorm
layers stay in eval mode** (`TriageNet.train`): with batches of 2–8 clips, updating their running
statistics would overwrite the Kinetics statistics even though the weights are frozen. This
affects the 3D CNNs only; TimeSformer uses LayerNorm.

## Classical baselines (`classical.py`)
Input: `triage.pose.features.feature_table(manifest, root)` → one row per clip with the 13 named
clip features (NaN = not computable). Output: `predict_proba` (n, 3), always in class order, even
when a class is missing from a training fold (its column is 0 and a warning is logged).
* `pose_logreg`: median imputation with missing-value indicators → standardisation →
  multinomial logistic regression. `coefficients()` gives the standardised weights per class,
  which make the baseline explainable.
* `pose_gbm`: scikit-learn `HistGradientBoostingClassifier`; NaN handled natively, shallow trees
  (depth 3), 300 rounds, no early stopping (it would hold out 10 % of a small training set).
  Features that are NaN for every training clip are dropped and listed in `describe()`. Replaces
  XGBoost (ADR-030).
* No class reweighting by default (ADR-026); `class_weight: balanced` is an option.

## Tests
* `tests/unit/test_models.py` (tiny random-init networks, CPU, seconds):
  * collate
  * prior initialisation
  * pose encoder ignores padding and missing frames (pool and GRU); velocity makes it order-aware
  * `PoseModelInput` crops/pads without resampling and is translation-free
  * forward/backward of every model type; each can memorise a fixed batch (gradients reach every
    part)
  * the composite loss sends gradients to both streams
  * freezing schedule
  * frozen BatchNorm stays in eval
  * S3D minimum frames
  * missing weights fail loudly
  * every model YAML names a registered model
  * synthetic dataset → collate → fusion model
* `tests/unit/test_classical.py`:
  * output contract and determinism
  * prevalence gives AUC 0.5
  * a planted signal is learnt (pipeline check on planted data, not a result)
  * absent class keeps 3 columns
  * coefficient direction
  * input checks
  * `feature_table` on synthetic pose files
* `tests/unit/test_models_pretrained.py` (slow; skipped without cached weights):
  * TimeSformer-K400 input spec equals the checkpoint's processor (8 × 224², its mean/std)
  * 768 + 64 fusion
  * revision recorded
  * phase-2 freezing leaves exactly the last 4 of 12 blocks trainable
  * S3D and R(2+1)D-18 shapes and statistics

## Limitations
* No model has been trained or evaluated in M5; there are **no performance numbers**. Training,
  calibration and the synthetic end-to-end run are M6–M7.
* TimeSformer-base fine-tuning needs a GPU (proposal: ≥ 16 GB for training).
  `gradient_checkpointing: true` reduces memory at the cost of speed; measured memory use on the
  lab GPU is not yet available.
* Optical flow (the second I3D stream) and SlowFast are not implemented (ADR-028).
