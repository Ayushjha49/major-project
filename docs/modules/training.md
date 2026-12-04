# Module: `triage.training`

Trains a model on the **train** split, selects it on the **validation** split, then hands the
validation logits to `triage.calibration`. It never loads the test split.

| File | Responsibility |
|---|---|
| `config.py` | `TrainConfig`, `PhaseConfig`, `EarlyStopping` (strict: unknown keys are errors) |
| `imbalance.py` | `check_imbalance`: refuses stacked class-imbalance corrections (ADR-031) |
| `data.py` | `load_manifest` (one source per manifest), `build_dataset` (from the model's input spec), `make_loader` (optional oversampling) |
| `trainer.py` | `Trainer.fit / validate / predict`, checkpoints, exact resume |
| `run.py` | `run_experiment`: train → predict val → calibrate → run folder |
| `gpu.py` | M13: `collect_env`, `check_weights` (environment + weight hashes), `probe_memory` (peak GPU memory and step time per phase × batch size); see `docs/modules/gpu_server.md` |

CLI: `scripts/train.py <experiment> [overrides] [--resume …/last.pt]`. Configs:
`configs/train/default.yaml` (one phase), `configs/train/timesformer_phases.yaml` (the proposal's
three phases), `timesformer_phase1.yaml` (phase 1 only, M13 gate), `gpu_smoke.yaml` (server acceptance test);
experiments `smoke_synthetic`, `timesformer_pose`, and for the lab GPU (M13, ADR-057) `gpu_smoke_synthetic`,
`mock_ed_phase1`, `mock_ed_phases`, `pahs_phases`. Server procedure: `docs/sops/gpu_server_runbook.md`.

```bash
uv run python scripts/train.py smoke_synthetic                       # pose-only, CPU, synthetic
uv run python scripts/train.py smoke_synthetic model=pose_logreg     # classical baseline
python scripts/train.py mock_ed_phase1                               # lab GPU, inside the image (M13)
uv run python scripts/train.py timesformer_pose --resume outputs/runs/timesformer_pose/<ts>/checkpoints/last.pt
```

## The loop (`trainer.py`)
For each phase:
1. `set_trainable(model, video_blocks)`: backbone frozen (0), last k blocks (k) or all (-1).
2. **AdamW**, two learning rates: backbone blocks (`lr`) and the new parts, i.e. pose encoder,
   heads and video LayerNorm (`head_lr`). New layers start from random weights and need a larger
   step than pretrained ones. Biases and normalisation weights get no weight decay.
3. **Schedule:** linear warmup (`warmup_frac` of the phase's steps), then cosine decay to 0,
   stepped per optimiser step. Warmup avoids large, noisy first updates; cosine decay lets the
   model settle at the end of the phase.
4. **Each epoch:** train, then validate on the validation split. The monitored metric
   (`macro_auc` by default) decides early stopping and `best.pt`. If it is NaN (a class missing
   from validation), the run stops with an error asking for `monitor: val_loss`, rather than
   silently selecting on nothing.
5. **End of phase:** the best weights so far are restored, so the next phase starts from the best
   model, not from an over-fitted last epoch. Early stopping ends the current phase, not the run.

| Feature | Setting | Why |
|---|---|---|
| Mixed precision | `amp: true`, CUDA only (bf16 if supported, else fp16 + GradScaler) | about half the memory, faster on the lab GPU; CPU/MPS stay in float32 |
| Gradient accumulation | `grad_accum` | TimeSformer fits 2–4 clips per step on 12 GB; accumulation gives a larger effective batch |
| Gradient clipping | `grad_clip: 1.0` | protects against single exploding steps when the backbone is unfrozen |
| Oversampling | `oversample: {RED: 5}` | `WeightedRandomSampler`; refused together with loss class weights (ADR-031) |
| Smoke runs | `max_steps_per_epoch` | limits steps per epoch; never for real runs |

Validation loss is plain cross-entropy on the main logits, whatever the training loss, so it is
comparable between loss configurations.

## Checkpoints and resume
`checkpoints/last.pt` holds everything needed to continue: model, optimiser, scheduler, scaler,
history, early-stopping state, and every RNG state (torch, CUDA, numpy, python, the loader's
generator, the random frame sampler). Resuming replays the identical sequence of batches: a run
stopped after 3 of 4 epochs and resumed ends with the same weights as an uninterrupted run (unit
test, CPU). `stop_after=N` ends a call after N epochs, e.g. for time-limited GPU jobs. Files are
written to a temporary name and renamed, so a crash never leaves half a checkpoint.
`checkpoints/best.pt` holds only the best model weights. Checkpoints are read with
`weights_only=False`; load only checkpoints you wrote.

## The imbalance guard (ADR-031)
`check_imbalance(loss_cfg, oversample, allow_stacked)` runs before anything is built. It counts two
class-level corrections:
* non-uniform class weights in the loss (focal `alpha`, CE `weight`, also inside the composite
  loss's main and pose terms)
* non-uniform oversampling (`{RED: 5}` means factors 1, 1, 5)

If both are present, training stops with `ImbalanceConfigError` unless
`train.allow_stacked_imbalance: true`. In that case a warning is logged and `run.json` records
`stacked: true, allowed: true`. Focal γ is recorded but not counted (it weights examples by
difficulty, not by class).

## Data wiring (`data.py`)
* The manifest must contain one source only (PROJECT_RULES.md), and it must match the data config.
* Video: frames, image size and mean/std from `model.input_spec`. Samplers from the
  `preprocess` config: `random_segment` for training (seeded, checkpointed), `uniform` for
  validation. Each DataLoader worker gets its own random stream for frame sampling.
* Pose: pixel keypoints → `PoseModelInput(**model.pose_input)`. `.npy` pose files take their frame
  size from `data.pose_frame_hw` or the synthetic generator's `build.frame_size`.

## Run folder (`run.py`)
`outputs/runs/<experiment>/<timestamp>/`:

| File | Content |
|---|---|
| `config.yaml` | the composed config |
| `run.json` | git revision, config hash, seed, **provenance and watermark**, splits used (train, val), class counts, imbalance summary, model description, parameter counts, device, best epoch, T and τ |
| `history.json` | per epoch: phase, LR, train loss (and loss parts), validation metrics, monitor, time |
| `checkpoints/` | `last.pt`, `best.pt` (neural) / `model.joblib` (classical) |
| `val_predictions.csv` | clip, patient, label, raw logits, calibrated probabilities |
| `calibration.json` | temperature and τ, both fitted on validation (`docs/modules/calibration.md`) |

Classical baselines (`pose_logreg`, `pose_gbm`, `prevalence`) go through the same path. Their
features come from `feature_table`, and their log-probabilities act as logits for temperature
scaling.

## Tests (`tests/unit/test_training.py`)
* every train config parses; unknown keys and bad values are refused
* the imbalance guard: the proposal's phase-3 combination is refused, allowed with the flag,
  `{RED: 5}` counted correctly, uniform weights not counted, the pose term inside the composite
  loss checked
* the run is refused before any file is written
* warmup + cosine schedule
* parameter groups: two learning rates, no decay for biases and norms
* **memorises 16 synthetic clips** (the loop can learn)
* best weights restored, and `best.pt` matches
* **resume reproduces the uninterrupted run**
* early stopping ends a phase but not the run
* a frozen phase leaves the backbone unchanged, and a full phase changes it
* `run_experiment` **never reads a test-split file** (spied file reads), writes the run folder
  with the watermark, and its validation sensitivity at τ meets the target (pose model and
  logistic regression)

## Pipeline checks run (synthetic, not results)
Both runs are in `outputs/runs/`, watermarked `PIPELINE TEST — NOT RESEARCH RESULTS`:
* `smoke_synthetic` (pose model, 3 epochs, MPS)
* `timesformer_pose` (the real TimeSformer-K400 fusion model, 2 steps per phase, MPS), through all
  three phases. Trainable parameters per phase: 259,846 → 40,430,854 → 121,518,598 of 121,518,598.

No metric from these runs is a result.

## Limitations
* Training memory and speed on the lab GPU are not yet measured.
* Epoch counts in `timesformer_phases.yaml` are placeholders; the proposal gives none. Set them
  from validation curves.
* Distributed / multi-GPU training is not implemented (one lab GPU).
