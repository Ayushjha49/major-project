# SOP: Lab GPU server runbook (M13)

How to set up the lab CUDA server, check it, and run the training phases. The Mac M2 is for
development and smoke runs only. Real training runs here.

**Status (2026-12-04): written, not yet run on the server.** The steps below have been checked on
the Mac only, as far as a Mac can check them:
- configs load;
- the environment and weight checks run;
- the memory probe runs on the tiny model;
- the Docker files pass static tests.

The image has **not been built** and no step has run on a GPU. The first session on the server is
the real test. Record what happens in `docs/PROGRESS.md`, including what had to change.

Design decisions: ADR-053 (image = environment), ADR-056 (batch size from measurement),
ADR-057 (phase configs, acceptance test, no cross-source initialisation).

## 0. What the server needs (once, by the lab admin)
| Need | Check |
|---|---|
| NVIDIA driver that supports **CUDA 13** (`uv.lock` pins torch 2.15.0, whose Linux wheel brings the `nvidia-*-cu13` runtime) | `nvidia-smi` header: "CUDA Version" ≥ 13.0 |
| Docker Engine with the compose plugin | `docker compose version` |
| NVIDIA Container Toolkit | `docker run --rm --gpus all python:3.11-slim-bookworm nvidia-smi` lists the GPU (the toolkit mounts `nvidia-smi` into the container) |
| Disk: image (several GB, mostly torch + CUDA wheels), weights (~0.6 GB), mock-ED recordings, outputs | `df -h` |
| Your user in the `docker` group | `docker ps` works without `sudo` |

If the driver is older than CUDA 13 and cannot be upgraded, the fix is a dependency change: lock a
torch build for an older CUDA. That needs an ADR, a new `uv.lock` and a rebuilt image. Do not install
a different torch by hand inside the container: the run would then not match the lock.

## 1. Code
```bash
git clone <repo> triage && cd triage
git checkout <commit to run>           # every run records this revision in run.json
```
Do not edit code on the server without committing. A dirty tree is recorded as `<rev>-dirty`, and that
run cannot be tied to a commit.

## 2. Build the image (only when `pyproject.toml` / `uv.lock` change)
```bash
make gpu-image          # = UID=$(id -u) GID=$(id -g) docker compose -f docker/compose.yaml build
```
The image holds Python 3.11 and the locked dependencies only, in `/opt/venv`. The checkout is
bind-mounted at `/app` at run time, so code, configs, `data/`, `weights/` and `outputs/` stay on the host
(ADR-053). The build context is an allow-list (`.dockerignore`): only `pyproject.toml`, `uv.lock` and
`.python-version` are sent to the Docker daemon.

Every later command runs inside the container, as your own user:
```bash
alias tri='UID=$(id -u) GID=$(id -g) docker compose -f docker/compose.yaml run --rm triage'
tri python scripts/<script>.py ...
```

## 3. Weights
The runs never download weights (`allow_download: false`, `HF_HUB_OFFLINE=1` in the image). In the
container, the caches are on the host under `weights/` (`HF_HOME=/app/weights/hf`,
`TORCH_HOME=/app/weights/torch`).

Choose one of two ways to put them there:

* **Copy from the Mac.** This gives exactly the files that were used in development:
  - `weights/yolov8n-pose.pt` → `weights/`
  - `weights/video_weights.json` → `weights/`
  - `~/.cache/huggingface/hub/models--facebook--timesformer-base-finetuned-k400` → `weights/hf/hub/`
  - `~/.cache/torch/hub/checkpoints/{s3d-*.pth,r2plus1d_18-*.pth}` → `weights/torch/hub/checkpoints/`
* **Download the pinned snapshot.** Copy `yolov8n-pose.pt` and `video_weights.json` first, then:
  ```bash
  UID=$(id -u) GID=$(id -g) docker compose -f docker/compose.yaml run --rm -e HF_HUB_OFFLINE=0 triage \
      python scripts/fetch_weights.py all --pinned
  ```
  `--pinned` takes the revision already in `configs/model/timesformer*.yaml` and never re-pins it. It
  refuses if a file's hash differs from `video_weights.json`. Without `--pinned`, the script fetches
  the hub's current `main` and rewrites the configs: do not do that on the server.

## 4. Environment check
```bash
make gpu-env            # python scripts/check_gpu_env.py --require-cuda, inside the image
```
Writes `outputs/env_check/<ts>/env.json` and fails on any of these:
- no CUDA;
- a weight file missing or with the wrong hash;
- an image built from another `uv.lock` (rebuild it);
- OpenCV not importing;
- a non-finite matmul.

The JSON records the torch / CUDA / cuDNN versions, the GPU, its memory, bf16 support and the driver.
Add the GPU name and memory to `docs/PROGRESS.md`.

## 5. Acceptance test on synthetic data
```bash
tri python scripts/make_synthetic.py          # if data/synthetic/processed/manifest.csv is absent
make gpu-smoke                                 # python scripts/train.py gpu_smoke_synthetic
```
Runs the proposal's TimeSformer + pose fusion model with its loss through **all three phases** (3 steps
each, batch 2, AMP, CUDA). This exercises the container, driver, weights, AMP dtype, phase switching,
checkpoints and calibration. It needs no mock-ED data. Its numbers mean nothing: the run is
watermarked as a pipeline test. To check resume on this machine, start a second run, stop it with Ctrl-C
during phase 2, and resume it with `--resume <run>/checkpoints/last.pt` (`docs/modules/training.md`).

## 6. Measure memory, then set the batch size (ADR-056)
```bash
tri python scripts/probe_gpu_memory.py timesformer_pose --batch-sizes 1 2 4 8 train.device=cuda
tri python scripts/probe_gpu_memory.py timesformer_pose --batch-sizes 2 4 8 16 train.device=cuda \
    model.backbone.gradient_checkpointing=true
```
Writes `outputs/gpu_probe/<ts>/probe.json` with peak memory and step time per phase × batch size. Phase 3
(whole backbone) needs the most memory. Then:
1. take the largest batch size whose **phase-3** peak leaves ≥ 10 % of the card free (data loading and
   fragmentation are not in the probe);
2. set `grad_accum` so that `batch_size × grad_accum` stays 16, the effective batch in
   `configs/train/timesformer_phases.yaml`;
3. turn on gradient checkpointing only if it is needed to fit. It trades memory for time, and the
   probe shows how much time;
4. edit `configs/train/timesformer_phases.yaml` and `timesformer_phase1.yaml` together (a test checks
   that they agree), commit, and record the probe folder in `docs/PROGRESS.md`.

## 7. Mock-ED data (needs recordings; see `docs/sops/mock_ed_annotation.md`)
```bash
tri python scripts/annotate_cvat_import.py              # check the CVAT exports; writes interim/cvat_tracks.csv
tri python scripts/build_manifest.py --data mock_ed     # cut 5 s clips + box sidecars, split, manifest
tri python scripts/check_head_boxes.py data/mock_ed/processed/clips/   # face-box check (ADR-022), BEFORE any export
tri python scripts/extract_pose.py --data mock_ed backend.device=cuda
```

## 8. M13 gate: phase 1 on mock-ED
```bash
tri python scripts/train.py mock_ed_phase1
```
The experiment uses:
- `configs/train/timesformer_phase1.yaml`: backbone frozen, heads and pose encoder at LR 1e-3,
  `device: cuda`;
- the proposal's loss;
- calibration on validation.

Record in `docs/PROGRESS.md`:
- the run folder;
- epochs run;
- time per epoch;
- peak memory (`nvidia-smi` during the run, or the probe);
- whether early stopping triggered.

Mock-ED labels are scripted, so its metrics are engineering checks and never results (ADR-004).

Then all three phases: `tri python scripts/train.py mock_ed_phases train.device=cuda`. Its validation
curves set the epoch counts for the PAHS run, which are placeholders now.

## 9. Latency on the server GPU (open item from M10)
```bash
tri python scripts/benchmark_latency.py --run outputs/runs/<exp>/<ts> --device cuda
```
The target is 2 s per clip. Record p50 / p95 in `docs/PROGRESS.md`.

## 10. Rules on the server
- Keep the PAHS data under `data/pahs/` only. Never copy files between source trees.
- **Never initialise a PAHS model from mock-ED or synthetic weights** (ADR-057). Every PAHS run starts
  from the public pretrained checkpoints.
- Run one training job per GPU. Check `nvidia-smi` before starting.
- Long runs: start them inside `tmux` on the host, so a dropped SSH session does not kill the run. If a
  run is interrupted anyway, resume it with `--resume <run>/checkpoints/last.pt`.
- Evaluate the test split once, at the end: `scripts/evaluate.py` keeps a ledger (ADR-035). For PAHS,
  use `--research`.
- Copy outputs back with `rsync`. Do not commit them: `outputs/` is not in git.
