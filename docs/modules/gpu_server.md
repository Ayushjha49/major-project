# Module: GPU server, Docker, phase configs, CVAT import (M13)

M13 adds no new model or method. It prepares two things that cannot be tested on the Mac: training on
the lab GPU, and real mock-ED footage. Procedures: `docs/sops/gpu_server_runbook.md` and
`docs/sops/mock_ed_annotation.md`.

| Part | Files | Runs on the Mac? |
|---|---|---|
| CVAT reader | `triage/data/cvat.py` | yes (tested on hand-written XML following CVAT's docs) |
| Mock-ED adapter | `triage/data/sources/mock_ed.py`, `configs/data/mock_ed.yaml` | yes (tiny generated videos); no real recording yet |
| Generic manifest build | `triage/data/build.py`, `scripts/build_manifest.py` | yes |
| Import check | `scripts/annotate_cvat_import.py` | yes (reports that `recordings.csv` is missing) |
| Environment + weight check | `triage/training/gpu.py` (`collect_env`, `check_weights`), `scripts/check_gpu_env.py` | yes (CUDA reported absent) |
| Memory probe | `triage/training/gpu.py` (`probe_memory`), `scripts/probe_gpu_memory.py` | step time only; peak memory is CUDA only |
| Phase configs | `configs/train/{timesformer_phase1,gpu_smoke}.yaml`, `configs/experiment/{gpu_smoke_synthetic,mock_ed_phase1,mock_ed_phases,pahs_phases}.yaml` | load and validate; `device: cuda` |
| Docker | `docker/Dockerfile`, `docker/compose.yaml`, `.dockerignore`, `make gpu-image / gpu-env / gpu-smoke` | static tests only; **image not built** |
| Pinned weight download | `scripts/fetch_weights.py --pinned` | revision lookup checked; download not run |

## CVAT reader (`data/cvat.py`, ADR-054)
`parse_cvat_video(xml, immutable=...)` returns a `CvatTask` (`size`, `frame_hw`, labels) with
`CvatTrack`s (id, label, sorted `CvatBox`es, patient attributes).

**Why it is strict.** The CVAT documentation (format "CVAT", version 1.1, checked 2026-12-04) does not
say whether `<box frame>` counts original video frames when a task has a start offset or a frame
step. A wrong guess would shift every clip silently. So the reader:
* refuses a non-zero `start_frame`, a non-empty `frame_filter`, a mode other than `interpolation`, and
  a version other than 1.1;
* has the adapter compare `<size>` and `<original_size>` with the video itself;
* refuses non-box shapes in a patient track;
* refuses a change of an immutable attribute (acuity, encounter) along a track. The docs say immutable
  attributes are cloned on every box, so a change means an annotation error.

`CvatTrack.boxes_array(n)` turns a track into one box per frame. Visible runs are linearly interpolated
between consecutive boxes. An `outside=1` box ends the run, and frames are NaN until the next visible
box. This gives the same result whether CVAT exported every frame or only keyframes.

## Mock-ED adapter (`data/sources/mock_ed.py`, ADR-055)
* `import_annotations(recordings_csv, recordings_dir, cvat_dir)` returns an `ImportReport`: one row
  per patient track, plus errors and warnings. It writes nothing.
* `build_manifest(root, ...)` is registered as `SOURCES["mock_ed"]`. For each track it:
  1. cuts the window `clip_window(first_visible, …)`: `clip_s` = 5 s, starting `pre_roll_s` = 1 s
     earlier, cut at the end of the recording. This is the live segmenter's rule (ADR-042), and a test
     keeps `configs/data/mock_ed.yaml` equal to `configs/segmentation/default.yaml`;
  2. writes `clips/<recording>_t<track>.mp4`, decoding each recording **once**. Overlapping clips
     share frames, and only one frame is held in memory (`video_io.Mp4Writer`), which matters for
     1080p recordings;
  3. writes the box sidecar `<clip_id>.boxes.npz` in the segmenter's format (read by
     `segmentation.load_clip_boxes`, tested);
  4. emits manifest rows: `source=mock_ed`, `patient_id` = encounter, `label` = scripted acuity,
     `arrival_ts` = recording start + entry time, `activity_tag`, `camera`.

  It also writes `build_info.json`: the clip settings, sha256 of `recordings.csv` and of every XML,
  and the warnings.
* Every input path must be inside the mock-ED folder (`data/mock_ed/`). Inputs from another source
  tree are refused (PROJECT_RULES.md: never mix sources).

## Generic build (`data/build.py`)
`build_source(data_cfg)` loads the adapter `triage.data.sources.<source>` by name. It then:
1. maps outcomes with `label_map` if there are any;
2. splits (`make_split`);
3. checks leakage;
4. validates and writes `<root>/manifest.csv`.

The adapter must emit only its own source. The future PAHS adapter uses the same path: adding it
changes no other module.

## Environment check (`training/gpu.py`)
`collect_env` records:
- Python, platform and git revision;
- torch, CUDA and cuDNN versions;
- the GPU: name, memory, compute capability, bf16 support;
- `nvidia-smi`;
- OpenCV, which fails to import in an image without libGL;
- inside the image, whether the image's `uv.lock` hash matches the checkout's (a stale image);
- one timed matmul on the device.

`check_weights` re-hashes the pose weights (sha256 in `configs/pose/yolov8n.yaml`) and every entry
of `weights/video_weights.json` found in this machine's HF / torch hub caches.

**Measured on the Mac M2** (`outputs/env_check/20261204-152009/env.json`): all six weight files `ok`;
CUDA not available; device MPS. This only shows that the check works.

## Memory probe (`training/gpu.py`, ADR-056)
`probe_memory(cfg, batch_sizes)` builds the experiment's real model and loss on the experiment's
device, with its AMP setting. For each phase it:
1. applies the phase's freezing;
2. builds its AdamW parameter groups;
3. runs `steps` optimiser steps on random inputs of the model's own input shape, for increasing batch
   sizes.

It records `torch.cuda.max_memory_allocated` and the median step time. After an out-of-memory error,
the larger batch sizes of that phase are skipped. It measures model, activations, gradients and
optimiser state. It does not measure data loading. Use it to set `batch_size` / `grad_accum` /
gradient checkpointing for the 12 GB card. Those values are placeholders until the probe has run on
the server.

## Phase configs (ADR-057)
| Config | Phases | Purpose |
|---|---|---|
| `train/timesformer_phases.yaml` (M6) | 1 frozen (LR 1e-3) → 2 last 4 blocks (1e-5) → 3 all (1e-6) | the proposal's schedule |
| `train/timesformer_phase1.yaml` | phase 1 only, identical values (tested) | the M13 gate run on mock-ED |
| `train/gpu_smoke.yaml` | the same 3 phases, 1 epoch × 3 steps, batch 2 | server acceptance test |

| Experiment | Data | Train |
|---|---|---|
| `gpu_smoke_synthetic` | synthetic | `gpu_smoke` |
| `mock_ed_phase1` | mock_ed | `timesformer_phase1` |
| `mock_ed_phases` | mock_ed | `timesformer_phases` |
| `pahs_phases` | pahs (adapter not written: waits for the real export) | `timesformer_phases` |

All four use `timesformer_pose` with the proposal's composite loss and no oversampling (ADR-031). The
GPU configs say `device: cuda`, so a missing GPU fails at once instead of training on the CPU for
days.

## Docker (ADR-053)
The image is the **environment only**: `python:3.11-slim-bookworm`, uv 0.13.1, and
`uv sync --locked --all-extras --no-install-project` into `/opt/venv`. The locked torch 2.15.0 Linux
wheel depends on NVIDIA's CUDA 13 runtime wheels (`nvidia-*-cu13` in `uv.lock`, tested), so no CUDA
base image is needed. The host provides the driver through the NVIDIA Container Toolkit.

The checkout is bind-mounted at `/app`, and the container runs as the host user. The image also sets:
- `HF_HOME` / `TORCH_HOME` to `weights/`;
- `HF_HUB_OFFLINE=1` and `YOLO_AUTOINSTALL=false`: no silent downloads or installs (ADR-040);
- git `safe.directory`, so `git_revision` works inside the container.

## Tests
`tests/unit/test_cvat_mock_ed.py` (14) and `tests/unit/test_gpu_setup.py` (12).
- **Parser:** tracks, attributes, interpolation and `outside`. It refuses `start_frame`,
  `frame_filter`, annotation mode and versions other than 1.1. It accepts an empty filter, and refuses
  a changing acuity and polygon tracks.
- **Import checks:** missing attributes, bad acuity, conflicting encounter, frame-0 warning, actor
  warning, frame-count mismatch.
- **Clip window:** equal to the segmenter's config.
- **Build** (48×64 px videos at 10 fps): clip lengths, first frame content, a clip cut at the end of
  the recording, a short tail skipped, the sidecar read by `segmentation.load_clip_boxes`,
  interpolated and outside boxes, `arrival_ts`. It also refuses foreign paths and import errors, and
  runs `build_source` end to end with `training.load_manifest`.
- **GPU:** the four experiments load; phase-1 and smoke phases agree with the 3-phase schedule;
  `collect_env` on CPU; lock-hash status; weight statuses (missing / mismatch / unchecked); the probe
  on `fusion_tiny` (2 phases × 2 batch sizes, CPU, freezing applied).
- **Docker** (static): the context is an allow-list; the only `COPY`s are uv and the lock files; no
  silent downloads; git safe directory; Python version equals `.python-version`; the CUDA 13 claim
  matches `uv.lock`; compose mounts the checkout and reserves one NVIDIA GPU.

## Not done here, and why
| Item | Needs |
|---|---|
| Build the image; run `gpu-env`, `gpu-smoke`, the probe | the lab server (the Docker daemon is not used on the Mac, by choice: heavy) |
| Batch size / grad accumulation / gradient checkpointing for the 12 GB card | the probe on the server |
| M13 gate: `mock_ed_phase1` on the GPU | mock-ED recordings + CVAT annotation + the server |
| Importer check on a real CVAT export | a first annotated recording |
| Face-box, pose and segmentation checks on real footage | mock-ED recordings |
| Latency on the server GPU | the server |
| Serving several entrance cameras (open since M11) | a decision, still open: one process per camera works today |
