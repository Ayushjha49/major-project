# Module: `triage.data`

| File | Responsibility |
|---|---|
| `schema.py` | Manifest columns, `normalise_manifest`, `validate_manifest` → `ValidationReport`, read/write CSV/Parquet |
| `labels.py` | `map_outcome`, `apply_label_map` (config-driven EMR outcome → class) |
| `splits.py` | `stratified_group_split`, `temporal_split`, `group_kfold`, `make_split`, `check_leakage`, `split_summary` |
| `video_io.py` | `read_frames(path, indices)`, `iter_frames(path, indices)` (single-pass, one frame in memory; used by pose extraction), `video_info`, `write_video` (mp4 via OpenCV, or lossless `.npy`), `Mp4Writer` (one frame at a time; M13) |
| `datasets.py` | `ClipDataset` (manifest split → `Sample`). Frame sampler and transforms are injected (built by `triage.preprocess`); no sampler = all frames. Pose files are read by `load_pose` (`.npz` or `.npy`); `pose_units="pixels"` converts them to pixels (file `frame_hw`, or `pose_frame_hw` for `.npy`), which body normalisation needs (ADR-017, ADR-025) |
| `sources/` | Adapters registered in `SOURCES`: `synthetic.py`, `mock_ed.py` (CVAT-annotated campus recordings, M13); `pahs.py` comes once the data exists |
| `cvat.py` | `parse_cvat_video`: "CVAT for video 1.1" XML → tracks with per-frame boxes and patient attributes (M13, ADR-054) |
| `build.py` | `build_source(data_cfg)`: adapter by name → label map → split → leakage check → `manifest.csv` (`scripts/build_manifest.py`) |

## Splitting algorithms
* **Stratified group split.** Group rows by patient, then for each label shuffle the patients
  with a seeded RNG and cut at 70/15/15. Every class with ≥3 patients gets ≥1 val and ≥1 test
  patient, so rare RED cases always appear in evaluation.
* **Temporal split.** Sort patients by first arrival and cut. This is the honest estimate for
  deployment because the test patients arrive *after* everything the model was trained on.
* **Group k-fold.** Patients go round-robin into k folds within each label, with a random
  per-label offset. Use it for confidence estimates when data is small (e.g. mock ED).
* **Leakage check.** No patient in more than one split; no clip without a split; temporal
  ranges do not overlap.

## Synthetic source (pipeline testing only)
`sources/synthetic.py` generates stick-figure patients. The video is rendered from the *true*
skeleton and the pose files hold *observed* keypoints (true + detector noise + occlusions;
`generate_pose_with_truth`, ADR-015). Patients have class-dependent gait frequency,
speed, trunk lean, sway, scenario (walking / assisted / lying / collapse) and head colour
(a pallor proxy). `difficulty ∈ [0,1]` pulls the class means together so the task is learnable
but not trivial. It also simulates a noisy nurse label (59 % accuracy, errors mostly to
adjacent classes) so the baseline-comparison code can be exercised. **These are not clinical
facts and no number from this data is a result.**

CLI: `uv run python scripts/make_synthetic.py [build.num_patients=50] [--regenerate]`
(300 patients ≈ 38 MB as mp4).

## Mock-ED source (M13; engineering tests only)
Campus recordings annotated in CVAT become 5 s clips cut with the live segmenter's window, plus box
sidecars and a manifest. Details: `docs/modules/gpu_server.md`. Procedure:
`docs/sops/mock_ed_annotation.md`. Labels are scripted, so this is never research data (ADR-004,
ADR-055).

## Tests
`tests/unit/test_cvat_mock_ed.py` (M13), `tests/unit/test_data_schema.py`, `test_splits.py`, `test_synthetic_and_dataset.py`. They cover
every validation rule, split determinism, no leakage, temporal ordering, RED present in every
split, k-fold partitioning, reproducible generation, the class-direction sanity check
(GREEN faster than RED), the video round-trip (mp4/npy) and dataset shapes.
