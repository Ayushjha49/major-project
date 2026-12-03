# Progress Log

Status of each milestone. Update it at the end of every milestone; numbers come from the gate
run (`make check`).

**Data status:** no real PAHS data yet (ethics approval pending). Every result so far comes
from synthetic data and is a pipeline test only.

## Milestones
| M | Module(s) | Status | Gate result | Docs |
|---|---|---|---|---|
| 0 | Scaffold + `triage/core` (types, registry, config, paths, seed, logging) | ✅ done | 18 tests; ruff + mypy clean | `modules/core.md`, ADR-001…005 |
| 1 | `triage/data` (manifest schema, labels, splits, video I/O, dataset, synthetic source) | ✅ done | +34 tests (52 total) | `modules/data.md`, `data_contract.md`, ADR-006, 007 |
| 2 | `triage/evaluation` (metrics, CIs, calibration, clinical, subgroups, errors, compare, plots, report) | ✅ done | +20 tests (72 total) | `modules/evaluation.md`, `evaluation_protocol.md`, ADR-008, 009 |
| 3 | `triage/preprocess` (temporal sampling, resize, normalise, face blur) | ⏭ next | — | — |
| 4 | `triage/pose` (YOLOv8n-pose backend, features, cache) | pending | — | — |
| 5 | `triage/models` + `triage/losses` (pose MLP, classical baselines, TimeSformer, fusion, I3D) | pending | — | — |
| 6 | `triage/training` + `triage/calibration` | pending | — | — |
| 7 | End-to-end synthetic experiment (`make smoke`) | pending | — | — |
| 8 | `triage/xai` (GradCAM-ViT, attention rollout, pose attribution) | pending | — | — |
| 9 | `triage/segmentation` + `triage/capture` (MOG2, ByteTrack, clipper) | pending | — | — |
| 10 | `triage/inference` (engine, re-scoring, alerts) + latency benchmark | pending | — | — |
| 11 | `triage/serve` (FastAPI, SQLite audit log, WebSocket) | pending | — | — |
| 12 | `dashboard/` (React + TypeScript) | pending | — | — |
| 13 | GPU server runbook, Docker, phase 1–3 training configs, CVAT import | pending | — | — |
| 14 | Docs completion, defence guide, LaTeX report | pending | — | — |

## Log
### 2026-12-03 — M0–M2
- Set up the environment with uv and Python 3.11. Installed extras: `eval`, `vision`.
- Corrected the proposal (recorded as ADRs):
  - class order by severity
  - patient-level and temporal splits
  - provenance guard
  - RED-threshold decision rule
  - evaluation built before any model
- Synthetic generator: 300 patients ≈ 38 MB (mp4). Split (patients): train 210 / val 45 /
  test 45, of which RED 13 / 3 / 2.
- Sample evaluation report (random demo predictions, watermarked), kept locally in
  `outputs/demo_report_pipeline_test/` (not in git). Figures were inspected and three layout
  issues fixed.
- Initial commit `38f3f3d`.

### 2026-12-03 — literature references corrected (ADR-010)
- Ip et al. 2024 verified by the team (doi:10.1038/s41746-024-01375-3, Stanford, admission
  target, video-only AUROC 0.693 [0.689–0.696], triage clinical data 0.678). Source recorded.
- Proposal's "nurse ≈0.67" marked uncited and not a nurse benchmark.
- Literature values moved out of the `macro_auc` column into `reported_metric` / `reported_value`.

## Open items / risks
- The PAHS export must include **nurse triage category** and **arrival timestamps**; the
  nurse comparison and the temporal split depend on them.
- Proposal text: cite a source for the nurse ≈0.67 figure or drop it; check that the 59 % nurse
  accuracy citation [20] (a paediatric hospital) fits an adult-only study.
- Unmapped EMR outcomes (LAMA, referral, transfer) need a decision from the clinical supervisors.
- Sample size: at ~110 patients/day, 2 months of collection gives roughly 330 RED patients.
  That is close to the 300 gate.
- The `ml` and `pose` extras (torch, transformers, ultralytics) are not installed yet; they are
  needed from M4/M5.
