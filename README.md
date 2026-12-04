# Video-Based AI Triage for Emergency Departments in Nepal

BE Major Project — Department of Electronics & Computer Engineering, IOE Pulchowk Campus.

A computer-vision **decision-support** system that analyses CCTV footage of patients entering the
Emergency Department at Patan Academy of Health Sciences (PAHS) and produces a calibrated
RED / YELLOW / GREEN acuity probability before vital signs are measured.
**Every alert requires nurse confirmation before any clinical action.**

> **Data status:** no real PAHS data is available yet (ethics approval pending). All numbers this
> repository currently produces come from *synthetic* or *mock* data. They are pipeline tests and
> carry the watermark `PIPELINE TEST — NOT RESEARCH RESULTS`. See `docs/data_contract.md`.

## Quick start
```bash
make install      # uv creates .venv with Python 3.11 and installs all extras
make test         # unit + integration tests
make check        # lint + typecheck + tests
make smoke        # whole pipeline on synthetic data → outputs/smoke/<ts>/reports/SUMMARY.md (~2 min)
uv run python scripts/train.py smoke_synthetic                          # one training run
uv run python scripts/evaluate.py mymodel=outputs/runs/<exp>/<ts> --out outputs/eval/x   # test split, once
uv run python scripts/explain.py outputs/runs/<exp>/<ts>                # explanation sheets (validation)
```
Pose extraction needs the YOLOv8n-pose weights in `weights/yolov8n-pose.pt` (not in git; get
them from the Ultralytics assets release and check the SHA-256 in `configs/pose/yolov8n.yaml`).
Runs never download weights by themselves. Video backbones (TimeSformer, S3D, R(2+1)D) are
fetched once with `uv run python scripts/fetch_weights.py timesformer s3d r2plus1d_18`.

Lab GPU server (training): Docker image with the locked environment, code mounted from the checkout.
`make gpu-image`, `make gpu-env`, `make gpu-smoke`; full procedure in `docs/sops/gpu_server_runbook.md`.
Mock-ED footage is annotated in CVAT and imported with `scripts/annotate_cvat_import.py` and
`scripts/build_manifest.py --data mock_ed` (`docs/sops/mock_ed_annotation.md`).

## Layout
| Path | Purpose |
|---|---|
| `triage/` | Python package, one sub-package per module (see `docs/architecture.md`) |
| `configs/` | Composable YAML configs: `data/`, `model/`, `train/`, `eval/`, `serve/`, `experiment/` |
| `scripts/` | Command-line entry points (synthetic data, training, evaluation, benchmarking) |
| `tests/` | `unit/` per module, `integration/` end-to-end |
| `docker/` | GPU server image (environment only) and compose file (M13) |
| `docs/` | Technical reference, ADRs, SOPs (`docs/sops/`), defence guide |
| `report/` | LaTeX final report; results only through `scripts/export_report.py` (`report/README.md`, ADR-058) |
| `data/` | **Not in git.** `synthetic/`, `mock_ed/`, `pahs/`, `public/` are kept physically separate |
| `outputs/` | **Not in git.** Run directories with config snapshot, metrics, plots, checkpoints |

## Documentation
Start with `docs/architecture.md`, then `docs/design_decisions.md` (why the implementation
departs from the proposal in places), then `docs/modules/*.md`.
For the defence: `docs/defence_guide.md`. Before any clinical use: `docs/deployment.md`.
Procedures: `docs/sops/` (GPU server, mock-ED annotation, data handling, model maintenance).
Report: `report/README.md` (`make report` needs TeX Live).
