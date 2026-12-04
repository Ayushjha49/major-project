# Deployment: what exists, what blocks clinical use

The system is a **research prototype** for an observational study. It is decision support: a named nurse
confirms or dismisses every alert (ADR-046). This page lists how it runs today and what must exist before
any use in patient care. Nothing here has been deployed at PAHS.

## How it runs today
| Part | Where | How |
|---|---|---|
| Training, pose extraction, latency on the deployment-class GPU | lab CUDA server | Docker image (environment only), `docs/sops/gpu_server_runbook.md` |
| Live pipeline + API + dashboard | one machine, localhost | `scripts/serve.py` (one camera pipeline per process); dashboard at `/ui/` (`docs/modules/serve.md`, `dashboard.md`) |
| Replay demo | Mac or server | recorded file as the frame source; watermark on non-PAHS data |

## Blockers before any clinical use
| Blocker | Why | Reference |
|---|---|---|
| Per-nurse authentication through the hospital's system; TLS; audit-log retention policy | today the server listens on localhost, without authentication; the nurse id is self-declared | ADR-049 |
| Anchor the audit hash chain outside the server (daily export or printout of the last hash) | the chain detects tampering only if its head is kept elsewhere | ADR-048 |
| Licensing decision for Ultralytics (AGPL-3.0): AGPL release, Enterprise licence, or replace the detector | the detector is AGPL | ADR-023 |
| Research results on PAHS data that meet the pre-specified targets at the required tier | no result exists yet | `evaluation_protocol.md` |
| Latency on the deployment GPU within 2 s per clip | **not yet measured** on the RTX 3060 | ADR-045 |
| Alert settings (trend δ, cooldown, margin) agreed with the clinical supervisors; alert burden measured | values are unvalidated | ADR-046 |
| Segmentation tuned per camera; arrival recall and ID switches measured | not tuned on any real camera | ADR-042 |
| How several entrance cameras are served | one pipeline per process today; needs the PAHS camera layout | PROGRESS open items |
| Usability session with nurses on mock-ED; wording and layout review | not done | ADR-050 |
| Face-blurred frames before any live overlay or explanation view | privacy | ADR-014, ADR-038 |
| Hospital, ethics and regulatory approval for use in care (beyond the research approval) | — | — |
| Monitoring and re-validation plan | models drift with season, cameras and practice | `sops/model_maintenance.md` |

## Refusals already built in
* A model calibrated on non-PAHS data is refused on a PAHS stream (`DeploymentError`, ADR-046).
* Audit log: one data source per file; append-only by database trigger (ADR-048).
* The dashboard shows the pipeline-test watermark for non-PAHS data (ADR-050).
