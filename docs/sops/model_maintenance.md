# SOP: model maintenance (after a research model exists)

**Status:** procedure for later. No research model exists yet. It applies once a PAHS model has
been evaluated and only if a later phase uses it prospectively.

## 1. What is versioned
A model in use is a **run folder**, not a weights file. It holds:
* configuration, git revision and data sources;
* checkpoints and the pinned, hashed pretrained weights (ADR-024);
* the validation temperature T and τ (`calibration.json`);
* the test-access ledger (ADR-035).

The inference engine loads exactly that bundle.

## 2. Monitoring (per week, from the audit log)
* Alert rate per hour and per shift, against the rate measured on the test split.
* Nurse confirm/dismiss ratio per alert rule. A rising dismissal share is the first sign of alert
  fatigue or drift.
* Score distribution (p_RED quantiles) and the share of clips flagged for low pose coverage.
* Overdue re-scores and pipeline errors.
* Camera changes (position, lens, lighting): any change triggers §3.

## 3. Re-validation triggers
* A camera moved, replaced or re-angled; the entrance layout changed.
* Monitoring in §2 is outside the agreed bounds. [TEAM + clinical supervisors] Agree the bounds before
  prospective use.
* A change to the triage protocol, the label map or the EMR outcome vocabulary.
* Any code change in segmentation, preprocessing, pose or the model that the inference engine uses.

## 4. Re-calibration vs. re-training
* **Re-calibration** (new T and τ) uses a new, labelled validation set from the current period. It never
  uses the test split.
* **Re-training** is a new run. It needs a new test split, evaluated once (ADR-035), and the full
  evaluation report.
* A model is never initialised from mock-ED or synthetic weights (ADR-057).
* Every change is recorded as an ADR with the evaluation that justified it.

## 5. Roll-back
Keep the previous run folder. Switching back is a configuration change in the server. Each audit-log
session records the model bundle and the git revision it ran with (`serve.service`), so every event can
be traced to the run that produced it.
