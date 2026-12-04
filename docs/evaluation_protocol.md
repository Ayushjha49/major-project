# Evaluation Protocol

The evaluation framework existed **before any model**. Every model, baseline, and the nurse
comparator goes through the same code (`triage.evaluation`), so numbers are comparable and
reproducible.

## 1. Rules that protect validity
1. **Test set touched once.** Model selection, early stopping, temperature scaling and the RED
   threshold τ all use the **validation** split. The test split is used only for the final report.
   Enforced in code since M6: training loads only train and val, and `fit_calibration` raises
   `SplitError` on any non-validation row (`docs/modules/calibration.md`). Since M7 each run has
   a test-access ledger: a second test evaluation raises `TestReuseError`, and a forced one is
   recorded and shown in the report (ADR-035).
2. **Patient-level everything.** Splits are by patient (ADR-006), and CIs come from a
   patient-level (cluster) bootstrap.
3. **Provenance guard.** Only `source = pahs` data gives research results; anything else is
   watermarked `PIPELINE TEST — NOT RESEARCH RESULTS` (ADR-004).
4. **Pre-specified targets** (from the proposal): macro AUC > 0.80, RED sensitivity ≥ 0.85,
   ECE < 0.05. They are reported as *met (whole CI)*, *point estimate only*, or *not met*.
   For RED sensitivity the CI is the wider of the patient bootstrap and the Wilson interval,
   because the percentile bootstrap collapses to [1, 1] when every RED case is detected (ADR-036).
5. **Data-sufficiency gate.** The primary targets apply only if ≥ 300 RED patients were captured.
   Otherwise the project reports baseline / protocol-validation results with CIs.

## 2. Decision rule (ADR-008)
`RED if p_RED ≥ τ, else argmax(p_GREEN, p_YELLOW)`. τ is the largest threshold that reaches the
target RED sensitivity (0.85) on validation (`threshold_for_sensitivity`). We do not use plain
argmax: with a 5 % RED prevalence, argmax keeps specificity high but misses RED patients, which
is the wrong trade-off for triage.

## 3. Metrics and why each is there
| Group | Metrics | Why |
|---|---|---|
| Discrimination | OvR ROC-AUC per class, macro, micro; RED-vs-rest AUC (DeLong CI); PR-AUC | Threshold-free ranking quality. PR-AUC is informative for the rare RED class |
| Operating point | Sensitivity (recall), specificity, PPV (precision), NPV, F1 per class; balanced accuracy; accuracy; MCC | What nurses actually experience at τ |
| Ordinal / clinical | Under-triage, over-triage, critical under-triage (RED not flagged), RED→GREEN rate, quadratic-weighted κ | Errors are not equal; under-triage of RED is the worst |
| Calibration | ECE (top-label, adaptive, class-wise), MCE, Brier, NLL, reliability diagrams before/after temperature scaling | A probability shown to a nurse must mean what it says |
| Utility | Decision curve (net benefit vs alert-all / alert-none), alert burden per hour, sensitivity at a fixed alert rate, sensitivity at 80 % specificity | Is acting on the alert better than the alternatives, and is the workload tolerable? |
| Robustness | Subgroups: age band, sex, time of day, camera, activity tag (flagged when n < 30 or no RED) | Fairness and failure modes |
| Errors | Lists of missed REDs and false alerts with context; error rate by activity | Feedback for data collection and model design |

## 4. Statistical methods
* **Patient-level bootstrap** (default 1000 resamples, percentile 95 % CI). A resample where a
  metric is undefined (e.g. no RED) is skipped, and `n_valid` reports how many remained.
* **Wilson interval** for RED sensitivity. With about 75 RED test patients the half-width is
  ≈ ±0.08–0.11, matching the proposal's ±11 % power statement.
* **DeLong test** for correlated AUCs on the same patients (model vs baseline, model vs nurse,
  RED-vs-rest).
* **Paired bootstrap** of the macro-AUC difference (the same resamples for both models).
* **Model comparisons** use the same test clips for all models (enforced), and each model's
  operating-point metrics use its **own** validation τ (ADR-036).

## 5. Baselines
| Baseline | Status |
|---|---|
| Prevalence / majority class | trivial floor |
| Nurse triage category (`nurse_triage`, same patients) | **the key clinical comparator**; the PAHS export must include it |
| Pose features + logistic regression / gradient boosting (`pose_logreg`, `pose_gbm`) | Milestone 5 |
| I3D-style 3D CNN | Milestone 5 |
| TimeSformer video-only (ablation without pose) | Milestone 5 |
| TimeSformer + pose (proposed) | Milestone 5 |
| Ip et al. 2024 (doi:10.1038/s41746-024-01375-3): video-only AUROC 0.693 [0.689–0.696], triage clinical data 0.678. Stanford ED, binary hospital-admission target | **context only**: different cohort, task and label; shown in a separate column, never as macro AUC (ADR-010) |
| "Nurse triage ≈0.67" (proposal) | **uncited in proposal, not a nurse benchmark**; listed only so the report covers the proposal's numbers (ADR-010) |

## 6. Outputs
`scripts/evaluate.py name=run_dir … --out DIR` (or `make smoke`) writes, per model,
`DIR/<model>/`: `metrics.json`, `predictions.csv`, `tables/*.csv` (including
`calibration_from_validation`, `model_comparison`, `test_access_ledger`), `figures/*.png`,
`report.md`, `report.html` (self-contained); plus `DIR/model_comparison.csv` and
`DIR/summary.json`. `--research` additionally requires every test clip to be PAHS data.

## 7. Into the report (M14)
`scripts/export_report.py DIR [--research] [--latency latency.json]` turns one evaluation folder into
`report/generated/`: result macros, tables and figures for the LaTeX report. `--research` repeats the
provenance check, and a non-PAHS export puts the watermark on every page. A value the evaluation did
not produce prints "[not yet measured]" (ADR-058, `docs/modules/report.md`).
