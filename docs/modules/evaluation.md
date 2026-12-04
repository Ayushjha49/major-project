# Module: `triage.evaluation`

Model-agnostic and torch-free. Inputs: `y_true` (indices, GREEN=0 YELLOW=1 RED=2), `probs` (N×3
softmax), optional `meta` (manifest rows).

| File | Key functions |
|---|---|
| `metrics.py` | `check_inputs`, `predict_labels(probs, tau_red)`, `confusion_matrix`, `per_class_stats`, `classification_summary`, `discrimination`, `binary_at_threshold`, `roc_points`, `threshold_for_sensitivity`, `sensitivity_at_specificity`, `specificity_at_sensitivity` |
| `calibration_metrics.py` | `calibration_report` (ECE top/adaptive/class-wise, MCE, Brier, NLL), `reliability_curve` |
| `bootstrap.py` | `bootstrap_ci` (patient-level), `wilson_ci`, `flatten` |
| `compare.py` | `delong_ci`, `delong_test`, `paired_bootstrap_diff` |
| `clinical.py` | `triage_error_rates`, `net_benefit`, `alert_burden`, `sensitivity_at_alert_rate` |
| `subgroups.py` | `subgroup_metrics` (age band, sex, time of day, camera, activity) |
| `errors.py` | `error_analysis` (missed RED, false alerts, by activity) |
| `plots.py` | ROC, PR, confusion, reliability, decision curve, p_RED distribution, model-comparison ROC |
| `report.py` | `EvalConfig`, `evaluate` → `EvaluationResult`, `compare_models`, `nurse_baseline`, `write_report`, `ProvenanceError` |
| `latex_export.py` | M14: `export_report` → `report/generated/` (result macros, tables, figures); provenance check; ADR appendix. See `docs/modules/report.md` |

## Algorithms worth explaining in the defence
* **ECE.** Split predictions into 15 confidence bins; ECE = Σ_b (n_b/N)·|acc_b − conf_b|.
* **Fast DeLong.** An AUC is a Mann–Whitney statistic. Its variance comes from *structural
  components* (per-positive and per-negative placement values), computed with mid-ranks in
  O(n log n). The covariance between two models' AUCs on the same cases gives
  z = (AUC_a − AUC_b) / sqrt(var_a + var_b − 2cov).
* **Net benefit.** NB(p_t) = TP/N − FP/N · p_t/(1−p_t). The weight is the exchange rate between
  false alarms and caught REDs implied by choosing threshold p_t.

## Tests (`tests/unit/test_evaluation.py`, 20 tests)
Agreement with sklearn (confusion, recall/precision/specificity, macro/weighted F1, balanced
accuracy, macro AUC, NLL, Brier); perfect/random/inverted predictors (AUC 1/≈0.5/0); NaN when a
class is absent; the threshold rule; τ reaching its target sensitivity; ECE low for calibrated
and high for over-confident predictions; a known Wilson value; patient-level bootstrap wider than
clip-level on clustered data; DeLong SE ≈ bootstrap SE and DeLong p=1 for identical models;
paired bootstrap; the net-benefit formula; alert burden; the full report written; the provenance
guard (mock → error, pahs → no watermark, mixed → watermark); the comparison table with
literature rows.
