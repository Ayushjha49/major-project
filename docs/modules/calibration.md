# Module: `triage.calibration`

Turns a trained model's raw validation logits into an operating model: a **temperature** T (so
probabilities mean what they say) and a **RED threshold** τ (so the RED sensitivity target is met).
Both are fitted on the **validation** split only, and nothing else. No torch: the inference
engine (M10) uses the same code.

| File | Responsibility |
|---|---|
| `temperature.py` | `softmax`, `apply_temperature`, `fit_temperature` → `TemperatureResult` |
| `threshold.py` | `choose_red_threshold` → `ThresholdResult` |
| `bundle.py` | `fit_calibration` (both, with the split guard) → `CalibrationResult`; save/load `calibration.json` |

## Temperature scaling (Guo et al. 2017)
Calibrated probabilities are `softmax(z / T)`. T is chosen to minimise the negative log-likelihood
(NLL) of the validation labels: a 1-D bounded search over log T in [0.05, 20].
* **Why NLL:** it is a proper scoring rule, minimised only by the true probabilities.
* **Why one parameter:** it cannot overfit a small validation set. Histogram binning and isotonic
  regression need many examples per bin, and we may have about 50 RED validation patients.
* **Why it is safe:** dividing all logits by the same T keeps each clip's ranking of classes,
  so accuracy and argmax are unchanged; it only changes how confident the model is. T > 1 means
  the model was over-confident; T < 1 means under-confident (focal loss tends to produce this).
* **Degenerate cases are flagged** (`degenerate: true`): validation already fitted perfectly, or
  the optimum on a bound. T is then meaningless and the report must say so.
* **What it cannot fix:** miscalibration that differs by class or subgroup (one T for all).
  Class-wise ECE and subgroup calibration are therefore still reported by `triage.evaluation`.

## RED threshold τ (ADR-008)
Decision rule: RED if calibrated p_RED ≥ τ, else the more likely of GREEN and YELLOW
(`evaluation.metrics.predict_labels`). τ is the **largest** threshold with validation RED
sensitivity ≥ the target (0.85, `eval.target_red_sensitivity`). Largest means the target is met
with the fewest alerts.
* τ is chosen **after** temperature scaling, and T must be applied before τ everywhere.
  Temperature scaling changes p_RED across clips non-uniformly, so a τ chosen on raw
  probabilities would not transfer.
* The result reports the validation sensitivity with a Wilson 95 % CI, the specificity, the alert
  rate and the RED count. With fewer than `min_red_for_stable_tau` (20) RED clips it is flagged
  `stable: false`. With 3 RED clips, sensitivity can only take the values 0, ⅓, ⅔ and 1, so "≥ 0.85"
  means all three.
* No RED in validation: τ cannot be chosen and the call fails.

## The split guard
`fit_calibration(logits, y, splits, …)` takes the split label of every row and raises `SplitError`
unless all of them are `val`. Fitting T or τ on test would set the operating point with test
labels and inflate the reported sensitivity; the test split is used once, for the final report.

`calibration.json` records T, τ, both fit summaries, ECE before and after, `fitted_on: "val"`, the
data sources and the watermark.

## Tests (`tests/unit/test_calibration.py`)
* stable softmax
* **recovers a known temperature** (labels drawn from softmax(z / T_true), T_true = 0.5 and 2):
  fitted within 5 %, NLL never worse, argmax unchanged
* degenerate cases flagged
* τ meets the target and is the largest such threshold; CI contains the estimate; alert rate is
  correct
* small-RED flag; refusal without RED
* split guard (test and train refused)
* ECE falls on over-confident logits
* save/load round trip
