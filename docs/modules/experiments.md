# Module: `triage.experiments`

Orchestration on top of training, calibration and evaluation: the **final test evaluation** of
finished runs, and **`make smoke`**, the whole pipeline in one command on synthetic data.

| File | Responsibility |
|---|---|
| `final_eval.py` | `load_run`, `predict_split`, `evaluate_runs` (reports + comparison), the test-access ledger (`TestReuseError`) |
| `smoke.py` | `load_smoke_config`, `run_smoke`, `write_summary` |
| `explain.py` | `explain_run`, `select_clips`, `TestNotEvaluatedError` (M8, `docs/modules/xai.md`) |

CLI: `make smoke` (`scripts/smoke.py`), `scripts/evaluate.py name=run_dir … --out DIR [--research] [--force]`.

## `make smoke`
```
configs/smoke/default.yaml
  1. data       synthetic dataset (generated if missing: triage.data.sources.synthetic.prepare)
  2. per model  run_experiment: train (train split) → early stopping + calibration (val split)
                → outputs/smoke/<ts>/runs/<model>/
  3. evaluate   evaluate_runs: test split, once, every model → outputs/smoke/<ts>/reports/
                  <model>/report.{md,html}, metrics.json, figures/, tables/, predictions.csv
                  model_comparison.csv, summary.json, SUMMARY.md
```
| Model in the smoke run | What it exercises |
|---|---|
| `fusion_tiny` (reference) | the proposal's architecture at toy size: video decoding, sampling and resizing from the input spec, TimeSformer divided attention (random init, 64², 4 frames), fusion, pose aux head, composite loss, two training phases. **Not a baseline** (ADR-036) |
| `pose_mlp` | pose stream, focal loss, early stopping |
| `pose_logreg`, `pose_gbm` | classical path: feature table, joblib model, log-prob calibration |
| `prevalence` | the floor; shows why sensitivity must be read with specificity |

The real TimeSformer-K400 model uses the same code (`model=timesformer_pose`). It is too slow for a
CPU smoke run, and it was run through all three phases in M6.

**Measured** (MacBook M2, CPU, `outputs/smoke/20261204-112246/`, from its `smoke.json`): the whole
pipeline takes 127 s (training all five models 20 s, of which `fusion_tiny` 15 s; evaluation with
1000 bootstrap resamples per model 107 s). An earlier run (`outputs/smoke/20261204-111812/`) gave
identical metrics, so the run is reproducible. Everything is watermarked. The synthetic validation
and test sets have 3 RED clips each, so every τ is flagged unstable and the sufficiency gate says
"insufficient RED cases". This is the expected, honest output on this data. **No number from a
smoke run is a result.**

Since M8 the smoke run ends with an explanation step (`explain:` in `configs/smoke/default.yaml`):
4 validation clips each for `fusion_tiny` and `pose_mlp`, plus permutation importance for
`pose_logreg`, in `outputs/smoke/<ts>/xai/<model>/`. Measured in `outputs/smoke/20261204-115843/`:
130 s in total, of which the explanations take 4.2 s. The metrics are identical to the M7 run.

## Limitations
* Synthetic RED counts are tiny (3 per split): the smoke run checks plumbing, not statistics.
* `fusion_tiny` is randomly initialised and tiny; its scores say nothing about TimeSformer.
* Evaluation time is dominated by the bootstrap (1000 resamples × 5 models); lower
  `eval_overrides.n_bootstrap` for faster iteration, never for reported results.

## Final evaluation (`final_eval.py`)
For each run: load `config.yaml`, the best weights (`best.pt`) or `model.joblib`, and
`calibration.json`. Then predict raw logits on the test split, compute calibrated probabilities as
softmax(z / T), and apply the decision rule with **that run's own τ** (each model's τ comes
from its own validation predictions). `triage.evaluation.evaluate` writes the full report. Three
extra tables are added:
* `calibration_from_validation`: T, τ, validation sensitivity with Wilson CI, RED count, stability
* `model_comparison`: all models on the same test clips, each at its own τ; DeLong for RED AUC,
  paired bootstrap for macro AUC; literature rows as context only (ADR-010)
* `test_access_ledger`: when this run's test split was used

Runs evaluated together must share the same test clips, otherwise the call fails.

### Test-access ledger (ADR-035)
The first evaluation writes `test_access.json` into the run folder. A second one raises
`TestReuseError`. `force=True` (`--force`) allows it, appends `forced: true` to the ledger, and
the report shows the ledger table, so every repeated look at the test set is visible in the
report. `research=True` checks provenance **before** claiming the test split: on non-PAHS data it
raises `ProvenanceError` and the ledger is unchanged.

## Tests (`tests/integration/test_smoke.py`, marked slow; about 12 s)
The same `run_smoke` on a 40-patient generated dataset:
* every report, figure and summary carries the watermark, and `is_research` is false
* the extra tables exist, and the comparison holds every model plus the literature rows
* each report's τ equals its run's validation `calibration.json`
* reported test probabilities equal softmax(logits / T) with the run's own T
* a second evaluation is refused; research mode on synthetic data is refused without touching the
  ledger; a forced re-evaluation is recorded and shown
* the smoke pipeline refuses non-synthetic data
