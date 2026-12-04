"""Experiment orchestration on top of training, calibration and evaluation.

* ``final_eval``  load finished runs, predict the **test** split once, apply each run's validation
                  temperature and τ, evaluate with ``triage.evaluation``, write the reports.
                  A per-run test-access ledger refuses a second look at test (ADR-035).
* ``smoke``       ``make smoke``: synthetic data → train every configured model → calibrate on
                  validation → one test evaluation → watermarked reports (ADR-036).
"""

from triage.experiments.final_eval import TestReuseError, evaluate_runs, load_run, predict_split

__all__ = ["TestReuseError", "evaluate_runs", "load_run", "predict_split"]
