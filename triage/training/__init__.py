"""Training: staged fine-tuning, checkpoints with exact resume, validation-only model selection.

* ``config.py``     ``TrainConfig`` / ``PhaseConfig`` (from ``configs/train/*.yaml``)
* ``imbalance.py``  refuses configs that stack class-imbalance corrections (ADR-026, ADR-031)
* ``data.py``       datasets and loaders built from the model's input spec; optional oversampling
* ``trainer.py``    the loop: AdamW, warmup + cosine, AMP (CUDA), grad accumulation and clipping,
                    early stopping on a validation metric, checkpoints, ``predict``
* ``run.py``        ``run_experiment``: train → predict validation → calibrate (T, τ) → run folder.
                    It never loads the test split.
"""

from triage.training.config import EarlyStopping, PhaseConfig, TrainConfig
from triage.training.imbalance import ImbalanceConfigError, check_imbalance

__all__ = ["EarlyStopping", "ImbalanceConfigError", "PhaseConfig", "TrainConfig", "check_imbalance"]
