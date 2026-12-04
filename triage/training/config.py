"""Training configuration (``configs/train/*.yaml``), validated on load.

Staged fine-tuning is a list of phases. Each phase sets which backbone blocks train
(``video_blocks``, see ``models.freeze``) and its own learning rates; the proposal's three phases
are ``configs/train/timesformer_phases.yaml``. A one-phase config is ordinary training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

from triage.core.registry import _to_dict
from triage.core.types import CLASS_NAMES

MONITORS = {"macro_auc": "max", "red_auc": "max", "val_loss": "min", "nll": "min"}


def _strict(cls: type, d: dict[str, Any]) -> dict[str, Any]:
    known = {f.name for f in fields(cls)}
    d = {k: v for k, v in d.items() if not str(k).startswith("_")}
    unknown = sorted(set(d) - known)
    if unknown:
        raise TypeError(f"unknown {cls.__name__} keys: {unknown}")
    return d


@dataclass
class PhaseConfig:
    name: str = "train"
    epochs: int = 10
    lr: float = 1e-3  # backbone (trainable blocks)
    head_lr: float | None = None  # pose encoder + heads; None = same as lr
    video_blocks: int = -1  # -1 all, 0 frozen, k = last k blocks (models.freeze.set_trainable)

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.lr <= 0 or (self.head_lr is not None and self.head_lr <= 0):
            raise ValueError(f"phase {self.name!r}: epochs >= 1 and learning rates > 0 required")


@dataclass
class EarlyStopping:
    monitor: str = "macro_auc"  # macro_auc | red_auc | val_loss | nll   (always on VALIDATION)
    patience: int = 5
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        if self.monitor not in MONITORS:
            raise ValueError(f"monitor must be one of {sorted(MONITORS)}")

    @property
    def mode(self) -> str:
        return MONITORS[self.monitor]


@dataclass
class TrainConfig:
    phases: list[PhaseConfig] = field(default_factory=lambda: [PhaseConfig()])
    batch_size: int = 8
    eval_batch_size: int | None = None
    weight_decay: float = 0.01
    scheduler: str = "cosine"  # cosine | constant (both with linear warmup)
    warmup_frac: float = 0.05
    grad_clip: float | None = 1.0
    grad_accum: int = 1
    amp: bool = True  # CUDA only (bf16 if supported, else fp16 + GradScaler); ignored on CPU/MPS
    device: str = "auto"
    num_workers: int = 0
    oversample: dict[str, float] | None = None  # e.g. {RED: 5}: sampling weight per class
    allow_stacked_imbalance: bool = False  # ADR-031
    early_stopping: EarlyStopping = field(default_factory=EarlyStopping)
    deterministic: bool = False
    max_steps_per_epoch: int | None = None  # smoke runs only

    def __post_init__(self) -> None:
        if not self.phases:
            raise ValueError("at least one phase is required")
        if self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError("batch_size and grad_accum must be >= 1")
        if self.scheduler not in ("cosine", "constant"):
            raise ValueError("scheduler must be 'cosine' or 'constant'")
        if self.oversample:
            bad = sorted(set(self.oversample) - set(CLASS_NAMES))
            if bad or any(v <= 0 for v in self.oversample.values()):
                raise ValueError(
                    f"oversample keys must be {CLASS_NAMES} with factors > 0, got {self.oversample}"
                )

    @classmethod
    def from_cfg(cls, cfg: Any) -> TrainConfig:
        d = _strict(cls, dict(_to_dict(cfg)))
        if "phases" in d:
            d["phases"] = [PhaseConfig(**_strict(PhaseConfig, dict(p))) for p in d["phases"]]
        if "early_stopping" in d:
            d["early_stopping"] = EarlyStopping(**_strict(EarlyStopping, dict(d["early_stopping"])))
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
