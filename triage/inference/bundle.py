"""Model bundle: everything the live engine needs from one finished training run.

A run folder (``triage.training.run``) holds ``config.yaml``, the model (``checkpoints/best.pt`` or
``model.joblib``) and ``calibration.json`` (temperature T and RED threshold τ, fitted on the
validation split, ADR-033). The engine uses that T and τ unchanged: the live operating point is the
validated one, never re-tuned on live or test data.

Provenance (ADR-004): the bundle knows which data sources the model was calibrated on. A model that
was not trained on PAHS data is a pipeline-test model; ``check_deployment`` refuses to let it score
a PAHS stream, because its alerts would reach nurses about real patients.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from triage.calibration import CalibrationResult
from triage.core.types import DataSource
from triage.models import build_model, is_classical


class DeploymentError(RuntimeError):
    """A pipeline-test model was about to score real patients (ADR-004)."""


@dataclass
class ModelBundle:
    name: str
    model: Any
    calibration: CalibrationResult
    classical: bool
    model_cfg: Any
    preprocess_cfg: Any = None
    run_dir: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def needs(self) -> frozenset[str]:
        return frozenset({"pose"}) if self.classical else frozenset(self.model.needs)

    @property
    def train_sources(self) -> list[str]:
        return list(self.calibration.sources)

    @property
    def pipeline_test(self) -> bool:
        """True unless the model was calibrated on PAHS data only."""
        src = self.train_sources
        return not src or any(not DataSource(s).is_research for s in src)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "run_dir": str(self.run_dir) if self.run_dir else None,
            "classical": self.classical,
            "needs": sorted(self.needs),
            "temperature": self.calibration.temperature,
            "tau": self.calibration.tau,
            "tau_stable": self.calibration.threshold_fit.stable,
            "train_sources": self.train_sources,
            "pipeline_test": self.pipeline_test,
        }


def load_bundle(run_dir: Path | str, name: str | None = None) -> ModelBundle:
    """Load a run folder's best model and its validation calibration (weights on CPU, eval mode)."""
    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / "config.yaml")
    assert isinstance(cfg, DictConfig)
    cal = CalibrationResult.load(run_dir / "calibration.json")
    classical = is_classical(cfg.model)
    if classical:
        import joblib

        model = joblib.load(run_dir / "model.joblib")
    else:
        import torch

        model = build_model(cfg.model)
        best = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best["model"])
        model.eval()
    return ModelBundle(
        name=name or str(cfg.model.get("name", run_dir.parent.name)),
        model=model,
        calibration=cal,
        classical=classical,
        model_cfg=cfg.model,
        preprocess_cfg=cfg.get("preprocess"),
        run_dir=run_dir,
        meta={"data_cfg": OmegaConf.to_container(cfg.data, resolve=True) if "data" in cfg else None},
    )


def check_deployment(bundle: ModelBundle, stream_source: str) -> None:
    """Refuse a pipeline-test model on a PAHS stream. Any model may score synthetic or mock-ED
    streams (pipeline tests); their outputs are marked ``pipeline_test``."""
    if DataSource(stream_source).is_research and bundle.pipeline_test:
        raise DeploymentError(
            f"model {bundle.name!r} was calibrated on {bundle.train_sources or 'unknown'} data, not PAHS; "
            "it must not score a PAHS stream (ADR-004)"
        )


__all__ = ["DeploymentError", "ModelBundle", "check_deployment", "load_bundle"]
