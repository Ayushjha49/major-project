"""One experiment: train on the train split, predict the validation split, calibrate on validation.

    run_dir/                     outputs/runs/<experiment>/<timestamp>/
      config.yaml                the full composed config
      run.json                   git revision, config hash, data provenance (+ watermark), imbalance
                                 summary, model description, parameter counts, timings
      history.json               one record per epoch (neural models)
      checkpoints/{last,best}.pt neural models; model.joblib for classical baselines
      val_predictions.csv        clip_id, patient_id, label, raw logits, calibrated probabilities
      calibration.json           temperature T and RED threshold τ, both fitted on validation

The test split is never loaded here. Final evaluation on test (once) is a separate step (M7).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from triage.calibration import CalibrationResult, fit_calibration
from triage.core.config import config_hash, save_config
from triage.core.logging import add_file_handler, get_logger
from triage.core.paths import git_revision, new_run_dir
from triage.core.registry import _to_dict
from triage.core.seed import seed_everything
from triage.core.types import CLASS_NAMES, TriageClass
from triage.evaluation.report import provenance_info
from triage.models import build_model, is_classical

log = get_logger(__name__)
TRAIN_SPLITS = ("train", "val")


@dataclass
class RunResult:
    run_dir: Path
    calibration: CalibrationResult
    val_predictions: pd.DataFrame
    record: dict[str, Any]


def _labels(df: pd.DataFrame) -> np.ndarray:
    return np.array([int(TriageClass.from_name(str(v))) for v in df["label"]], dtype=int)


def _save_val_predictions(
    df: pd.DataFrame, logits: np.ndarray, cal: CalibrationResult, path: Path
) -> pd.DataFrame:
    probs = cal.calibrated_probs(logits)
    out = pd.DataFrame(
        {
            "clip_id": df["clip_id"].to_numpy(),
            "patient_id": df["patient_id"].to_numpy(),
            "label": df["label"].to_numpy(),
            "split": "val",
        }
    )
    for k, name in enumerate(CLASS_NAMES):
        out[f"logit_{name}"] = logits[:, k]
    for k, name in enumerate(CLASS_NAMES):
        out[f"p_{name}"] = probs[:, k]
    out.to_csv(path, index=False)
    return out


def run_experiment(cfg: DictConfig, *, run_dir: Path | None = None, resume: Path | None = None) -> RunResult:
    from triage.training.data import load_manifest

    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 0))
    train_cfg_raw = cfg.get("train", {})
    deterministic = (
        bool(dict(_to_dict(train_cfg_raw)).get("deterministic", False)) if train_cfg_raw else False
    )
    seed_everything(seed, deterministic)
    run_dir = run_dir or new_run_dir(str(cfg.get("_experiment", "experiment")))
    run_dir.mkdir(parents=True, exist_ok=True)
    add_file_handler(run_dir / "train.log")
    save_config(cfg, run_dir / "config.yaml")

    manifest, root = load_manifest(cfg.data)
    labelled = manifest[manifest["label"].notna()]
    parts = {s: labelled[labelled["split"] == s].reset_index(drop=True) for s in TRAIN_SPLITS}
    for s, d in parts.items():
        if d.empty:
            raise ValueError(f"no labelled clips in split {s!r}")
    prov = provenance_info(pd.concat(parts.values()))
    if prov["watermark"]:
        log.warning("%s (sources: %s)", prov["watermark"], prov["sources"])
    record: dict[str, Any] = {
        "experiment": cfg.get("_experiment"),
        "git_revision": git_revision(),
        "config_hash": config_hash(cfg),
        "seed": seed,
        "provenance": prov,
        "splits_used": list(TRAIN_SPLITS),
        "n_clips": {s: len(d) for s, d in parts.items()},
        "class_counts": {s: np.bincount(_labels(d), minlength=3).tolist() for s, d in parts.items()},
    }
    target = float(cfg.get("eval", {}).get("target_red_sensitivity", 0.85))
    min_red = int(cfg.get("eval", {}).get("min_red_for_stable_tau", 20))

    if is_classical(cfg.model):
        logits = _run_classical(cfg, parts, root, run_dir, record)
    else:
        logits = _run_neural(cfg, parts, root, run_dir, record, seed, resume)

    val = parts["val"]
    cal = fit_calibration(
        logits,
        _labels(val),
        val["split"].to_numpy(),
        target_sensitivity=target,
        min_red=min_red,
        sources=val["source"].to_numpy(),
        meta={"run_dir": str(run_dir), "watermark": prov["watermark"]},
    )
    cal.save(run_dir / "calibration.json")
    preds = _save_val_predictions(val, logits, cal, run_dir / "val_predictions.csv")
    record["calibration"] = {
        "temperature": cal.temperature,
        "tau": cal.tau,
        "stable_tau": cal.threshold_fit.stable,
    }
    record["seconds"] = time.perf_counter() - t0
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))
    log.info("run finished: %s (T=%.3f, tau=%.4f)", run_dir, cal.temperature, cal.tau)
    return RunResult(run_dir, cal, preds, record)


def _run_classical(
    cfg: DictConfig, parts: dict[str, pd.DataFrame], root: Path, run_dir: Path, record: dict[str, Any]
) -> np.ndarray:
    import joblib

    from triage.pose.features import feature_table
    from triage.training.data import pose_frame_hw

    hw = pose_frame_hw(cfg.data)
    X = {s: feature_table(d, root, frame_hw=hw) for s, d in parts.items()}
    model = build_model(cfg.model).fit(X["train"], _labels(parts["train"]))
    joblib.dump(model, run_dir / "model.joblib")
    record["model"] = model.describe()
    # classical models give probabilities; log-probabilities act as logits for temperature scaling
    return np.log(np.clip(model.predict_proba(X["val"]), 1e-7, 1.0))


def _run_neural(
    cfg: DictConfig,
    parts: dict[str, pd.DataFrame],
    root: Path,
    run_dir: Path,
    record: dict[str, Any],
    seed: int,
    resume: Path | None,
) -> np.ndarray:
    from triage.losses import build_loss
    from triage.models.freeze import count_parameters
    from triage.training.config import TrainConfig
    from triage.training.data import build_dataset
    from triage.training.imbalance import check_imbalance
    from triage.training.trainer import Trainer

    tcfg = TrainConfig.from_cfg(cfg.get("train", {}))
    record["imbalance"] = check_imbalance(cfg.get("loss"), tcfg.oversample, tcfg.allow_stacked_imbalance)
    model = build_model(cfg.model)
    loss = build_loss(cfg.get("loss") or {"name": "ce"})
    common = {
        "model_cfg": cfg.model,
        "preprocess_cfg": cfg.get("preprocess"),
        "data_cfg": cfg.data,
        "seed": seed,
    }
    train_ds = build_dataset(parts["train"], root, "train", model, train=True, **common)
    val_ds = build_dataset(parts["val"], root, "val", model, train=False, **common)
    trainer = Trainer(model, loss, tcfg, run_dir=run_dir, seed=seed)
    state = trainer.fit(train_ds, val_ds, resume=resume)
    (run_dir / "history.json").write_text(json.dumps([asdict(r) for r in state.history], indent=2))
    record |= {
        "model": model.describe(),
        "parameters": count_parameters(model),
        "device": str(trainer.device),
        "best_epoch": state.best_where,
        "best_score": state.best_score,
        "monitor": tcfg.early_stopping.monitor,
        "train_config": tcfg.to_dict(),
    }
    _, val_loader = trainer.loaders(train_ds, val_ds)
    pred = trainer.predict(val_loader)
    if pred.clip_ids != parts["val"]["clip_id"].astype(str).tolist():
        raise RuntimeError("validation predictions are not aligned with the manifest")
    return pred.logits
