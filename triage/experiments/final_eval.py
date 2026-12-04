"""The final evaluation: each finished run is scored on the test split, once.

For every run folder (``triage.training.run``):
1. load the config, the best model (``best.pt`` or ``model.joblib``) and ``calibration.json``;
2. predict raw logits for the **test** split;
3. calibrated probabilities = softmax(logits / T), decision rule with the run's own τ (both from
   validation, ADR-008/033);
4. ``triage.evaluation.evaluate`` → full report per model; ``compare_models`` → one comparison
   table on the same test clips (DeLong, paired bootstrap, literature rows as context only).

Test-access ledger (ADR-035): each run folder gets ``test_access.json`` the first time its test
predictions are made. A second evaluation of the same run raises ``TestReuseError`` unless
``force=True``; forced re-evaluations are appended to the ledger and shown in the report, so
repeated looks at test are visible instead of silent.

Provenance: reports on non-PAHS data are watermarked; ``research=True`` on such data raises
``ProvenanceError`` (ADR-004).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from triage.calibration import CalibrationResult, apply_temperature
from triage.calibration.temperature import softmax
from triage.core.logging import get_logger
from triage.core.registry import _to_dict
from triage.core.types import RED, TriageClass
from triage.evaluation.report import EvalConfig, compare_models, evaluate, write_report
from triage.models import build_model, is_classical

log = get_logger(__name__)
LEDGER = "test_access.json"


class TestReuseError(RuntimeError):
    """The test split of this run was already evaluated."""

    __test__ = False  # not a pytest test class, despite the name


@dataclass
class LoadedRun:
    name: str
    run_dir: Path
    cfg: DictConfig
    model: Any
    calibration: CalibrationResult
    classical: bool


def load_run(run_dir: Path | str, name: str | None = None) -> LoadedRun:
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
    return LoadedRun(name or run_dir.parent.name, run_dir, cfg, model, cal, classical)


def _labels(df: pd.DataFrame) -> np.ndarray:
    return np.array([int(TriageClass.from_name(str(v))) for v in df["label"]], dtype=int)


def predict_split(
    run: LoadedRun, split: str = "test", device: str = "cpu"
) -> tuple[pd.DataFrame, np.ndarray]:
    """(manifest rows of ``split`` with labels, raw logits (n, 3)) for one run."""
    from triage.training.data import load_manifest, pose_frame_hw

    manifest, root = load_manifest(run.cfg.data)
    df = manifest[(manifest["split"] == split) & manifest["label"].notna()].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no labelled clips in split {split!r}")
    if run.classical:
        from triage.pose.features import feature_table

        X = feature_table(df, root, frame_hw=pose_frame_hw(run.cfg.data))
        return df, np.log(np.clip(run.model.predict_proba(X), 1e-7, 1.0))
    import torch

    from triage.training.data import build_dataset, make_loader
    from triage.training.trainer import predict_logits

    ds = build_dataset(
        df,
        root,
        split,
        run.model,
        model_cfg=run.cfg.model,
        preprocess_cfg=run.cfg.get("preprocess"),
        data_cfg=run.cfg.data,
        train=False,
    )
    batch = int(dict(_to_dict(run.cfg.get("train", {}))).get("eval_batch_size") or 16)
    dev = torch.device(device)
    run.model.to(dev)
    pred = predict_logits(run.model, make_loader(ds, batch, train=False), dev)
    if pred.clip_ids != df["clip_id"].astype(str).tolist():
        raise RuntimeError("test predictions are not aligned with the manifest")
    return df, pred.logits


def _claim_test(run_dir: Path, report_dir: Path, force: bool) -> list[dict[str, Any]]:
    path = run_dir / LEDGER
    entries: list[dict[str, Any]] = json.loads(path.read_text()) if path.is_file() else []
    if entries and not force:
        raise TestReuseError(
            f"the test split of {run_dir} was already evaluated "
            f"({entries[0]['time']}, {entries[0]['report_dir']}). "
            "The test set is used once (PROJECT_RULES.md). Re-evaluating needs force=True and is recorded."
        )
    entries.append(
        {
            "time": datetime.now().isoformat(timespec="seconds"),
            "report_dir": str(report_dir),
            "forced": bool(entries),
        }
    )
    path.write_text(json.dumps(entries, indent=2))
    return entries


def eval_config(eval_cfg: Any, tau: float | None) -> EvalConfig:
    d = dict(_to_dict(eval_cfg)) if eval_cfg is not None else {}
    known = {f.name for f in fields(EvalConfig)}
    return EvalConfig(**{k: v for k, v in d.items() if k in known and k != "tau_red"}, tau_red=tau)


def _calibration_table(cal: CalibrationResult) -> pd.DataFrame:
    th, tf = cal.threshold_fit, cal.temperature_fit
    rows = {
        "fitted on": "validation split",
        "temperature T": cal.temperature,
        "temperature fit degenerate": tf.degenerate,
        "validation NLL before / after": f"{tf.nll_before:.4f} / {tf.nll_after:.4f}",
        "validation ECE before / after": f"{cal.ece_before:.4f} / {cal.ece_after:.4f}",
        "RED threshold τ": cal.tau,
        "target RED sensitivity": cal.target_sensitivity,
        "validation RED sensitivity at τ": f"{th.val_sensitivity:.3f} [{th.val_sensitivity_ci[0]:.3f}, "
        f"{th.val_sensitivity_ci[1]:.3f}]",
        "validation RED clips": th.n_red,
        "τ stable (≥ 20 RED)": th.stable,
    }
    return pd.DataFrame({"item": list(rows), "value": [str(v) for v in rows.values()]})


def evaluate_runs(
    runs: Mapping[str, Path | str],
    out_dir: Path | str,
    *,
    eval_cfg: Any = None,
    reference: str | None = None,
    research: bool = False,
    force: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate every run on the test split (once) and write one report per model plus a comparison.

    All runs must use the same data (same test clips); the comparison would be meaningless otherwise."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = {name: load_run(d, name) for name, d in runs.items()}
    reference = reference or next(iter(loaded))
    if reference not in loaded:
        raise KeyError(f"reference {reference!r} is not among the runs {list(loaded)}")
    if research:  # check provenance before claiming the test split, so a refused call costs nothing
        from triage.evaluation.report import ProvenanceError, provenance_info
        from triage.training.data import load_manifest

        man, _ = load_manifest(loaded[reference].cfg.data)
        prov = provenance_info(man[man["split"] == "test"])
        if not prov["is_research"]:
            raise ProvenanceError(f"research=True but test data sources are {prov['sources']} (ADR-004)")
    for run in loaded.values():  # claim every ledger before predicting anything
        _claim_test(run.run_dir, out_dir, force)

    preds: dict[str, tuple[pd.DataFrame, np.ndarray]] = {
        n: predict_split(r, "test", device) for n, r in loaded.items()
    }
    ids = {n: tuple(df["clip_id"]) for n, (df, _) in preds.items()}
    if len(set(ids.values())) != 1:
        raise ValueError("runs were evaluated on different test clips; they cannot be compared")
    test_df = next(iter(preds.values()))[0]
    y = _labels(test_df)
    from triage.training.data import load_manifest

    full, _ = load_manifest(loaded[reference].cfg.data)
    red_patients = int(full.loc[full["label"] == TriageClass.RED.name, "patient_id"].nunique())

    probs = {n: apply_temperature(z, loaded[n].calibration.temperature) for n, (_, z) in preds.items()}
    taus = {n: loaded[n].calibration.tau for n in loaded}
    cfg_ref = eval_config(eval_cfg, taus[reference])
    comparison = compare_models(y, probs, test_df, reference=reference, cfg=cfg_ref, taus=taus)  # type: ignore[arg-type]
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    summary: dict[str, Any] = {"reference": reference, "out_dir": str(out_dir), "models": {}}
    for name, run in loaded.items():
        df, z = preds[name]
        res = evaluate(
            y,
            probs[name],
            df,
            eval_config(eval_cfg, taus[name]),
            model_name=name,
            research=research,
            probs_uncalibrated=softmax(z),
            dataset_red_patients=red_patients,
        )
        ledger = json.loads((run.run_dir / LEDGER).read_text())
        extra = {
            "calibration_from_validation": _calibration_table(run.calibration),
            "model_comparison": comparison,
            "test_access_ledger": pd.DataFrame(ledger),
        }
        paths = write_report(res, out_dir / name, extra_tables=extra)
        m = res.metrics
        ci = m["bootstrap_ci"]
        summary["models"][name] = {
            "run_dir": str(run.run_dir),
            "report": str(paths["report_html"]),
            "macro_auc": ci["macro_auc"],
            "red_auc": ci["auc.RED"],
            "red_sensitivity": ci["red_sensitivity"],
            "red_sensitivity_wilson": m.get("red_sensitivity_wilson"),
            "red_specificity": ci["red_specificity"],
            "alert_rate": float((res.arrays["y_pred"] == RED).mean()),
            "red_target_status": m["targets"].get("red_sensitivity", {}).get("status"),
            "sufficiency_tier": m["sufficiency_gate"].get("tier"),
            "ece": ci["ece"],
            "temperature": run.calibration.temperature,
            "tau": taus[name],
            "tau_stable": run.calibration.threshold_fit.stable,
            "n_test_clips": m["n_clips"],
            "n_test_red": int((y == RED).sum()),
            "watermark": m["provenance"]["watermark"],
        }
    summary["provenance"] = next(iter(summary["models"].values()))["watermark"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("test evaluation written to %s", out_dir)
    return summary


__all__ = ["LoadedRun", "TestReuseError", "evaluate_runs", "load_run", "predict_split"]
