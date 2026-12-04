"""End-to-end: synthetic data → training → calibration on validation → one test evaluation →
watermarked reports, on a tiny generated dataset (the same code path as ``make smoke``)."""

import json

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from triage.calibration import CalibrationResult, apply_temperature
from triage.evaluation.report import WATERMARK, ProvenanceError
from triage.experiments import TestReuseError, evaluate_runs
from triage.experiments.explain import TestNotEvaluatedError, explain_run
from triage.experiments.smoke import load_smoke_config, run_smoke

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    cfg = load_smoke_config()
    cfg.data_overrides = [
        f"data.root={tmp / 'data'}", "data.build.num_patients=40", "data.build.duration_s=2",
        "data.build.frame_size=[64,64]", "data.build.class_prior=[0.4,0.3,0.3]", "data.build.seed=5",
    ]  # fmt: skip
    cfg.models = {
        "fusion_tiny": ["model=fusion_tiny", "loss=proposal", "train=smoke_phases",
                        "train.phases=[{name: f, epochs: 1, lr: 0.001, video_blocks: 0},"
                        "{name: u, epochs: 1, lr: 0.001, video_blocks: -1}]"],
        "pose_mlp": ["model=pose_mlp", "train.phases=[{name: t, epochs: 2, lr: 0.003}]", "train.device=cpu"],
        "pose_logreg": ["model=pose_logreg"],
        "prevalence": ["model=prevalence"],
    }  # fmt: skip
    cfg.eval_overrides = {"n_bootstrap": 50}
    return run_smoke(cfg, out_dir=tmp / "out")


def test_reports_written_and_watermarked(smoke):
    rep = smoke.out_dir / "reports"
    summary = (rep / "SUMMARY.md").read_text()
    assert WATERMARK in summary and "fusion_tiny" in summary and "Data sufficiency" in summary
    for name in smoke.runs:
        d = rep / name
        assert WATERMARK in (d / "report.md").read_text() and WATERMARK in (d / "report.html").read_text()
        metrics = json.loads((d / "metrics.json").read_text())["metrics"]
        assert metrics["provenance"]["is_research"] is False
        assert {"roc.png", "confusion.png", "reliability.png"} <= {p.name for p in (d / "figures").iterdir()}
        tables = {p.stem for p in (d / "tables").iterdir()}
        assert {"calibration_from_validation", "model_comparison", "test_access_ledger"} <= tables
    comp = pd.read_csv(rep / "model_comparison.csv")
    assert set(smoke.runs) <= set(comp["model"]) and comp["cohort"].str.startswith("literature").any()


def test_report_uses_each_runs_validation_calibration(smoke):
    rep = smoke.out_dir / "reports"
    for name, run_dir in smoke.runs.items():
        cal = CalibrationResult.load(run_dir / "calibration.json")
        metrics = json.loads((rep / name / "metrics.json").read_text())["metrics"]
        assert metrics["tau_red"] == pytest.approx(cal.tau)
        val = pd.read_csv(run_dir / "val_predictions.csv")  # calibration saw validation clips only
        assert len(val) > 0 and len(pd.read_csv(rep / name / "predictions.csv")) == metrics["n_clips"]
    # calibrated test probs = softmax(logits / T) with the run's own T
    run = smoke.runs["pose_logreg"]
    from triage.experiments.final_eval import load_run, predict_split

    loaded = load_run(run, "pose_logreg")
    _, z = predict_split(loaded, "test")
    pred = pd.read_csv(rep / "pose_logreg" / "predictions.csv")
    assert np.allclose(pred[["p_green", "p_yellow", "p_red"]].to_numpy(),
                       apply_temperature(z, loaded.calibration.temperature), atol=1e-6)  # fmt: skip


def test_test_split_is_evaluated_once(smoke, tmp_path):
    runs = {"pose_logreg": smoke.runs["pose_logreg"]}
    with pytest.raises(TestReuseError, match="already evaluated"):
        evaluate_runs(runs, tmp_path / "again")
    with pytest.raises(ProvenanceError):  # research mode on synthetic data, refused before claiming test
        evaluate_runs(runs, tmp_path / "research", research=True, force=True)
    ledger = json.loads((smoke.runs["pose_logreg"] / "test_access.json").read_text())
    assert len(ledger) == 1 and ledger[0]["forced"] is False
    quick = OmegaConf.create({"n_bootstrap": 20, "make_plots": False})
    evaluate_runs(runs, tmp_path / "forced", eval_cfg=quick, force=True)
    ledger = json.loads((smoke.runs["pose_logreg"] / "test_access.json").read_text())
    assert [e["forced"] for e in ledger] == [False, True]
    shown = pd.read_csv(tmp_path / "forced" / "pose_logreg" / "tables" / "test_access_ledger.csv")
    assert shown["forced"].tolist() == [False, True]  # the repeated look is visible in the report


def test_explanations_written_and_watermarked(smoke):
    xai = smoke.out_dir / "xai"
    for name in ("fusion_tiny", "pose_mlp", "pose_logreg"):
        summary = json.loads((xai / name / "xai.json").read_text())
        assert summary["provenance"]["watermark"] == WATERMARK and summary["split"] == "val"
    fusion = json.loads((xai / "fusion_tiny" / "xai.json").read_text())
    assert fusion["show_frames"] is True and not fusion["skipped_methods"]  # synthetic frames may be shown
    sheets = sorted((xai / "fusion_tiny").glob("clip_*.png"))
    assert len(sheets) == len(fusion["selected"]) > 0 and (xai / "fusion_tiny" / "sanity.csv").is_file()
    records = json.loads((xai / "fusion_tiny" / "explanations.json").read_text())
    assert {"gradcam", "grad_rollout", "rollout"} <= set(records[0]["frame_importance"])
    assert set(json.loads((xai / "pose_mlp" / "xai.json").read_text())["skipped_methods"]) >= {"gradcam"}
    assert "Explanations" in (smoke.out_dir / "reports" / "SUMMARY.md").read_text()


def test_test_clips_explained_only_after_final_evaluation(smoke, tmp_path):
    import shutil

    fresh = tmp_path / "run"
    shutil.copytree(smoke.runs["pose_mlp"], fresh)
    (fresh / "test_access.json").unlink()
    with pytest.raises(TestNotEvaluatedError, match="not been evaluated"):
        explain_run(fresh, split="test", out_dir=tmp_path / "x")
    assert not (tmp_path / "x").exists()
    res = explain_run(smoke.runs["pose_mlp"], split="test", out_dir=tmp_path / "ok")  # evaluated: allowed
    assert res.summary["split"] == "test" and (tmp_path / "ok" / "explanations.json").is_file()


def test_smoke_refuses_non_synthetic_data(tmp_path):
    cfg = load_smoke_config()
    cfg.data_overrides = ["data=mock_ed"]
    with pytest.raises(ValueError, match="synthetic"):
        run_smoke(cfg, out_dir=tmp_path / "out")
