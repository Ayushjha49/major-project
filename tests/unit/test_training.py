import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from triage.core.paths import CONFIG_DIR
from triage.data.schema import write_manifest
from triage.data.splits import make_split
from triage.losses import build_loss
from triage.models import build_model
from triage.training import ImbalanceConfigError, PhaseConfig, TrainConfig, check_imbalance
from triage.training.data import build_dataset
from triage.training.trainer import Trainer, _lr_lambda, _param_groups

FRAME_HW = (90, 160)
TINY_TSF = {
    "name": "timesformer", "pretrained": None,
    "config": {"image_size": 32, "patch_size": 16, "num_frames": 4, "hidden_size": 32,
               "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64},
}  # fmt: skip
POSE_MODEL = {"name": "pose_net", "pose_input": {"num_frames": 30}}


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    """30 synthetic patients, 2 s clips, every class in every split (pipeline test data)."""
    from triage.data.sources.synthetic import SyntheticConfig, generate

    root = tmp_path_factory.mktemp("synth")
    cfg = SyntheticConfig(num_patients=30, duration_s=2, fps=15, frame_size=FRAME_HW,
                          class_prior=(0.4, 0.3, 0.3), difficulty=0.2, seed=11)  # fmt: skip
    df = make_split(generate(cfg, root), "stratified_group", seed=0)
    write_manifest(df, root / "manifest.csv")
    return df, root


def _data_cfg(root):
    return {"source": "synthetic", "root": str(root), "pose_frame_hw": list(FRAME_HW)}


def _ds(synth, model, split, model_cfg=POSE_MODEL, train=False):
    df, root = synth
    return build_dataset(df[df["split"] == split], root, split, model, model_cfg=model_cfg,
                         data_cfg=_data_cfg(root), train=train)  # fmt: skip


def _tcfg(**kw):
    base = {"phases": [{"name": "p", "epochs": 4, "lr": 3e-3}], "batch_size": 8, "device": "cpu",
            "early_stopping": {"monitor": "val_loss", "patience": 50}}  # fmt: skip
    base.update(kw)
    return TrainConfig.from_cfg(base)


# --- config ---------------------------------------------------------------------------------------
def test_train_configs_parse_and_reject_unknown_keys():
    for f in sorted((CONFIG_DIR / "train").glob("*.yaml")):
        TrainConfig.from_cfg(OmegaConf.load(f))
    tsf = TrainConfig.from_cfg(OmegaConf.load(CONFIG_DIR / "train" / "timesformer_phases.yaml"))
    assert [p.video_blocks for p in tsf.phases] == [0, 4, -1]
    assert [p.lr for p in tsf.phases] == [1e-3, 1e-5, 1e-6]  # proposal Table 3
    with pytest.raises(TypeError, match="unknown"):
        TrainConfig.from_cfg({"epochs": 3})
    with pytest.raises(ValueError):
        TrainConfig.from_cfg({"oversample": {"PURPLE": 2}})
    with pytest.raises(ValueError):
        TrainConfig.from_cfg({"early_stopping": {"monitor": "test_auc"}})
    with pytest.raises(ValueError):
        PhaseConfig(epochs=0)


# --- imbalance guard (ADR-031) --------------------------------------------------------------------
def test_imbalance_guard():
    proposal = OmegaConf.load(CONFIG_DIR / "loss" / "proposal.yaml")
    with pytest.raises(ImbalanceConfigError, match="stacked"):
        check_imbalance(proposal, {"RED": 5.0})  # the proposal's phase 3: weights 5/1.5/1 + RED x5
    allowed = check_imbalance(proposal, {"RED": 5.0}, allow_stacked=True)
    assert allowed["stacked"] and allowed["allowed"]
    one = check_imbalance(proposal, None)  # default: loss class weights only
    assert one["loss_class_weights"] == ["loss.main.alpha=[1.0, 1.5, 5.0]"] and not one["stacked"]
    assert one["focal_gamma"] == {"loss.main": 2.0}  # recorded, not counted
    assert not check_imbalance({"name": "ce"}, {"RED": 5.0})["stacked"]  # oversampling only
    assert not check_imbalance({"name": "ce", "weight": [2, 2, 2]}, {"RED": 5.0})["stacked"]  # uniform = none
    assert not check_imbalance({"name": "focal", "alpha": [1, 1.5, 5]}, {"RED": 1, "GREEN": 1})["stacked"]
    pose_weighted = {"name": "composite", "main": {"name": "ce"}, "pose": {"name": "ce", "weight": [1, 1, 4]}}
    with pytest.raises(ImbalanceConfigError, match="loss.pose.weight"):
        check_imbalance(pose_weighted, {"RED": 3})


def test_run_refuses_stacked_imbalance_before_training(synth, tmp_path):
    from triage.training.run import run_experiment

    _, root = synth
    cfg = OmegaConf.create({"data": _data_cfg(root), "model": POSE_MODEL,
                            "loss": {"name": "focal", "alpha": [1, 1.5, 5]},
                            "train": {"oversample": {"RED": 5}, "device": "cpu"}})  # fmt: skip
    with pytest.raises(ImbalanceConfigError):
        run_experiment(cfg, run_dir=tmp_path / "run")
    assert not (tmp_path / "run" / "checkpoints").exists()


# --- optimiser pieces -----------------------------------------------------------------------------
def test_lr_schedule_warmup_then_cosine():
    f = _lr_lambda(total=100, warmup=10, kind="cosine")
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert (
        f(10) == pytest.approx(1.0) and f(55) == pytest.approx(0.5, abs=0.01) and f(100) == pytest.approx(0.0)
    )
    assert _lr_lambda(100, 0, "constant")(70) == 1.0


def test_param_groups_split_backbone_and_head():
    model = build_model({"name": "fusion_net", "backbone": TINY_TSF})
    groups = _param_groups(model, phase_lr=1e-5, head_lr=1e-3, wd=0.05)
    by = {g["group"]: g for g in groups}
    assert by["backbone"]["lr"] == 1e-5 and by["head"]["lr"] == 1e-3
    assert by["backbone_no_decay"]["weight_decay"] == 0.0 and by["head"]["weight_decay"] == 0.05
    n = sum(p.numel() for g in groups for p in g["params"])
    assert n == sum(p.numel() for p in model.parameters())


# --- the loop ------------------------------------------------------------------------------------------
def test_overfits_16_synthetic_clips(synth):
    torch.manual_seed(0)
    model = build_model(POSE_MODEL)
    ds = _ds(synth, model, "train")
    ds.df = ds.df.iloc[:16].reset_index(drop=True)
    cfg = _tcfg(phases=[{"name": "p", "epochs": 150, "lr": 3e-3}], batch_size=16)
    trainer = Trainer(model, build_loss({"name": "ce"}), cfg, seed=0)
    trainer.fit(ds, ds)
    _, train_loader = trainer.loaders(ds, ds)
    pred = trainer.predict(train_loader)
    assert (pred.probs.argmax(1) == pred.labels).all()  # memorises 16 clips: the loop can learn


def test_checkpoints_and_best_weights_restored(synth, tmp_path):
    torch.manual_seed(0)
    model = build_model(POSE_MODEL)
    trainer = Trainer(model, build_loss({"name": "ce"}), _tcfg(), run_dir=tmp_path, seed=0)
    state = trainer.fit(_ds(synth, model, "train", train=True), _ds(synth, model, "val"))
    assert len(state.history) == 4 and {p.name for p in (tmp_path / "checkpoints").iterdir()} == {
        "best.pt",
        "last.pt",
    }
    best = torch.load(tmp_path / "checkpoints" / "best.pt", weights_only=True)
    assert best["epoch"] == state.best_where[1]
    assert all(torch.equal(v, best["model"][k]) for k, v in model.state_dict().items())
    scores = [r.monitor for r in state.history]
    assert state.best_score == pytest.approx(min(scores))  # val_loss: lower is better


def test_resume_reproduces_uninterrupted_run(synth, tmp_path):
    def make():
        torch.manual_seed(1)
        m = build_model(POSE_MODEL)
        return m, _ds(synth, m, "train", train=True), _ds(synth, m, "val")

    cfg = _tcfg(phases=[{"name": "a", "epochs": 2, "lr": 3e-3}, {"name": "b", "epochs": 2, "lr": 1e-3}])
    m1, tr1, va1 = make()
    Trainer(m1, build_loss({"name": "ce"}), cfg, run_dir=tmp_path / "full", seed=0).fit(tr1, va1)

    m2, tr2, va2 = make()
    Trainer(m2, build_loss({"name": "ce"}), cfg, run_dir=tmp_path / "split", seed=0).fit(
        tr2, va2, stop_after=3
    )
    m3, tr3, va3 = make()
    t3 = Trainer(m3, build_loss({"name": "ce"}), cfg, run_dir=tmp_path / "split", seed=0)
    state = t3.fit(tr3, va3, resume=tmp_path / "split" / "checkpoints" / "last.pt")
    assert len(state.history) == 4
    for k, v in m1.state_dict().items():
        assert torch.allclose(v, m3.state_dict()[k], atol=1e-6), k


def test_early_stopping_ends_a_phase_but_not_the_run(synth):
    model = build_model(POSE_MODEL)
    cfg = _tcfg(phases=[{"name": "a", "epochs": 10, "lr": 1e-9}, {"name": "b", "epochs": 2, "lr": 1e-3}],
                early_stopping={"monitor": "val_loss", "patience": 2, "min_delta": 1.0})  # fmt: skip
    state = Trainer(model, build_loss({"name": "ce"}), cfg, seed=0).fit(
        _ds(synth, model, "train"), _ds(synth, model, "val")
    )
    phases = [r.phase for r in state.history]
    assert phases.count("a") == 3 and phases.count("b") == 2  # 1 improving + 2 patience epochs


def test_phases_freeze_backbone_then_train_it(synth):
    torch.manual_seed(0)
    model_cfg = {"name": "fusion_net", "backbone": TINY_TSF, "pose_input": {"num_frames": 30}}
    model = build_model(model_cfg)
    initial = {k: v.clone() for k, v in model.video.state_dict().items()}
    cfg = _tcfg(phases=[{"name": "frozen", "epochs": 1, "lr": 1e-2, "video_blocks": 0}], batch_size=4)
    loss = build_loss(OmegaConf.load(CONFIG_DIR / "loss" / "proposal.yaml"))
    tr, va = (_ds(synth, model, s, model_cfg) for s in ("train", "val"))
    Trainer(model, loss, cfg, seed=0).fit(tr, va)
    assert all(torch.equal(v, initial[k]) for k, v in model.video.state_dict().items())
    cfg2 = _tcfg(phases=[{"name": "full", "epochs": 1, "lr": 1e-2, "video_blocks": -1}], batch_size=4)
    Trainer(model, loss, cfg2, seed=0).fit(tr, va)
    assert not all(torch.equal(v, initial[k]) for k, v in model.video.state_dict().items())


# --- run_experiment --------------------------------------------------------------------------------
@pytest.mark.parametrize("model_cfg", [POSE_MODEL, {"name": "pose_logreg"}])
def test_run_experiment_never_touches_test(synth, tmp_path, monkeypatch, model_cfg):
    import triage.data.datasets as datasets
    from triage.training.run import run_experiment

    df, root = synth
    loaded = []
    real = datasets.load_pose
    monkeypatch.setattr(datasets, "load_pose", lambda p: loaded.append(p.name) or real(p))
    cfg = OmegaConf.create({
        "_experiment": "t", "seed": 3, "data": _data_cfg(root), "model": model_cfg, "loss": {"name": "focal"},
        "train": {"phases": [{"name": "p", "epochs": 2, "lr": 1e-3}], "device": "cpu",
                  "early_stopping": {"monitor": "val_loss"}},
        "eval": {"target_red_sensitivity": 0.85},
    })  # fmt: skip
    res = run_experiment(cfg, run_dir=tmp_path / "run")
    test_files = {f"{c}.npy" for c in df.loc[df["split"] == "test", "clip_id"]}
    assert loaded and not test_files & set(loaded)  # no test pose file was ever read
    files = {p.name for p in (tmp_path / "run").iterdir()}
    assert {"config.yaml", "run.json", "calibration.json", "val_predictions.csv"} <= files
    rec = json.loads((tmp_path / "run" / "run.json").read_text())
    assert rec["provenance"]["watermark"] == "PIPELINE TEST — NOT RESEARCH RESULTS"
    assert rec["splits_used"] == ["train", "val"]
    val_ids = set(df.loc[df["split"] == "val", "clip_id"])
    assert set(res.val_predictions["clip_id"]) == val_ids
    assert np.allclose(res.val_predictions[["p_GREEN", "p_YELLOW", "p_RED"]].sum(axis=1), 1)
    cal = json.loads((tmp_path / "run" / "calibration.json").read_text())
    assert cal["fitted_on"] == "val" and cal["threshold_fit"]["val_sensitivity"] >= 0.85
