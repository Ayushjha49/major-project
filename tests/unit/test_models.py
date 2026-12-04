import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from triage.core.paths import CONFIG_DIR
from triage.core.types import ModelBatch, Sample
from triage.losses import build_loss, compute_loss
from triage.models import CLASSICAL, MODELS, build_model, is_classical
from triage.models.batch import collate
from triage.models.freeze import count_parameters, set_trainable
from triage.models.heads import ClassifierHead
from triage.models.pose_encoder import PoseEncoder
from triage.models.video import MissingWeightsError
from triage.pose.features import PoseModelInput

TINY_TSF = {
    "name": "timesformer",
    "pretrained": None,
    "config": {
        "image_size": 32, "patch_size": 16, "num_frames": 4, "hidden_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
    },
}  # fmt: skip


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _pose(rng, B=4, T=20):
    p = rng.normal(size=(B, T, 17, 3)).astype(np.float32)
    p[..., 2] = 0.9
    return torch.from_numpy(p)


def _batch(rng, B=4, T=4, video=True, pose=True):
    return ModelBatch(
        clip_ids=[f"c{i}" for i in range(B)],
        video=torch.from_numpy(rng.normal(size=(B, T, 3, 32, 32)).astype(np.float32)) if video else None,
        pose=_pose(rng, B) if pose else None,
        labels=torch.as_tensor(np.arange(B) % 3),
    )


# --- contracts / collate ----------------------------------------------------------------------
def test_collate(rng):
    s = [
        Sample(f"c{i}", f"p{i}", rng.normal(size=(4, 3, 8, 8)), rng.normal(size=(6, 17, 3)), i % 3)
        for i in range(3)
    ]
    b = collate(s)
    assert b.video.shape == (3, 4, 3, 8, 8) and b.video.dtype == torch.float32
    assert b.pose.shape == (3, 6, 17, 3) and b.labels.tolist() == [0, 1, 2]
    s[1].label = None
    assert collate(s).labels is None
    s[2].pose = rng.normal(size=(7, 17, 3))
    with pytest.raises(ValueError, match="different shapes"):
        collate(s)


def test_head_prior_initialisation():
    head = ClassifierHead(8, prior=[0.70, 0.25, 0.05])
    p = torch.softmax(head(torch.zeros(1, 8)), 1)[0]
    assert torch.allclose(p, torch.tensor([0.70, 0.25, 0.05]), atol=1e-6)


# --- pose stream --------------------------------------------------------------------------------
@pytest.mark.parametrize("temporal", ["pool", "gru"])
def test_pose_encoder_ignores_padding_and_missing(rng, temporal):
    enc = PoseEncoder(temporal=temporal).eval()
    x = _pose(rng, B=2, T=10)
    padded = torch.cat([x, torch.zeros(2, 5, 17, 3)], dim=1)
    assert torch.allclose(enc(x), enc(padded), atol=1e-5)
    empty = enc(torch.zeros(2, 10, 17, 3))
    assert torch.isfinite(empty).all()


def test_velocity_makes_pooling_order_sensitive(rng):
    x = _pose(rng, B=2, T=12)
    rev = x.flip(1)
    blind = PoseEncoder(temporal="pool", use_velocity=False).eval()
    assert torch.allclose(blind(x), blind(rev), atol=1e-5)  # pooling alone cannot see time order
    aware = PoseEncoder(temporal="pool", use_velocity=True).eval()
    assert not torch.allclose(aware(x), aware(rev), atol=1e-3)


def test_pose_model_input_crops_and_pads_without_resampling():
    T = 40
    kp = np.zeros((T, 17, 3), np.float32)
    kp[:, :, 0] = np.linspace(0, 100, 17)[None] + np.arange(T)[:, None] * 3  # walking right
    kp[:, :, 1] = np.linspace(100, 300, 17)[None]
    kp[:, :, 2] = 0.9
    long = PoseModelInput(num_frames=20)(kp)
    short = PoseModelInput(num_frames=60)(kp)
    assert long.shape == (20, 17, 3) and short.shape == (60, 17, 3)
    assert (short[T:] == 0).all() and (short[:T, :, 2] > 0).all()
    shifted = kp.copy()
    shifted[..., :2] += [500, -50]
    assert np.allclose(PoseModelInput(num_frames=60)(shifted), short, atol=1e-4)  # translation-free


# --- neural models ---------------------------------------------------------------------------
def _fit_steps(model, batch, loss, steps=40, lr=1e-2):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    first = None
    for _ in range(steps):
        res = compute_loss(loss, model(batch), batch.labels)
        opt.zero_grad()
        res.total.backward()
        opt.step()
        first = float(res.total.detach()) if first is None else first
    return first, float(res.total.detach())


def test_pose_net_forward_backward_and_learns(rng):
    model = build_model(OmegaConf.load(CONFIG_DIR / "model" / "pose_mlp.yaml"))
    batch = _batch(rng, B=8, video=False)
    out = model(batch)
    assert out.logits.shape == (8, 3) and out.embedding.shape == (8, 64) and out.aux_logits == {}
    first, last = _fit_steps(model, batch, build_loss({"name": "ce"}))
    assert last < 0.5 * first  # gradients reach every layer: it can memorise a fixed batch


def test_video_net_tiny_timesformer(rng):
    model = build_model({"name": "video_net", "backbone": TINY_TSF})
    spec = model.input_spec
    assert (spec.num_frames, spec.image_size, spec.mean, spec.std) == (4, 32, (0.0,) * 3, (1.0,) * 3)
    out = model(_batch(rng, pose=False))
    assert out.logits.shape == (4, 3) and out.embedding.shape == (4, 32)
    with pytest.raises(ValueError, match="needs video"):
        model(_batch(rng, video=False))


def test_timesformer_other_frame_count_matches_native_model(rng):
    """Using 8 frames on a 4-frame TimeSformer must equal a native 8-frame model with the time
    embeddings interpolated: every layer has to split tokens with the new frame count (ADR-037)."""
    from transformers import TimesformerConfig, TimesformerModel

    bb = build_model({"name": "video_net", "backbone": TINY_TSF | {"num_frames": 8}}).video.eval()
    native = TimesformerModel(TimesformerConfig(**(TINY_TSF["config"] | {"num_frames": 8}))).eval()
    sd = bb.model.state_dict()
    te = sd["embeddings.time_embeddings"].transpose(1, 2)
    te8 = torch.nn.functional.interpolate(te, size=8, mode="nearest")
    sd["embeddings.time_embeddings"] = te8.transpose(1, 2)
    native.load_state_dict(sd)
    x = torch.from_numpy(rng.normal(size=(1, 8, 3, 32, 32)).astype(np.float32))
    with torch.no_grad():
        assert torch.allclose(bb(x), native(pixel_values=x).last_hidden_state[:, 0], atol=1e-6)


def test_fusion_net_with_composite_loss(rng):
    model = build_model({"name": "fusion_net", "backbone": TINY_TSF})
    batch = _batch(rng, B=6)
    out = model(batch)
    assert out.logits.shape == (6, 3) and out.aux_logits["pose"].shape == (6, 3)
    assert out.embedding.shape == (6, 32 + 64)
    loss = build_loss(OmegaConf.load(CONFIG_DIR / "loss" / "proposal.yaml"))
    res = compute_loss(loss, out, batch.labels)
    res.total.backward()
    for part in (model.video, model.pose, model.head, model.pose_head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters())
    first, last = _fit_steps(model, batch, loss, steps=60, lr=3e-3)
    assert last < 0.5 * first


def test_freezing_schedule_timesformer(rng):
    model = build_model({"name": "fusion_net", "backbone": TINY_TSF})
    tsf = model.video.model

    def trainable(m):
        return all(p.requires_grad for p in m.parameters())

    def frozen(m):
        return not any(p.requires_grad for p in m.parameters())

    set_trainable(model, video_blocks=0)
    assert frozen(model.video) and trainable(model.pose) and trainable(model.head)
    set_trainable(model, video_blocks=1)  # proposal phase 2 uses 4 of 12 blocks
    assert frozen(tsf.embeddings) and frozen(tsf.encoder.layer[0])
    assert trainable(tsf.encoder.layer[1]) and trainable(tsf.layernorm)
    counts = set_trainable(model, video_blocks=-1)
    assert counts["frozen"] == 0 and counts == count_parameters(model)
    with pytest.raises(ValueError):
        set_trainable(model, video_blocks=3)
    set_trainable(model, video_blocks=0)
    first, last = _fit_steps(model, _batch(rng, B=6), build_loss({"name": "ce"}), steps=5)
    assert frozen(model.video)  # optimiser built from trainable params only


def test_video_cnn_frozen_batchnorm_stays_in_eval(rng):
    backbone = {"name": "video_cnn", "arch": "r3d_18", "pretrained": False, "num_frames": 4}
    model = build_model({"name": "video_net", "backbone": backbone})
    out = model(_batch(rng, B=2, pose=False))
    assert out.logits.shape == (2, 3) and out.embedding.shape == (2, 512)
    bns = [m for m in model.video.modules() if isinstance(m, torch.nn.BatchNorm3d)]
    set_trainable(model, video_blocks=0)
    model.train()
    assert bns and not any(m.training for m in bns) and model.head.training
    set_trainable(model, video_blocks=1)  # layer4 trainable: its BN trains, earlier BN stays frozen
    model.train()
    l4 = [m for m in model.video.net.layer4.modules() if isinstance(m, torch.nn.BatchNorm3d)]
    assert all(m.training for m in l4) and not model.video.net.stem[1].training


def test_s3d_minimum_frames():
    with pytest.raises(ValueError, match="at least 14"):
        build_model({"name": "video_net", "backbone": {"name": "video_cnn", "arch": "s3d",
                                                       "pretrained": False, "num_frames": 8}})  # fmt: skip


def test_missing_pretrained_weights_fail_loudly(tmp_path, monkeypatch):
    old = torch.hub.get_dir()
    torch.hub.set_dir(str(tmp_path))
    try:
        with pytest.raises(MissingWeightsError, match="fetch_weights"):
            build_model({"name": "video_net", "backbone": {"name": "video_cnn", "arch": "r3d_18"}})
    finally:
        torch.hub.set_dir(old)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(MissingWeightsError, match="fetch_weights"):
        build_model({"name": "video_net", "backbone": {"name": "timesformer", "pretrained": "no-such/repo"}})


def test_every_model_config_names_a_registered_model():
    import triage.models.classical  # noqa: F401
    import triage.models.net  # noqa: F401

    files = sorted((CONFIG_DIR / "model").glob("*.yaml"))
    assert len(files) >= 9
    for f in files:
        cfg = OmegaConf.load(f)
        assert (cfg.name in CLASSICAL) if is_classical(cfg) else (cfg.name in MODELS), f.name


# --- data → model wiring -------------------------------------------------------------------------
def test_dataset_to_fusion_model(tmp_path):
    from triage.data.datasets import ClipDataset
    from triage.data.sources.synthetic import SyntheticConfig, generate
    from triage.preprocess.pipeline import PreprocessConfig, VideoPreprocessor
    from triage.preprocess.temporal import build_sampler

    df = generate(
        SyntheticConfig(num_patients=4, duration_s=2, fps=15, frame_size=(90, 160), seed=3), tmp_path
    )
    model = build_model({"name": "fusion_net", "backbone": TINY_TSF}).eval()
    spec = model.input_spec
    with pytest.raises(ValueError, match="frame size unknown"):
        ClipDataset(df, tmp_path, load_video=False, pose_units="pixels")[0]
    ds = ClipDataset(
        df, tmp_path,
        frame_sampler=build_sampler({"name": "uniform", "num_frames": spec.num_frames}),
        video_transform=VideoPreprocessor(
            PreprocessConfig(size=spec.image_size, mean=spec.mean, std=spec.std)
        ),
        pose_units="pixels", pose_frame_hw=(90, 160),
        pose_transform=PoseModelInput(num_frames=30),
    )  # fmt: skip
    batch = collate([ds[i] for i in range(len(ds))])
    assert batch.video.shape == (len(ds), 4, 3, 32, 32) and batch.pose.shape == (len(ds), 30, 17, 3)
    with torch.no_grad():
        out = model(batch)
    assert torch.isfinite(out.logits).all() and out.logits.shape == (len(ds), 3)
