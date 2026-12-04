"""Checks against the real pretrained checkpoints (skipped when they are not in the local cache;
fetch them with ``uv run python scripts/fetch_weights.py timesformer s3d r2plus1d_18``)."""

import pytest
import torch
from omegaconf import OmegaConf

from triage.core.paths import CONFIG_DIR
from triage.core.types import ModelBatch
from triage.models import build_model
from triage.models.freeze import set_trainable
from triage.models.video import MissingWeightsError

pytestmark = pytest.mark.slow


def _build(name):
    cfg = OmegaConf.load(CONFIG_DIR / "model" / f"{name}.yaml")
    try:
        return cfg, build_model(cfg)
    except MissingWeightsError as e:
        pytest.skip(str(e))


def test_timesformer_k400_fusion():
    cfg, model = _build("timesformer_pose")
    from transformers import AutoImageProcessor

    proc = AutoImageProcessor.from_pretrained(
        cfg.backbone.pretrained, revision=cfg.backbone.revision, local_files_only=True
    )
    spec = model.input_spec
    assert spec.num_frames == 8 and spec.image_size == 224  # ADR-003
    assert spec.mean == tuple(proc.image_mean) and spec.std == tuple(proc.image_std)  # ADR-013
    assert model.video.out_dim == 768 and model.embed_dim == 768 + 64  # proposal: CLS 768 ⊕ pose 64
    assert model.describe()["video"]["revision"] == cfg.backbone.revision

    model.eval()
    batch = ModelBatch(["a"], video=torch.zeros(1, 8, 3, 224, 224), pose=torch.zeros(1, 75, 17, 3))
    with torch.no_grad():
        out = model(batch)
    assert out.logits.shape == (1, 3) and torch.isfinite(out.logits).all()

    tsf = model.video.model
    set_trainable(model, video_blocks=4)  # proposal phase 2
    layers = tsf.encoder.layer
    assert len(layers) == 12
    assert all(not p.requires_grad for blk in layers[:8] for p in blk.parameters())
    assert all(p.requires_grad for blk in layers[8:] for p in blk.parameters())
    assert not any(p.requires_grad for p in tsf.embeddings.parameters())


@pytest.mark.parametrize(("name", "size", "dim"), [("s3d", 224, 1024), ("r2plus1d", 112, 512)])
def test_video_cnn_kinetics_baselines(name, size, dim):
    cfg, model = _build(name)
    spec = model.input_spec
    assert spec.num_frames == 16 and spec.image_size == size and model.video.out_dim == dim
    assert spec.mean == pytest.approx((0.43216, 0.394666, 0.37645))  # torchvision Kinetics stats
    model.eval()
    with torch.no_grad():
        out = model(ModelBatch(["a"], video=torch.zeros(1, 16, 3, size, size)))
    assert out.logits.shape == (1, 3)
