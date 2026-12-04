import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from triage.core.paths import CONFIG_DIR
from triage.core.types import ModelOutput
from triage.losses import build_loss, class_weights, compute_loss
from triage.losses.composite import consistency_kl


def _data(rng, n=64):
    logits = torch.as_tensor(rng.normal(size=(n, 3)) * 2, dtype=torch.float32)
    target = torch.as_tensor(rng.integers(0, 3, n))
    return logits, target


def test_focal_gamma0_equals_cross_entropy(rng):
    logits, y = _data(rng)
    assert torch.allclose(build_loss({"name": "focal", "gamma": 0.0})(logits, y), F.cross_entropy(logits, y))
    w = [1.0, 1.5, 5.0]
    weighted = F.cross_entropy(logits, y, weight=torch.tensor(w))
    assert torch.allclose(build_loss({"name": "focal", "gamma": 0.0, "alpha": w})(logits, y), weighted)
    assert torch.allclose(build_loss({"name": "ce", "weight": w})(logits, y), weighted)


def test_focal_downweights_easy_examples():
    easy = torch.tensor([[6.0, 0.0, 0.0]])  # confident and correct
    hard = torch.tensor([[0.0, 0.5, 0.0]])  # wrong
    y = torch.tensor([0])
    focal, ce = build_loss({"name": "focal", "gamma": 2.0}), build_loss({"name": "ce"})
    ratio_easy = float(focal(easy, y) / ce(easy, y))
    ratio_hard = float(focal(hard, y) / ce(hard, y))
    assert ratio_easy < 1e-3 < ratio_hard < 1  # easy examples nearly vanish, hard ones stay


def test_focal_gradient_matches_finite_difference(rng):
    logits, y = _data(rng, 8)
    logits = logits.double().requires_grad_(True)
    loss = build_loss({"name": "focal", "gamma": 2.0, "alpha": [1, 2, 3]})
    assert torch.autograd.gradcheck(lambda z: loss(z, y), (logits,))


def test_bad_class_weights_rejected():
    with pytest.raises(ValueError):
        build_loss({"name": "focal", "alpha": [1.0, 2.0]})
    with pytest.raises(ValueError):
        build_loss({"name": "ce", "weight": [1.0, 0.0, 1.0]})


def test_class_weight_schemes():
    counts = [700, 250, 50]
    for scheme in ("inverse", "sqrt_inverse", "effective"):
        w = class_weights(counts, scheme)
        assert w.mean() == pytest.approx(1.0)
        assert w[2] > w[1] > w[0]  # rarer class, larger weight
    assert np.allclose(class_weights(counts, "none"), 1.0)
    assert class_weights(counts, "inverse")[2] / class_weights(counts, "inverse")[0] == pytest.approx(14.0)
    assert np.allclose(class_weights(scheme="fixed", values=[1, 1.5, 5]), np.array([1, 1.5, 5]) / 2.5)
    with pytest.raises(ValueError):
        class_weights([10, 5, 0], "inverse")  # no RED in training: refuse, don't divide by zero


def test_consistency_kl():
    z = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    assert float(consistency_kl(z, z)) == pytest.approx(0.0, abs=1e-6)
    teacher = z.clone().requires_grad_(True)
    student = torch.zeros_like(z, requires_grad=True)
    kl = consistency_kl(teacher, student, temperature=2.0, detach=True)
    assert float(kl.detach()) > 0
    kl.backward()
    assert teacher.grad is None and student.grad is not None  # teacher detached


def test_composite_loss_parts_and_weights(rng):
    cfg = OmegaConf.load(CONFIG_DIR / "loss" / "proposal.yaml")
    loss = build_loss(cfg)
    logits, y = _data(rng)
    pose_logits = logits.flip(1)
    res = compute_loss(loss, ModelOutput(logits, {"pose": pose_logits}), y)
    assert set(res.parts) == {"main", "pose", "consistency"}
    expected = 1.0 * res.parts["main"] + 0.3 * res.parts["pose"] + 0.2 * res.parts["consistency"]
    assert float(res.total) == pytest.approx(expected, rel=1e-5)
    focal = build_loss({"name": "focal", "gamma": 2.0, "alpha": [1.0, 1.5, 5.0]})
    assert res.parts["main"] == pytest.approx(float(focal(logits, y)), rel=1e-6)


def test_composite_needs_pose_head_unless_weights_zero(rng):
    logits, y = _data(rng)
    with pytest.raises(ValueError, match="pose"):
        compute_loss(build_loss({"name": "composite"}), ModelOutput(logits), y)
    only_main = build_loss({"name": "composite", "w_pose": 0, "w_consistency": 0})
    assert set(compute_loss(only_main, ModelOutput(logits), y).parts) == {"main"}


def test_compute_loss_plain():
    logits, y = torch.zeros(4, 3), torch.tensor([0, 1, 2, 0])
    res = compute_loss(build_loss({"name": "ce"}), ModelOutput(logits), y)
    assert res.parts["main"] == pytest.approx(np.log(3))
