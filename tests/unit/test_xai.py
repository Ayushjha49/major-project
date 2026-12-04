"""Explainability: token layout, Grad-CAM, rollout (vs a dense reference), gradient-weighted rollout,
integrated gradients (completeness, known ground truth), occlusion, sanity checks, permutation
importance, clip selection, rendering and privacy."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from triage.core.types import CLASS_NAMES, RED, ModelBatch, ModelOutput
from triage.experiments.explain import select_clips
from triage.models import build_model
from triage.xai import permutation_importance
from triage.xai.common import capture
from triage.xai.explainer import Explainer
from triage.xai.gradcam import GradCAM
from triage.xai.layout import timesformer_grid, tokens_to_grid
from triage.xai.pose_attribution import JointOcclusion, ModalityOcclusion, PoseIntegratedGradients
from triage.xai.render import obscure, overlay, render_sanity, render_sheet
from triage.xai.rollout import AttentionRollout, GradientWeightedRollout, propagate_cls, recording_attention
from triage.xai.sanity import planted_evidence, pointing_accuracy, randomization_test

TSF = {"name": "timesformer", "pretrained": None,
       "config": {"image_size": 32, "patch_size": 8, "num_frames": 2, "hidden_size": 32,
                  "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64}}  # fmt: skip


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _video_net(frames=2):
    cfg = dict(TSF, config=TSF["config"] | {"num_frames": frames})
    return build_model({"name": "video_net", "backbone": cfg})


def _fusion():
    return build_model(
        {"name": "fusion_net", "backbone": TSF, "pose_encoder": {"hidden_dim": 32, "out_dim": 16}}
    )


def _pose(rng, B=2, T=12):
    p = rng.normal(size=(B, T, 17, 3)).astype(np.float32)
    p[..., 2] = 0.9
    p[:, -2:] = 0.0  # zero padding at the end, as PoseModelInput produces
    return torch.from_numpy(p)


def _batch(rng, B=2, video=True, pose=True, frames=2):
    return ModelBatch(
        clip_ids=[f"c{i}" for i in range(B)],
        video=torch.from_numpy(rng.normal(size=(B, frames, 3, 32, 32)).astype(np.float32)) if video else None,
        pose=_pose(rng, B) if pose else None,
    )


# --- a model trained on planted evidence (ground truth for localisation) ---------------------------
@pytest.fixture(scope="module")
def planted():
    torch.manual_seed(0)
    gen = np.random.default_rng(0)  # module-scoped fixture: its own generator, not the global RNG
    model = _video_net()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(300):
        v, y, _ = planted_evidence(gen, 32)
        loss = nn.functional.cross_entropy(model(ModelBatch([""] * 32, video=v)).logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    v, y, cell = planted_evidence(gen, 64)
    pos = np.flatnonzero(y.numpy() == RED)
    batch = ModelBatch([str(i) for i in pos], video=v[pos])
    acc = (model(ModelBatch([""] * 64, video=v)).logits.argmax(1) == y).float().mean().item()
    return model, batch, cell[pos], acc


# --- token layout -----------------------------------------------------------------------------------
def test_token_layout_matches_timesformer():
    bb = _video_net(frames=4).video.eval()
    x = torch.zeros(1, 4, 3, 32, 32)
    x2 = x.clone()
    t, r, c = 2, 1, 3
    x2[0, t, :, r * 8 : r * 8 + 8, c * 8 : c * 8 + 8] = 1.0
    with torch.no_grad():
        diff = (bb.model.embeddings(x2) - bb.model.embeddings(x)).abs().sum(-1)
    grid = timesformer_grid(bb)
    p = r * grid.cols + c
    assert torch.nonzero(diff[0]).flatten().tolist() == [1 + p * grid.frames + t]  # patch-major, frame-minor
    g = tokens_to_grid(diff[..., None], grid)[0, ..., 0]
    assert torch.nonzero(g).tolist() == [[t, r, c]]


def test_last_block_output_tokens_get_no_gradient(rng):
    """Why Grad-CAM uses the INPUT of the last block: only CLS of its output reaches the head."""
    model = _video_net().eval()
    b = _batch(rng, pose=False)
    last = model.video.model.encoder.layer[-1]
    for inputs, zero in ((False, True), (True, False)):
        video = b.video.clone().requires_grad_(True)
        with capture(last, inputs=inputs) as st:
            out = model(ModelBatch(b.clip_ids, video=video))
            (g,) = torch.autograd.grad(out.logits[:, RED].sum(), st["act"])
        assert (g[:, 1:].abs().max().item() == 0) is zero


# --- maps -------------------------------------------------------------------------------------------
def test_explainer_on_fusion_model(rng):
    b = _batch(rng)
    exps = Explainer(_fusion(), temperature=2.0).explain(b)
    assert len(exps) == 2 and not exps[0].meta["skipped"]
    for e in exps:
        assert e.target == RED and np.isclose(e.probs.sum(), 1.0)
        assert e.meta["primary_video_method"] == "grad_rollout"
        assert set(e.video_maps) == {"gradcam", "grad_rollout", "rollout"}
        for name, m in e.video_maps.items():
            assert m.shape == (2, 32, 32) and m.dtype == np.float32 and m.min() >= 0 and m.max() <= 1
            share = e.frame_importance[name]
            assert share.shape == (2,) and (np.isclose(share.sum(), 1) or share.sum() == 0)
        assert e.pose_keypoint_attr.shape == (12, 17, 3)
        assert set(e.pose_joint_attr) == {"ig", "occlusion"} and set(e.modality) == {"video", "pose"}
        assert e.meta["pose_ig"]["completeness_gap"] < 0.02


def test_pointing_game_on_planted_evidence(planted):
    """Ground truth: the planted square decides the class. A localising method must point at it
    (chance = 1/16). Grad-CAM on tokens varies widely between seeds; scripts/check_xai_localisation.py
    measures all methods over several seeds (ADR-037)."""
    model, batch, cells, acc = planted
    assert acc > 0.95  # the model learned the task
    target = torch.full((len(batch),), RED)
    score = {}
    for name, method in (("gradcam", GradCAM()), ("grad_rollout", GradientWeightedRollout()),
                         ("rollout", AttentionRollout())):  # fmt: skip
        score[name] = pointing_accuracy([r["video_maps"][name] for r in method(model, batch, target)], cells)
    assert score["grad_rollout"] >= 0.9 and score["rollout"] >= 0.9, score
    assert score["gradcam"] > 4 / 16, score  # far above chance, but not reliable


def test_grad_rollout_is_class_specific_and_rollout_is_not(planted):
    model, batch, _, _ = planted
    red, green = torch.full((len(batch),), RED), torch.zeros(len(batch), dtype=torch.long)
    for method, same in ((GradientWeightedRollout(), False), (AttentionRollout(), True)):
        name = "grad_rollout" if isinstance(method, GradientWeightedRollout) else "rollout"
        a = np.stack([r["video_maps"][name] for r in method(model, batch, red)])
        b = np.stack([r["video_maps"][name] for r in method(model, batch, green)])
        assert np.allclose(a, b) is same


def test_recorded_attention_is_the_models_own(rng):
    bb = _video_net().video.eval()
    x = _batch(rng, pose=False).video
    with torch.no_grad():
        ref = bb.model(pixel_values=x, output_attentions=True)
        with recording_attention(bb) as store:
            out = bb.model(pixel_values=x)
        again = bb.model(pixel_values=x).last_hidden_state  # original forward restored
    assert torch.equal(out.last_hidden_state, ref.last_hidden_state) and torch.equal(
        again, ref.last_hidden_state
    )
    assert len(store) == 4  # 2 blocks × (temporal, spatial)
    for i, spatial in enumerate(ref.attentions):  # HF returns the spatial attention only
        assert torch.allclose(store[2 * i + 1], spatial)


def _dense_cls_row(layers, T, P, keep, mix):
    """Reference: build each step's (1 + P·T)² matrix explicitly and multiply."""
    n = 1 + P * T

    def tok(p, t):
        return 1 + p * T + t

    R = torch.eye(n, dtype=torch.float64)
    for t_att, s_att in layers:  # first block first
        Mt = torch.eye(n, dtype=torch.float64)
        Ms = torch.zeros(n, n, dtype=torch.float64)
        Ms[0, 0] = keep
        for p in range(P):
            for t in range(T):
                Mt[tok(p, t), tok(p, t)] = keep
                for u in range(T):
                    Mt[tok(p, t), tok(p, u)] += mix * t_att[p, t, u]
        for t in range(T):
            Ms[0, 0] += mix * s_att[t, 0, 0] / T
            for q in range(P):
                Ms[0, tok(q, t)] += mix * s_att[t, 0, 1 + q] / T
            for p in range(P):
                Ms[tok(p, t), tok(p, t)] += keep
                Ms[tok(p, t), 0] += mix * s_att[t, 1 + p, 0]
                for q in range(P):
                    Ms[tok(p, t), tok(q, t)] += mix * s_att[t, 1 + p, 1 + q]
        R = Ms @ Mt @ R
    return R[0]


@pytest.mark.parametrize(("keep", "mix"), [(0.5, 0.5), (1.0, 1.0)])
def test_propagation_matches_dense_matrix_product(rng, keep, mix):
    T, P, L = 3, 4, 3
    layers = []
    for _ in range(L):
        t_att = torch.from_numpy(rng.random((1, P, T, T))).softmax(-1)
        s_att = torch.from_numpy(rng.random((1, T, 1 + P, 1 + P))).softmax(-1)
        layers.append((t_att, s_att))
    r_pat, r_cls = propagate_cls(layers, keep, mix)
    ref = _dense_cls_row([(t[0], s[0]) for t, s in layers], T, P, keep, mix)
    assert torch.isclose(r_cls[0], ref[0])
    assert torch.allclose(r_pat[0].T.reshape(-1), ref[1:])  # token order: patch-major, frame-minor
    if keep == mix == 0.5:
        assert torch.isclose(r_pat.sum() + r_cls.sum(), torch.tensor(1.0, dtype=torch.float64))


# --- pose attribution -------------------------------------------------------------------------------
class Joint9Model(nn.Module):
    """RED logit depends only on the x of joint 9 (left wrist) and never on the video."""

    needs = {"pose", "video"}

    def forward(self, batch):
        x = batch.pose[:, :, 9, 0].mean(1)
        z = torch.stack([torch.zeros_like(x), torch.zeros_like(x), 3 * torch.tanh(x)], dim=1)
        return ModelOutput(logits=z)


def test_ig_and_occlusion_find_the_only_joint_that_matters(rng):
    b = _batch(rng)
    target = torch.full((2,), RED)
    model = Joint9Model()
    ig = PoseIntegratedGradients(steps=64)(model, b, target)
    occ = JointOcclusion()(model, b, target)
    for r, o in zip(ig, occ, strict=True):
        joints = r["pose_joint_attr"]["ig"]
        assert np.flatnonzero(np.abs(joints) > 1e-7).tolist() == [9]
        assert np.all(r["pose_keypoint_attr"][..., 2] == 0)  # confidences are not attributed
        assert r["meta"]["pose_ig"]["completeness_gap"] < 1e-3
        assert np.flatnonzero(o["pose_joint_attr"]["occlusion"]).tolist() == [9]
    mod = ModalityOcclusion()(model, b, target)
    assert all(m["modality"]["video"] == 0 for m in mod)


@pytest.mark.parametrize("temporal", ["pool", "gru"])
def test_ig_completeness_on_pose_net(rng, temporal):
    model = build_model({"name": "pose_net", "pose_encoder": {"hidden_dim": 32, "out_dim": 16,
                                                              "temporal": temporal}}).eval()  # fmt: skip
    res = PoseIntegratedGradients(steps=64)(model, _batch(rng, video=False), torch.full((2,), RED))
    for r in res:
        m = r["meta"]["pose_ig"]
        assert m["completeness_gap"] < 0.02, m
        assert np.isclose(r["pose_frame_attr"].sum(), r["pose_joint_attr"]["ig"].sum(), atol=1e-5)


def test_explainer_skips_targets_and_refuses(rng):
    pose_net = build_model({"name": "pose_net", "pose_encoder": {"hidden_dim": 32, "out_dim": 16}})
    ex = Explainer(pose_net, target="predicted")
    assert set(ex.skipped) == {"gradcam", "grad_rollout", "rollout", "modality_occlusion"}
    b = _batch(rng, video=False)
    e = ex.explain(b)
    assert [x.target for x in e] == [int(np.argmax(x.probs)) for x in e]
    assert e[0].meta["skipped"]["rollout"] and not e[0].video_maps
    assert "gradcam" not in Explainer(_fusion(), {"gradcam": False, "rollout": {}}).methods
    with pytest.raises(KeyError, match="xai method"):
        Explainer(_fusion(), {"lime": {}})
    with pytest.raises(TypeError, match="permutation_importance"):
        Explainer(build_model({"name": "pose_logreg"}))


def test_gradcam_on_3d_cnn(rng):
    backbone = {"name": "video_cnn", "arch": "r3d_18", "pretrained": False, "num_frames": 4}
    model = build_model({"name": "video_net", "backbone": backbone}).eval()
    ex = Explainer(model)
    assert "rollout" in ex.skipped and "gradcam" in ex.methods
    e = ex.explain(_batch(rng, B=1, pose=False, frames=4))[0]
    assert e.video_maps["gradcam"].shape == (4, 32, 32)


# --- sanity check -----------------------------------------------------------------------------------
def test_randomisation_sanity_check(planted):
    model, batch, _, _ = planted
    sub = ModelBatch(batch.clip_ids[:4], video=batch.video[:4])

    def maps_fn(m, b):
        res = Explainer(m, {"gradcam": {}, "grad_rollout": {}, "rollout": {}}).explain(b)
        return {k: np.stack([e.video_maps[k] for e in res]) for k in ("gradcam", "grad_rollout", "rollout")}

    df = randomization_test(model, sub, maps_fn)
    mean = df.groupby(["method", "stage"])["spearman"].mean()
    stages = list(dict.fromkeys(df["stage"]))
    assert mean["rollout", "head"] == pytest.approx(1.0)  # rollout never looks at the head
    assert mean["rollout", stages[-1]] < 0.9
    for m in ("gradcam", "grad_rollout"):  # class-specific maps must follow the model
        assert mean[m, stages[-1]] < 0.5, mean


# --- classical, selection, rendering --------------------------------------------------------------
def test_permutation_importance_finds_the_signal(rng):
    X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300), "c": rng.normal(size=300)})
    y = np.where(X["a"] > 0.8, RED, np.where(X["a"] > -0.3, 1, 0))

    def predict(df):
        a = df["a"].to_numpy()
        z = np.stack([-a, 0 * a, 2 * a], 1)
        return np.exp(z) / np.exp(z).sum(1, keepdims=True)

    t = permutation_importance(predict, X, y, rng, n_repeats=5)
    assert t["feature"].iloc[0] == "a" and t["importance"].iloc[0] > 0.2
    assert (t.set_index("feature").loc[["b", "c"], "importance"] == 0).all()
    with pytest.raises(ValueError, match="metric"):
        permutation_importance(predict, X, y, rng, metric="accuracy")


def test_select_clips():
    df = pd.DataFrame({"clip_id": list("abcdefg"),
                       "label": ["RED", "RED", "RED", "GREEN", "YELLOW", "GREEN", "GREEN"]})  # fmt: skip
    p = np.array([0.05, 0.9, 0.6, 0.7, 0.2, 0.1, 0.4])
    auto = select_clips(df, p, tau=0.5, n=5)
    assert auto["clip_id"].tolist() == ["a", "d", "b", "c", "g"]
    assert auto["reason"].tolist() == ["missed_red", "false_alert", "top_red", "top_red", "highest p_RED"]
    assert select_clips(df, p, 0.5, "false_alert", 3)["clip_id"].tolist() == ["d"]
    assert len(select_clips(df, p, 0.5, "random", 3)) == 3
    with pytest.raises(ValueError, match="mode"):
        select_clips(df, p, 0.5, "worst")


def test_render_and_privacy(rng, tmp_path):
    e = Explainer(_fusion()).explain(_batch(rng, B=1))[0]
    frames = rng.integers(0, 255, size=(2, 32, 32, 3), dtype=np.uint8)
    for show in (True, False):
        path = render_sheet(e, frames, tmp_path / f"s{show}.png", watermark="W", label="RED", tau=0.3,
                            show_frames=show)  # fmt: skip
        assert path.stat().st_size > 10_000
    hidden = obscure(frames)
    assert hidden.shape == frames.shape and np.abs(hidden.astype(int) - frames).mean() > 10
    with pytest.raises(ValueError, match="differ"):
        overlay(frames[0], np.zeros((8, 8)))
    df = pd.DataFrame({"stage": ["head", "head"], "method": ["gradcam", "rollout"], "spearman": [0.1, 1.0]})
    assert render_sanity(df, tmp_path / "sanity.png", None).is_file()
    assert CLASS_NAMES[e.target] == "RED"


def test_xai_package_import_is_torch_free():
    code = "import sys, triage.xai, triage.core.types; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
