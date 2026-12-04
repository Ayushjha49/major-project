import logging

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from triage.models import build_model
from triage.pose.features import CLIP_FEATURE_NAMES, feature_table


def _features(rng, n=120):
    y = rng.choice(3, size=n, p=[0.6, 0.3, 0.1])
    X = pd.DataFrame(rng.normal(size=(n, len(CLIP_FEATURE_NAMES))), columns=list(CLIP_FEATURE_NAMES))
    X["trunk_angle_mean"] += 2.0 * y  # signal: sicker patients lean more
    X["speed"] -= 1.0 * y
    X.loc[rng.random(n) < 0.2, "cadence_hz"] = np.nan  # e.g. ankles not visible
    X["arm_swing"] = np.nan  # a feature that is never computable
    return X, y


@pytest.mark.parametrize("name", ["prevalence", "pose_logreg", "pose_gbm"])
def test_classical_output_contract(rng, name):
    X, y = _features(rng)
    m = build_model({"name": name}).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(X), 3) and np.allclose(p.sum(1), 1) and (p >= 0).all()
    p2 = build_model({"name": name}).fit(X, y).predict_proba(X)
    assert np.allclose(p, p2)  # deterministic with a fixed seed
    assert m.describe()["name"] == name


def test_prevalence_is_the_auc_floor(rng):
    X, y = _features(rng)
    p = build_model({"name": "prevalence"}).fit(X, y).predict_proba(X)
    assert np.allclose(p[0], np.bincount(y, minlength=3) / len(y))
    assert roc_auc_score(y == 2, p[:, 2]) == 0.5


@pytest.mark.parametrize("name", ["pose_logreg", "pose_gbm"])
def test_classical_models_learn_a_planted_signal(rng, name):
    X, y = _features(rng, n=300)
    p = build_model({"name": name}).fit(X[:200], y[:200]).predict_proba(X[200:])
    assert roc_auc_score(y[200:] == 2, p[:, 2]) > 0.8  # pipeline check on planted data, not a result


@pytest.mark.parametrize("name", ["pose_logreg", "pose_gbm"])
def test_absent_class_keeps_three_columns(rng, caplog, name):
    X, y = _features(rng)
    keep = y != 2  # no RED in this training fold
    with caplog.at_level(logging.WARNING):
        p = build_model({"name": name}).fit(X[keep], y[keep]).predict_proba(X)
    assert p.shape == (len(X), 3) and (p[:, 2] == 0).all() and np.allclose(p.sum(1), 1)
    assert "RED" in caplog.text


def test_logreg_coefficients_and_input_checks(rng):
    X, y = _features(rng)
    m = build_model({"name": "pose_logreg"}).fit(X, y)
    coef = m.coefficients()
    assert list(coef.index) == ["GREEN", "YELLOW", "RED"]
    assert coef.loc["RED", "trunk_angle_mean"] > coef.loc["GREEN", "trunk_angle_mean"]
    assert "missingindicator_cadence_hz" in coef.columns
    with pytest.raises(TypeError):
        m.predict_proba(X.to_numpy())
    with pytest.raises(KeyError):
        m.predict_proba(X.drop(columns=["speed"]))


def test_feature_table_from_synthetic_pose_files(tmp_path):
    from triage.data.sources.synthetic import SyntheticConfig, generate

    df = generate(
        SyntheticConfig(num_patients=6, duration_s=2, fps=15, frame_size=(90, 160), seed=1), tmp_path
    )
    with pytest.raises(ValueError, match="frame size"):
        feature_table(df, tmp_path)
    X = feature_table(df, tmp_path, frame_hw=(90, 160))
    assert list(X.columns) == list(CLIP_FEATURE_NAMES) and len(X) == len(df)
    assert X["detected_frac"].between(0, 1).all() and X["trunk_angle_mean"].notna().all()
