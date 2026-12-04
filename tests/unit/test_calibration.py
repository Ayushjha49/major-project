import numpy as np
import pytest

from triage.calibration import (
    CalibrationResult,
    SplitError,
    apply_temperature,
    choose_red_threshold,
    fit_calibration,
    fit_temperature,
    softmax,
)
from triage.calibration.temperature import nll


def _sample(rng, logits, T):
    p = softmax(logits / T)
    return np.array([rng.choice(3, p=row) for row in p])


def test_softmax_is_stable():
    p = softmax(np.array([[1000.0, 0.0, -1000.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(1), 1) and np.isfinite(p).all()
    assert np.allclose(p[1], 1 / 3)


@pytest.mark.parametrize("T_true", [0.5, 2.0])
def test_fit_temperature_recovers_known_temperature(rng, T_true):
    z = rng.normal(size=(20000, 3)) * 3
    y = _sample(rng, z, T_true)  # labels drawn from softmax(z / T_true): the right answer is T_true
    res = fit_temperature(z, y)
    assert res.temperature == pytest.approx(T_true, rel=0.05)
    assert res.nll_after <= res.nll_before and not res.degenerate
    assert (apply_temperature(z, res.temperature).argmax(1) == z.argmax(1)).all()  # ranking per clip kept


def test_temperature_flags_degenerate_logits():
    y = np.array([0, 1, 2] * 10)
    separated = fit_temperature(np.eye(3)[y] * 8.0, y)  # all correct: NLL keeps falling as T → 0
    assert separated.degenerate and separated.temperature < 1
    certain = fit_temperature(np.eye(3)[y] * 50.0, y)  # NLL already 0 in float64
    assert certain.degenerate and certain.temperature == 1.0
    with pytest.raises(ValueError):
        fit_temperature(np.full((3, 3), np.nan), np.array([0, 1, 2]))


def test_choose_red_threshold_meets_target_with_largest_tau(rng):
    n = 400
    y = rng.choice(3, size=n, p=[0.6, 0.3, 0.1])
    p_red = np.clip(0.15 + 0.5 * (y == 2) + rng.normal(0, 0.15, n), 0.001, 0.98)
    rest = (1 - p_red)[:, None] * np.array([0.6, 0.4])
    probs = np.column_stack([rest, p_red])
    res = choose_red_threshold(y, probs, 0.85)
    red_scores = p_red[y == 2]
    assert res.val_sensitivity >= 0.85
    above = red_scores[red_scores > res.tau]
    if len(above):  # any higher threshold among the RED scores would miss the target
        assert (red_scores >= above.min()).mean() < 0.85
    assert res.n_red == int((y == 2).sum()) and res.stable == (res.n_red >= 20)
    lo, hi = res.val_sensitivity_ci
    assert lo <= res.val_sensitivity <= hi
    assert res.val_alert_rate == pytest.approx((p_red >= res.tau).mean())


def test_threshold_unstable_with_few_red_and_refused_without_red():
    y = np.array([0, 0, 1, 1, 2, 2, 2])
    probs = softmax(np.eye(3)[y] * 2)
    assert not choose_red_threshold(y, probs, 0.85).stable
    with pytest.raises(ValueError, match="no RED"):
        choose_red_threshold(np.array([0, 1, 1]), softmax(np.zeros((3, 3))))


def _overconfident(rng, n=3000):
    z = rng.normal(size=(n, 3)) * 2
    y = _sample(rng, z, 1.0)
    return z * 3, y  # model is 3x too confident


def test_fit_calibration_val_only_and_improves_ece(rng, tmp_path):
    z, y = _overconfident(rng)
    with pytest.raises(SplitError):
        fit_calibration(z, y, ["val"] * (len(y) - 1) + ["test"])
    with pytest.raises(SplitError):
        fit_calibration(z, y, ["train"] * len(y))
    cal = fit_calibration(z, y, ["val"] * len(y), sources=["synthetic"] * len(y))
    assert cal.temperature == pytest.approx(3.0, rel=0.1)
    assert cal.ece_after < cal.ece_before
    assert nll(z, y, cal.temperature) < nll(z, y, 1.0)
    path = cal.save(tmp_path / "calibration.json")
    back = CalibrationResult.load(path)
    assert back.to_dict() == cal.to_dict() and back.to_dict()["fitted_on"] == "val"
    assert np.allclose(back.calibrated_probs(z), apply_temperature(z, cal.temperature))
    assert back.sources == ["synthetic"]
