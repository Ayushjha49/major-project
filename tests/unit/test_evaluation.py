import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import confusion_matrix as sk_cm

from triage.evaluation.bootstrap import bootstrap_ci, flatten, wilson_ci
from triage.evaluation.calibration_metrics import calibration_report
from triage.evaluation.clinical import (
    alert_burden,
    net_benefit,
    sensitivity_at_alert_rate,
    triage_error_rates,
)
from triage.evaluation.compare import delong_ci, delong_test, paired_bootstrap_diff
from triage.evaluation.metrics import (
    binary_at_threshold,
    check_inputs,
    classification_summary,
    confusion_matrix,
    discrimination,
    per_class_stats,
    predict_labels,
    sensitivity_at_specificity,
    specificity_at_sensitivity,
    threshold_for_sensitivity,
)
from triage.evaluation.report import (
    WATERMARK,
    EvalConfig,
    ProvenanceError,
    compare_models,
    evaluate,
    write_report,
)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@pytest.fixture
def data(rng):
    n = 600
    y = rng.choice(3, n, p=[0.6, 0.3, 0.1])
    logits = rng.normal(0, 1, (n, 3))
    logits[np.arange(n), y] += 1.5  # informative but imperfect
    return y, softmax(logits)


# ------------------------------------------------------------------ input checks
def test_check_inputs_rejects_bad():
    with pytest.raises(ValueError, match="shape"):
        check_inputs([0, 1], np.ones((2, 2)) / 2)
    with pytest.raises(ValueError, match="sum to 1"):
        check_inputs([0, 1], np.ones((2, 3)))
    with pytest.raises(ValueError, match="invalid class"):
        check_inputs([0, 3], np.ones((2, 3)) / 3)


# ------------------------------------------------------------------ agreement with sklearn
def test_metrics_match_sklearn(data):
    y, p = data
    yhat = p.argmax(1)
    cm = confusion_matrix(y, yhat)
    assert np.array_equal(cm, sk_cm(y, yhat, labels=[0, 1, 2]))
    st = per_class_stats(cm)
    for k, name in enumerate(("GREEN", "YELLOW", "RED")):
        assert st[name]["sensitivity"] == pytest.approx(recall_score(y == k, yhat == k))
        assert st[name]["ppv"] == pytest.approx(precision_score(y == k, yhat == k))
        assert st[name]["specificity"] == pytest.approx(recall_score(y != k, yhat != k))
    cs = classification_summary(y, yhat)
    assert cs["macro_f1"] == pytest.approx(f1_score(y, yhat, average="macro"))
    assert cs["weighted_f1"] == pytest.approx(f1_score(y, yhat, average="weighted"))
    assert cs["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, yhat))
    d = discrimination(y, p)
    assert d["macro_auc"] == pytest.approx(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    assert d["red_auc"] == pytest.approx(roc_auc_score(y == 2, p[:, 2]))
    cal = calibration_report(y, p)
    assert cal["nll"] == pytest.approx(log_loss(y, p), rel=1e-6)
    onehot = np.eye(3)[y]
    assert cal["brier"] == pytest.approx(sum(brier_score_loss(onehot[:, k], p[:, k]) for k in range(3)))


# ------------------------------------------------------------------ reference predictors
def test_perfect_random_inverted(rng):
    y = np.repeat([0, 1, 2], 100)
    perfect = np.eye(3)[y] * 0.98 + 0.01 / 1
    perfect /= perfect.sum(1, keepdims=True)
    d = discrimination(y, perfect)
    assert d["macro_auc"] == pytest.approx(1.0)
    assert classification_summary(y, perfect.argmax(1))["quadratic_kappa"] == pytest.approx(1.0)
    rand = softmax(rng.normal(0, 1, (300, 3)))
    assert abs(discrimination(y, rand)["macro_auc"] - 0.5) < 0.08
    inverted = (1 - perfect) / 2
    assert discrimination(y, inverted)["macro_auc"] == pytest.approx(0.0)


def test_auc_nan_when_class_absent():
    y = np.array([0, 0, 1, 1])
    p = np.full((4, 3), 1 / 3)
    d = discrimination(y, p)
    assert np.isnan(d["auc"]["RED"]) and d["n_classes_in_macro"] == 2


# ------------------------------------------------------------------ decision rule & thresholds
def test_predict_labels_threshold_rule():
    p = np.array([[0.6, 0.1, 0.3], [0.2, 0.5, 0.3], [0.5, 0.45, 0.05]])
    assert predict_labels(p).tolist() == [0, 1, 0]
    assert predict_labels(p, tau_red=0.25).tolist() == [2, 2, 0]


def test_threshold_for_sensitivity_hits_target(data):
    y, p = data
    for target in (0.5, 0.85, 0.95, 1.0):
        tau = threshold_for_sensitivity(y == 2, p[:, 2], target)
        assert binary_at_threshold(y == 2, p[:, 2], tau)["sensitivity"] >= target - 1e-12
    with pytest.raises(ValueError):
        threshold_for_sensitivity(np.zeros(5, bool), np.ones(5), 0.9)


def test_operating_points_consistent(data):
    y, p = data
    s = sensitivity_at_specificity(y == 2, p[:, 2], 0.8)
    sp = specificity_at_sensitivity(y == 2, p[:, 2], s)
    assert sp >= 0.8 - 1e-9


def test_triage_error_rates():
    y = np.array([2, 2, 1, 0, 0])
    yhat = np.array([2, 0, 2, 0, 1])
    r = triage_error_rates(y, yhat)
    assert r["under_triage_rate"] == pytest.approx(1 / 5)
    assert r["over_triage_rate"] == pytest.approx(2 / 5)
    assert r["critical_under_triage_rate"] == pytest.approx(0.5)
    assert r["red_as_green_rate"] == pytest.approx(0.5)


# ------------------------------------------------------------------ calibration
def test_ece_small_when_calibrated_large_when_overconfident(rng):
    n = 20000
    p = softmax(rng.normal(0, 1.2, (n, 3)))
    y = np.array([rng.choice(3, p=row) for row in p])  # labels drawn from p → calibrated
    assert calibration_report(y, p)["ece"] < 0.02
    over = softmax(np.log(p) * 4)
    assert calibration_report(y, over)["ece"] > 0.1


# ------------------------------------------------------------------ CIs and comparison
def test_wilson_known_value():
    lo, hi = wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert all(np.isnan(wilson_ci(0, 0)))


def test_flatten():
    assert flatten({"a": 1, "b": {"c": 2.0, "d": "x"}, "e": True}) == {"a": 1.0, "b.c": 2.0}


def test_bootstrap_patient_level_wider_than_clip_level(rng):
    # 50 patients x 10 identical clips: clip-level bootstrap pretends n=500
    n_pat = 50
    y_pat = rng.choice(3, n_pat)
    lp = rng.normal(0, 1, (n_pat, 3))
    lp[np.arange(n_pat), y_pat] += 1.0
    y = np.repeat(y_pat, 10)
    p = np.repeat(softmax(lp), 10, axis=0)
    groups = np.repeat(np.arange(n_pat), 10)

    def fn(a, b):
        return {"auc": discrimination(a, b)["macro_auc"]}

    pat = bootstrap_ci(fn, y, p, groups, n_boot=300)["auc"]
    clip = bootstrap_ci(fn, y, p, None, n_boot=300)["auc"]
    assert (pat["hi"] - pat["lo"]) > 2 * (clip["hi"] - clip["lo"])
    assert pat["lo"] <= pat["point"] <= pat["hi"]


def test_delong(data, rng):
    y, p = data
    yb = y == 2
    ci = delong_ci(yb, p[:, 2])
    assert ci["auc"] == pytest.approx(roc_auc_score(yb, p[:, 2]))
    assert ci["lo"] < ci["auc"] < ci["hi"]
    same = delong_test(yb, p[:, 2], p[:, 2])
    assert same["p_value"] == pytest.approx(1.0)
    noise = rng.random(len(y))
    diff = delong_test(yb, p[:, 2], noise)
    assert diff["p_value"] < 0.01 and diff["diff"] > 0


def test_delong_se_matches_bootstrap(data):
    y, p = data
    yb = y == 2
    se = delong_ci(yb, p[:, 2])["se"]

    def fn(a, b):
        return {"auc": roc_auc_score(a == 2, b[:, 2])}

    b = bootstrap_ci(fn, y, p, n_boot=600, seed=1)["auc"]
    boot_se = (b["hi"] - b["lo"]) / (2 * 1.96)
    assert boot_se == pytest.approx(se, rel=0.3)


def test_paired_bootstrap_diff(data, rng):
    y, p = data
    bad = softmax(rng.normal(0, 1, p.shape))

    def fn(a, b):
        return {"m": discrimination(a, b)["macro_auc"]}

    r = paired_bootstrap_diff(fn, "m", y, p, bad, n_boot=200)
    assert r["diff"] > 0 and r["lo"] > 0 and r["p_value"] < 0.05


# ------------------------------------------------------------------ clinical utility
def test_net_benefit_formula():
    y = np.array([1, 0, 0, 0], bool)
    s = np.array([0.9, 0.6, 0.1, 0.1])
    df = net_benefit(y, s, np.array([0.5]))
    assert df.model[0] == pytest.approx(1 / 4 - 1 / 4 * 1.0)
    assert df.treat_all[0] == pytest.approx(0.25 - 0.75)


def test_alert_burden_and_rate():
    ts = pd.Series(pd.date_range("2026-01-01", periods=5, freq="h"))
    b = alert_burden(np.array([1, 0, 1, 0, 0], bool), ts)
    assert b["alerts_per_hour"] == pytest.approx(0.5)
    r = sensitivity_at_alert_rate(np.array([1, 0, 0, 0], bool), np.array([0.9, 0.5, 0.2, 0.1]), 0.25)
    assert r["sensitivity"] == 1.0 and r["alert_rate"] == 0.25


# ------------------------------------------------------------------ end-to-end report
def _meta(y, rng, source="synthetic"):
    n = len(y)
    pid = [f"P{i // 2}" for i in range(n)]  # 2 clips per patient
    return pd.DataFrame(
        {
            "clip_id": [f"c{i}" for i in range(n)],
            "patient_id": pid,
            "source": source,
            "age": rng.integers(18, 90, n),
            "sex": rng.choice(["M", "F"], n),
            "arrival_ts": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 60 * 24 * 30, n), "m"),
            "camera": rng.choice(["entry", "overhead"], n),
            "activity_tag": rng.choice(["walking", "lying"], n),
            "nurse_triage": [["GREEN", "YELLOW", "RED"][v] if rng.random() < 0.6 else "GREEN" for v in y],
        }
    )


def test_full_report(tmp_path, data, rng):
    y, p = data
    meta = _meta(y, rng)
    cfg = EvalConfig(tau_red=0.3, n_bootstrap=100)
    res = evaluate(
        y,
        p,
        meta,
        cfg,
        model_name="test",
        probs_uncalibrated=softmax(np.log(p) * 2),
        dataset_red_patients=120,
    )
    m = res.metrics
    assert m["provenance"]["watermark"] == WATERMARK
    assert m["sufficiency_gate"]["tier"].startswith("insufficient")
    assert set(m["targets"]) == {"macro_auc", "red_sensitivity", "ece"}
    assert "nurse_vs_model" in res.tables and "subgroups" in res.tables
    paths = write_report(res, tmp_path)
    for k in ("metrics", "report_md", "report_html", "fig_roc", "fig_confusion", "fig_reliability"):
        assert paths[k].is_file(), k
    js = json.loads(paths["metrics"].read_text())
    assert js["metrics"]["n_clips"] == len(y)
    md = paths["report_md"].read_text()
    assert WATERMARK in md and "Missed RED" in md
    assert "data:image/png;base64" in paths["report_html"].read_text()


def test_provenance_guard(data, rng):
    y, p = data
    with pytest.raises(ProvenanceError):
        evaluate(y, p, _meta(y, rng, "mock_ed"), EvalConfig(n_bootstrap=20, make_plots=False), research=True)
    res = evaluate(y, p, _meta(y, rng, "pahs"), EvalConfig(n_bootstrap=20), research=True)
    assert res.provenance["watermark"] is None and res.provenance["is_research"]
    mixed = _meta(y, rng, "pahs")
    mixed.loc[0, "source"] = "synthetic"
    assert evaluate(y, p, mixed, EvalConfig(n_bootstrap=20)).provenance["watermark"] == WATERMARK


def test_compare_models(data, rng):
    y, p = data
    worse = softmax(np.log(p) * 0.3 + rng.normal(0, 1, p.shape))
    tab = compare_models(y, {"ours": p, "baseline": worse}, _meta(y, rng), cfg=EvalConfig(n_bootstrap=50))
    assert tab.iloc[0]["model"] == "ours"
    assert tab.loc[tab.model == "baseline", "delong_p_vs_ref"].iloc[0] < 0.05
    assert tab["cohort"].str.startswith("literature").sum() == 3
    lit = tab[tab["cohort"].str.startswith("literature")]
    assert lit["macro_auc"].isna().all()  # literature never sits in the same-cohort metric column
    assert lit["source"].notna().all()
    assert (lit["source"] == "doi:10.1038/s41746-024-01375-3").sum() == 2
    assert "not a nurse benchmark" in lit.loc[lit.model.str.startswith("Nurse"), "cohort"].iloc[0]


def test_compare_models_uses_each_models_own_tau(data, rng):
    y, p = data
    meta = _meta(y, rng)
    low = compare_models(
        y, {"a": p, "b": p}, meta, cfg=EvalConfig(n_bootstrap=50), taus={"a": 0.01, "b": 0.99}
    )
    a, b = (low.loc[low.model == m].iloc[0] for m in ("a", "b"))
    assert a["tau_red"] == 0.01 and b["tau_red"] == 0.99
    assert a["red_sensitivity"] >= b["red_sensitivity"] and a["red_auc"] == b["red_auc"]
    assert a["red_sensitivity"] == pytest.approx(1.0)  # a τ near 0 alerts on every RED clip


def test_red_sensitivity_target_not_met_on_three_red_patients(rng):
    """3/3 RED detected: the bootstrap CI collapses to [1, 1]; Wilson keeps it honest."""
    y = np.array([0] * 30 + [1] * 10 + [2] * 3)
    p = np.tile([0.6, 0.3, 0.1], (len(y), 1))
    p[y == 2] = [0.1, 0.2, 0.7]
    res = evaluate(y, p, _meta(y, rng), EvalConfig(tau_red=0.5, n_bootstrap=200, make_plots=False))
    t = res.metrics["targets"]["red_sensitivity"]
    assert res.metrics["bootstrap_ci"]["red_sensitivity"]["lo"] == 1.0  # the degenerate bootstrap
    assert t["point"] == 1.0 and t["lo"] < 0.6 and t["ci_method"].startswith("wider")
    assert t["status"] == "point estimate only (CI crosses target)"
