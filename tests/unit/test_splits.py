import numpy as np
import pandas as pd
import pytest

from triage.data.splits import (
    check_leakage,
    group_kfold,
    make_split,
    split_summary,
    stratified_group_split,
    temporal_split,
)


@pytest.fixture
def df(rng) -> pd.DataFrame:
    rows = []
    for p in range(400):
        lab = rng.choice(["GREEN", "YELLOW", "RED"], p=[0.7, 0.25, 0.05])
        ts = pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=int(rng.integers(0, 90 * 24 * 60)))
        for c in range(int(rng.integers(1, 4))):  # several clips per patient
            rows.append({"clip_id": f"{p}_{c}", "patient_id": f"P{p}", "label": lab,
                         "arrival_ts": ts + pd.Timedelta(minutes=5 * c)})  # fmt: skip
    return pd.DataFrame(rows)


def test_stratified_group_split_no_leakage_and_red_everywhere(df):
    out = stratified_group_split(df, seed=1)
    assert check_leakage(out) == []
    pt = out.drop_duplicates("patient_id")
    for s in ("train", "val", "test"):
        assert (pt[pt.split == s].label == "RED").sum() >= 1
    frac = pt.split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.05


def test_stratified_split_is_deterministic(df):
    a = stratified_group_split(df, seed=3)["split"]
    b = stratified_group_split(df, seed=3)["split"]
    c = stratified_group_split(df, seed=4)["split"]
    assert a.equals(b) and not a.equals(c)


def test_temporal_split_ordering(df):
    out = temporal_split(df)
    assert check_leakage(out, temporal=True) == []
    r = out.groupby("split")["arrival_ts"].agg(["min", "max"])
    assert r.loc["train", "max"] <= r.loc["val", "min"] <= r.loc["val", "max"] <= r.loc["test", "min"]


def test_temporal_requires_timestamps(df):
    with pytest.raises(ValueError):
        temporal_split(df.drop(columns="arrival_ts"))


def test_leakage_detector_flags_problems(df):
    out = stratified_group_split(df)
    pid = out.patient_id.iloc[0]
    idx = out.index[out.patient_id == pid]
    if len(idx) == 1:
        out = pd.concat([out, out.loc[idx].assign(clip_id="dup")], ignore_index=True)
        idx = out.index[out.patient_id == pid]
    out.loc[idx[-1], "split"] = "test" if out.loc[idx[0], "split"] != "test" else "train"
    assert any("more than one split" in p for p in check_leakage(out))


def test_group_kfold_partitions_patients(df):
    seen = np.zeros(len(df), int)
    for tr, te in group_kfold(df, k=5):
        assert set(df.patient_id.iloc[tr]).isdisjoint(df.patient_id.iloc[te])
        seen[te] += 1
    assert (seen == 1).all()


def test_bad_fracs_and_strategy(df):
    with pytest.raises(ValueError):
        stratified_group_split(df, fracs=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        make_split(df, "random")
    with pytest.raises(ValueError):
        make_split(df, "predefined")


def test_split_summary(df):
    s = split_summary(stratified_group_split(df))
    assert s.loc["All", "All"] == df.patient_id.nunique()
