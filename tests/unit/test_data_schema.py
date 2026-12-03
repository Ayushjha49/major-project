import pandas as pd
import pytest

from triage.data.labels import apply_label_map, map_outcome
from triage.data.schema import (
    ManifestError,
    normalise_manifest,
    read_manifest,
    validate_manifest,
    write_manifest,
)


def good_manifest() -> pd.DataFrame:
    return normalise_manifest(
        pd.DataFrame(
            {
                "clip_id": ["a", "b", "c", "d"],
                "patient_id": ["p1", "p1", "p2", "p3"],
                "source": ["synthetic"] * 4,
                "video_path": ["a.npy", "b.npy", "c.npy", "d.npy"],
                "label": ["red", "RED", "green", "Yellow"],
                "t_start": [0, 5, 0, 0],
                "t_end": [5, 10, 5, 5],
                "age": [40, 40, 30, 70],
            }
        )
    )


def test_good_manifest_passes_and_is_canonicalised():
    df = good_manifest()
    rep = validate_manifest(df)
    assert rep.ok, str(rep)
    assert set(df["label"]) == {"RED", "GREEN", "YELLOW"}
    assert "split" in df.columns  # optional columns added


@pytest.mark.parametrize(
    "mutate,msg",
    [
        (lambda d: d.drop(columns="patient_id"), "missing required"),
        (lambda d: d.assign(clip_id=["a", "a", "c", "d"]), "duplicate clip_id"),
        (lambda d: d.assign(label=["RED", "BLUE", "GREEN", "RED"]), "invalid values"),
        (lambda d: d.assign(source=["synthetic", "synthetic", "nowhere", "pahs"]), "invalid values"),
        (lambda d: d.assign(label=["RED", "GREEN", "GREEN", "RED"]), "conflicting labels"),
        (lambda d: d.assign(t_end=[1, 1, 5, 5]), "t_end <= t_start"),
        (lambda d: d.assign(age=[40, 40, 150, 3]), "implausible age"),
        (lambda d: d.assign(split=["train", "test", "val", "val"]), "leakage"),
        (lambda d: d.assign(source=["synthetic", "pahs", "pahs", "pahs"]), "several sources"),
        (lambda d: d.iloc[0:0], "empty"),
    ],
)
def test_validation_catches_bad_rows(mutate, msg):
    rep = validate_manifest(normalise_manifest(mutate(good_manifest())))
    assert not rep.ok
    assert any(msg in e for e in rep.errors), rep.errors


def test_warnings_for_minors_and_missing_class():
    df = good_manifest().assign(age=[10, 10, 30, 30], label=["RED", "RED", "GREEN", "GREEN"])
    rep = validate_manifest(normalise_manifest(df))
    assert rep.ok
    assert any("age < 18" in w for w in rep.warnings)
    assert any("YELLOW" in w for w in rep.warnings)


def test_require_labels():
    df = good_manifest()
    df.loc[3, "label"] = pd.NA
    assert validate_manifest(df).ok
    assert not validate_manifest(df, require_labels=True).ok


def test_roundtrip_csv_and_parquet(tmp_path):
    df = good_manifest()
    for name in ("m.csv", "m.parquet"):
        try:
            write_manifest(df, tmp_path / name)
        except ImportError:  # parquet engine optional
            continue
        back = read_manifest(tmp_path / name)
        assert back["clip_id"].tolist() == df["clip_id"].tolist()


def test_write_rejects_invalid(tmp_path):
    with pytest.raises(ManifestError):
        write_manifest(good_manifest().assign(clip_id=["a"] * 4), tmp_path / "x.csv")


def test_label_mapping():
    assert map_outcome("ICU") == "RED"
    assert map_outcome(" Ward ") == "YELLOW"
    assert map_outcome("unknown") is None
    assert map_outcome(None) is None
    assert map_outcome("lama", {"lama": "yellow"}) == "YELLOW"
    with pytest.raises(ValueError):
        map_outcome("x", {"x": "PURPLE"})
    df = pd.DataFrame({"outcome_raw": ["icu", "discharge", "referred", None]})
    out, unmapped = apply_label_map(df)
    assert out["label"].tolist()[:2] == ["RED", "GREEN"]
    assert unmapped == ["referred"]
