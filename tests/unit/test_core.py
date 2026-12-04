from pathlib import Path

import numpy as np
import pytest

from triage.core.config import config_hash, load_config
from triage.core.paths import data_dir, new_run_dir
from triage.core.registry import Registry
from triage.core.seed import seed_everything
from triage.core.types import CLASS_NAMES, DataSource, Prediction, TriageClass


# ---------- types ----------
def test_class_order_is_ascending_severity():
    assert CLASS_NAMES == ("GREEN", "YELLOW", "RED")
    assert TriageClass.GREEN < TriageClass.YELLOW < TriageClass.RED


@pytest.mark.parametrize("name,expected", [("red", 2), (" Yellow ", 1), ("GRN", 0), ("Y", 1)])
def test_class_from_name(name, expected):
    assert TriageClass.from_name(name) == expected


def test_class_from_bad_name():
    with pytest.raises(ValueError):
        TriageClass.from_name("BLUE")


def test_only_pahs_is_research():
    assert [s for s in DataSource if s.is_research] == [DataSource.PAHS]


def test_prediction_properties():
    p = Prediction("c1", np.array([0.1, 0.2, 0.7]), np.array([0.2, 0.3, 0.5]), True, 0.3)
    assert p.p_red == pytest.approx(0.5)
    assert p.predicted_class is TriageClass.RED


# ---------- registry ----------
def test_registry_build_and_errors():
    reg: Registry[object] = Registry("thing")

    @reg.register("a")
    class A:
        def __init__(self, x: int = 0, y: int = 0) -> None:
            self.x, self.y = x, y

    obj = reg.build({"name": "a", "x": 3}, y=4)
    assert (obj.x, obj.y) == (3, 4)
    assert "a" in reg and reg.names() == ["a"]
    with pytest.raises(KeyError, match="already registered"):
        reg.register("a")(A)
    with pytest.raises(KeyError, match="Available"):
        reg.get("missing")
    with pytest.raises(KeyError, match="name"):
        reg.build({"x": 1})


def test_registry_accepts_omegaconf():
    from omegaconf import OmegaConf

    reg: Registry[dict] = Registry("f")
    reg.register("d")(lambda **kw: kw)
    assert reg.build(OmegaConf.create({"name": "d", "k": [1, 2]})) == {"k": [1, 2]}
    assert reg.build({"name": "d", "k": 1, "_source": "file"}) == {"k": 1}  # config bookkeeping skipped


# ---------- config ----------
@pytest.fixture
def cfg_dir(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "model").mkdir()
    (tmp_path / "experiment").mkdir()
    (tmp_path / "data" / "a.yaml").write_text("source: synthetic\nn: 1\n")
    (tmp_path / "data" / "b.yaml").write_text("source: pahs\nn: 2\n")
    (tmp_path / "model" / "m.yaml").write_text("name: m\nhidden: 8\n")
    (tmp_path / "experiment" / "e.yaml").write_text(
        "defaults:\n  - data: a\n  - model: m\nseed: 1\nmodel:\n  hidden: 16\n"
    )
    return tmp_path


def test_config_composition_and_experiment_override(cfg_dir):
    cfg = load_config("e", config_dir=cfg_dir)
    assert cfg.data.n == 1 and cfg.data._source == "a"
    assert cfg.model.hidden == 16  # experiment body wins over group file
    assert cfg._experiment == "e"


def test_config_group_swap_and_key_override(cfg_dir):
    cfg = load_config("e", overrides=["data=b", "model.hidden=32", "seed=9"], config_dir=cfg_dir)
    assert cfg.data.source == "pahs" and cfg.model.hidden == 32 and cfg.seed == 9


def test_config_errors(cfg_dir):
    with pytest.raises(FileNotFoundError):
        load_config("nope", config_dir=cfg_dir)
    with pytest.raises(ValueError):
        load_config("e", overrides=["badoverride"], config_dir=cfg_dir)


def test_config_hash_stable_and_sensitive(cfg_dir):
    a = config_hash(load_config("e", config_dir=cfg_dir))
    assert a == config_hash(load_config("e", config_dir=cfg_dir))
    assert a != config_hash(load_config("e", overrides=["seed=2"], config_dir=cfg_dir))


def test_repo_experiment_configs_compose():
    cfg = load_config("smoke_synthetic")
    assert cfg.data.source == "synthetic"


# ---------- paths / seed ----------
def test_data_dir_separates_sources():
    assert data_dir("synthetic") != data_dir("pahs")
    assert data_dir(DataSource.PAHS, "raw").parts[-2:] == ("pahs", "raw")
    with pytest.raises(ValueError):
        data_dir("pahs", "bogus")


def test_new_run_dir_unique(tmp_path):
    a = new_run_dir("x", root=tmp_path)
    b = new_run_dir("x", root=tmp_path)
    assert a != b and a.is_dir() and b.is_dir()


def test_seed_everything_reproducible():
    seed_everything(3)
    a = np.random.rand(3)  # noqa: NPY002
    seed_everything(3)
    assert np.array_equal(a, np.random.rand(3))  # noqa: NPY002
