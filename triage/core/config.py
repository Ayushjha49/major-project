"""Composable YAML configuration (a small, explainable subset of Hydra).

An *experiment* file lists one config per *group* (data, model, train, eval, ...)
and may override any key::

    # configs/experiment/smoke_synthetic.yaml
    defaults:
      - data: synthetic
      - model: pose_mlp
    seed: 7
    train:
      epochs: 3

``load_config("smoke_synthetic", overrides=["data=pahs", "train.lr=1e-4"])``

1. loads ``configs/<group>/<name>.yaml`` into ``cfg.<group>`` for each default,
2. merges the experiment body on top,
3. applies overrides: ``group=name`` swaps a whole group file, ``a.b=value`` sets a key.

We avoid full Hydra on purpose: the whole mechanism fits in this file, so it is easy
to explain and to debug, and it does not take over the program entry point.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

from triage.core.paths import CONFIG_DIR


def _group_file(config_dir: Path, group: str, name: str) -> Path:
    path = config_dir / group / f"{name}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in (config_dir / group).glob("*.yaml"))
        raise FileNotFoundError(f"No config '{group}/{name}'. Available in {group}/: {available}")
    return path


def _parse_defaults(defaults: Any) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if defaults is None:
        return out
    items: Iterable[Any] = defaults if isinstance(defaults, list | ListConfig) else [defaults]
    for item in items:
        if isinstance(item, dict | DictConfig):
            for group, name in item.items():
                out.append((str(group), str(name)))
        else:
            raise ValueError(f"defaults entries must be 'group: name' mappings, got {item!r}")
    return out


def load_config(
    experiment: str | Path,
    overrides: Sequence[str] = (),
    config_dir: Path | None = None,
) -> DictConfig:
    """Compose an experiment config. ``experiment`` is a name in configs/experiment/ or a path."""
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR
    exp_path = Path(experiment)
    if not exp_path.suffix:
        exp_path = config_dir / "experiment" / f"{experiment}.yaml"
    if not exp_path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {exp_path}")

    body = OmegaConf.load(exp_path)
    assert isinstance(body, DictConfig)
    groups = dict(_parse_defaults(body.pop("defaults", None)))

    # Group swaps in overrides ("data=pahs") are applied before composition.
    key_overrides: list[str] = []
    for ov in overrides:
        key, _, value = ov.partition("=")
        if not _:
            raise ValueError(f"Override must look like key=value, got {ov!r}")
        is_group_swap = "." not in key and (config_dir / key / f"{value}.yaml").is_file()
        if is_group_swap:
            groups[key] = value
        else:
            key_overrides.append(ov)

    cfg: Any = OmegaConf.create({})
    for group, name in groups.items():
        cfg[group] = OmegaConf.load(_group_file(config_dir, group, name))
        cfg[group]["_source"] = name  # remember which file was used (for run records)
    cfg = OmegaConf.merge(cfg, body)
    if key_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(key_overrides))
    cfg["_experiment"] = exp_path.stem
    assert isinstance(cfg, DictConfig)
    return cfg


def to_dict(cfg: DictConfig) -> dict[str, Any]:
    out = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(out, dict)
    return {str(k): v for k, v in out.items()}


def config_hash(cfg: DictConfig) -> str:
    """Stable short hash of the resolved config (for run naming / provenance)."""
    blob = json.dumps(to_dict(cfg), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:10]


def save_config(cfg: DictConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path, resolve=True)


def load_group_config(
    group: str, name: str = "default", overrides: Sequence[str] = (), config_dir: Path | None = None
) -> dict[str, Any]:
    """``configs/<group>/default.yaml``, then ``<name>.yaml`` merged on top (if not default), then dotted
    ``overrides``. For runtime tools (segmentation, live inference) whose variants only change a few keys."""
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR
    cfg: Any = OmegaConf.load(_group_file(config_dir, group, "default"))
    if name != "default":
        extra = OmegaConf.load(_group_file(config_dir, group, name))
        assert isinstance(extra, DictConfig)
        extra.pop("defaults_from", None)
        cfg = OmegaConf.merge(cfg, extra)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    out = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(out, dict)
    return {str(k): v for k, v in out.items()}
