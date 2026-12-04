"""Name -> constructor registry so components are chosen from config, not code.

Example
-------
>>> MODELS = Registry("model")
>>> @MODELS.register("pose_mlp")
... class PoseMLP: ...
>>> model = MODELS.build({"name": "pose_mlp", "hidden": 64})

Swapping a backbone, pose backend, loss or dataset is then a one-line config change,
which is the main mechanism for keeping modules independent and replaceable.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def deco(obj: Callable[..., T]) -> Callable[..., T]:
            if name in self._items:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._items[name] = obj
            return obj

        return deco

    def get(self, name: str) -> Callable[..., T]:
        if name not in self._items:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {sorted(self._items) or 'none'}")
        return self._items[name]

    def build(self, cfg: Mapping[str, Any] | Any, **extra: Any) -> T:
        """Build from a mapping with a ``name`` key; remaining keys become kwargs. Keys starting with
        ``_`` are bookkeeping added by ``load_config`` (e.g. ``_source``) and are skipped."""
        params = {k: v for k, v in dict(_to_dict(cfg)).items() if not str(k).startswith("_")}
        name = params.pop("name", None)
        if name is None:
            raise KeyError(f"{self.kind} config needs a 'name' key, got keys {list(params)}")
        params.update(extra)
        return self.get(name)(**params)

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items


def _to_dict(cfg: Any) -> Mapping[str, Any]:
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(cfg, DictConfig):
            out = OmegaConf.to_container(cfg, resolve=True)
            assert isinstance(out, dict)
            return {str(k): v for k, v in out.items()}
    except ImportError:  # pragma: no cover
        pass
    return cfg
