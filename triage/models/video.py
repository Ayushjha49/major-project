"""Video backbones: (B, T, C, H, W) normalised frames → clip embedding (B, out_dim).

* ``timesformer``  HuggingFace TimeSformer (divided space-time attention). Embedding = CLS token
  after the final LayerNorm (768-d for the base model). Default checkpoint
  ``facebook/timesformer-base-finetuned-k400`` (8 frames, 224²).
* ``video_cnn``    torchvision 3D CNNs pretrained on Kinetics-400: ``s3d`` (the I3D family: an
  Inception network inflated to 3D with separable convolutions; the baseline in place of the
  proposal's I3D, ADR-028), ``r2plus1d_18``, ``r3d_18``, ``mc3_18``.

Weights policy (as for pose, ADR-016/024): pretrained weights are read from the local cache only;
``allow_download`` is false by default, so a run never fetches different weights silently. Fetch
them once with ``scripts/fetch_weights.py``. Each backbone exposes:

* ``spec``      ``VideoInputSpec`` (frames, image size, mean/std **read from the checkpoint**)
* ``blocks()``  its main blocks from input to output, and ``post_blocks()`` (e.g. final norm),
  used by the freezing schedule
* ``describe()`` provenance (checkpoint id, revision / file, library versions)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from triage.core.logging import get_logger
from triage.core.types import VideoInputSpec
from triage.models.registry import VIDEO_BACKBONES

log = get_logger(__name__)
UNIT = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))  # no pretraining → no statistics to match


def _hf_quiet() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


class MissingWeightsError(FileNotFoundError):
    pass


@VIDEO_BACKBONES.register("timesformer")
class TimesformerBackbone(nn.Module):
    def __init__(
        self,
        pretrained: str | None = "facebook/timesformer-base-finetuned-k400",
        revision: str | None = None,
        allow_download: bool = False,
        num_frames: int | None = None,
        config: dict[str, Any] | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        _hf_quiet()
        import transformers
        from transformers import TimesformerConfig, TimesformerModel

        self._desc: dict[str, Any] = {"name": "timesformer", "transformers": transformers.__version__}
        if pretrained:
            try:
                self.model = TimesformerModel.from_pretrained(
                    pretrained, revision=revision or "main", local_files_only=not allow_download
                )
                stats = self._checkpoint_stats(pretrained, revision, allow_download)
            except OSError as e:
                raise MissingWeightsError(
                    f"TimeSformer weights {pretrained!r} are not in the local cache. Run "
                    "`uv run python scripts/fetch_weights.py timesformer` (or set allow_download: true)."
                ) from e
            self._desc |= {
                "checkpoint": pretrained,
                "revision": self._resolved_commit(pretrained, revision),
            }
        else:
            self.model = TimesformerModel(TimesformerConfig(**(config or {})))
            stats = UNIT
            self._desc |= {"checkpoint": None, "config": config or {}}
        cfg = self.model.config
        n = int(num_frames or cfg.num_frames)
        if n != cfg.num_frames:
            log.warning("TimeSformer pretrained on %d frames, using %d: time embeddings are interpolated",
                        cfg.num_frames, n)  # fmt: skip
            # Every layer splits its tokens into (patch, frame) with config.num_frames (the layers
            # share this config object). Left at the pretrained value, a different frame count runs
            # without error but attends over the wrong tokens (found in M8, ADR-037).
            cfg.num_frames = n
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.out_dim = int(cfg.hidden_size)
        self.spec = VideoInputSpec(n, int(cfg.image_size), stats[0], stats[1])  # type: ignore[arg-type]
        self._desc["spec"] = self.spec.__dict__

    @staticmethod
    def _checkpoint_stats(repo: str, revision: str | None, allow_download: bool) -> tuple[Any, Any]:
        """image_mean / image_std from the checkpoint's own preprocessor_config.json (ADR-013)."""
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo, "preprocessor_config.json", revision=revision,
                               local_files_only=not allow_download)  # fmt: skip
        pc = json.loads(Path(path).read_text())
        return tuple(float(v) for v in pc["image_mean"]), tuple(float(v) for v in pc["image_std"])

    @staticmethod
    def _resolved_commit(repo: str, revision: str | None) -> str:
        """The commit actually loaded: the cache stores files under snapshots/<commit hash>/."""
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo, "config.json", revision=revision, local_files_only=True)
        return Path(path).parent.name

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=video)
        return out.last_hidden_state[:, 0]

    def blocks(self) -> list[nn.Module]:
        return list(self.model.encoder.layer)

    def post_blocks(self) -> list[nn.Module]:
        return [self.model.layernorm]

    def describe(self) -> dict[str, Any]:
        return dict(self._desc)


def _tv_weights(arch: str) -> Any:
    import torchvision.models.video as V

    table = {
        "s3d": V.S3D_Weights.KINETICS400_V1,
        "r2plus1d_18": V.R2Plus1D_18_Weights.KINETICS400_V1,
        "r3d_18": V.R3D_18_Weights.KINETICS400_V1,
        "mc3_18": V.MC3_18_Weights.KINETICS400_V1,
    }
    if arch not in table:
        raise ValueError(f"unknown video_cnn arch {arch!r}; choose from {sorted(table)}")
    return table[arch], getattr(V, arch)


@VIDEO_BACKBONES.register("video_cnn")
class VideoCNNBackbone(nn.Module):
    def __init__(
        self, arch: str = "s3d", pretrained: bool = True, allow_download: bool = False, num_frames: int = 16
    ) -> None:
        super().__init__()
        import torchvision

        weights, builder = _tv_weights(arch)
        self.arch = arch
        self._desc: dict[str, Any] = {
            "name": "video_cnn",
            "arch": arch,
            "torchvision": torchvision.__version__,
        }
        if pretrained:
            file = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
            if not allow_download and not file.is_file():
                raise MissingWeightsError(
                    f"{arch} Kinetics-400 weights not found at {file}. Run "
                    f"`uv run python scripts/fetch_weights.py {arch}` (or set allow_download: true)."
                )
            net = builder(weights=weights)
            t = weights.transforms()
            stats = (tuple(t.mean), tuple(t.std))
            size = int(t.crop_size[0])
            self._desc |= {"weights": str(weights), "file": Path(weights.url).name}
        else:
            net = builder(weights=None)
            stats, size = UNIT, 112
            self._desc["weights"] = None
        min_frames = int(weights.meta.get("min_temporal_size") or 1)
        if num_frames < min_frames:
            raise ValueError(f"{arch} needs at least {min_frames} frames, got {num_frames}")
        if arch == "s3d":
            self.features = net.features
            self.out_dim = 1024
        else:
            net.fc = nn.Identity()
            self.net = net
            self.out_dim = 512
        self.spec = VideoInputSpec(num_frames, size, stats[0], stats[1], min_frames)
        self._desc["spec"] = self.spec.__dict__

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        x = video.permute(0, 2, 1, 3, 4)  # (B, T, C, H, W) → (B, C, T, H, W), torchvision's layout
        if self.arch == "s3d":
            return nn.functional.adaptive_avg_pool3d(self.features(x), 1).flatten(1)
        return self.net(x)

    def blocks(self) -> list[nn.Module]:
        if self.arch == "s3d":
            return list(self.features.children())
        return [self.net.layer1, self.net.layer2, self.net.layer3, self.net.layer4]

    def post_blocks(self) -> list[nn.Module]:
        return []

    def describe(self) -> dict[str, Any]:
        return dict(self._desc)
