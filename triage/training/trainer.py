"""The training loop.

Per phase (``PhaseConfig``):
1. ``set_trainable(model, video_blocks)``: which backbone blocks learn in this phase.
2. AdamW with two parameter groups: backbone (``lr``) and pose encoder + heads (``head_lr``).
   Weight decay is not applied to biases and normalisation weights (standard practice: decaying
   them only shrinks offsets and scales without regularising anything useful).
3. Linear warmup, then cosine decay (or constant), stepped per optimiser step.
4. Each epoch: train, then evaluate on **validation**; early stopping and the best checkpoint use the
   validation monitor only. At the end of a phase the best weights so far are restored, so the next
   phase starts from the best model, not from an over-fitted last epoch.

Precision: on CUDA, autocast (bf16 if the GPU supports it, else fp16 with a GradScaler). On CPU
and MPS training runs in float32.

Checkpoints (``run_dir/checkpoints``): ``last.pt`` (everything needed to resume: model, optimiser,
scheduler, scaler, history, early-stopping state and every RNG state) and ``best.pt`` (model
weights of the best validation epoch). Resuming continues the identical sequence of batches, so a
run that is interrupted and resumed ends with the same weights as an uninterrupted one (tested on
CPU). Checkpoints are loaded with ``weights_only=False``: only load checkpoints you wrote.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from triage.calibration.temperature import softmax
from triage.core.logging import get_logger
from triage.core.types import ModelBatch
from triage.evaluation.metrics import discrimination
from triage.losses import compute_loss
from triage.models.freeze import count_parameters, set_trainable
from triage.training.config import TrainConfig

log = get_logger(__name__)


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class EpochRecord:
    phase: str
    epoch: int
    lr: float
    train_loss: float
    train_parts: dict[str, float]
    val_loss: float
    val: dict[str, float]
    monitor: float
    improved: bool
    seconds: float


@dataclass
class Predictions:
    clip_ids: list[str]
    logits: np.ndarray  # (n, 3), raw (uncalibrated)
    labels: np.ndarray | None

    @property
    def probs(self) -> np.ndarray:
        return softmax(self.logits)


@dataclass
class TrainState:
    phase: int = 0
    epoch: int = 0  # epochs completed within ``phase``
    best_score: float | None = None
    best_where: tuple[int, int] | None = None
    bad_epochs: int = 0
    history: list[EpochRecord] = field(default_factory=list)


def _to_device(batch: ModelBatch, device: torch.device) -> ModelBatch:
    nb = device.type == "cuda"
    return ModelBatch(
        clip_ids=batch.clip_ids,
        video=None if batch.video is None else batch.video.to(device, non_blocking=nb),
        pose=None if batch.pose is None else batch.pose.to(device, non_blocking=nb),
        labels=None if batch.labels is None else batch.labels.to(device, non_blocking=nb),
    )


def _param_groups(model: nn.Module, phase_lr: float, head_lr: float, wd: float) -> list[dict[str, Any]]:
    video = getattr(model, "video", None)
    backbone_ids = {id(p) for p in video.parameters()} if video is not None else set()
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim <= 1 or name.endswith(".bias")
        groups.setdefault((id(p) in backbone_ids, no_decay), []).append(p)
    out = []
    for (is_backbone, no_decay), params in groups.items():
        out.append(
            {
                "params": params,
                "lr": phase_lr if is_backbone else head_lr,
                "weight_decay": 0.0 if no_decay else wd,
                "group": ("backbone" if is_backbone else "head") + ("_no_decay" if no_decay else ""),
            }
        )
    return out


def _lr_lambda(total: int, warmup: int, kind: str) -> Any:
    def f(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if kind == "constant" or total <= warmup:
            return 1.0
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return f


@torch.no_grad()
def predict_logits(
    model: nn.Module, loader: DataLoader, device: torch.device, autocast: Any = None
) -> Predictions:
    """Raw logits for every clip in ``loader`` (model in eval mode). Used for validation during
    training and for the final test evaluation (``triage.experiments``)."""
    model.eval()
    ids, logits, labels = [], [], []
    for batch in loader:
        batch = _to_device(batch, device)
        with autocast() if autocast is not None else torch.autocast(device_type="cpu", enabled=False):
            out = model(batch)
        ids += batch.clip_ids
        logits.append(out.logits.float().cpu())
        if batch.labels is not None:
            labels.append(batch.labels.cpu())
    z = torch.cat(logits).numpy().astype(np.float64)
    y = torch.cat(labels).numpy() if labels and len(labels) == len(logits) else None
    return Predictions(ids, z, y)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        loss: nn.Module,
        cfg: TrainConfig,
        *,
        run_dir: Path | None = None,
        seed: int = 0,
    ) -> None:
        self.model, self.loss, self.cfg, self.seed = model, loss, cfg, seed
        self.device = resolve_device(cfg.device)
        self.model.to(self.device)
        self.loss.to(self.device)
        self.ckpt_dir = None if run_dir is None else Path(run_dir) / "checkpoints"
        if self.ckpt_dir is not None:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.generator = torch.Generator().manual_seed(seed)
        self.state = TrainState()
        cuda = self.device.type == "cuda"
        self.amp_dtype = None
        if cfg.amp and cuda:
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)

    # --- data -----------------------------------------------------------------------------------
    def loaders(self, train_ds: Any, val_ds: Any) -> tuple[DataLoader, DataLoader]:
        from triage.training.data import make_loader

        pin = self.device.type == "cuda"
        tl = make_loader(
            train_ds,
            self.cfg.batch_size,
            train=True,
            generator=self.generator,
            oversample=self.cfg.oversample,
            num_workers=self.cfg.num_workers,
            pin_memory=pin,
        )
        vl = make_loader(
            val_ds,
            self.cfg.eval_batch_size or self.cfg.batch_size,
            train=False,
            num_workers=self.cfg.num_workers,
            pin_memory=pin,
        )
        return tl, vl

    # --- one epoch ------------------------------------------------------------------------------
    def _autocast(self) -> Any:
        if self.amp_dtype is None:
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def train_epoch(self, loader: DataLoader, opt: torch.optim.Optimizer, sched: Any) -> tuple[float, dict]:
        self.model.train()
        acc = self.cfg.grad_accum
        total, n = 0.0, 0
        parts_sum: dict[str, float] = {}
        opt.zero_grad(set_to_none=True)
        steps = (
            len(loader)
            if self.cfg.max_steps_per_epoch is None
            else min(len(loader), self.cfg.max_steps_per_epoch)
        )
        for i, batch in enumerate(loader):
            if i >= steps:
                break
            batch = _to_device(batch, self.device)
            with self._autocast():
                assert batch.labels is not None, "training clips need labels"
                res = compute_loss(self.loss, self.model(batch), batch.labels)
            if not torch.isfinite(res.total):
                raise FloatingPointError(f"non-finite loss at step {i}: {res.parts}")
            self.scaler.scale(res.total / acc).backward()
            if (i + 1) % acc == 0 or i + 1 == steps:
                if self.cfg.grad_clip:
                    self.scaler.unscale_(opt)
                    params = [p for g in opt.param_groups for p in g["params"]]
                    nn.utils.clip_grad_norm_(params, self.cfg.grad_clip)
                self.scaler.step(opt)
                self.scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            b = len(batch)
            total += float(res.total.detach()) * b
            n += b
            for k, v in res.parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v * b
        return total / max(n, 1), {k: v / max(n, 1) for k, v in parts_sum.items()}

    def predict(self, loader: DataLoader) -> Predictions:
        return predict_logits(self.model, loader, self.device, self._autocast)

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> tuple[float, dict[str, float]]:
        pred = self.predict(loader)
        assert pred.labels is not None, "validation clips need labels"
        z, y = torch.as_tensor(pred.logits), torch.as_tensor(pred.labels)
        loss = float(nn.functional.cross_entropy(z, y))  # comparable across loss configs
        d = discrimination(pred.labels, pred.probs)
        metrics = {
            "macro_auc": d["macro_auc"],
            "red_auc": d["red_auc"],
            "nll": loss,
            "accuracy": float((pred.probs.argmax(1) == pred.labels).mean()),
        }
        return loss, metrics

    # --- checkpoints ----------------------------------------------------------------------------
    def _rng_state(self, train_ds: Any) -> dict[str, Any]:
        sampler: Any = getattr(train_ds, "frame_sampler", None)
        return {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),  # noqa: NPY002 - third-party code may use it
            "python": random.getstate(),
            "loader": self.generator.get_state(),
            "frame_sampler": sampler.rng.bit_generator.state if hasattr(sampler, "rng") else None,
        }

    def _set_rng_state(self, s: dict[str, Any], train_ds: Any) -> None:
        torch.set_rng_state(s["torch"])
        if s.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(s["cuda"])
        np.random.set_state(s["numpy"])  # noqa: NPY002
        random.setstate(s["python"])
        self.generator.set_state(s["loader"])
        sampler = getattr(train_ds, "frame_sampler", None)
        if s.get("frame_sampler") is not None and hasattr(sampler, "rng"):
            sampler.rng.bit_generator.state = s["frame_sampler"]  # type: ignore[union-attr]

    def _save(self, name: str, payload: dict[str, Any]) -> None:
        if self.ckpt_dir is not None:
            tmp = self.ckpt_dir / f"{name}.tmp"
            torch.save(payload, tmp)
            tmp.replace(self.ckpt_dir / name)  # atomic: a crash never leaves a half-written checkpoint

    def _best_weights(self) -> dict[str, torch.Tensor] | None:
        if self.ckpt_dir is not None and (self.ckpt_dir / "best.pt").is_file():
            return torch.load(self.ckpt_dir / "best.pt", map_location=self.device, weights_only=True)["model"]
        return getattr(self, "_best_in_memory", None)

    # --- the loop -------------------------------------------------------------------------------
    def fit(
        self, train_ds: Any, val_ds: Any, *, resume: Path | None = None, stop_after: int | None = None
    ) -> TrainState:
        """Train all phases. ``resume``: a ``last.pt`` to continue from. ``stop_after``: return after
        this many epochs in this call (e.g. a time-limited GPU job); resume later from ``last.pt``."""
        cfg, es = self.cfg, self.cfg.early_stopping
        train_loader, val_loader = self.loaders(train_ds, val_ds)
        ckpt = torch.load(resume, map_location=self.device, weights_only=False) if resume else None
        if ckpt is not None:
            self.model.load_state_dict(ckpt["model"])
            st = ckpt["state"]
            self.state = TrainState(
                st["phase"],
                st["epoch"],
                st["best_score"],
                st["best_where"],
                st["bad_epochs"],
                [EpochRecord(**r) for r in st["history"]],
            )
            if ckpt.get("best_model") is not None:
                self._best_in_memory = ckpt["best_model"]
            log.info("resuming at phase %d, epoch %d", self.state.phase, self.state.epoch)
        sign = 1.0 if es.mode == "max" else -1.0
        done_this_call = 0
        for pi in range(self.state.phase, len(cfg.phases)):
            phase = cfg.phases[pi]
            counts = set_trainable(self.model, video_blocks=phase.video_blocks)
            log.info("phase %s: %s", phase.name, counts)
            opt = torch.optim.AdamW(
                _param_groups(self.model, phase.lr, phase.head_lr or phase.lr, cfg.weight_decay)
            )
            per_epoch = (
                len(train_loader)
                if cfg.max_steps_per_epoch is None
                else min(len(train_loader), cfg.max_steps_per_epoch)
            )
            total = phase.epochs * math.ceil(per_epoch / cfg.grad_accum)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, _lr_lambda(total, int(cfg.warmup_frac * total), cfg.scheduler)
            )
            if ckpt is not None and pi == ckpt["state"]["phase"]:
                opt.load_state_dict(ckpt["optimizer"])
                sched.load_state_dict(ckpt["scheduler"])
                self.scaler.load_state_dict(ckpt["scaler"])
                self._set_rng_state(ckpt["rng"], train_ds)
                ckpt = None
            for epoch in range(self.state.epoch, phase.epochs):
                if stop_after is not None and done_this_call >= stop_after:
                    return self.state
                t0 = time.perf_counter()
                lr = float(opt.param_groups[0]["lr"])
                train_loss, parts = self.train_epoch(train_loader, opt, sched)
                val_loss, val = self.validate(val_loader)
                score = val["nll"] if es.monitor == "val_loss" else val[es.monitor]
                if not np.isfinite(score):
                    raise ValueError(
                        f"monitor {es.monitor} is NaN on validation (a class missing?); "
                        "use early_stopping.monitor: val_loss"
                    )
                best = self.state.best_score
                improved = best is None or sign * (score - best) > es.min_delta
                self.state.history.append(
                    EpochRecord(
                        phase.name,
                        epoch,
                        lr,
                        train_loss,
                        parts,
                        val_loss,
                        val,
                        float(score),
                        improved,
                        time.perf_counter() - t0,
                    )
                )
                if improved:
                    self.state.best_score, self.state.best_where, self.state.bad_epochs = (
                        float(score),
                        (pi, epoch),
                        0,
                    )
                    weights = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                    self._best_in_memory = weights
                    self._save("best.pt", {"model": weights, "phase": pi, "epoch": epoch, "score": score})
                else:
                    self.state.bad_epochs += 1
                log.info(
                    "[%s %d] train %.4f | val loss %.4f %s %.4f%s",
                    phase.name,
                    epoch,
                    train_loss,
                    val_loss,
                    es.monitor,
                    score,
                    " *" if improved else "",
                )
                self.state.epoch = epoch + 1
                done_this_call += 1
                stop_phase = self.state.bad_epochs >= es.patience
                if stop_phase:
                    self.state.epoch = phase.epochs  # early stop: the phase is finished
                self._save(
                    "last.pt",
                    {
                        "model": self.model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "scaler": self.scaler.state_dict(),
                        "rng": self._rng_state(train_ds),
                        "best_model": None
                        if self.ckpt_dir is not None
                        else getattr(self, "_best_in_memory", None),
                        "state": {
                            **{k: v for k, v in asdict(self.state).items() if k != "history"},
                            "history": [asdict(r) for r in self.state.history],
                        },
                        "train_config": cfg.to_dict(),
                    },
                )
                if stop_phase:
                    log.info(
                        "early stop in phase %s after %d epochs without improvement", phase.name, es.patience
                    )
                    break
            best_weights = self._best_weights()
            if best_weights is not None:
                self.model.load_state_dict(best_weights)  # next phase starts from the best model
            self.state.phase, self.state.epoch, self.state.bad_epochs = pi + 1, 0, 0
        self.model.train(False)
        self.trainable_summary = count_parameters(self.model)
        return self.state
