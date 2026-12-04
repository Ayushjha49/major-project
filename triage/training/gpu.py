"""Lab GPU server checks (M13): what the environment is, and how much memory each training phase needs.

* :func:`collect_env` records the software and hardware a run would use (torch / CUDA / cuDNN versions,
  GPU name and memory, bf16 support, driver from ``nvidia-smi``, git revision) and times one matmul on
  the device, so a broken CUDA setup fails here and not an hour into training.
* :func:`check_weights` verifies the pretrained weights against the hashes recorded when they were
  fetched (``weights/video_weights.json``, the sha256 in ``configs/pose/yolov8n.yaml``).
* :func:`probe_memory` runs a few real optimiser steps of an experiment's model, loss and phase settings on
  random inputs of the model's own input shape, for several batch sizes, and records peak GPU memory and
  step time per phase. The phases differ (phase 1 trains the heads only, phase 3 the whole backbone),
  so each is measured. It picks ``batch_size`` / ``grad_accum`` / gradient checkpointing for the
  12 GB card **from measurement** (ADR-056). Data loading is not included; peak memory on CPU / MPS is
  not measured (recorded as null).
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from triage.core.logging import get_logger
from triage.core.paths import CONFIG_DIR, PROJECT_ROOT, git_revision
from triage.core.types import NUM_KEYPOINTS, ModelBatch

log = get_logger(__name__)


def _nvidia_smi() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def collect_env(device: str = "auto", matmul_n: int = 1024) -> dict[str, Any]:
    from triage.training.trainer import resolve_device

    dev = resolve_device(device)
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git": git_revision(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "device": str(dev),
        "nvidia_smi": _nvidia_smi(),
        "opencv": _opencv_version(),
        **image_lock_status(),
    }
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(dev)
        env |= {
            "gpu_name": p.name,
            "gpu_memory_gb": round(p.total_memory / 1024**3, 2),
            "compute_capability": f"{p.major}.{p.minor}",
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "gpu_count": torch.cuda.device_count(),
        }
    a = torch.randn(matmul_n, matmul_n, device=dev)
    _sync(dev)
    t0 = time.perf_counter()
    b = a @ a
    _sync(dev)
    env["matmul_s"] = round(time.perf_counter() - t0, 4)
    env["matmul_finite"] = bool(torch.isfinite(b).all())
    return env


def _opencv_version() -> str | None:
    try:
        import cv2  # fails in an image without libGL; better here than in the first pose run

        return str(cv2.__version__)
    except ImportError:
        return None


def image_lock_status(prefix: Path | None = None, lock: Path | None = None) -> dict[str, Any]:
    """In the Docker image, compare the uv.lock the environment was built from (``<venv>/LOCK_SHA256``,
    written by docker/Dockerfile) with the checkout's uv.lock. ``None`` outside the image."""
    marker = Path(prefix or sys.prefix) / "LOCK_SHA256"
    lock = Path(lock) if lock is not None else PROJECT_ROOT / "uv.lock"
    if not marker.is_file():
        return {"image_lock_matches": None}
    built = marker.read_text().strip()
    current = hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None
    return {"image_lock_matches": built == current, "image_lock_sha256": built}


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_weights(root: Path | None = None, hash_files: bool = True) -> dict[str, Any]:
    """{name: {"status": ok | missing | mismatch | unchecked, ...}} for the pose weights and every entry
    of ``weights/video_weights.json`` (looked up in the HF / torch hub caches of this machine)."""
    root = Path(root) if root is not None else PROJECT_ROOT
    out: dict[str, Any] = {}
    pose_cfg = (CONFIG_DIR / "pose" / "yolov8n.yaml").read_text()
    m = re.search(r"weights:\s*(\S+)\s*#\s*sha256\s*([0-9a-f]{64})", pose_cfg)
    if m:
        out["yolov8n-pose"] = _file_status(root / m.group(1), m.group(2), hash_files)
    record = root / "weights" / "video_weights.json"
    if not record.is_file():
        out["video_weights.json"] = {"status": "missing", "path": str(record)}
        return out
    for name, entry in json.loads(record.read_text()).items():
        if "repo" in entry:  # HuggingFace snapshot
            for fname, sha in entry["files"].items():
                out[f"{name}/{fname}"] = _file_status(_hf_file(entry["repo"], entry["revision"], fname),
                                                      sha, hash_files)  # fmt: skip
        else:
            ckpt = Path(torch.hub.get_dir()) / "checkpoints" / entry["file"]
            out[name] = _file_status(ckpt, entry["sha256"], hash_files)
    return out


def _hf_file(repo: str, revision: str, fname: str) -> Path | None:
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo, fname, revision=revision, local_files_only=True))
    except Exception:  # not cached (LocalEntryNotFoundError) or hub not installed
        return None


def _file_status(path: Path | None, sha: str, hash_files: bool) -> dict[str, Any]:
    if path is None or not Path(path).is_file():
        return {"status": "missing", "path": None if path is None else str(path)}
    if not hash_files:
        return {"status": "unchecked", "path": str(path)}
    ok = _sha256(Path(path)) == sha
    return {"status": "ok" if ok else "mismatch", "path": str(path)}


def random_batch(model: Any, model_cfg: Any, batch_size: int, rng: np.random.Generator) -> ModelBatch:
    """A batch of the model's own input shapes: video from ``model.input_spec``, pose from the model
    config's ``pose_input.num_frames``. Values are random; only shapes matter for memory."""
    video = pose = None
    if "video" in model.needs:
        s = model.input_spec
        video = torch.from_numpy(
            rng.standard_normal((batch_size, s.num_frames, 3, s.image_size, s.image_size), dtype=np.float32)
        )
    if "pose" in model.needs:
        t = int((model_cfg.get("pose_input") or {}).get("num_frames", 75))
        kp = rng.uniform(-1, 1, (batch_size, t, NUM_KEYPOINTS, 3)).astype(np.float32)
        kp[..., 2] = rng.uniform(0.3, 1.0, kp.shape[:-1])
        pose = torch.from_numpy(kp)
    labels = torch.from_numpy(rng.integers(0, 3, batch_size)).long()
    return ModelBatch([f"probe{i}" for i in range(batch_size)], video=video, pose=pose, labels=labels)


def probe_memory(
    cfg: Any, batch_sizes: list[int], *, steps: int = 3, device: str | None = None, seed: int = 0
) -> list[dict[str, Any]]:
    """Peak memory and step time per (phase, batch size), with the experiment's own model, loss, AMP and
    freezing. Batch sizes are tried in increasing order; after an out-of-memory error the larger ones of
    that phase are skipped. Returns one record per attempt."""
    from triage.losses import build_loss, compute_loss
    from triage.models import build_model
    from triage.models.freeze import set_trainable
    from triage.training.config import TrainConfig
    from triage.training.trainer import Trainer, _param_groups, _to_device

    tcfg = TrainConfig.from_cfg(cfg.get("train", {}))
    if device is not None:
        tcfg.device = device
    model = build_model(cfg.model)
    trainer = Trainer(model, build_loss(cfg.get("loss") or {"name": "ce"}), tcfg, seed=seed)
    dev = trainer.device
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for phase in tcfg.phases:
        counts = set_trainable(model, phase.video_blocks)
        model.train()
        oom = False
        for bs in sorted(batch_sizes):
            rec: dict[str, Any] = {
                "phase": phase.name,
                "video_blocks": phase.video_blocks,
                "batch_size": bs,
                "trainable": counts.get("trainable"),
                "device": str(dev),
                "amp_dtype": str(trainer.amp_dtype) if trainer.amp_dtype else None,
            }
            if oom:
                records.append(rec | {"status": "skipped_after_oom"})
                continue
            opt = torch.optim.AdamW(
                _param_groups(model, phase.lr, phase.head_lr or phase.lr, tcfg.weight_decay)
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            times = []
            try:
                for _ in range(steps):
                    batch = _to_device(random_batch(model, cfg.model, bs, rng), dev)
                    assert batch.labels is not None
                    _sync(dev)
                    t0 = time.perf_counter()
                    with trainer._autocast():
                        res = compute_loss(trainer.loss, model(batch), batch.labels)
                    trainer.scaler.scale(res.total).backward()
                    trainer.scaler.step(opt)
                    trainer.scaler.update()
                    opt.zero_grad(set_to_none=True)
                    _sync(dev)
                    times.append(time.perf_counter() - t0)
            except torch.cuda.OutOfMemoryError:
                oom = True
                rec |= {"status": "oom"}
            else:
                rec |= {
                    "status": "ok",
                    "step_s_median": round(float(np.median(times[1:] or times)), 4),  # first step warms up
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated(dev) / 1024**3, 3)
                    if dev.type == "cuda" else None,
                }  # fmt: skip
            del opt
            model.zero_grad(set_to_none=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            records.append(rec)
            log.info("probe %s", rec)
    return records
