"""Latency bookkeeping: per-stage timings → p50 / p95 / max, and the process's peak memory.

The proposal's target is an alert within 2 s of the clip being cut, on the lab RTX 3060. Numbers from
another machine (e.g. the development Mac) are recorded with the device, so they are never read as
the deployment figure.
"""

from __future__ import annotations

import platform
import resource
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np


def summarise(stage_ms: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    """``[{stage: ms}, …]`` (one dict per clip) → ``{stage: {n, mean, p50, p95, max}}``."""
    stages = sorted({k for d in stage_ms for k in d})
    out: dict[str, dict[str, float]] = {}
    for s in stages:
        v = np.array([d[s] for d in stage_ms if s in d], float)
        out[s] = {
            "n": int(len(v)),
            "mean": float(v.mean()),
            "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
            "max": float(v.max()),
        }
    return out


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (MB). ``ru_maxrss`` is bytes on macOS, KB on Linux."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r) / (1024 * 1024 if sys.platform == "darwin" else 1024)


def machine_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }
    if "torch" in sys.modules:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
    return info


__all__ = ["machine_info", "peak_rss_mb", "summarise"]
