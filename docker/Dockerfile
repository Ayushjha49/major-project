# syntax=docker/dockerfile:1
# Environment image for the lab GPU server (M13, ADR-053; runbook: docs/sops/gpu_server_runbook.md).
#
# The image holds the ENVIRONMENT only: Python 3.11 and the dependencies locked in uv.lock. The code,
# data, weights and outputs are NOT copied in; the server's git checkout is bind-mounted at /app at run
# time (docker/compose.yaml). So every run records the real git revision (run.json), the data never enters
# an image layer, and a code change needs no rebuild. Rebuild only when pyproject.toml / uv.lock change;
# scripts/check_gpu_env.py reports a stale image (lock hash mismatch).
#
# CUDA: the locked torch 2.15.0 Linux wheel depends on NVIDIA's CUDA 13 runtime wheels (nvidia-*-cu13), so
# no CUDA base image is needed. The host needs the NVIDIA driver (supporting CUDA 13) and the NVIDIA
# Container Toolkit; the driver is injected into the container at run time.
FROM python:3.11-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/

# git: run provenance (core.paths.git_revision); libgl1 + libglib2.0-0: opencv-python (needed by ultralytics).
RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && git config --system --add safe.directory /app

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
# --locked: fail if uv.lock is out of date with pyproject.toml (no silent re-resolution on the server).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --all-extras \
 && sha256sum uv.lock | cut -d' ' -f1 > /opt/venv/LOCK_SHA256 \
 && rm pyproject.toml uv.lock .python-version

# Runs as the host user (compose `user:`), so HOME and caches must be writable for any uid.
# Pretrained weights live in the mounted checkout's weights/ folder (not in git, not in the image).
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    YOLO_AUTOINSTALL=false \
    HF_HOME=/app/weights/hf \
    HF_HUB_OFFLINE=1 \
    TORCH_HOME=/app/weights/torch

CMD ["python", "scripts/check_gpu_env.py", "--require-cuda"]
