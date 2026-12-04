"""M13: training configs for phases 1-3, GPU environment check, memory probe, Docker files (static)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
import yaml

from triage.core.config import load_config
from triage.core.paths import CONFIG_DIR, PROJECT_ROOT
from triage.training.config import TrainConfig

EXPERIMENTS = ["gpu_smoke_synthetic", "mock_ed_phase1", "mock_ed_phases", "pahs_phases"]


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_m13_experiments_load_and_validate(name: str) -> None:
    cfg = load_config(name)
    tcfg = TrainConfig.from_cfg(cfg.train)
    assert cfg.model.name == "fusion_net" and cfg.loss.name == "composite"
    assert cfg.data.source == {"gpu_smoke_synthetic": "synthetic", "pahs_phases": "pahs"}.get(name, "mock_ed")
    assert tcfg.oversample is None  # the proposal loss already weights classes (ADR-026/031)


def _phases(name: str) -> list[dict]:
    return yaml.safe_load((CONFIG_DIR / "train" / f"{name}.yaml").read_text())["phases"]


def test_phase_configs_agree_with_the_three_phase_schedule() -> None:
    full = yaml.safe_load((CONFIG_DIR / "train" / "timesformer_phases.yaml").read_text())
    p1 = yaml.safe_load((CONFIG_DIR / "train" / "timesformer_phase1.yaml").read_text())
    assert [p["video_blocks"] for p in full["phases"]] == [0, 4, -1]
    assert p1["phases"] == full["phases"][:1]  # a phase-1 run is the first part of a full run
    for k in ("batch_size", "grad_accum", "weight_decay", "warmup_frac", "grad_clip", "early_stopping"):
        assert p1[k] == full[k], k
    smoke = _phases("gpu_smoke")
    strip = ("epochs",)
    assert [{k: v for k, v in p.items() if k not in strip} for p in smoke] == [
        {k: v for k, v in p.items() if k not in strip} for p in full["phases"]
    ]


def test_collect_env_on_this_machine() -> None:
    from triage.training.gpu import collect_env

    env = collect_env("cpu", matmul_n=64)
    assert env["device"] == "cpu" and env["matmul_finite"] is True
    assert env["torch"] and env["python"].startswith("3.11") and env["opencv"]
    assert env["image_lock_matches"] is None  # not inside the Docker image


def test_image_lock_status(tmp_path: Path) -> None:
    from triage.training.gpu import image_lock_status

    lock = tmp_path / "uv.lock"
    lock.write_text("locked")
    (tmp_path / "LOCK_SHA256").write_text(hashlib.sha256(b"locked").hexdigest() + "\n")
    assert image_lock_status(tmp_path, lock)["image_lock_matches"] is True
    lock.write_text("changed")
    assert image_lock_status(tmp_path, lock)["image_lock_matches"] is False


def test_check_weights_missing_and_mismatch(tmp_path: Path) -> None:
    from triage.training.gpu import check_weights

    res = check_weights(tmp_path)
    assert res["yolov8n-pose"]["status"] == "missing" and res["video_weights.json"]["status"] == "missing"
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "yolov8n-pose.pt").write_bytes(b"not the weights")
    assert check_weights(tmp_path)["yolov8n-pose"]["status"] == "mismatch"
    assert check_weights(tmp_path, hash_files=False)["yolov8n-pose"]["status"] == "unchecked"


def test_probe_memory_tiny_fusion_on_cpu() -> None:
    from triage.training.gpu import probe_memory

    cfg = load_config("smoke_synthetic", ["model=fusion_tiny", "loss=proposal", "train=smoke_phases"])
    recs = probe_memory(cfg, [2, 1], steps=2, device="cpu")
    assert [(r["phase"], r["batch_size"]) for r in recs] == [
        ("frozen", 1),
        ("frozen", 2),
        ("full", 1),
        ("full", 2),
    ]
    assert all(r["status"] == "ok" and r["peak_mem_gb"] is None and r["step_s_median"] > 0 for r in recs)
    assert recs[0]["trainable"] < recs[2]["trainable"]  # phase freezing applied


# --- Docker (static: no image is built on the dev machine) -----------------------------------------
def test_docker_context_is_an_allow_list() -> None:
    lines = [ln.strip() for ln in (PROJECT_ROOT / ".dockerignore").read_text().splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    assert lines[0] == "*"
    assert set(lines[1:]) == {"!pyproject.toml", "!uv.lock", "!.python-version"}  # no data, weights, outputs


def test_dockerfile_copies_only_the_lock_and_keeps_provenance() -> None:
    text = (PROJECT_ROOT / "docker" / "Dockerfile").read_text()
    copies = [ln for ln in text.splitlines() if ln.startswith("COPY ")]
    assert copies == ["COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/",
                      "COPY pyproject.toml uv.lock .python-version ./"]  # fmt: skip
    assert "uv sync --locked" in text and "LOCK_SHA256" in text
    assert "YOLO_AUTOINSTALL=false" in text and "HF_HUB_OFFLINE=1" in text  # no silent installs/downloads
    assert "safe.directory /app" in text and " git " in text  # git_revision works in the container
    assert "FROM python:3.11" in text and (PROJECT_ROOT / ".python-version").read_text().strip() == "3.11"
    # The comment says the locked torch brings CUDA 13 wheels; keep it true.
    assert "cu13" in text and re.search(
        r'name = "nvidia-[a-z-]+-cu13"', (PROJECT_ROOT / "uv.lock").read_text()
    )


def test_compose_mounts_the_checkout_and_requests_one_gpu() -> None:
    c = yaml.safe_load((PROJECT_ROOT / "docker" / "compose.yaml").read_text())["services"]["triage"]
    assert c["volumes"] == ["..:/app"] and c["working_dir"] == "/app"
    assert c["build"] == {"context": "..", "dockerfile": "docker/Dockerfile"}
    dev = c["deploy"]["resources"]["reservations"]["devices"][0]
    assert dev["driver"] == "nvidia" and dev["capabilities"] == ["gpu"]
    assert c["user"].startswith("${UID")
