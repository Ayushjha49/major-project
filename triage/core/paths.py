"""Project paths and run-directory management.

Data for each provenance lives in a physically separate folder
(``data/<source>/{raw,interim,processed}``) so that synthetic or mock data cannot be
mixed into research data by accident.
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path

from triage.core.types import DataSource

PROJECT_ROOT: Path = Path(os.environ.get("TRIAGE_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = Path(os.environ.get("TRIAGE_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_DIR: Path = Path(os.environ.get("TRIAGE_OUTPUT_DIR", PROJECT_ROOT / "outputs"))


def data_dir(source: DataSource | str, stage: str = "processed") -> Path:
    if stage not in {"raw", "interim", "processed"}:
        raise ValueError(f"stage must be raw|interim|processed, got {stage!r}")
    return DATA_DIR / DataSource(source).value / stage


def git_revision() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5, check=False,
        )  # fmt: skip
        rev = out.stdout.strip() or "nogit"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip()  # fmt: skip
        return f"{rev}-dirty" if dirty and rev != "nogit" else rev
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def new_run_dir(experiment: str, root: Path | None = None) -> Path:
    """Create ``outputs/runs/<experiment>/<YYYYmmdd-HHMMSS>/`` and return it."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run = (root or OUTPUT_DIR) / "runs" / experiment / stamp
    suffix = 1
    while run.exists():
        run = run.with_name(f"{stamp}-{suffix}")
        suffix += 1
    run.mkdir(parents=True)
    return run
