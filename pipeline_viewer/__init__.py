"""Demo-only pipeline viewer: shows step by step what the real ``triage`` code does to a clip.

Not part of the research pipeline. It imports ``triage`` read-only and never changes it.
Every screen carries the PIPELINE TEST watermark; it never shows performance numbers.
"""

from pathlib import Path

VIEWER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = VIEWER_DIR.parent
SAMPLES_DIR = VIEWER_DIR / "samples"
OUTPUT_DIR = VIEWER_DIR / "outputs"
WEB_DIR = VIEWER_DIR / "web"
