#!/usr/bin/env bash
# Pipeline viewer (demo only): precompute if needed, then serve on http://127.0.0.1:8001.
#   bash pipeline_viewer/run.sh            # reuse finished clips, compute new ones
#   bash pipeline_viewer/run.sh --force    # recompute everything
#   bash pipeline_viewer/run.sh --no-blur  # without face blur (extra flags go to precompute)
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m pipeline_viewer.precompute "$@"
exec uv run python -m pipeline_viewer.serve
