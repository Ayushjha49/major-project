"""Check the training machine before the first run (lab GPU server, inside the Docker image; M13).

    uv run python scripts/check_gpu_env.py                    # report only
    python scripts/check_gpu_env.py --require-cuda            # in the container: fail without a GPU
    python scripts/check_gpu_env.py --no-hash                 # skip hashing the weight files

Writes ``outputs/env_check/<timestamp>/env.json`` (environment, matmul timing, weight checks) and exits with
status 1 if ``--require-cuda`` is set and CUDA is unavailable, or if a weight file is missing or its hash
differs from the one recorded when it was fetched.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from triage.core.paths import OUTPUT_DIR
from triage.training.gpu import check_weights, collect_env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--no-hash", action="store_true")
    args = ap.parse_args()
    env = collect_env(args.device)
    weights = check_weights(hash_files=not args.no_hash)
    out = OUTPUT_DIR / "env_check" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "env.json").write_text(json.dumps({"env": env, "weights": weights}, indent=2))
    print(json.dumps(env, indent=2))
    problems = [
        f"weights {k}: {v['status']}" for k, v in weights.items() if v["status"] in ("missing", "mismatch")
    ]
    if args.require_cuda and not env["cuda_available"]:
        problems.append("CUDA is not available (driver, --gpus / compose device reservation?)")
    if env.get("image_lock_matches") is False:
        problems.append("the image was built from another uv.lock: rebuild it (make gpu-image)")
    if env.get("opencv") is None:
        problems.append("OpenCV does not import (missing system libraries in the image?)")
    if not env["matmul_finite"]:
        problems.append("matmul on the device returned non-finite values")
    for p in problems:
        print("PROBLEM", p)
    print(f"{'OK' if not problems else 'FAILED'} → {out / 'env.json'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
