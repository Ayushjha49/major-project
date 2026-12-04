"""Measure peak GPU memory and step time per training phase and batch size (M13, ADR-056).

    python scripts/probe_gpu_memory.py timesformer_pose --batch-sizes 1 2 4 8
    python scripts/probe_gpu_memory.py timesformer_pose model.backbone.gradient_checkpointing=true \
        --batch-sizes 4 8 16

Uses the experiment's real model, loss, AMP and per-phase freezing on random inputs of the model's own
input shape (no data needed). Writes ``outputs/gpu_probe/<timestamp>/probe.json``. Choose ``train.batch_size``
and ``train.grad_accum`` from it (leave ~10 % headroom for data loading and fragmentation).
On CPU / MPS only step time is recorded; peak memory is CUDA only.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from triage.core.config import load_config, to_dict
from triage.core.paths import OUTPUT_DIR
from triage.training.gpu import collect_env, probe_memory


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--device", default=None, help="default: the train config's device")
    args = ap.parse_args()
    cfg = load_config(args.experiment, args.overrides)
    records = probe_memory(cfg, args.batch_sizes, steps=args.steps, device=args.device)
    out = OUTPUT_DIR / "gpu_probe" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    payload = {
        "experiment": args.experiment,
        "overrides": args.overrides,
        "steps": args.steps,
        "env": collect_env(args.device or "auto", matmul_n=256),
        "config": to_dict(cfg),
        "records": records,
    }
    (out / "probe.json").write_text(json.dumps(payload, indent=2, default=str))
    for r in records:
        print(r)
    print(f"→ {out / 'probe.json'}")


if __name__ == "__main__":
    main()
