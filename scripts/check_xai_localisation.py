"""Localisation check of the video explanation methods on planted evidence (ADR-037).

For each seed: train a tiny randomly initialised TimeSformer on clips whose class is decided by a
bright square in one of 16 patch cells (and, in a second condition, a brighter distractor square
that every clip carries), then measure how often each method's RED map is hottest in
that cell (the "pointing game"; chance = 1/16). Writes outputs/xai_checks/<timestamp>/pointing.json.

This checks the *methods* on a task with known ground truth. It says nothing about what the real
model attends to on patients.

    uv run python scripts/check_xai_localisation.py [--seeds 5] [--steps 300]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np
import torch

from triage.core.paths import OUTPUT_DIR, git_revision
from triage.core.types import RED, ModelBatch
from triage.models import build_model
from triage.xai.explainer import Explainer
from triage.xai.sanity import planted_evidence, pointing_accuracy

METHODS = ("gradcam", "grad_rollout", "rollout")
BACKBONE = {
    "name": "timesformer", "pretrained": None,
    "config": {"image_size": 32, "patch_size": 8, "num_frames": 2, "hidden_size": 32,
               "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64},
}  # fmt: skip


def one_seed(seed: int, steps: int, n_eval: int, distractor: bool) -> dict:
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    model = build_model({"name": "video_net", "backbone": BACKBONE})
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(steps):
        v, y, _ = planted_evidence(gen, 32, distractor=distractor)
        loss = torch.nn.functional.cross_entropy(model(ModelBatch([""] * 32, video=v)).logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    v, y, cell = planted_evidence(gen, n_eval, distractor=distractor)
    with torch.no_grad():
        acc = float((model(ModelBatch([""] * n_eval, video=v)).logits.argmax(1) == y).float().mean())
    pos = np.flatnonzero(y.numpy() == RED)
    batch = ModelBatch([str(i) for i in pos], video=v[pos])
    exps = Explainer(model, {m: {} for m in METHODS}).explain(batch)
    point = {m: pointing_accuracy([e.video_maps[m] for e in exps], cell[pos]) for m in METHODS}
    return {
        "seed": seed,
        "distractor": distractor,
        "accuracy": acc,
        "n_red_clips": len(pos),
        "pointing": point,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=128)
    args = ap.parse_args()
    t = time.perf_counter()
    runs = [one_seed(s, args.steps, args.n_eval, d) for d in (False, True) for s in range(args.seeds)]
    summary = {}
    for cond, d in (("evidence_only", False), ("with_distractor", True)):
        sub = [r for r in runs if r["distractor"] is d]
        summary[cond] = {
            m: {"mean": float(np.mean([r["pointing"][m] for r in sub])),
                "min": float(np.min([r["pointing"][m] for r in sub])),
                "max": float(np.max([r["pointing"][m] for r in sub]))}
            for m in METHODS
        }  # fmt: skip
    out = OUTPUT_DIR / "xai_checks" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "what": "pointing game on planted evidence, without and with a salient distractor (chance = 1/16); "
                "checks the methods, not the real model",
        "git": git_revision(), "seeds": args.seeds, "train_steps": args.steps, "chance": 1 / 16,
        "summary": summary, "runs": runs, "seconds": time.perf_counter() - t,
    }  # fmt: skip
    (out / "pointing.json").write_text(json.dumps(result, indent=2))
    for cond, per in summary.items():
        for m, s in per.items():
            print(
                f"{cond:16s} {m:13s} pointing mean {s['mean']:.3f} (min {s['min']:.3f}, max {s['max']:.3f})"
            )
    print(f"model accuracy per run: {[round(r['accuracy'], 3) for r in runs]}")
    print(f"written to {out / 'pointing.json'}")


if __name__ == "__main__":
    main()
