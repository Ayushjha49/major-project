"""Latency benchmark of the inference engine: per-stage p50 / p95 / max for one clip at a time.

    uv run python scripts/benchmark_latency.py --run outputs/runs/<exp>/<ts>   # synthetic 1080p clips
    uv run python scripts/benchmark_latency.py --run <run_dir> --segments <dir>/segments.csv   # real clips
    uv run python scripts/benchmark_latency.py --demo        # posture model + blob skeleton, no weights
    options: --n 20 --warmup 2 --resolution 1080x1920 --fps 30 --length 5 --device auto --pose-batch 4
    Engine settings come from configs/inference/<--config>.yaml (as in the live loop).

What is timed: everything after a clip is cut, as in the live loop — decoding, pose detection and
subject selection, pose features / model input, video preprocessing, the model, calibration. The
proposal's target is ≤ 2 s per clip on the lab RTX 3060. A run on another machine is recorded with
its machine and device and must not be quoted as the deployment latency.

Synthetic clips (default) contain painted boxes, not people: the pose detector runs at full cost but
finds no one, so the measured time is the real compute of every stage, not a test of what is detected.

Writes ``outputs/latency/<ts>/latency.json`` and ``latency.md``. Memory: clips are rendered and scored one
at a time; frames are upscaled while being written, so a 1080p clip is never held in memory whole.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from triage.core.config import load_group_config
from triage.core.paths import OUTPUT_DIR, git_revision
from triage.core.types import ClipSegment
from triage.inference import EngineConfig, InferenceEngine, load_bundle
from triage.inference.latency import machine_info, peak_rss_mb, summarise

STAGES = [
    "decode",
    "pose_detect",
    "pose_select",
    "pose_features",
    "video_prep",
    "model",
    "calibrate",
    "total",
]


def synthetic_clips(out: Path, k: int, hw: tuple[int, int], fps: float, length_s: float) -> list[ClipSegment]:
    from triage.inference.synthetic import make_deterioration_scene

    H, W = hw
    n = int(round(length_s * fps))
    segs = []
    for i in range(k):
        scene = make_deterioration_scene(n, fps=fps, appear=0, stop=n, slump=(0, n), seed=i)  # 120×160
        sy, sx = H / scene.frames.shape[1], W / scene.frames.shape[2]
        path = out / f"bench_{i}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))  # type: ignore[attr-defined]
        for f in scene.frames:
            big = cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR)
            writer.write(cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
        writer.release()
        boxes = scene.truth_boxes[0] * np.array([sx, sy, sx, sy], np.float32)
        side = out / f"bench_{i}.boxes.npz"
        np.savez_compressed(side, boxes=boxes, frame_indices=np.arange(n), frame_hw=np.asarray(hw),
                            track_id=np.asarray(i), fps=np.asarray(fps))  # fmt: skip
        segs.append(ClipSegment(f"bench_{i}", i, "bench", "synthetic", str(path), str(side), 0, n, fps, 0.0,
                                length_s, 0))  # fmt: skip
    return segs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="training run folder")
    ap.add_argument(
        "--demo", action="store_true", help="synthetic posture model + blob skeleton (no weights)"
    )
    ap.add_argument("--segments", type=Path, help="segments.csv of real clips (default: synthetic clips)")
    ap.add_argument("--n", type=int, default=20, help="timed clips")
    ap.add_argument("--warmup", type=int, default=2, help="untimed clips first (model load, caches)")
    ap.add_argument("--resolution", default="1080x1920", help="HxW of synthetic clips")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--length", type=float, default=5.0, help="seconds per synthetic clip")
    ap.add_argument("--distinct", type=int, default=3, help="distinct synthetic clips (cycled)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--config", default="default", help="configs/inference/<name>.yaml (engine section)")
    ap.add_argument(
        "--pose-config", default=None, help="override engine.pose_config (configs/pose/<name>.yaml)"
    )
    ap.add_argument("--pose-batch", type=int, default=None, help="frames per detector call (default: config)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or OUTPUT_DIR / "latency" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    if args.demo:
        from triage.inference.synthetic import BlobSkeletonBackend, posture_bundle

        bundle = posture_bundle(seed=0)
        engine = InferenceEngine(bundle, EngineConfig(device="cpu"), BlobSkeletonBackend())
    elif args.run:
        bundle = load_bundle(args.run)
        ecfg = load_group_config("inference", args.config)["engine"] | {"device": args.device}
        if args.pose_config:
            ecfg["pose_config"] = args.pose_config
        cfg = EngineConfig.from_cfg(ecfg)
        if cfg.pose_backend is not None:
            cfg.pose_backend = {**cfg.pose_backend, "device": args.device}
        if args.pose_batch:
            cfg.pose_batch = args.pose_batch
        engine = InferenceEngine(bundle, cfg)
    else:
        ap.error("--run or --demo is required")
    load_s = time.perf_counter() - t_load

    if args.segments:
        from triage.segmentation import read_segments

        segs = read_segments(args.segments)
        clip_desc: dict[str, Any] = {"kind": "segments", "path": str(args.segments), "available": len(segs)}
    else:
        H, W = (int(v) for v in args.resolution.lower().split("x"))
        segs = synthetic_clips(out, max(1, args.distinct), (H, W), args.fps, args.length)
        clip_desc = {"kind": "synthetic (painted boxes, no real people)", "frame_hw": [H, W], "fps": args.fps,
                     "length_s": args.length, "distinct": len(segs)}  # fmt: skip
    if not segs:
        raise SystemExit("no clips")

    for i in range(args.warmup):
        engine.predict(segs[i % len(segs)])
    timings, flags = [], {}
    for i in range(args.n):
        p = engine.predict(segs[i % len(segs)])
        timings.append(p.meta["stage_ms"])
        for f in p.meta["flags"]:
            flags[f] = flags.get(f, 0) + 1
    stats = summarise(timings)
    cuda_mb = None
    if engine.device is not None and engine.device.type == "cuda":
        import torch

        cuda_mb = torch.cuda.max_memory_allocated() / 2**20
    total = stats["total"]
    machine = machine_info()
    result = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": git_revision(),
        "machine": machine,
        "engine": engine.describe(),
        "clips": clip_desc,
        "n_timed": args.n,
        "warmup": args.warmup,
        "bundle_load_s": round(load_s, 3),
        "stage_ms": stats,
        "clip_flags": flags,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "cuda_max_allocated_mb": cuda_mb,
        "target": "≤ 2000 ms per clip on the lab RTX 3060 (proposal)",
        "note": "Measured on the machine above only; not the deployment GPU unless it says so.",
    }
    (out / "latency.json").write_text(json.dumps(result, indent=2, default=str))
    lines = [
        "# Inference latency benchmark",
        "",
        f"Machine: {machine['platform']} ({machine['machine']}); device `{result['engine']['device']}`; "
        f"torch threads {machine.get('torch_threads', 'n/a')}. **Not the deployment GPU** unless stated.",
        f"Model: `{bundle.name}` ({'classical' if bundle.classical else 'neural'}); "
        f"pose backend `{(engine.backend.describe() or {}).get('backend') if engine.backend else 'none'}`.",
        f"Clips: {clip_desc}. Timed {args.n} (after {args.warmup} warm-up), one at a time.",
        "",
        "| stage | p50 ms | p95 ms | max ms |",
        "|---|---|---|---|",
        *[f"| {s} | {stats[s]['p50']:.1f} | {stats[s]['p95']:.1f} | {stats[s]['max']:.1f} |"
          for s in STAGES if s in stats],
        "",
        f"Peak process memory {result['peak_rss_mb']} MB"
        + (f"; CUDA max allocated {cuda_mb:.0f} MB" if cuda_mb else "") + ".",
        f"Clip flags: {flags or 'none'}.",
    ]  # fmt: skip
    (out / "latency.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"total p95 {total['p95']:.0f} ms on this machine → {out}")
    for s in segs if not args.segments else []:
        Path(s.video_path).unlink(missing_ok=True)  # synthetic clips are not kept
        Path(s.boxes_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
