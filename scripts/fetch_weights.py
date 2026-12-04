"""Download pretrained video weights once, explicitly, and record their provenance.

Runs never download weights by themselves (``allow_download: false``, ADR-016/024). This script is
the one place that does, so what was fetched, from where and with which hash is visible.

    uv run python scripts/fetch_weights.py timesformer s3d r2plus1d_18
    uv run python scripts/fetch_weights.py all
    python scripts/fetch_weights.py all --pinned      # lab GPU server: the snapshot pinned in configs (M13)

* ``timesformer``: HuggingFace ``facebook/timesformer-base-finetuned-k400`` (config, weights,
  preprocessor_config.json). The commit hash is written into configs/model/timesformer*.yaml
  (``revision:``), so later runs load exactly this snapshot.
* torchvision 3D CNNs (``s3d``, ``r2plus1d_18``, ``r3d_18``, ``mc3_18``): Kinetics-400 weights into
  the torch hub cache, with torchvision's own hash check.

Writes a summary to ``weights/video_weights.json`` (sha256 of every file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from triage.core.paths import CONFIG_DIR, PROJECT_ROOT

HF_REPO = "facebook/timesformer-base-finetuned-k400"
TV_ARCHS = ("s3d", "r2plus1d_18", "r3d_18", "mc3_18")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned_revision() -> str:
    """The TimeSformer revision the configs are pinned to (configs/model/timesformer.yaml)."""
    m = re.search(r"revision:\s*([0-9a-f]{40})", (CONFIG_DIR / "model" / "timesformer.yaml").read_text())
    if m is None:
        raise SystemExit("no 40-character revision pinned in configs/model/timesformer.yaml")
    return m.group(1)


def fetch_timesformer(pinned: bool = False) -> dict[str, object]:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import HfApi, snapshot_download

    revision = pinned_revision() if pinned else HfApi().model_info(HF_REPO).sha
    patterns = ["config.json", "preprocessor_config.json", "*.safetensors"]
    path = Path(snapshot_download(HF_REPO, revision=revision, allow_patterns=patterns))
    if not list(path.glob("*.safetensors")):
        path = Path(
            snapshot_download(HF_REPO, revision=revision, allow_patterns=[*patterns, "pytorch_model.bin"])
        )
    files = {p.name: sha256(p) for p in sorted(path.iterdir()) if p.is_file()}
    if pinned:  # a second machine reproduces the pinned snapshot; configs stay untouched
        return {"repo": HF_REPO, "revision": revision, "files": files}
    for cfg in sorted((CONFIG_DIR / "model").glob("timesformer*.yaml")):
        text = cfg.read_text()
        new = re.sub(r"(revision:\s*)(\S+)", rf"\g<1>{revision}", text, count=1)
        if new != text:
            cfg.write_text(new)
            print(f"pinned revision in {cfg.relative_to(PROJECT_ROOT)}")
    return {"repo": HF_REPO, "revision": revision, "files": files}


def fetch_torchvision(arch: str) -> dict[str, object]:
    import torch

    from triage.models.video import _tv_weights

    weights, _ = _tv_weights(arch)
    torch.hub.load_state_dict_from_url(weights.url, progress=True, check_hash=True)
    file = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    return {
        "arch": arch,
        "weights": str(weights),
        "url": weights.url,
        "file": file.name,
        "sha256": sha256(file),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help=f"timesformer, {', '.join(TV_ARCHS)} or all")
    ap.add_argument(
        "--pinned",
        action="store_true",
        help="fetch the TimeSformer revision already pinned in the configs (second machine, e.g. the lab "
        "GPU server); never re-pin; refuse if a file differs from the hash in video_weights.json",
    )
    args = ap.parse_args()
    names = ["timesformer", *TV_ARCHS[:2]] if args.names == ["all"] else args.names
    out_path = PROJECT_ROOT / "weights" / "video_weights.json"
    summary = json.loads(out_path.read_text()) if out_path.is_file() else {}
    for name in names:
        if name == "timesformer":
            got = fetch_timesformer(pinned=args.pinned)
            old = summary.get(name)
            if args.pinned and old and old.get("files") != got["files"]:
                raise SystemExit(
                    f"TimeSformer files differ from the recorded hashes: {old['files']} vs {got['files']}"
                )
            summary[name] = got
        elif name in TV_ARCHS:
            summary[name] = fetch_torchvision(name)
        else:
            raise SystemExit(f"unknown name {name!r}")
        print(json.dumps({name: summary[name]}, indent=2))
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
