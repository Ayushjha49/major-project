"""Explain a finished run: choose clips from its own predictions, explain them, render sheets.

    run folder ─ load_run ─ predict the split ─ select clips (missed RED, false alerts, top RED)
               └ Explainer (configs/xai/default.yaml) ─ sheets, maps.npz, explanations.json
               └ sanity check (weights randomised) ─ sanity.csv / sanity.png
    classical run ─ permutation importance of the pose features ─ permutation.csv / .png

Output: ``<run>/xai/<split>-<timestamp>/`` (or ``out_dir``).

Test split (ADR-038): a run's test split may be explained only **after** its final evaluation has
been recorded (``test_access.json``). Explanations of test clips can then feed the error analysis
but no longer influence any choice made before the test evaluation. The default split is val.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from triage.calibration import apply_temperature
from triage.core.logging import get_logger
from triage.core.paths import CONFIG_DIR
from triage.core.registry import _to_dict
from triage.core.types import CLASS_NAMES, RED, DataSource, Explanation
from triage.evaluation.report import provenance_info
from triage.experiments.final_eval import LEDGER, LoadedRun, load_run, predict_split

log = get_logger(__name__)
MODES = ("auto", "missed_red", "false_alert", "top_red", "random")


class TestNotEvaluatedError(RuntimeError):
    """Explaining test clips before the run's final evaluation is not allowed."""

    __test__ = False


@dataclass
class ExplainResult:
    out_dir: Path
    selected: pd.DataFrame
    summary: dict[str, Any]


def load_xai_config(overrides: list[str] | None = None, base: Any = None) -> DictConfig:
    cfg: Any = OmegaConf.load(CONFIG_DIR / "xai" / "default.yaml")
    if base is not None:
        cfg = OmegaConf.merge(cfg, base)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    assert isinstance(cfg, DictConfig)
    return cfg


def select_clips(
    df: pd.DataFrame, p_red: np.ndarray, tau: float, mode: str = "auto", n: int = 6, seed: int = 0
) -> pd.DataFrame:
    """Rows of ``df`` to explain, with ``p_red`` and a ``reason`` column. ``auto`` takes, in turn,
    missed RED (lowest p_RED first), false alerts (highest first) and detected RED (highest first),
    then fills up with the highest remaining p_RED."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    d = df.reset_index(drop=True).assign(p_red=np.asarray(p_red, float))
    is_red = d["label"].astype(str) == CLASS_NAMES[RED]
    alert = d["p_red"] >= tau
    groups = {
        "missed_red": d[is_red & ~alert].sort_values("p_red"),
        "false_alert": d[~is_red & alert].sort_values("p_red", ascending=False),
        "top_red": d[is_red & alert].sort_values("p_red", ascending=False),
    }
    if mode == "random":
        idx = np.random.default_rng(seed).permutation(len(d))[:n]
        return d.iloc[np.sort(idx)].assign(reason="random").reset_index(drop=True)
    if mode != "auto":
        return groups[mode].head(n).assign(reason=mode).reset_index(drop=True)
    picked: list[pd.DataFrame] = []
    queues = {k: g.assign(reason=k) for k, g in groups.items()}
    taken: set[int] = set()
    while len(taken) < n and any(len(q) for q in queues.values()):
        for k in list(queues):
            if len(taken) < n and len(queues[k]):
                row = queues[k].iloc[:1]
                picked.append(row)
                taken.add(int(row.index[0]))
                queues[k] = queues[k].iloc[1:]
    rest = d.drop(index=list(taken)).sort_values("p_red", ascending=False).head(n - len(taken))
    picked.append(rest.assign(reason="highest p_RED"))
    return pd.concat(picked).reset_index(drop=True)


def _check_split(run: LoadedRun, split: str) -> None:
    if split == "test" and not (run.run_dir / LEDGER).is_file():
        raise TestNotEvaluatedError(
            f"the test split of {run.run_dir} has not been evaluated yet. Explain validation clips, or run "
            "the final evaluation first (scripts/evaluate.py); test explanations are for error analysis "
            "after it (ADR-038)."
        )


def _jsonable(e: Explanation, label: str) -> dict[str, Any]:
    return {
        "clip_id": e.clip_id,
        "label": label,
        "target": CLASS_NAMES[e.target],
        "probs": dict(zip(CLASS_NAMES, map(float, e.probs), strict=True)),
        "frame_importance": {k: v.round(4).tolist() for k, v in e.frame_importance.items()},
        "pose_joint_attr": {k: v.round(5).tolist() for k, v in e.pose_joint_attr.items()},
        "modality": e.modality,
        "meta": e.meta,
    }


def _explain_classical(run: LoadedRun, df: pd.DataFrame, cfg: DictConfig, out: Path, wm: str | None) -> dict:
    from triage.pose.features import feature_table
    from triage.training.data import load_manifest, pose_frame_hw
    from triage.xai import permutation_importance
    from triage.xai.render import render_permutation

    _, root = load_manifest(run.cfg.data)
    X = feature_table(df, root, frame_hw=pose_frame_hw(run.cfg.data))
    y = np.array([CLASS_NAMES.index(str(v)) for v in df["label"]])
    pc = cfg.permutation
    feats = getattr(run.model, "features", None)
    present = set(y.tolist())
    if str(pc.metric) == "red_auc" and RED not in present or len(present) < 2:
        log.warning("permutation importance skipped: %s is undefined on this split", pc.metric)
        reason = f"{pc.metric} undefined on this split (classes present: {sorted(present)})"
        return {"method": "permutation_importance", "metric": str(pc.metric), "skipped": reason}
    table = permutation_importance(
        run.model.predict_proba, X, y, np.random.default_rng(int(pc.seed)),
        metric=str(pc.metric), n_repeats=int(pc.n_repeats), features=list(feats) if feats else None,
    )  # fmt: skip
    table.to_csv(out / "permutation.csv", index=False)
    render_permutation(table, out / "permutation.png", wm)
    return {
        "method": "permutation_importance",
        "metric": str(pc.metric),
        "top": table.head(10).to_dict("records"),
    }


def explain_run(
    run_dir: Path | str,
    *,
    split: str = "val",
    cfg: Any = None,
    out_dir: Path | None = None,
    device: str = "cpu",
) -> ExplainResult:
    t0 = time.perf_counter()
    xcfg = load_xai_config(base=cfg)
    run = load_run(run_dir)
    _check_split(run, split)
    out = Path(out_dir) if out_dir else run.run_dir / "xai" / f"{split}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    df, logits = predict_split(run, split, device=device)
    prov = provenance_info(df)
    wm = prov["watermark"]
    if wm:
        log.warning("%s (sources: %s)", wm, prov["sources"])
    summary: dict[str, Any] = {
        "run_dir": str(run.run_dir), "split": split, "created": datetime.now().isoformat(timespec="seconds"),
        "provenance": prov, "config": OmegaConf.to_container(xcfg, resolve=True),
    }  # fmt: skip
    if run.classical:
        summary["classical"] = _explain_classical(run, df, xcfg, out, wm)
        summary["seconds"] = time.perf_counter() - t0
        (out / "xai.json").write_text(json.dumps(summary, indent=2, default=str))
        return ExplainResult(out, df.iloc[:0], summary)

    import torch

    from triage.models.batch import collate
    from triage.preprocess.normalize import from_model_input
    from triage.training.data import build_dataset, load_manifest
    from triage.xai.explainer import Explainer
    from triage.xai.render import render_sanity, render_sheet
    from triage.xai.sanity import randomization_test

    T = run.calibration.temperature
    tau = float(run.calibration.tau)
    probs = apply_temperature(logits, T)
    sel = xcfg.select
    chosen = select_clips(df, probs[:, RED], tau, str(sel.mode), int(sel.n_clips), int(sel.seed))
    show = xcfg.show_frames
    if show is None:
        show = prov["sources"] == [DataSource.SYNTHETIC.value]
    summary |= {"tau": tau, "temperature": T, "show_frames": bool(show),
                "selected": chosen[["clip_id", "label", "p_red", "reason"]].to_dict("records")}  # fmt: skip

    model = run.model.to(torch.device(device)).eval()
    explainer = Explainer(
        model,
        dict(_to_dict(xcfg.methods)),
        temperature=T,
        target=str(xcfg.target),
        primary_video_method=str(xcfg.get("primary_video_method", "grad_rollout")),
    )
    _, root = load_manifest(run.cfg.data)
    rows = df[df["clip_id"].isin(chosen["clip_id"])].set_index("clip_id").loc[chosen["clip_id"]].reset_index()
    ds = build_dataset(
        rows, root, split, model,
        model_cfg=run.cfg.model, preprocess_cfg=run.cfg.get("preprocess"), data_cfg=run.cfg.data, train=False,
    )  # fmt: skip
    spec = model.input_spec
    labels: dict[str, str] = {
        str(c): str(lab) for c, lab in zip(chosen["clip_id"], chosen["label"], strict=True)
    }
    records, arrays = [], {}
    bs = int(xcfg.batch_size)
    first_batch = None
    for s in range(0, len(ds), bs):
        batch = collate([ds[i] for i in range(s, min(s + bs, len(ds)))])
        if first_batch is None:
            first_batch = batch
        for i, e in enumerate(explainer.explain(batch)):
            frames = None
            if batch.video is not None:
                frames = from_model_input(batch.video[i].numpy(), np.array(spec.mean), np.array(spec.std))
            render_sheet(e, frames, out / f"clip_{e.clip_id}.png", watermark=wm, label=labels[e.clip_id],
                         tau=tau, show_frames=bool(show))  # fmt: skip
            records.append(_jsonable(e, labels[e.clip_id]))
            for k, v in e.video_maps.items():
                arrays[f"{e.clip_id}/{k}"] = v.astype(np.float16)
            if e.pose_keypoint_attr is not None:
                arrays[f"{e.clip_id}/pose_ig"] = e.pose_keypoint_attr
    np.savez_compressed(out / "maps.npz", **arrays)
    (out / "explanations.json").write_text(json.dumps(records, indent=2, default=str))

    video_methods = [m for m in ("gradcam", "grad_rollout", "rollout") if m in explainer.methods]
    if xcfg.sanity.enabled and first_batch is not None and video_methods:
        n_sanity = int(xcfg.sanity.n_clips)
        sb = collate([ds[i] for i in range(min(n_sanity, len(ds)))])

        def maps_fn(m: Any, b: Any) -> dict[str, np.ndarray]:
            ex = Explainer(m, {n: dict(_to_dict(xcfg.methods))[n] for n in video_methods}, temperature=T,
                           target=str(xcfg.target))  # fmt: skip
            res = ex.explain(b)
            return {n: np.stack([e.video_maps[n] for e in res]) for n in video_methods}

        table = randomization_test(model, sb, maps_fn, seed=0, max_blocks=int(xcfg.sanity.max_blocks))
        table.to_csv(out / "sanity.csv", index=False)
        render_sanity(table, out / "sanity.png", wm)
        summary["sanity"] = table.groupby(["method", "stage"], sort=False)["spearman"].mean().reset_index()\
            .to_dict("records")  # fmt: skip
    summary["skipped_methods"] = explainer.skipped
    summary["seconds"] = time.perf_counter() - t0
    (out / "xai.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("explanations written to %s (%d clips, %.1f s)", out, len(records), summary["seconds"])
    return ExplainResult(out, chosen, summary)
