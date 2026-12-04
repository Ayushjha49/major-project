"""Inference engine: one clip (``ClipSegment``) in, one calibrated ``Prediction`` out, with per-stage
latency.

    clip.mp4 ──(one decoding pass)──┬─► pose frames (fixed_rate 15 fps) ─► pose backend, batches
                                    │        └─► select_subject(target_box = the clip's tracked box)
                                    │              └─► pose model input (neural) or clip features (classical)
                                    └─► video frames (the run's sampler, e.g. 8 uniform) ─► run's transform
                                                                                  │
                     model ─► logits ─► softmax(logits / T) ─► p_RED >= τ ? (T, τ from validation)

Train/serve parity (ADR-045): the video sampler and transform, the pose transform and the clip
features come from the same functions training used (``training.data.video_pipeline``,
``pose_pipeline``, ``pose.features.clip_feature_row``), and the decision rule is the evaluation's
(``p_RED >= τ``). The pose extraction settings (backend, sampler) should equal those that built the
training pose cache; the engine compares them when it can and flags a mismatch on every prediction.

Memory: the clip is decoded once, frame by frame. Only the video model's frames (8) are kept; pose
frames go to the detector in batches and are dropped, so a 1080p clip never sits in memory whole.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from triage.calibration import apply_temperature, softmax
from triage.core.logging import get_logger
from triage.core.paths import CONFIG_DIR, PROJECT_ROOT
from triage.core.types import CLASS_NAMES, RED, ClipSegment, PoseSequence, Prediction, Sample
from triage.data.video_io import iter_frames, video_info
from triage.evaluation.metrics import predict_labels
from triage.inference.bundle import ModelBundle
from triage.pose.base import Detection, PoseBackend, build_backend
from triage.pose.features import CLIP_FEATURE_NAMES, clip_feature_row, keypoint_rate
from triage.pose.select import select_subject
from triage.preprocess.spatial import resize_geometry
from triage.preprocess.temporal import build_sampler

log = get_logger(__name__)
WATERMARK = "PIPELINE TEST — NOT RESEARCH RESULTS"  # same text as triage.evaluation.report (ADR-004)


@dataclass
class EngineConfig:
    device: str = "auto"  # torch device for neural models: auto = cuda > mps > cpu
    pose_backend: dict[str, Any] | None = None  # e.g. configs/pose/yolov8n.yaml `backend`
    pose_sampler: dict[str, Any] = field(default_factory=lambda: {"name": "fixed_rate", "target_fps": 15})
    selection: dict[str, Any] = field(default_factory=lambda: {"strategy": "target_box", "iou_thr": 0.3})
    fallback_strategy: str = "iou_track"  # when the clip has no usable tracked box
    features: dict[str, Any] = field(default_factory=lambda: {"min_conf": 0.3, "max_gap": 5, "lying_deg": 60})
    min_pose_detected: float = 0.3  # below this share of pose frames, flag "low_pose_coverage"
    pose_batch: int | None = None  # frames per detector call (memory); None = the backend's own batch

    @classmethod
    def from_cfg(cls, cfg: Any) -> EngineConfig:
        """From an inference config (``configs/inference/*.yaml``): ``pose_config`` names a file in
        configs/pose/ whose backend, sampler and feature settings are used unless overridden."""
        from omegaconf import OmegaConf

        raw: Any = OmegaConf.to_container(cfg, resolve=True) if not isinstance(cfg, dict) else dict(cfg)
        d = {str(k): v for k, v in raw.items() if not str(k).startswith("_")}
        pose_file = d.pop("pose_config", None)
        if pose_file:
            pc: Any = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "pose" / f"{pose_file}.yaml"))
            d.setdefault("pose_backend", pc.get("backend"))
            d.setdefault("pose_sampler", pc.get("sampler"))
            d.setdefault("features", pc.get("features"))
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown engine config keys: {unknown}")
        return cls(**{k: v for k, v in d.items() if v is not None})


@dataclass
class PreparedClip:
    """Model input for one clip plus what the engine learnt on the way (for the prediction's meta)."""

    sample: Sample | None  # neural models
    features: Any | None  # classical models: one-row DataFrame
    pose: PoseSequence | None
    meta: dict[str, Any]
    stage_ms: dict[str, float]


def _torch_device(device: str) -> Any:
    import torch

    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pose_settings_check(bundle: ModelBundle, backend_desc: dict[str, Any], sampler: dict[str, Any]) -> dict:
    """Compare the engine's pose extraction with the one that built the training pose cache.

    Status ``match`` / ``differs`` (with the differing keys) / ``unknown`` (no training data folder
    on this machine, or training poses not from a pose cache, e.g. synthetic ground truth)."""
    data_cfg = bundle.meta.get("data_cfg") or {}
    try:
        import pandas as pd

        root = PROJECT_ROOT / str(data_cfg["root"])
        paths = pd.read_csv(root / "manifest.csv", usecols=["pose_path"])["pose_path"].dropna()
        extraction = (root / str(paths.iloc[0])).parent / "extraction.json"
        train = json.loads(extraction.read_text())
    except (KeyError, IndexError, OSError, ValueError):
        return {
            "status": "unknown",
            "reason": "training pose cache not found (synthetic truth or other machine)",
        }
    ignore = {"device"}
    a = {k: v for k, v in train.get("backend", {}).items() if k not in ignore}
    b = {k: v for k, v in backend_desc.items() if k not in ignore}
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    if train.get("sampler") != sampler:
        diff.append("sampler")
    return {"status": "differs" if diff else "match", "differs": diff, "cache": str(extraction.parent)}


class InferenceEngine:
    def __init__(
        self, bundle: ModelBundle, cfg: EngineConfig | None = None, pose_backend: PoseBackend | None = None
    ) -> None:
        self.bundle, self.cfg = bundle, cfg or EngineConfig()
        needs = bundle.needs
        self.device: Any = None
        self.video_sampler = self.video_transform = self.pose_transform = None
        self.backend: PoseBackend | None = None
        if not bundle.classical:
            from triage.training.data import pose_pipeline, video_pipeline

            self.device = _torch_device(self.cfg.device)
            bundle.model.to(self.device)
            bundle.model.eval()
            if "video" in needs:
                self.video_sampler, self.video_transform = video_pipeline(
                    bundle.model, bundle.preprocess_cfg, train=False
                )
            if "pose" in needs:
                self.pose_transform = pose_pipeline(bundle.model_cfg)
        if "pose" in needs:
            self.pose_sampler = build_sampler(self.cfg.pose_sampler)
            if pose_backend is not None:
                self.backend = pose_backend
            elif self.cfg.pose_backend is not None:
                bcfg = dict(self.cfg.pose_backend)
                if self.cfg.pose_batch:
                    bcfg["batch"] = int(self.cfg.pose_batch)
                self.backend = build_backend(bcfg)
            else:
                raise ValueError(f"model {bundle.name} needs pose: give a pose backend (pose_config)")
            self.pose_check = pose_settings_check(bundle, self.backend.describe(), self.cfg.pose_sampler)
            if self.pose_check["status"] == "differs":
                log.warning("pose settings differ from the training cache: %s", self.pose_check["differs"])
        else:
            self.pose_check = {"status": "not_used"}

    # --- preparation ------------------------------------------------------------------------------
    def prepare(self, seg: ClipSegment) -> PreparedClip:
        path = Path(seg.video_path)
        ms: dict[str, float] = dict.fromkeys(("decode", "pose_detect"), 0.0)
        t_all = time.perf_counter()
        n, header_fps = video_info(path)
        fps = float(seg.fps or header_fps or 0.0) or None
        v_idx = np.asarray(self.video_sampler(n, fps)) if self.video_sampler is not None else np.zeros(0, int)
        p_idx = np.asarray(self.pose_sampler(n, fps)) if self.backend is not None else np.zeros(0, int)
        vset, pset = {int(i) for i in v_idx}, {int(i) for i in p_idx}
        kept: dict[int, np.ndarray] = {}
        dets_by: dict[int, list[Detection]] = {}
        batch: list[np.ndarray] = []
        bidx: list[int] = []
        bsize = max(1, int(self.cfg.pose_batch or getattr(self.backend, "batch", None) or 16))
        frame_hw: tuple[int, int] | None = None

        def flush() -> None:
            assert self.backend is not None
            t = time.perf_counter()
            for j, d in zip(bidx, self.backend.detect(np.stack(batch)), strict=True):
                dets_by[j] = d
            ms["pose_detect"] += 1000 * (time.perf_counter() - t)
            batch.clear()
            bidx.clear()

        frames = iter_frames(path, sorted(vset | pset))
        while True:
            t = time.perf_counter()
            item = next(frames, None)
            ms["decode"] += 1000 * (time.perf_counter() - t)
            if item is None:
                break
            j, frame = item
            frame_hw = (int(frame.shape[0]), int(frame.shape[1]))
            if j in vset:
                kept[j] = frame
            if j in pset:
                batch.append(frame)
                bidx.append(j)
                if len(batch) == bsize:
                    flush()
        if batch:
            flush()
        if frame_hw is None:
            raise OSError(f"no frames decoded from {path}")
        flags = list(seg.flags)
        meta: dict[str, Any] = {"frame_hw": list(frame_hw), "num_frames": n, "fps": fps}

        pose_seq = pose_in = features = None
        if self.backend is not None:
            t = time.perf_counter()
            pose_seq = self._select(seg, p_idx, dets_by, frame_hw, flags)
            ms["pose_select"] = 1000 * (time.perf_counter() - t)
            rate = keypoint_rate(fps, p_idx)
            frac = float(pose_seq.detected.mean()) if len(pose_seq) else 0.0
            if frac < self.cfg.min_pose_detected:
                flags.append("low_pose_coverage")
            meta |= {"pose_detected_frac": frac, "pose_rate_hz": rate, "pose_frame_indices": p_idx.tolist()}
            t = time.perf_counter()
            if self.bundle.classical:
                import pandas as pd

                row = clip_feature_row(
                    pose_seq.keypoints, pose_seq.frame_hw, rate or 15.0, **self.cfg.features
                )
                features = pd.DataFrame([row], columns=list(CLIP_FEATURE_NAMES))
            else:
                assert self.pose_transform is not None
                pose_in = self.pose_transform(pose_seq.keypoints_px())
            ms["pose_features"] = 1000 * (time.perf_counter() - t)
            if self.pose_check["status"] == "differs":
                flags.append("pose_settings_differ_from_training")

        video = None
        if self.video_transform is not None:
            t = time.perf_counter()
            last = kept[max(kept)] if kept else None
            if last is None:
                raise OSError(f"no video frames decoded from {path}")
            raw = np.stack([kept.get(int(i), last) for i in v_idx])  # past the end: repeat the last frame
            video = self.video_transform(raw)
            c = self.video_transform.cfg
            meta["video_frame_indices"] = v_idx.tolist()
            meta["video_geometry"] = resize_geometry(
                frame_hw, c.size, c.resize_mode, fallback=c.fallback_mode
            )
            ms["video_prep"] = 1000 * (time.perf_counter() - t)
        del kept
        meta["flags"] = flags
        sample = None
        if not self.bundle.classical:
            sample = Sample(seg.clip_id, "", video, pose_in, None, {})
        ms["prepare_total"] = 1000 * (time.perf_counter() - t_all)
        return PreparedClip(sample, features, pose_seq, meta, ms)

    def _select(
        self,
        seg: ClipSegment,
        p_idx: np.ndarray,
        dets_by: dict[int, list[Detection]],
        frame_hw: tuple[int, int],
        flags: list[str],
    ) -> PoseSequence:
        dets = [dets_by.get(int(j), []) for j in p_idx]
        sel = dict(self.cfg.selection)
        strategy = str(sel.pop("strategy", "target_box"))
        target = None
        if strategy == "target_box":
            target = self._target_boxes(seg, p_idx)
            if target is None or not np.isfinite(target).all(1).any():
                flags.append("no_target_box")
                strategy, target = self.cfg.fallback_strategy, None
        return select_subject(dets, frame_hw, strategy, target_box=target, **sel)

    @staticmethod
    def _target_boxes(seg: ClipSegment, p_idx: np.ndarray) -> np.ndarray | None:
        if not seg.boxes_path or not Path(seg.boxes_path).is_file():
            return None
        from triage.segmentation.clipper import load_clip_boxes

        boxes, _, _ = load_clip_boxes(seg.boxes_path)
        out = np.full((len(p_idx), 4), np.nan, np.float32)
        ok = p_idx < len(boxes)
        out[ok] = boxes[p_idx[ok]]
        return out

    # --- scoring ----------------------------------------------------------------------------------
    def logits(self, prep: PreparedClip) -> np.ndarray:
        if self.bundle.classical:
            return np.log(np.clip(self.bundle.model.predict_proba(prep.features), 1e-7, 1.0))[0]
        import torch

        from triage.models.batch import collate

        assert prep.sample is not None
        batch = collate([prep.sample])
        with torch.inference_mode():
            if batch.video is not None:
                batch.video = batch.video.to(self.device)
            if batch.pose is not None:
                batch.pose = batch.pose.to(self.device)
            out = self.bundle.model(batch)
        return out.logits.float().cpu().numpy().astype(np.float64)[0]

    def predict(self, seg: ClipSegment) -> Prediction:
        t0 = time.perf_counter()
        prep = self.prepare(seg)
        ms = prep.stage_ms
        t = time.perf_counter()
        z = self.logits(prep)
        if self.device is not None and self.device.type == "cuda":
            import torch

            torch.cuda.synchronize()
        ms["model"] = 1000 * (time.perf_counter() - t)
        t = time.perf_counter()
        cal = self.bundle.calibration
        probs = softmax(z[None])[0]
        cprobs = apply_temperature(z[None], cal.temperature)[0]
        flag = bool(cprobs[RED] >= cal.tau)  # the evaluation's rule (calibration.threshold)
        ms["calibrate"] = 1000 * (time.perf_counter() - t)
        ms["total"] = 1000 * (time.perf_counter() - t0)
        pipeline_test = self.bundle.pipeline_test or not _is_research(seg.source)
        meta = {
            **prep.meta,
            "camera": seg.camera,
            "reason": seg.reason,
            "t_start": seg.t_start,
            "t_end": seg.t_end,
            "wall_start": seg.wall_start,
            "entry_frame": seg.entry_frame,
            "source": seg.source,
            "model": self.bundle.name,
            "run_dir": str(self.bundle.run_dir) if self.bundle.run_dir else None,
            "logits": z.tolist(),
            "temperature": cal.temperature,
            "tau_stable": cal.threshold_fit.stable,
            # the evaluation's rule (RED if p_RED >= τ, else the larger of GREEN / YELLOW), not the argmax:
            # the class a nurse sees must be the one that was validated (ADR-051)
            "suggested": suggested_class(cprobs, cal.tau),
            "argmax": CLASS_NAMES[int(np.argmax(cprobs))],
            "stage_ms": {k: round(v, 3) for k, v in ms.items()},
            "pose_settings": self.pose_check["status"],
            "pipeline_test": pipeline_test,
            "watermark": WATERMARK if pipeline_test else None,
        }
        return Prediction(
            clip_id=seg.clip_id,
            probs=probs,
            calibrated_probs=cprobs,
            alert=flag,
            tau=float(cal.tau),
            latency_ms=ms["total"],
            track_id=seg.track_id,
            meta=meta,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "bundle": self.bundle.describe(),
            "device": str(self.device) if self.device is not None else "cpu (classical)",
            "pose_backend": self.backend.describe() if self.backend is not None else None,
            "pose_sampler": self.cfg.pose_sampler if self.backend is not None else None,
            "selection": self.cfg.selection,
            "pose_settings_check": self.pose_check,
        }


def suggested_class(calibrated_probs: np.ndarray, tau: float) -> str:
    """The class shown to nurses for one clip: the evaluation's decision rule (``predict_labels``: RED if
    calibrated p_RED >= τ, else the larger of GREEN and YELLOW), so the colour on the dashboard is the
    operating point that was validated. Not the argmax: with τ above 0.5 the argmax can say RED for a clip
    that does not reach τ, and with τ below it can say GREEN for a flagged clip (ADR-051)."""
    return CLASS_NAMES[int(predict_labels(np.asarray(calibrated_probs, float)[None], float(tau))[0])]


def _is_research(source: str) -> bool:
    from triage.core.types import DataSource

    try:
        return DataSource(source).is_research
    except ValueError:
        return False


__all__ = [
    "EngineConfig",
    "InferenceEngine",
    "PreparedClip",
    "WATERMARK",
    "pose_settings_check",
    "suggested_class",
]
