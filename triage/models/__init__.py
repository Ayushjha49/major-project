"""Triage models.

Neural models (torch) return ``core.types.ModelOutput`` from a ``core.types.ModelBatch``:

* ``pose_net``    pose stream only (MLP per frame + temporal pooling or GRU)
* ``video_net``   video backbone only (TimeSformer, or the 3D-CNN baseline S3D / R(2+1)D)
* ``fusion_net``  the proposal's model: video CLS ⊕ pose embedding → head, plus a pose aux head

Classical baselines (scikit-learn, **no torch**) work on clip-level pose features:
``prevalence``, ``pose_logreg``, ``pose_gbm``.

Everything is built by name with :func:`build_model` from ``configs/model/*.yaml``. This file
imports nothing heavy, so classical baselines can be used without torch installed.
"""

from triage.models.registry import CLASSICAL, MODELS, VIDEO_BACKBONES, build_model, is_classical

__all__ = ["CLASSICAL", "MODELS", "VIDEO_BACKBONES", "build_model", "is_classical"]
