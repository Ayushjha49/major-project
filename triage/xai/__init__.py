"""Explainability (M8): why did the model score this clip as it did?

* ``gradcam``            class-specific space-time heatmap (TimeSformer tokens or 3D-CNN features)
* ``grad_rollout``       gradient-weighted attention rollout (class-specific, Chefer et al. 2021)
* ``rollout``            attention rollout through divided space-time attention (class-agnostic)
* ``pose_ig``            integrated gradients on the pose keypoints (joints, frames)
* ``joint_occlusion``    drop in p(target) when one joint is removed
* ``modality_occlusion`` drop in p(target) when the video or the pose stream is removed
* ``permutation_importance`` for the classical baselines (no torch)
* ``randomization_test`` sanity check of the maps (Adebayo et al. 2018)

Explanations support review of the model's behaviour and error analysis. They are not proof that
the model is right, and the dashboard must not present them as a clinical reason.
Importing this package does not import torch; import ``triage.xai.explainer`` for ``Explainer``.
"""

from triage.xai.permutation import permutation_importance
from triage.xai.registry import XAI_METHODS

__all__ = ["XAI_METHODS", "permutation_importance"]
