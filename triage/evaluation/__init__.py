"""Evaluation framework: metrics, confidence intervals, calibration, clinical utility,
subgroups, error analysis, model comparison and reproducible reports.

It is model-agnostic. Everything takes ``y_true`` (class indices, GREEN=0, YELLOW=1, RED=2),
``probs`` (N×3) and an optional ``meta`` DataFrame (one row per clip, manifest columns).
It does not import torch.
"""
