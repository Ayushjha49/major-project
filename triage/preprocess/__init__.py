"""Frame preparation: which frames to use (temporal), how to size them (spatial), how to
turn them into model input (normalize), and how to de-identify exported footage (privacy).

Output is numpy (float32, T×C×H×W). The conversion to torch happens in the training/inference
collate step, so this module works without the deep-learning stack (ADR-011).
"""

from triage.preprocess.pipeline import PreprocessConfig, VideoPreprocessor, build_video_preprocessor
from triage.preprocess.temporal import SAMPLERS, FrameSampler, build_sampler

__all__ = [
    "SAMPLERS",
    "FrameSampler",
    "PreprocessConfig",
    "VideoPreprocessor",
    "build_sampler",
    "build_video_preprocessor",
]
