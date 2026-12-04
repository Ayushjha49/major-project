"""Live inference: score each clip, re-score each waiting patient, raise alerts for nurses to decide.

* ``bundle``     load a finished run (model + validation T and τ); deployment guard (ADR-004)
* ``engine``     ClipSegment → calibrated ``Prediction`` with per-stage latency (train/serve parity)
* ``rescoring``  per-track score history, trend, overdue re-scores
* ``alerts``     rules, one pending card per patient, cooldown, nurse acknowledgement (never automatic)
* ``live``       segmentation → engine → rescoring → alerts, audit trail (events.jsonl)
* ``latency``    p50 / p95 per stage, peak memory
* ``synthetic``  deterioration scene, blob-skeleton pose backend, posture model (**pipeline tests only**)

Decision support only: every alert waits for a named nurse to confirm or dismiss it.
Heavy imports (torch, the pose backend) happen only when an engine is built for a model that needs them.
"""

from triage.inference.alerts import AlertConfig, AlertDecision, AlertManager, AlertStateError
from triage.inference.bundle import DeploymentError, ModelBundle, check_deployment, load_bundle
from triage.inference.engine import EngineConfig, InferenceEngine
from triage.inference.live import LiveResult, LiveTriage
from triage.inference.rescoring import Rescorer, ScorePoint, TrackState, Trend

__all__ = [
    "AlertConfig",
    "AlertDecision",
    "AlertManager",
    "AlertStateError",
    "DeploymentError",
    "EngineConfig",
    "InferenceEngine",
    "LiveResult",
    "LiveTriage",
    "ModelBundle",
    "Rescorer",
    "ScorePoint",
    "TrackState",
    "Trend",
    "check_deployment",
    "load_bundle",
]
