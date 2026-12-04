"""Training losses (torch). Chosen by name from ``configs/loss/*.yaml`` via ``LOSSES``.

* ``ce``          cross-entropy, optional class weights / label smoothing
* ``focal``       multi-class focal loss (Lin et al. 2017), optional per-class alpha
* ``composite``   the proposal's L = w_main·L_main + w_pose·L_pose + w_cons·L_consistency

See docs/modules/losses.md and ADR-026/027.
"""

from triage.losses.base import LOSSES, LossOutput, build_loss, compute_loss
from triage.losses.weights import class_weights

__all__ = ["LOSSES", "LossOutput", "build_loss", "class_weights", "compute_loss"]
