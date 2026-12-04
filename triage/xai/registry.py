"""XAI method registry. Importing this module does not import torch."""

from __future__ import annotations

from typing import Any

from triage.core.registry import Registry

# name → method class. A method is built with its config keys and called as
# ``method(model, batch, target) -> list[dict]`` (one dict of ``Explanation`` fields per clip).
XAI_METHODS: Registry[Any] = Registry("xai method")
