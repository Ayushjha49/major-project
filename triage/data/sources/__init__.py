"""Source adapters. Each adapter turns its own raw format into a validated manifest.

Contract: ``build_manifest(cfg) -> pd.DataFrame`` that passes
``triage.data.schema.validate_manifest``. Register new adapters in ``SOURCES``.
"""

from triage.core.registry import Registry

SOURCES: Registry = Registry("data source")
