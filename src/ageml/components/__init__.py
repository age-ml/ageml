"""What pipelines are made of: versioned components, their parameters and the metrics."""

from ageml.components.metrics import METRICS, require_metric, supports
from ageml.components.registry import (
    COLUMN_TRANSFORMER,
    COMPONENTS,
    canonical_value,
    component,
    folded,
    latest,
    pipeline_path,
)
from ageml.components.tasks import TASKS

__all__ = [
    "COLUMN_TRANSFORMER",
    "COMPONENTS",
    "METRICS",
    "TASKS",
    "canonical_value",
    "component",
    "folded",
    "latest",
    "pipeline_path",
    "require_metric",
    "supports",
]
