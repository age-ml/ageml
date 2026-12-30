"""Metrics and what they need from a model."""

from collections.abc import Iterable
from dataclasses import dataclass

from ageml.components.registry import component
from ageml.domain import Task


@dataclass(frozen=True)
class Metric:
    task: Task
    greater_is_better: bool
    needs_probabilities: bool = False


METRICS = {
    "accuracy": Metric("classification", True),
    "balanced_accuracy": Metric("classification", True),
    "f1_macro": Metric("classification", True),
    "roc_auc": Metric("classification", True, needs_probabilities=True),
    "log_loss": Metric("classification", False, needs_probabilities=True),
    "r2": Metric("regression", True),
    "rmse": Metric("regression", False),
    "mae": Metric("regression", False),
    "silhouette": Metric("clustering", True),
    "calinski_harabasz": Metric("clustering", True),
    "davies_bouldin": Metric("clustering", False),
}


def supports(candidate_id: str, metric: str) -> None:
    """Reject a model that cannot produce what a metric needs."""
    if METRICS[metric].needs_probabilities and not component(candidate_id).probabilities:
        raise ValueError(f"{candidate_id} gives no probabilities, which {metric} needs")


def require_metric(metric: str, task: Task, models: Iterable[str]) -> None:
    """Reject a metric that does not measure the task or that a model cannot support."""
    if metric not in METRICS or METRICS[metric].task != task:
        raise ValueError(f"{metric!r} is not a {task} metric")
    for candidate_id in models:
        supports(candidate_id, metric)
