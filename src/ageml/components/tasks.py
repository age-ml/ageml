"""The tasks AGE-ML performs. A new one is an entry here, with components and metrics of its own."""

from collections.abc import Mapping
from dataclasses import dataclass

from ageml.domain import Family, Task


@dataclass(frozen=True)
class TaskInfo:
    family: Family  # prediction needs a target, structure takes none
    metric: str  # unless a specification names another


TASKS: Mapping[Task, TaskInfo] = {
    "classification": TaskInfo("prediction", "balanced_accuracy"),
    "regression": TaskInfo("prediction", "rmse"),
    "clustering": TaskInfo("structure", "silhouette"),
}
