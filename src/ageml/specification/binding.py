"""Joining a specification with the task and columns of one dataset."""

from ageml.components import TASKS
from ageml.domain import ColumnRoles, EvaluationPlan, Task
from ageml.specification.defects import SpecificationError, bound_defects
from ageml.specification.records import BoundSpecification, Decision, Specification


def bind(
    spec: Specification,
    task: Task,
    columns: ColumnRoles,
    inferred: tuple[Decision, ...] = (),
) -> BoundSpecification:
    """Complete a specification with what is known about a dataset, reporting every defect."""
    evaluation = spec.evaluation.model_dump()
    evaluation["metric"] = evaluation["metric"] or TASKS[task].metric
    shared = {name: getattr(spec, name) for name in Specification.model_fields}
    bound = BoundSpecification.model_validate(
        {
            **shared,
            "evaluation": EvaluationPlan.model_validate(evaluation),
            "search": spec.search.settled(spec.evaluation.folds * len(spec.seeds.estimator)),
            "task": task,
            "columns": columns,
            "inferred": inferred,
        }
    )
    if issues := list(bound_defects(bound)):
        raise SpecificationError(issues)
    return bound
