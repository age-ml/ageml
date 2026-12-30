"""What a dataset adds to a specification: declared by the user, or else inferred by fixed rules."""

import re
from typing import TYPE_CHECKING, Literal

from ageml.components import TASKS
from ageml.domain import ColumnRoles, Task
from ageml.specification.binding import bind
from ageml.specification.defects import Issue, SpecificationError, is_numeric
from ageml.specification.records import BoundSpecification, Decision, Inputs, Specification
from ageml.specification.structure import tasks

if TYPE_CHECKING:
    import pandas as pd

FEW_VALUES = 20  # below, distinct values say nothing about a column
MANY_NUMBERS = 30  # whole numbers with more distinct values than this are quantities
DATE = r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})([T ].*)?"

# Such as id, customer_id, Id number and customerID, but not paid or humid.
IDENTIFIER = re.compile(r"(^|[\W_])(?i:id)([\W_]|$)|[a-z]I[dD]$")

type Role = Literal["numeric", "categorical", "ignored"]


def infer(
    spec: Specification, data: "pd.DataFrame", inputs: Inputs | None = None
) -> BoundSpecification:
    """Complete a specification for one dataset, recording a reason for all that is inferred."""
    inputs = inputs or Inputs()
    names = [str(name) for name in data.columns]
    if names != list(data.columns) or len(set(names)) < len(names):
        raise _defect("data", "column names must be text and unique")
    if inputs.target is not None and inputs.target not in names:
        raise _defect("columns.target", f"column {inputs.target!r} is not in the data")
    decisions = []
    task, reason = _task(spec, data, inputs)
    if reason:
        decisions.append(Decision(path="task", answer=task, reason=reason))
    if spec.evaluation.metric is None:
        reason = f"the default for {task}"
        decisions.append(
            Decision(path="evaluation.metric", answer=TASKS[task].metric, reason=reason)
        )
    roles = {role: list(getattr(inputs, role)) for role in ("numeric", "categorical", "ignored")}
    declared = {inputs.target, inputs.group, inputs.time, inputs.sample_weight, *inputs.sensitive}
    declared.update(*roles.values())
    for name in names:
        if name not in declared:
            role, reason = _role(data[name])
            roles[role].append(name)
            decisions.append(Decision(path=f"columns.{name}", answer=role, reason=reason))
    columns = ColumnRoles.model_validate(
        {
            **{name: getattr(inputs, name) for name in ColumnRoles.model_fields},
            **{role: tuple(named) for role, named in roles.items()},
        }
    )
    return bind(spec, task, columns, tuple(decisions))


def _defect(path: str, message: str) -> SpecificationError:
    return SpecificationError([Issue(path=path, message=message)])


def _task(spec: Specification, data: "pd.DataFrame", inputs: Inputs) -> tuple[Task, str | None]:
    """The task, with a reason unless the user named it."""
    named = inputs.task
    if named is not None and named != "prediction" and named != "structure":
        return named, None
    offered = tasks(spec)
    family = named or ("prediction" if inputs.target is not None else None)
    if family is None:
        if any(TASKS[task].family == "prediction" for task in offered):
            untargeted = [task for task in offered if TASKS[task].family == "structure"]
            other = f", or a task that needs none: {', '.join(untargeted)}" if untargeted else ""
            raise _defect("columns.target", f"name the target column{other}")
        family = "structure"
    if not (left := [task for task in offered if TASKS[task].family == family]):
        message = f"the specification is for {' or '.join(offered)}, which is not {family}"
        raise _defect("task", message)
    if len(left) == 1:
        return left[0], f"the only {family} task of the specification"
    if inputs.target is None:
        raise _defect("columns.target", f"{family} needs a target column")
    return _predicted(data[inputs.target])


def _predicted(target: "pd.Series") -> tuple[Task, str]:
    from pandas.api.types import is_datetime64_any_dtype

    values = target.dropna()
    distinct = values.nunique()
    if is_numeric(target):
        if distinct <= 2:
            return "classification", f"{target.name} has {distinct} distinct values"
        if (values % 1 != 0).any():
            return "regression", f"{target.name} has numbers with fractions"
        if distinct > MANY_NUMBERS:
            return "regression", f"{target.name} has {distinct} distinct numbers"
        message = (
            f"{target.name} has {distinct} distinct whole numbers, which can be classes or "
            "quantities; say whether the task is classification or regression"
        )
        raise _defect("task", message)
    if is_datetime64_any_dtype(target):
        raise _defect("columns.target", f"{target.name} has dates, which cannot be predicted")
    return "classification", f"{target.name} has values that are not numbers"


def _role(column: "pd.Series") -> tuple[Role, str]:
    """How the pipeline sees a column. Dropping one is a last resort, for what models misuse."""
    from pandas.api.types import (
        infer_dtype,
        is_datetime64_any_dtype,
        is_integer_dtype,
        is_timedelta64_dtype,
    )

    values = column.dropna()
    if values.empty:
        return "ignored", "no values"
    distinct = values.nunique()
    if is_numeric(column):
        if distinct == len(column) > FEW_VALUES and is_integer_dtype(column):
            if int(values.max()) - int(values.min()) == distinct - 1:
                return "ignored", "a row number"
            if IDENTIFIER.search(str(column.name)):
                return "ignored", "an identifier"
        return "numeric", "numbers"
    if is_datetime64_any_dtype(column) or is_timedelta64_dtype(column):
        return "ignored", "dates"
    if infer_dtype(values) == "boolean":
        return "categorical", "true or false"
    text = values.astype("str")
    if text.str.fullmatch(DATE).all():
        return "ignored", "dates"
    if distinct > max(FEW_VALUES, len(values) / 2):
        return "ignored", "mostly distinct text, such as names or comments"
    return "categorical", "text"
