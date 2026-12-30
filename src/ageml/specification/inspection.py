"""What a dataset adds to a specification: declared by the user, or else inferred by fixed rules."""

import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, cast

from ageml.components import TASKS
from ageml.domain import ColumnKind, ColumnRoles, Task
from ageml.specification.binding import bind
from ageml.specification.defects import Issue, SpecificationError, is_numeric
from ageml.specification.records import (
    BoundSpecification,
    Decision,
    Inputs,
    Question,
    Specification,
)
from ageml.specification.structure import taken, tasks
from ageml.specification.values import as_dates, as_text, day_first

if TYPE_CHECKING:
    import pandas as pd

FEW_VALUES = 20  # below, distinct values say nothing about a column
SENTENCE = 5  # words from which text is worth reading; names have fewer
MANY_NUMBERS = 30  # more distinct whole numbers are quantities, fewer may be codes
DATE = r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})([T ].*)?"

# Such as id, customer_id, Id number and customerID, but not paid or humid.
IDENTIFIER = re.compile(r"(^|[\W_])(?i:id)([\W_]|$)|[a-z]I[dD]$")

REPEATED = "repeated values in a column named like an identifier"

# Answers the questions it can, by path. Those left out keep their guess.
type Decider = Callable[[tuple[Question, ...]], Mapping[str, str]]


def infer(
    spec: Specification,
    data: "pd.DataFrame",
    inputs: Inputs | None = None,
    decide: Decider | None = None,
    *,
    strict: bool = False,
) -> BoundSpecification:
    """Complete a specification for one dataset, recording a reason for all that is inferred.

    `decide` is asked, once, about everything in doubt. If `strict`, nothing is left to a guess.
    """
    inputs = inputs or Inputs()
    names = [str(name) for name in data.columns]
    if names != list(data.columns) or len(set(names)) < len(names):
        raise _defect("data", "column names must be text and unique")
    if inputs.target is not None and inputs.target not in names:
        raise _defect("columns.target", f"column {inputs.target!r} is not in the data")
    single = (inputs.target, inputs.group, inputs.time, inputs.sample_weight)
    declared = {*single, *inputs.sensitive, *inputs.features, *inputs.ignored}
    splits = inputs.group is None and inputs.time is None  # else how to split is settled
    kinds = taken(spec)
    left = [name for name in names if name not in declared]
    orders = {name: order for name in left if (order := _order(data[name])) is not None}
    found = [_role(data[name], splits, kinds) for name in left if name not in orders]
    named = _task(spec, data, inputs)
    if isinstance(named, Question):
        found.insert(0, named)
    decisions = _settled(found, decide, strict=strict)
    roles = {name: getattr(inputs, name) for name in ColumnRoles.model_fields}
    for item in decisions:
        section, _, name = item.path.partition(".")
        if section == "task":
            named = cast("Task", item.answer)
        elif item.answer not in ("group", "time"):
            roles[item.answer] += (name,)
        elif splits:
            roles[item.answer], splits = name, False
        else:
            raise _defect(item.path, "another column already says how to split the rows")
    task = cast("Task", named)  # a question about it was answered, or refused
    roles["ordinal"] = {**inputs.ordinal, **orders}
    for name in orders:
        reason = "categories that the data orders"
        decisions.append(Decision(path=f"columns.{name}", answer="ordinal", reason=reason))
    if spec.evaluation.metric is None:
        metric, reason = TASKS[task].metric, f"the default for {task}"
        decisions.append(Decision(path="evaluation.metric", answer=metric, reason=reason))
    return bind(spec, task, ColumnRoles.model_validate(roles), tuple(decisions))


def _settled(questions: list[Question], decide: Decider | None, *, strict: bool) -> list[Decision]:
    doubts = tuple(question for question in questions if len(question.options) > 1)
    answers = dict(decide(doubts)) if decide is not None and doubts else {}
    options = {question.path: question.options for question in doubts}
    for path, answer in answers.items():
        if answer not in options.get(path, ()):
            allowed = " or ".join(options.get(path, ())) or "no answer: it is not in doubt"
            raise ValueError(f"{path}: {answer!r} was answered, expected {allowed}")
    if open_ := [q for q in doubts if q.path not in answers and (strict or q.guess is None)]:
        texts = [(q.path, f"{q.reason}; say whether it is {' or '.join(q.options)}") for q in open_]
        raise SpecificationError([Issue(path=path, message=text) for path, text in texts])
    decisions = []
    for question in questions:
        path, reason, guess = question.path, question.reason, str(question.guess)
        if path in answers:
            item = Decision(path=path, answer=answers[path], reason=reason, source="user")
        elif len(question.options) == 1:
            item = Decision(path=path, answer=guess, reason=reason)
        else:
            (other,) = (option for option in question.options if option != guess)
            item = Decision(
                path=path, answer=guess, reason=reason, source="guess", alternative=other
            )
        decisions.append(item)
    return decisions


def _defect(path: str, message: str) -> SpecificationError:
    return SpecificationError([Issue(path=path, message=message)])


def _task(spec: Specification, data: "pd.DataFrame", inputs: Inputs) -> Question | Task:
    """The task if the user named it, otherwise what its evidence says."""
    named = inputs.task
    if named is not None and named != "prediction" and named != "structure":
        return named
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
        return _certain("task", left[0], f"the only {family} task of the specification")
    if inputs.target is None:
        raise _defect("columns.target", f"{family} needs a target column")
    return _predicted(data[inputs.target])


def _certain(path: str, answer: str, reason: str) -> Question:
    return Question(path=path, options=(answer,), reason=reason, guess=answer)


def _predicted(target: "pd.Series") -> Question:
    from pandas.api.types import is_datetime64_any_dtype

    values, name = target.dropna(), target.name
    distinct = values.nunique()
    if is_numeric(target):
        if distinct <= 2:
            return _certain("task", "classification", f"{name} has {distinct} distinct values")
        if (values % 1 != 0).any():
            return _certain("task", "regression", f"{name} has numbers with fractions")
        if distinct > MANY_NUMBERS:
            return _certain("task", "regression", f"{name} has {distinct} distinct numbers")
        reason = f"{name} has {distinct} distinct whole numbers, which can be classes or quantities"
        options = ("classification", "regression")
        return Question(path="task", options=options, reason=reason, guess=None)
    if is_datetime64_any_dtype(target):
        raise _defect("columns.target", f"{name} has dates, which cannot be predicted")
    return _certain("task", "classification", f"{name} has values that are not numbers")


def _order(column: "pd.Series") -> tuple[str, ...] | None:
    """The levels of an ordered category of pandas; no file has them."""
    import pandas as pd

    if not isinstance(column.dtype, pd.CategoricalDtype) or not column.dtype.ordered:
        return None
    levels = as_text(pd.Series(column.dtype.categories, dtype=object))
    return tuple(levels) if len(levels) > 1 else None


def _role(column: "pd.Series", splits: bool, kinds: frozenset[ColumnKind]) -> Question:
    """How the pipeline sees a column. Dropping one is a last resort, for what models misuse.

    `splits` tells whether a column can still say how to split the rows, and `kinds` are those the
    specification has a place for.
    """
    from pandas.api.types import (
        infer_dtype,
        is_datetime64_any_dtype,
        is_integer_dtype,
        is_timedelta64_dtype,
    )

    path = f"columns.{column.name}"

    def certain(answer: str, reason: str) -> Question:
        return _certain(path, answer, reason)

    def doubtful(guess: str, other: str, reason: str) -> Question:
        return Question(path=path, options=(guess, other), reason=reason, guess=guess)

    values = column.dropna()
    if values.empty:
        return certain("ignored", "no values")
    distinct = values.nunique()
    identifies = IDENTIFIER.search(str(column.name)) is not None
    grouping = splits and identifies and FEW_VALUES < distinct < len(values)
    if is_numeric(column):
        if distinct == len(column) > FEW_VALUES and is_integer_dtype(column):
            if int(values.max()) - int(values.min()) == distinct - 1:
                return certain("ignored", "a row number")
            if identifies:
                return certain("ignored", "an identifier")
        if grouping:
            return doubtful("numeric", "group", REPEATED)
        # With two values, both kinds tell a model the same.
        if 2 < distinct <= min(MANY_NUMBERS, len(values) / 2) and (values % 1 == 0).all():
            return doubtful("numeric", "categorical", "few distinct whole numbers")
        return certain("numeric", "numbers")
    if is_timedelta64_dtype(column):
        return certain("ignored", "durations")
    if infer_dtype(values) == "boolean":
        return certain("categorical", "true or false")
    text = values.astype("str")
    if is_datetime64_any_dtype(column) or text.str.fullmatch(DATE).all():
        try:
            as_dates(column, day_first(column))
        except ValueError:
            return certain("ignored", "dates that are ambiguous or invalid")
        guess = "datetime" if "datetime" in kinds else "ignored"
        return doubtful(guess, "time", "dates") if splits else certain(guess, "dates")
    if grouping:
        return doubtful("categorical", "group", REPEATED)
    many = distinct > max(FEW_VALUES, len(values) / 2)
    if text.str.fullmatch(r"\d+").all():
        return doubtful("ignored" if many else "categorical", "numeric", "numbers kept as text")
    if many and "text" in kinds and text.str.count(r"\w+").median() >= SENTENCE:
        return doubtful("text", "ignored", "mostly distinct text of several words")
    if many:
        reason = "mostly distinct text, such as names or comments"
        if distinct == len(values):
            return certain("ignored", reason)
        return doubtful("ignored", "categorical", reason)
    return certain("categorical", "text")
