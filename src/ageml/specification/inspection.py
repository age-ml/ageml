"""What a dataset adds to a specification: declared by the user, or else inferred by fixed rules."""

import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, cast

from pydantic import Field

from ageml.components import TASKS
from ageml.domain import ColumnKind, ColumnRoles, Named, Record, Task
from ageml.llm import LLMFailure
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

SURE = 0.7  # confidence from which the answer of a model counts
SAME = 3  # columns whose names differ only by a number, from which they are treated as one
PERSONAL = {  # what a column holds if any of its values looks like this
    "e-mail addresses": r"[^@\s]+@[^@\s]+\.\w+",
    "telephone numbers": r"\+\d[\d ()./-]{6,}\d|\(?\d{2,5}\)?[ -]\d{3,}[ -]?\d{3,}",
    "bank accounts": r"\b[A-Z]{2}\d{2} ?(?:[A-Z0-9]{4} ?){2,}[A-Z0-9]{1,4}\b",
    "card numbers": r"\b(?:\d{4}[ -]){3}\d{4}\b",
    "network addresses": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}

type Exposure = Literal["public", "private", "doubtful"]


class Reading(Record):
    """How fixed rules read one column, or several whose names differ only by a number."""

    label: str
    columns: tuple[str, ...]
    type: str
    distinct: int
    missing: float
    read_as: str
    because: str
    in_doubt: bool
    could_be: tuple[str, ...]


class Survey(Record):
    """A table without its values, for a model to look at."""

    rows: int
    target: str | None
    readings: tuple[Reading, ...]
    task: Question | None  # if it is in doubt


class Correction(Record):
    label: str
    kind: str
    reason: str
    confidence: float = Field(ge=0, le=1)


class TaskAdvice(Record):
    answer: str
    reason: str
    confidence: float = Field(ge=0, le=1)


class Advice(Record):
    """What a model makes of a survey."""

    privacy: Named[Exposure] = Field(default_factory=dict, validate_default=True)
    columns: tuple[Correction, ...] = ()
    task: TaskAdvice | None = None


type Consultant = Callable[[Survey], Advice | LLMFailure]


def infer(
    spec: Specification,
    data: "pd.DataFrame",
    inputs: Inputs | None = None,
    decide: Decider | None = None,
    *,
    strict: bool = False,
    consult: Consultant | None = None,
) -> BoundSpecification:
    """Complete a specification for one dataset, recording a reason for all that is inferred.

    `consult` asks a model first, which sees no value. What it is sure of settles a doubt, except
    what would change the evaluation or drop a column that seemed useful: that is left to
    `decide`, which is asked, once, about everything still in doubt. If `strict`, nothing is left
    to a guess, nor to a model.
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
    notes: list[Decision] = []
    advised: dict[str, Decision] = {}
    shown: tuple[str, ...] = ()
    if consult is not None:
        settled = {q.path.partition(".")[2]: q for q in found if q.path != "task"}
        doubt = named if isinstance(named, Question) and len(named.options) > 1 else None
        readings = _readings(data, settled, declared, kinds, splits, ask=spec.assistance.columns)
        survey = Survey(rows=len(data), target=inputs.target, readings=readings, task=doubt)
        advice = consult(survey)
        if isinstance(advice, LLMFailure):
            reason = f"no advice: {advice.message}"
            notes.append(Decision(path="assistance.columns", answer="not used", reason=reason))
            advice = Advice()
        elif spec.assistance.columns and not strict:
            advised = _advised(advice, survey, {q.path: q for q in found})
            found = [_reopened(question, advised) for question in found]
        if spec.assistance.values == "public" and advice.privacy:
            shown, doubts, private = _exposed(data, advice, survey, inputs)
            notes += private
            found += [] if strict else doubts
    decisions = _settled(found, decide, advised, strict=strict)
    roles = {name: getattr(inputs, name) for name in ColumnRoles.model_fields}
    for item in decisions:
        section, _, name = item.path.partition(".")
        if section == "task":
            named = cast("Task", item.answer)
        elif section == "privacy":
            shown += (name,) if item.answer == "public" else ()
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
    bound = bind(spec, task, ColumnRoles.model_validate(roles), (*decisions, *notes))
    used = {bound.columns.target, *bound.columns.features}
    return bound.model_copy(update={"public": tuple(n for n in names if n in shown and n in used)})


def _readings(
    data: "pd.DataFrame",
    questions: Mapping[str, Question],
    declared: set[str | None],
    kinds: frozenset[ColumnKind],
    splits: bool,
    *,
    ask: bool,
) -> tuple[Reading, ...]:
    """Describe every column by its name, type and counts, together those that are alike."""
    alike: dict[tuple[str, tuple[object, ...]], list[Reading]] = {}
    for name in map(str, data.columns):
        question = questions.get(name)
        could_be: tuple[str, ...] = ()
        if question is not None and ask:
            could_be = _alternatives(question, data[name], kinds, splits)
        reading = Reading(
            label=name,
            columns=(name,),
            type=str(data[name].dtype),
            distinct=int(data[name].nunique()),
            missing=round(float(data[name].isna().mean()), 3),
            read_as="declared by the user" if question is None else str(question.guess),
            because="" if question is None else question.reason,
            in_doubt=bool(could_be) and question is not None and len(question.options) > 1,
            could_be=could_be,
        )
        stem = re.sub(r"\d+", "#", name)
        key = (stem, (reading.type, reading.read_as, reading.because, reading.could_be))
        alike.setdefault(key, []).append(reading)
    found: list[Reading] = []
    for (stem, _), members in alike.items():
        if len(members) < SAME:
            found += members
            continue
        together = {
            "label": f"{stem} ({len(members)} columns)",
            "columns": tuple(reading.columns[0] for reading in members),
            "distinct": max(reading.distinct for reading in members),
            "missing": max(reading.missing for reading in members),
        }
        found.append(members[0].model_copy(update=together))
    return tuple(found)


def _alternatives(
    question: Question, column: "pd.Series", kinds: frozenset[ColumnKind], splits: bool
) -> tuple[str, ...]:
    """What else a column can be without failing later, whatever the rules think of it."""
    guess, found = question.guess, {*question.options}
    if not is_numeric(column):
        found.discard("numeric")  # it would have to be read from its file again
    if guess == "ignored" and len(question.options) == 1:
        return ()  # nothing in it to learn from
    if guess == "numeric" and (column.dropna() % 1 == 0).all():
        found.add("categorical")
    if guess in ("categorical", "text"):
        found |= {"categorical"} | ({"text"} & kinds)
    if splits and guess != "text":
        found.add("group")
    if splits and guess in ("numeric", "datetime"):
        found.add("time")
    return tuple(sorted((found | {"ignored"}) - {guess}))


def _advised(
    advice: Advice, survey: Survey, questions: Mapping[str, Question]
) -> dict[str, Decision]:
    """The usable answers of a model, by path. Those not to be applied are marked as guesses."""
    readings = {reading.label: reading for reading in survey.readings}
    found: dict[str, Decision] = {}
    task = survey.task
    answer = advice.task if task is not None else None
    if task and answer and answer.confidence >= SURE and answer.answer in task.options:
        found["task"] = Decision(
            path="task", answer=answer.answer, reason=answer.reason, source="model"
        )
    for item in advice.columns:
        reading = readings.get(item.label)
        if reading is None or item.confidence < SURE:
            continue
        if item.kind not in (reading.read_as, *reading.could_be):
            continue
        for name in reading.columns:
            question = questions.get(path := f"columns.{name}")
            if question is None or (item.kind == question.guess and not reading.in_doubt):
                continue
            splitting = item.kind in ("group", "time")
            drops = item.kind == "ignored" and "ignored" not in question.options
            other = next((o for o in question.options if o != item.kind), None)
            found[path] = Decision(
                path=path,
                answer=item.kind,
                reason=item.reason,
                source="guess" if splitting or drops else "model",
                alternative=other,
            )
    return found


def _reopened(question: Question, advised: dict[str, Decision]) -> Question:
    """Turn advice that a model may not settle alone into a doubt that says so."""
    item = advised.get(question.path)
    if item is None or item.source == "model" or question.guess is None:
        return question
    del advised[question.path]
    reason = f"{question.reason}; a model says: {item.reason}"
    options = (question.guess, item.answer)
    return question.model_copy(update={"options": options, "reason": reason})


def _exposed(
    data: "pd.DataFrame", advice: Advice, survey: Survey, inputs: Inputs
) -> tuple[tuple[str, ...], list[Question], list[Decision]]:
    """Which columns a model may see the values of, which to ask about, and why not the others.

    Local checks can only make a column private. What the user says comes before all.
    """
    public, doubts, private = list(inputs.public), [], []
    for reading in survey.readings:
        verdict = advice.privacy.get(reading.label, "private")
        for name in reading.columns:
            if name in (*inputs.public, *inputs.private) or verdict == "private":
                continue
            path = f"privacy.{name}"
            if (finding := _personal(data[name])) is not None:
                private.append(Decision(path=path, answer="private", reason=finding))
            elif verdict == "public":
                public.append(name)
            else:
                reason = "columns that may hold personal data"
                options = ("private", "public")
                doubts.append(Question(path=path, options=options, reason=reason, guess="private"))
    return tuple(public), doubts, private


def _personal(column: "pd.Series") -> str | None:
    """What makes a column private whatever its name, found on this machine."""
    values = column.dropna()
    if values.empty or is_numeric(column):
        return None
    text = values.astype("str")
    if text.str.fullmatch(DATE).all():
        return None
    for what, pattern in PERSONAL.items():
        if text.str.contains(pattern, regex=True).any():
            return f"it holds {what}"
    if values.nunique() > max(FEW_VALUES, len(values) / 2):
        return "mostly distinct text, such as names or comments"
    return None


def _settled(
    questions: list[Question],
    decide: Decider | None,
    advised: Mapping[str, Decision],
    *,
    strict: bool,
) -> list[Decision]:
    doubts = tuple(q for q in questions if len(q.options) > 1 and q.path not in advised)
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
        if path in advised:
            item = advised[path]
        elif path in answers:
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
