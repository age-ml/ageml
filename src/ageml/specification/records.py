"""The records a specification consists of."""

from collections.abc import Iterator, Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    PlainSerializer,
    Tag,
    ValidationError,
    model_validator,
)

from ageml.components import (
    COMPONENTS,
    RANGES,
    Written,
    folded,
    is_path,
    latest,
    task_of,
)
from ageml.domain import (
    Choices,
    ColumnKind,
    ColumnRoles,
    DataProfile,
    EvaluationPlan,
    EvaluationPolicy,
    Family,
    KeyedBy,
    Named,
    Range,
    Record,
    Task,
    Value,
)
from ageml.llm import LLM, Exchange, LLMFailure
from ageml.specification.policies import (
    Assistance,
    Budget,
    Execution,
    GenerationPolicy,
    SearchPolicy,
    Seeds,
)

# Union tags are in angle brackets, which tells them from the document's own names in locations.


def _domain_kind(raw: object) -> str:
    listed = isinstance(raw, Choices) or (isinstance(raw, dict) and "values" in raw)
    return "<choices>" if listed else "<range>"


def _domain_input(raw: Any) -> Any:
    # JSON arrays reach this validator as lists, so both spellings become tuples here.
    raw = as_tuples(raw)
    return {"values": raw} if isinstance(raw, tuple) else raw


# A YAML list declares choices; a mapping with low/high/log declares a range.
type DomainSpec = Annotated[
    Annotated[Choices, Tag("<choices>")] | Annotated[Range, Tag("<range>")],
    Discriminator(_domain_kind),
    BeforeValidator(
        _domain_input,
        json_schema_input_type=tuple[Value, ...] | Range,
    ),
]


def _canonical(names: Mapping[Any, Any], full: Mapping[str, str], what: str) -> dict[Any, Any]:
    found: dict[Any, Any] = {}
    for name, value in names.items():
        known = full.get(folded(name), name) if isinstance(name, str) else name
        if known in found:
            raise ValueError(f"duplicate {what} {known}")
        found[known] = value
    return found


def _candidates(raw: Any) -> Any:
    """Complete names on loading, so that everything after it, saved runs included, sees them."""
    if not isinstance(raw, Mapping):
        return raw
    listed = {}
    names = {folded(name): latest(name) for name in raw if isinstance(name, str)}
    if len(names) < len(raw):
        raise ValueError("duplicate candidate, or one whose name is not text")
    for use, parameters in _canonical(raw, names, "candidate").items():
        if use in COMPONENTS and isinstance(parameters, Mapping):
            known = {folded(name): name for name in COMPONENTS[use].parameters}
            parameters = _canonical(parameters, known, "parameter")
        listed[use] = {} if parameters is None else parameters
    return listed


ANY = "any"
AUTO = "auto"
type Auto = Literal["auto"]


class Step(Record):
    """A named activity: exactly one candidate is selected, or none if it is optional.

    `auto` in place of a parameter's values, or of all parameters of a candidate, stands for the
    values worth trying: those a language model suggests for the dataset, or else the catalog's.
    """

    optional: bool = False
    candidates: Annotated[
        Named[Named[DomainSpec]],
        BeforeValidator(
            _candidates,
            json_schema_input_type=dict[str, dict[str, DomainSpec | str] | Auto | None],
        ),
    ] = Field(min_length=1)
    # Which were declared `auto`, by candidate; `any` for all its parameters.
    automatic: Named[tuple[str, ...]] = Field(default_factory=dict, validate_default=True)

    @model_validator(mode="before")
    @classmethod
    def _suggested(cls, raw: Any) -> Any:
        """Start from the values of the catalog, so that everything after it sees concrete ones."""
        if not isinstance(raw, Mapping) or not isinstance(raw.get("candidates"), Mapping):
            return raw
        automatic = {use: tuple(names) for use, names in (raw.get("automatic") or {}).items()}
        listed = {}
        for name, parameters in raw["candidates"].items():
            use = latest(name) if isinstance(name, str) else name
            values = RANGES.get(use, {})
            if isinstance(parameters, str) and parameters == AUTO:
                automatic[use], parameters = (ANY,), as_tuples(values)
            elif isinstance(parameters, Mapping):
                named = [p for p, d in parameters.items() if isinstance(d, str) and d == AUTO]
                known = (
                    {folded(p): p for p in COMPONENTS[use].parameters}
                    if named and (use in COMPONENTS)
                    else {}
                )
                if named:
                    full = [known.get(folded(p), p) for p in named]
                    automatic[use] = tuple(full)
                    parameters = {p: d for p, d in parameters.items() if p not in named} | {
                        p: as_tuples(values[p]) for p in full if p in values
                    }
            listed[name] = parameters
        return {**raw, "candidates": listed, "automatic": automatic}


def _part_form(raw: object) -> str:
    if isinstance(raw, str):
        return "<name>"
    return "<list>" if isinstance(raw, list | tuple) else "<block>"


# The name of a step or block, a list that stands for a sequence, or a block written in place.
type Part = Annotated[
    Annotated[str, Tag("<name>")]
    | Annotated[tuple[Part, ...], Field(min_length=1), Tag("<list>")]
    | Annotated[Block, Tag("<block>")],
    Discriminator(_part_form),
]


class Block(Record):
    """Parts one after another, side by side on their own columns, or exactly one of them."""

    optional: bool = False  # all of it or nothing
    sequence: tuple[Part, ...] | None = Field(default=None, min_length=1)
    parallel: KeyedBy[ColumnKind, Part] | None = Field(default=None, min_length=1)
    choice: tuple[Part, ...] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _one_form(self) -> "Block":
        if sum(form is not None for form in (self.sequence, self.parallel, self.choice)) != 1:
            raise ValueError("declare exactly one of sequence, parallel and choice")
        return self


def _selected(raw: Any) -> Any:
    if raw == ANY:
        return ()
    if isinstance(raw, list | tuple) and not raw:
        raise ValueError("name candidates, or write any")
    return (raw,) if isinstance(raw, str) else tuple(raw) if isinstance(raw, list) else raw


# Alternative candidates; none stands for any of them.
type Selected = Annotated[
    tuple[Annotated[str, AfterValidator(latest)], ...],
    BeforeValidator(_selected, json_schema_input_type=str | tuple[str, ...]),
    PlainSerializer(lambda uses: list(uses) or ANY),
]


class Bounds(Record):
    """An inclusive interval over a data fact."""

    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _bounded(self) -> "Bounds":
        if self.min is None and self.max is None:
            raise ValueError("declare min or max")
        return self

    def contains(self, value: float) -> bool:
        return (self.min is None or self.min <= value) and (self.max is None or value <= self.max)


class DataCondition(Record):
    """Conjunction over facts of the development data; fields mirror DataProfile."""

    rows: Bounds | None = None
    numeric_features: Bounds | None = None
    categorical_features: Bounds | None = None
    columns_with_missing: Bounds | None = None
    numeric_with_missing: Bounds | None = None
    max_categories: Bounds | None = None
    classes: Bounds | None = None
    minority_fraction: Bounds | None = None

    def declared(self) -> Iterator[tuple[str, Bounds]]:
        for name in type(self).model_fields:
            if (bounds := getattr(self, name)) is not None:
                yield name, bounds

    def holds(self, facts: DataProfile) -> bool:
        """Whether every condition holds; none does on a fact that the task lacks."""
        return all(
            (value := getattr(facts, name)) is not None and bounds.contains(value)
            for name, bounds in self.declared()
        )


class Condition(Record):
    """Conjunction of step, data and natural-language conditions; empty means always."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, Selected]

    data: DataCondition = DataCondition()
    semantic: str | None = Field(default=None, min_length=1)

    @property
    def selected(self) -> Mapping[str, tuple[str, ...]]:
        """What it says about steps and blocks: every key but the declared ones."""
        return self.__pydantic_extra__ or {}


class Rule(Record):
    """When the condition applies, everything required holds and nothing forbidden does.

    A rule can also be a sentence, which has no effect until a model says what it means.
    """

    model_config = ConfigDict(serialize_by_alias=True, validate_by_name=True)

    when: Condition = Field(default=Condition(), alias="if")
    require: Named[Selected] = Field(default_factory=dict, validate_default=True)
    forbid: Named[Selected] = Field(default_factory=dict, validate_default=True)
    soft: bool = False
    describe: str | None = Field(default=None, min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _sentence(cls, raw: Any) -> Any:
        return {"describe": raw} if isinstance(raw, str) else raw

    @property
    def pending(self) -> bool:
        """Whether it is still only a sentence."""
        return not self.require and not self.forbid

    @model_validator(mode="after")
    def _consequential(self) -> "Rule":
        if self.pending and self.describe is None:
            raise ValueError("declare require or forbid, or describe the rule in a sentence")
        if self.pending and self.when != Condition():
            raise ValueError("a sentence says by itself when it applies; leave out `if`")
        return self


type Verdict = Literal["applies", "does-not-apply", "unknown"]


class Answer(Record):
    verdict: Verdict
    confidence: float = Field(ge=0, le=1)
    evidence: str


class Judgment(Record):
    """What a model said about one rule, and what the policy made of it."""

    rule_id: str
    request: str
    policy: str
    resolution: Verdict
    answer: Answer | None = None
    rule: Rule | None = None  # what a rule in plain language means
    failure: LLMFailure | None = None


SCIKIT_LEARN = ("scikitlearn", "sklearn")


def _new_candidate(use: str, declared: Mapping[Any, Any]) -> tuple[Written | None, dict[Any, Any]]:
    """A candidate that no library offers as it is, and the values to try for its parameters."""
    values = {k: v for k, v in declared.items() if k not in ("describe", "runtime")}
    describe, runtime = declared.get("describe"), declared.get("runtime")
    if isinstance(runtime, str) and folded(runtime) in SCIKIT_LEARN:
        runtime = None
    if is_path(use) or (runtime is None and describe is None):
        return None, values  # a class that can be used as it is
    if latest(use) != use:
        raise ValueError(f"{use} is already {latest(use)}; give what you describe another name")
    try:
        task = values.pop("task", None) or task_of(use)
        named = tuple(sorted(map(str, values)))
        given = {"describe": describe, "runtime": runtime, "task": task, "parameters": named}
        return Written.model_validate({"name": use, **given}), values
    except ValidationError as error:
        found = error.errors()[0]
        raise ValueError(f"{use}.{'.'.join(map(str, found['loc']))}: {found['msg']}") from None


def _with_written(raw: Mapping[str, Any]) -> Any:
    """Give the candidates to be written, or written before, the names by which all else goes."""
    written = {}
    for item in raw.get("written") or ():
        known = item if isinstance(item, Written) else Written.model_validate(as_tuples(item))
        written[known.candidate_id] = known
    steps: dict[Any, Any] = {}
    for name, step in raw["steps"].items():
        steps[name] = step
        if not isinstance(step, Mapping) or not isinstance(step.get("candidates"), Mapping):
            continue
        candidates = {}
        for use, declared in step["candidates"].items():
            values = declared
            if isinstance(declared, Mapping) and declared.keys() & {"describe", "runtime"}:
                new, values = _new_candidate(str(use), declared)
                if new is not None:
                    written[new.candidate_id] = new
            candidates[use] = values
        steps[name] = {**step, "candidates": candidates}
    if not written:
        return as_tuples({**raw, "steps": steps})
    names = {folded(item.name): use for use, item in written.items()}
    if len(names) < len(written):
        raise ValueError("two candidates have the same name but different descriptions")

    def full(use: Any) -> Any:
        if isinstance(use, list | tuple):
            return type(use)(full(item) for item in use)
        return names.get(folded(use), use) if isinstance(use, str) else use

    def renamed(rule: Any) -> Any:
        if not isinstance(rule, Mapping):
            return rule
        parts = {
            part: {k: v if k in ("data", "semantic") else full(v) for k, v in uses.items()}
            for part, uses in rule.items()
            if part in ("if", "require", "forbid") and isinstance(uses, Mapping)
        }
        return {**rule, **parts}

    for name, step in steps.items():
        if isinstance(step, Mapping) and isinstance(step.get("candidates"), Mapping):
            candidates = {full(use): values for use, values in step["candidates"].items()}
            steps[name] = {**step, "candidates": candidates}
    rules = raw.get("constraints")
    if isinstance(rules, Mapping):
        rules = {name: renamed(rule) for name, rule in rules.items()}
    found = {"steps": steps, "constraints": rules or {}, "written": (*written.values(),)}
    return as_tuples({**raw, **found})


class Specification(Record):
    """What pipelines to try and how to compare them, for any dataset it suits."""

    version: Literal[1]
    name: str | None = Field(default=None, min_length=1)  # groups the runs of one study
    evaluation: EvaluationPolicy = EvaluationPolicy()
    budget: Budget = Budget()
    seeds: Seeds = Seeds()
    search: SearchPolicy = SearchPolicy()
    execution: Execution = Execution()
    generation: GenerationPolicy = GenerationPolicy()
    assistance: Assistance = Assistance()
    llm: LLM | None = LLM()
    pipeline: tuple[Part, ...] = Field(min_length=1)
    blocks: Named[Block] = Field(default_factory=dict, validate_default=True)
    steps: Named[Step] = Field(min_length=1)
    constraints: Named[Rule] = Field(default_factory=dict, validate_default=True)
    written: tuple[Written, ...] = ()  # candidates that a model writes, or wrote

    @model_validator(mode="before")
    @classmethod
    def _candidates_to_write(cls, raw: Any) -> Any:
        readable = isinstance(raw, Mapping) and isinstance(raw.get("steps"), Mapping)
        return _with_written(raw) if readable else raw


class Inputs(ColumnRoles):
    """What a user says about a dataset. The task and the columns left out are inferred."""

    task: Task | Family | None = None
    public: tuple[str, ...] = ()  # columns whose values a language model may see
    private: tuple[str, ...] = ()


class Question(Record):
    """Something to find out about a dataset. More than one option means that it is in doubt."""

    path: str  # `task`, or `columns.` or `privacy.` and a name
    options: tuple[str, ...] = Field(min_length=1)
    reason: str  # the evidence, without values
    guess: str | None  # taken when nobody answers; without one, somebody must


class Decision(Record):
    """Something inferred from a dataset, and why."""

    path: str
    answer: str
    reason: str
    source: Literal["rule", "guess", "user", "model"] = "rule"
    alternative: str | None = None  # what a guess could have been


class BoundSpecification(Specification):
    """A specification completed for one dataset, which is what a run records and executes."""

    evaluation: EvaluationPlan
    task: Task
    columns: ColumnRoles
    inferred: tuple[Decision, ...] = ()
    public: tuple[str, ...] = ()  # columns whose values a language model may see
    assisted: bool = False  # whether a model has said all it can, or there is none
    judgments: tuple[Judgment, ...] = ()
    exchanges: tuple[Exchange, ...] = ()  # until a run records them


def as_tuples(node: Any) -> Any:
    if isinstance(node, dict):
        return {key: as_tuples(value) for key, value in node.items()}
    if isinstance(node, list):
        return tuple(as_tuples(value) for value in node)
    return node
