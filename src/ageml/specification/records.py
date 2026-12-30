"""The records a specification consists of."""

from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Discriminator,
    Field,
    PlainSerializer,
    Tag,
    model_validator,
)

from ageml.components import latest
from ageml.domain import (
    Choices,
    ColumnKind,
    ColumnRoles,
    EvaluationPlan,
    Range,
    Record,
    Task,
    Value,
)
from ageml.llm import LLM
from ageml.specification.policies import Budget, Execution, GenerationPolicy, SearchPolicy, Seeds


def _domain_kind(raw: object) -> str:
    listed = isinstance(raw, Choices) or (isinstance(raw, dict) and "values" in raw)
    return "choices" if listed else "range"


def _domain_input(raw: Any) -> Any:
    # JSON arrays reach this validator as lists, so both spellings become tuples here.
    raw = as_tuples(raw)
    return {"values": raw} if isinstance(raw, tuple) else raw


# A YAML list declares choices; a mapping with low/high/log declares a range.
type DomainSpec = Annotated[
    Annotated[Choices, Tag("choices")] | Annotated[Range, Tag("range")],
    Discriminator(_domain_kind),
    BeforeValidator(
        _domain_input,
        json_schema_input_type=tuple[Value, ...] | Range,
    ),
]


# Completed on loading, so that everything after it, saved runs included, sees full names.
type Use = Annotated[str, AfterValidator(latest)]


class Candidate(Record):
    use: Use
    parameters: Annotated[
        Mapping[str, DomainSpec],
        AfterValidator(MappingProxyType),
        PlainSerializer(dict),
    ] = Field(default_factory=dict, validate_default=True)


class Step(Record):
    """One stage: exactly one of its candidates is selected, or none if it is optional."""

    id: str = Field(min_length=1)
    optional: bool = False
    candidates: tuple[Candidate, ...] = ()


class Route(Record):
    id: str = Field(min_length=1)
    columns: ColumnKind
    steps: tuple[Step, ...] = Field(min_length=1)


class Stage(Step):
    """An outer stage, which may route column kinds instead of naming candidates."""

    routes: tuple[Route, ...] = ()


class Atom(Record):
    """True when the step is present and, if `use` is given, selects one of those candidates."""

    step: str
    use: tuple[Use, ...] = ()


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


class Condition(Record):
    """Conjunction of step, data and natural-language conditions; empty means always."""

    steps: tuple[Atom, ...] = ()
    data: DataCondition = DataCondition()
    semantic: str | None = Field(default=None, min_length=1)


class Rule(Record):
    """When the condition applies, every required atom holds and no forbidden atom does."""

    id: str = Field(min_length=1)
    when: Condition = Condition()
    require: tuple[Atom, ...] = ()
    forbid: tuple[Atom, ...] = ()
    soft: bool = False

    @model_validator(mode="after")
    def _consequential(self) -> "Rule":
        if not self.require and not self.forbid:
            raise ValueError("declare require or forbid")
        return self


class Specification(Record):
    version: Literal[1]
    name: str | None = Field(default=None, min_length=1)  # groups the runs of one study
    task: Task
    columns: ColumnRoles
    evaluation: EvaluationPlan
    budget: Budget = Budget()
    seeds: Seeds = Seeds()
    search: SearchPolicy = SearchPolicy()
    execution: Execution = Execution()
    generation: GenerationPolicy = GenerationPolicy()
    llm: LLM | None = None
    pipeline: tuple[Stage, ...] = Field(min_length=1)
    constraints: tuple[Rule, ...] = ()


def as_tuples(node: Any) -> Any:
    if isinstance(node, dict):
        return {key: as_tuples(value) for key, value in node.items()}
    if isinstance(node, list):
        return tuple(as_tuples(value) for value in node)
    return node
