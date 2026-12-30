"""Immutable, content-identified records shared by every AGE-ML boundary."""

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    WrapSerializer,
    model_validator,
)

from ageml import defaults

SCHEMA_VERSION = 1

type Value = bool | int | float | str | tuple[Value, ...] | None
type Task = Literal["classification", "regression", "clustering"]
type Family = Literal["prediction", "structure"]
type Label = bool | int | float | str
type ColumnKind = Literal["numeric", "categorical", "datetime", "text"]


UNITS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}


def seconds(raw: object) -> object:
    """Convert a duration such as `90s` or `1h30m`; a bare number counts seconds."""
    if not isinstance(raw, str):
        return raw
    text = raw.replace(" ", "")
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?", text):
        return float(text)
    part = r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h|d)"
    if not re.fullmatch(f"(?:{part})+", text):
        raise ValueError(f"{raw!r} is not a duration such as 90s, 30m or 1h30m")
    return float(sum(float(number) * UNITS[unit] for number, unit in re.findall(part, text)))


type Duration = Annotated[float, BeforeValidator(seconds, json_schema_input_type=float | str)]


class Record(BaseModel):
    """A frozen value whose identity is the digest of its canonical payload."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    def canonical_payload(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @property
    def fingerprint(self) -> str:
        envelope = f"{type(self).__name__}/{SCHEMA_VERSION}\n{self.canonical_payload()}"
        return digest(envelope.encode())


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class ParameterKey(Record):
    """Structural ownership of a parameter; never recovered from a display string."""

    node_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    name: str = Field(min_length=1)

    def __str__(self) -> str:
        return f"{self.node_id}[{self.candidate_id}].{self.name}"


class Binding(Record):
    key: ParameterKey
    value: Value


class Choices(Record):
    """A finite, ordered set of exact native values."""

    values: tuple[Value, ...]

    @model_validator(mode="after")
    def _distinct(self) -> "Choices":
        if not self.values:
            raise ValueError("the domain is empty")
        if len({repr(value) for value in self.values}) < len(self.values):
            raise ValueError("the domain has repeated values")
        return self


class Range(Record):
    """A closed numeric interval; both bounds share the parameter's numeric type."""

    low: int | float
    high: int | float
    log: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> "Range":
        if self.low >= self.high:
            raise ValueError("low must be below high")
        if self.log and self.low <= 0:
            raise ValueError("a logarithmic domain needs a positive low bound")
        return self


type Domain = Choices | Range


def contains(domain: Domain, value: Value) -> bool:
    """Membership without conflating values such as 1, 1.0 and True."""
    if isinstance(domain, Choices):
        return any(repr(value) == repr(choice) for choice in domain.values)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return type(value) is type(domain.low) and domain.low <= value <= domain.high


class ParameterDomain(Record):
    key: ParameterKey
    domain: Domain


class PlanRoute(Record):
    route_id: str = Field(min_length=1)
    columns: ColumnKind
    nodes: tuple["PlanNode", ...]


class PlanNode(Record):
    """One occurrence of a candidate; composite nodes route column kinds to nested nodes."""

    node_id: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    routes: tuple[PlanRoute, ...] = ()

    def walk(self) -> Iterator["PlanNode"]:
        yield self
        for route in self.routes:
            for node in route.nodes:
                yield from node.walk()


class PipelinePlan(Record):
    task: Task
    nodes: tuple[PlanNode, ...] = Field(min_length=1)
    domains: tuple[ParameterDomain, ...] = ()

    def walk(self) -> Iterator[PlanNode]:
        """Every node, including those nested in routes, in pipeline order."""
        for node in self.nodes:
            yield from node.walk()


def _sorted[T](named: Mapping[Any, T]) -> Mapping[Any, T]:
    return MappingProxyType(dict(sorted(named.items())))


def _plain(named: Mapping[Any, Any], serialize: SerializerFunctionWrapHandler) -> Any:
    return serialize(dict(named))


# Sorted, so that the order in which a document names things cannot change a run.
def _distinct_levels(levels: tuple[str, ...]) -> tuple[str, ...]:
    if len(set(levels)) < len(levels):
        raise ValueError("a level is repeated")
    return levels


type Named[T] = KeyedBy[str, T]
type KeyedBy[K, T] = Annotated[Mapping[K, T], AfterValidator(_sorted), WrapSerializer(_plain)]


# The levels of an ordered category, from the lowest.
type Order = Annotated[tuple[str, ...], Field(min_length=2), AfterValidator(_distinct_levels)]


class ColumnRoles(Record):
    target: str | None = None  # clustering has none
    numeric: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    ordinal: Named[Order] = Field(default_factory=dict, validate_default=True)
    datetime: tuple[str, ...] = ()
    text: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()
    group: str | None = None
    time: str | None = None
    sample_weight: str | None = None
    sensitive: tuple[str, ...] = ()

    @property
    def features(self) -> tuple[str, ...]:
        return (*self.numeric, *self.categorical, *self.ordinal, *self.datetime, *self.text)

    def of_kind(self, kind: ColumnKind) -> tuple[str, ...]:
        """The features a pipeline receives as one kind; ordered categories arrive as ranks."""
        named: tuple[str, ...] = getattr(self, kind)
        return (*named, *self.ordinal) if kind == "numeric" else named


class DatasetSnapshot(Record):
    content_digest: str
    columns: ColumnRoles
    names: tuple[str, ...]
    dtypes: tuple[str, ...]
    rows: int
    source_rows: int | None = None  # of the file these rows were drawn from


class DataArtifact(Record):
    """The retained copy of the dataset that lets a run resume on its own."""

    digest: str


class DataProfile(Record):
    """Aggregate facts about development rows, usable by declarative rules."""

    rows: int
    numeric_features: int
    categorical_features: int
    columns_with_missing: int
    numeric_with_missing: int
    max_categories: int
    classes: int | None
    minority_fraction: float | None
    # What the values of public columns look like; those of others are never described.
    distributions: Named[str] = Field(default_factory=dict, validate_default=True)


class EvaluationPolicy(Record):
    metric: str | None = None  # that of the task
    split_seed: int = defaults.SPLIT_SEED
    test_fraction: float = Field(default=defaults.TEST_FRACTION, gt=0, lt=1)
    folds: int = Field(default=defaults.FOLDS, ge=1)  # 1 is a holdout of validation_fraction
    validation_fraction: float = Field(default=defaults.VALIDATION_FRACTION, gt=0, lt=1)


class EvaluationPlan(EvaluationPolicy):
    """A policy for a known task."""

    metric: str


class Fold(Record):
    train: tuple[int, ...] = Field(min_length=1)
    validation: tuple[int, ...] = Field(min_length=1)


class Partition(Record):
    """Row positions fixed for a whole run, and the class order probabilities must use."""

    test: tuple[int, ...] = Field(min_length=1)
    folds: tuple[Fold, ...] = Field(min_length=1)
    classes: tuple[Label, ...] = ()

    @property
    def development(self) -> tuple[int, ...]:
        """Every row that search may inspect, in position order."""
        return tuple(sorted({row for f in self.folds for row in f.train + f.validation}))


class CodeRevision(Record):
    source_digest: str
    origin: Literal["template", "llm", "human"]
    generator: str  # the template or prompt that produced it
    parent: str | None = None  # the revision this one repairs or edits
    request: str | None = None  # the LLM request that wrote it


class Environment(Record):
    python: str
    platform: str
    threads: int
    packages: tuple[tuple[str, str], ...]
    image: str | None = None


class TrialSpec(Record):
    """Every input that can affect the scientific behavior of one trial."""

    dataset: str
    evaluation: str
    partition: str
    plan: str
    revision: str
    environment: str
    bindings: tuple[Binding, ...]
    estimator_seed: int
    seeds: tuple[Binding, ...]


class Configuration(Record):
    """One concrete parameter assignment of a plan, evaluated across every estimator seed."""

    plan: str
    revision: str
    verification: str
    bindings: tuple[Binding, ...]


class Prediction(Record):
    row_id: int
    label: Label
    probabilities: tuple[float, ...] | None = None


type ScoreRole = Literal["validation", "test", "post-hoc-test"]


class FoldResult(Record):
    """Trusted scoring of one complete set of held-out predictions."""

    score_role: ScoreRole = "validation"
    metric: str
    score: float
    classes: tuple[Label, ...] = ()
    observed: tuple[Binding, ...] = ()
    predictions: tuple[Prediction, ...]


type FailureKind = Literal[
    "invalid-configuration",  # a library rejected the parameter values
    "code-defect",  # the factory source is unusable
    "fitting-failure",  # the pipeline raised while learning or predicting
    "invalid-output",  # predictions violate the output contract
    "timeout",
    "cancelled",
    "infrastructure-failure",  # the worker disappeared without reporting; retryable
]


class Failure(Record):
    kind: FailureKind
    message: str


class Success(Record):
    """Unscored worker output; `observed` is read back from the constructed estimator."""

    row_ids: tuple[int, ...]
    labels: tuple[Label, ...]
    classes: tuple[Label, ...] = ()
    probabilities: tuple[tuple[float, ...], ...] | None = None
    observed: tuple[Binding, ...] = ()
    facts: Named[str] = Field(default_factory=dict, validate_default=True)  # what a check found


type Outcome = Success | Failure


class EligibleConfiguration(Record):
    configuration: str
    score: float


class SelectionRecord(Record):
    """The frozen winner and refit policy; eligible configurations keep admission order."""

    metric: str
    partition: str
    eligible: tuple[EligibleConfiguration, ...]
    tie_policy: Literal["earliest-admitted"] = "earliest-admitted"
    winner: str
    refit_rows: Literal["development"] = "development"
    refit_seed: int
    seeds: tuple[Binding, ...]


class FinalModel(Record):
    """The exact refitted artifact, or the reason there is none."""

    selection: str
    artifact: str | None = None
    failure: Failure | None = None


class TestAccess(Record):
    """Its presence means test features may have been exposed; it is never removed."""

    __test__ = False  # not a pytest class

    model: str


class FinalEvaluation(Record):
    model: str
    status: Literal["complete", "failed", "interrupted"]
    result: FoldResult | None = None
    failure: Failure | None = None


class Lineage(Record):
    """The run another one was derived from, and what changed between them."""

    run_id: str
    directory: str
    plan: str | None = None  # the plan whose source or structure was edited
    revised_plan: str | None = None  # the plan that replaced it
    revision: str | None = None  # the source a person wrote
    metric: str | None = None  # the metric before it changed
    test_exposed: bool  # whether this revision could follow a look at the test rows
