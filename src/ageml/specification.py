"""Strict loading and reference validation of versioned pipeline specifications."""

from collections.abc import Generator, Iterator, Mapping
from importlib.util import find_spec
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import (
    AfterValidator,
    BeforeValidator,
    Discriminator,
    Field,
    PlainSerializer,
    Tag,
    ValidationError,
    model_validator,
)
from ruamel.yaml import YAML
from ruamel.yaml.constructor import DuplicateKeyError
from ruamel.yaml.error import MarkedYAMLError, YAMLError

from ageml.domain import (
    Choices,
    ColumnKind,
    ColumnRoles,
    EvaluationPlan,
    PipelinePlan,
    PlanNode,
    Range,
    Record,
    Task,
    Value,
)
from ageml.llm import LLM
from ageml.registry import COMPONENTS, METRICS, canonical_value, component, latest, supports
from ageml.settings import Budget, Execution, GenerationPolicy, SearchPolicy, Seeds


class Issue(Record):
    path: str
    message: str


class SpecificationError(ValueError):
    """Every located defect found in a specification, or in data checked against it."""

    def __init__(self, issues: list[Issue]) -> None:
        self.issues = tuple(issues)
        super().__init__("\n".join(f"{issue.path}: {issue.message}" for issue in issues))


def _domain_kind(raw: object) -> str:
    listed = isinstance(raw, Choices) or (isinstance(raw, dict) and "values" in raw)
    return "choices" if listed else "range"


def _domain_input(raw: Any) -> Any:
    # JSON arrays reach this validator as lists, so both spellings become tuples here.
    raw = _tuples(raw)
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


def load_specification(
    source: str | Path, overrides: Mapping[str, object] = MappingProxyType({})
) -> Specification:
    """Load YAML text, or a file given as a Path, reporting every located defect.

    `overrides` replaces settings by path, such as `{"budget.trials": 50}`.
    """
    text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
    try:
        document = YAML(typ="safe", pure=True).load(text)
    except DuplicateKeyError as error:
        raise SpecificationError([_located(error, "duplicate key")]) from None
    except MarkedYAMLError as error:
        raise SpecificationError([_located(error, error.problem or "invalid YAML")]) from None
    except YAMLError as error:
        raise SpecificationError([Issue(path="document", message=str(error))]) from None
    try:
        spec = Specification.model_validate(_overridden(_tuples(document), overrides))
    except ValidationError as error:
        issues = [
            Issue(path=_path(detail["loc"]), message=detail["msg"]) for detail in error.errors()
        ]
        raise SpecificationError(issues) from None
    if issues := list(_defects(spec)):
        raise SpecificationError(issues)
    return spec


def _overridden(document: Any, overrides: Mapping[str, object]) -> Any:
    if not isinstance(document, dict):
        return document  # validation reports it
    for path, value in overrides.items():
        section, name = path.split(".")
        if isinstance(settings := document.get(section, {}) or {}, dict):
            document[section] = {**settings, name: value}
    return document


def _located(error: MarkedYAMLError, message: str) -> Issue:
    line = error.problem_mark.line + 1 if error.problem_mark else 0
    detail = (error.problem or "").splitlines()[:1]
    return Issue(path=f"line {line}", message=": ".join([message, *detail]))


def _tuples(node: Any) -> Any:
    if isinstance(node, dict):
        return {key: _tuples(value) for key, value in node.items()}
    if isinstance(node, list):
        return tuple(_tuples(value) for value in node)
    return node


def _path(location: tuple[int | str, ...]) -> str:
    # The union tag that follows a parameter name is not part of the document.
    parts = [
        str(part)
        for index, part in enumerate(location)
        if index < 2 or location[index - 2] != "parameters" or part not in ("choices", "range")
    ]
    return ".".join(parts) or "document"


def _defects(spec: Specification) -> Iterator[Issue]:
    yield from _target_defects(spec.task, spec.columns)
    yield from _column_defects(spec.columns)
    if spec.generation.source == "llm" and spec.llm is None:
        yield Issue(path="llm", message="generation by an LLM needs llm.model")
    if spec.search.prioritizer == "llm" and spec.llm is None:
        yield Issue(path="llm", message="prioritization by an LLM needs llm.model")
    metric = METRICS.get(spec.evaluation.metric)
    if metric is None:
        yield Issue(path="evaluation.metric", message=f"unknown metric; use one of {[*METRICS]}")
    elif metric.task != spec.task:
        message = f"{spec.evaluation.metric} does not measure {spec.task}"
        yield Issue(path="evaluation.metric", message=message)

    if metric is not None:
        last_path = f"pipeline.{len(spec.pipeline) - 1}.candidates"
        for index, candidate in enumerate(spec.pipeline[-1].candidates):
            if candidate.use not in COMPONENTS:
                continue  # reported below
            try:
                supports(candidate.use, spec.evaluation.metric)
            except ValueError as error:
                yield Issue(path=f"{last_path}.{index}.use", message=str(error))

    kinds: set[ColumnKind] = set()
    if spec.columns.numeric:
        kinds.add("numeric")
    if spec.columns.categorical:
        kinds.add("categorical")
    seen: set[str] = set()
    last = len(spec.pipeline) - 1
    for index, stage in enumerate(spec.pipeline):
        path = f"pipeline.{index}"
        if not stage.routes:
            kinds = yield from _step_defects(
                stage, path, seen, kinds, spec.task, "last" if index == last else "stage"
            )
            continue
        yield from _identity_defects(stage.id, path, seen)
        if stage.candidates:
            yield Issue(path=path, message="declare either candidates or routes, not both")
        if index > 0:
            yield Issue(path=f"{path}.routes", message="only the first stage can route columns")
        if index == last:
            yield Issue(path=f"{path}.routes", message="the last stage must be an estimator")
        routed = [route.columns for route in stage.routes]
        if len(set(routed)) < len(routed) or set(routed) != kinds:
            message = f"routes must cover each declared column kind once: {sorted(kinds)}"
            yield Issue(path=f"{path}.routes", message=message)
        produced: set[ColumnKind] = set()
        for r, route in enumerate(stage.routes):
            yield from _identity_defects(route.id, f"{path}.routes.{r}", seen)
            route_kinds: set[ColumnKind] = {route.columns}
            for s, step in enumerate(route.steps):
                where = f"{path}.routes.{r}.steps.{s}"
                route_kinds = yield from _step_defects(
                    step, where, seen, route_kinds, spec.task, "route"
                )
            produced |= route_kinds
        kinds = produced | (kinds if stage.optional else set())
    yield from _rule_defects(spec)


def plan_defects(spec: Specification, plan: PipelinePlan) -> Iterator[Issue]:
    """Check a plan as if it were the only pipeline its specification declared."""

    def chosen(node: PlanNode) -> tuple[Candidate, ...]:
        owned = {
            d.key.name: d.domain
            for d in plan.domains
            if (d.key.node_id, d.key.candidate_id) == (node.node_id, node.candidate_id)
        }
        return (Candidate(use=node.candidate_id, parameters=owned),)

    def stage(node: PlanNode) -> Stage:
        if not node.routes:
            return Stage(id=node.node_id, candidates=chosen(node))
        routes = tuple(
            Route.model_construct(
                id=route.route_id,
                columns=route.columns,
                steps=tuple(Step(id=n.node_id, candidates=chosen(n)) for n in route.nodes),
            )
            for route in node.routes
        )
        return Stage(id=node.node_id, routes=routes)

    alone = {"pipeline": tuple(stage(node) for node in plan.nodes), "constraints": ()}
    yield from _defects(spec.model_copy(update=alone))


def _rule_defects(spec: Specification) -> Iterator[Issue]:
    uses: dict[str, set[str]] = {}
    for stage in spec.pipeline:
        for step in (stage, *(step for route in stage.routes for step in route.steps)):
            uses[step.id] = {candidate.use for candidate in step.candidates}
    seen: set[str] = set()
    for index, rule in enumerate(spec.constraints):
        path = f"constraints.{index}"
        yield from _identity_defects(rule.id, path, seen)
        located = {"when.steps": rule.when.steps, "require": rule.require, "forbid": rule.forbid}
        for field, atoms in located.items():
            for position, atom in enumerate(atoms):
                where = f"{path}.{field}.{position}"
                if atom.step not in uses:
                    yield Issue(path=f"{where}.step", message=f"unknown step {atom.step!r}")
                    continue
                for u, use in enumerate(atom.use):
                    if use not in uses[atom.step]:
                        message = f"{use} is not a candidate of {atom.step!r}"
                        yield Issue(path=f"{where}.use.{u}", message=message)
        if spec.task != "classification":
            for name, _ in rule.when.data.declared():
                if name in ("classes", "minority_fraction"):
                    message = "this fact exists only for classification"
                    yield Issue(path=f"{path}.when.data.{name}", message=message)


def _target_defects(task: Task, columns: ColumnRoles) -> Iterator[Issue]:
    if task == "clustering" and columns.target is not None:
        message = "clustering has no target; list a column of known groups as ignored"
        yield Issue(path="columns.target", message=message)
    elif task != "clustering" and columns.target is None:
        yield Issue(path="columns.target", message=f"{task} needs a target column")


def _column_defects(columns: ColumnRoles) -> Iterator[Issue]:
    if not columns.features:
        yield Issue(path="columns", message="declare at least one feature column")
    owners = {} if columns.target is None else {columns.target: "target"}
    for role in ("group", "time", "sample_weight"):
        name = getattr(columns, role)
        if name is not None and owners.setdefault(name, role) != role:
            yield Issue(path=f"columns.{role}", message=f"{name!r} is already {owners[name]}")
    for role in ("numeric", "categorical", "ignored"):
        for index, name in enumerate(getattr(columns, role)):
            if name in owners:
                message = f"{name!r} is already declared as {owners[name]}"
                yield Issue(path=f"columns.{role}.{index}", message=message)
            owners.setdefault(name, role)


def _identity_defects(identity: str, path: str, seen: set[str]) -> Iterator[Issue]:
    if identity in seen:
        yield Issue(path=f"{path}.id", message=f"duplicate id {identity!r}")
    seen.add(identity)


def _step_defects(
    step: Step,
    path: str,
    seen: set[str],
    kinds: set[ColumnKind],
    task: Task,
    place: Literal["route", "stage", "last"],
) -> Generator[Issue, None, set[ColumnKind]]:
    """Yield defects and return the column kinds that can leave the step."""
    estimates = task if place == "last" else None
    yield from _identity_defects(step.id, path, seen)
    if not step.candidates:
        yield Issue(path=f"{path}.candidates", message="declare at least one candidate")
    if estimates is not None and step.optional:
        yield Issue(path=f"{path}.optional", message="the final estimator cannot be optional")
    produced: set[ColumnKind] = set(kinds) if step.optional else set()
    uses = [candidate.use for candidate in step.candidates]
    for index, candidate in enumerate(step.candidates):
        where = f"{path}.candidates.{index}"
        if candidate.use in uses[:index]:
            yield Issue(path=f"{where}.use", message=f"duplicate candidate {candidate.use}")
        try:
            declared = component(candidate.use)
        except ValueError as error:
            yield Issue(path=f"{where}.use", message=str(error))
            continue
        if declared.estimates != estimates:
            role = f"a {estimates} estimator" if estimates else "a transformer, not an estimator"
            yield Issue(path=f"{where}.use", message=f"this stage needs {role}")
        elif declared.task not in (None, task):
            yield Issue(path=f"{where}.use", message=f"{candidate.use} is for {declared.task}")
        elif declared.resamples and place == "route":
            message = "resampling changes rows, so it belongs outside routes"
            yield Issue(path=f"{where}.use", message=message)
        elif unsupported := kinds - declared.accepts:
            message = f"{candidate.use} cannot receive {sorted(unsupported)} columns"
            yield Issue(path=f"{where}.use", message=message)
        produced |= {declared.produces} if declared.produces else kinds
        for name, domain in candidate.parameters.items():
            yield from _domain_defects(candidate.use, name, domain, f"{where}.parameters.{name}")
    return produced


def _domain_defects(use: str, name: str, domain: Choices | Range, path: str) -> Iterator[Issue]:
    located: dict[str, Value] = (
        {f"{path}.{index}": value for index, value in enumerate(domain.values)}
        if isinstance(domain, Choices)
        else {f"{path}.low": domain.low, f"{path}.high": domain.high}
    )
    declared = component(use)
    if name not in declared.parameters:
        located = {path: None}  # one report for the name instead of one per value
    for where, value in located.items():
        try:
            canonical_value(use, name, value)
        except ValueError as error:
            yield Issue(path=where, message=str(error))


def preflight(spec: Specification, data: pd.DataFrame) -> None:
    """Reject data or policies this version cannot honor, before any work or output exists."""
    if issues := list(data_defects(spec.task, spec.columns, data)):
        raise SpecificationError(issues)
    uses = [candidate.use for stage in spec.pipeline for candidate in stage.candidates]
    if any(component(use).resamples for use in uses) and find_spec("imblearn") is None:
        raise ValueError("resampling needs imbalanced-learn: install age-ml[imbalance]")


def data_defects(task: Task, columns: ColumnRoles, data: pd.DataFrame) -> Iterator[Issue]:
    yield from _target_defects(task, columns)
    for role in ("sample_weight", "sensitive"):
        if getattr(columns, role):
            yield Issue(path=f"columns.{role}", message="this role is not supported yet")
    located = {} if columns.target is None else {"columns.target": columns.target}
    for role in ("numeric", "categorical", "ignored"):
        located |= {f"columns.{role}.{i}": n for i, n in enumerate(getattr(columns, role))}
    for role in ("group", "time", "sample_weight"):
        if name := getattr(columns, role):
            located[f"columns.{role}"] = name
    present = [str(name) for name in data.columns]
    if len(set(present)) < len(present):
        yield Issue(path="data", message="column names must be unique")
        return
    if undeclared := sorted(set(present) - set(located.values()) - set(columns.sensitive)):
        message = f"undeclared columns: {', '.join(undeclared)}; list them as ignored or features"
        yield Issue(path="columns", message=message)
    for path, name in located.items():
        if name not in present:
            yield Issue(path=path, message=f"column {name!r} is not in the data")
        elif path.startswith("columns.numeric") and not _is_numeric(data[name]):
            yield Issue(path=path, message=f"column {name!r} is not numeric")
    if columns.target is not None and columns.target in present:
        target = data[columns.target]
        if target.isna().any():
            yield Issue(path="columns.target", message="the target has missing values")
        elif task == "classification" and target.nunique() < 2:
            yield Issue(path="columns.target", message="the target needs at least two classes")
        elif task == "regression" and not _is_numeric(target):
            yield Issue(path="columns.target", message="a regression target must be numeric")


def _is_numeric(column: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
